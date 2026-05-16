"""
FastAPI application — Multimodal Document Intelligence API.

Endpoints
---------
POST /extract                   — single-file synchronous extraction
POST /extract/batch             — multi-file async extraction via Celery
GET  /jobs/{job_id}             — batch job status + results
GET  /review-queue              — paginated list of flagged extractions
PATCH /review/{extraction_id}  — human correction submission
"""

from __future__ import annotations

import io
import os
import tempfile
import uuid
from typing import Annotated, Any

from fastapi import Depends, FastAPI, File, Form, HTTPException, Query, UploadFile, status
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from PIL import Image
from pydantic import BaseModel, Field
from sqlalchemy.ext.asyncio import AsyncSession

from api.database import (
    AsyncSessionLocal,
    apply_human_review,
    create_batch_job,
    create_extraction,
    get_batch_job,
    get_extraction,
    get_session,
    init_db,
    list_review_queue,
)
from extractor.pdf_processor import process_image_file, process_pdf_bytes
from extractor.schemas import DocumentType, ExtractionResult
from extractor.vision_extractor import VisionExtractor

# ---------------------------------------------------------------------------
# Config
# ---------------------------------------------------------------------------

OPENAI_API_KEY = os.getenv("OPENAI_API_KEY", "")
MAX_FILE_SIZE = int(os.getenv("MAX_FILE_SIZE_MB", "10")) * 1024 * 1024
ALLOWED_TYPES = {"application/pdf", "image/png", "image/jpeg", "image/webp"}
ALLOWED_EXTENSIONS = {".pdf", ".png", ".jpg", ".jpeg", ".webp"}

app = FastAPI(
    title="Document Intelligence API",
    version="1.0.0",
    description="Multimodal document extraction with GPT-4o vision and confidence scoring.",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.on_event("startup")
async def startup() -> None:
    await init_db()


def get_extractor() -> VisionExtractor:
    if not OPENAI_API_KEY:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="OPENAI_API_KEY is not configured.",
        )
    return VisionExtractor(api_key=OPENAI_API_KEY)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _validate_upload(file: UploadFile, data: bytes) -> None:
    ext = os.path.splitext(file.filename or "")[1].lower()
    if ext not in ALLOWED_EXTENSIONS:
        raise HTTPException(
            status_code=status.HTTP_415_UNSUPPORTED_MEDIA_TYPE,
            detail=f"Unsupported file type '{ext}'. Allowed: {ALLOWED_EXTENSIONS}",
        )
    if len(data) > MAX_FILE_SIZE:
        raise HTTPException(
            status_code=status.HTTP_413_REQUEST_ENTITY_TOO_LARGE,
            detail=f"File exceeds {MAX_FILE_SIZE // (1024*1024)} MB limit.",
        )


async def _run_extraction(
    extractor: VisionExtractor,
    filename: str,
    file_data: bytes,
    extraction_id: str,
) -> ExtractionResult:
    ext = os.path.splitext(filename)[1].lower()

    if ext == ".pdf":
        pdf_result = process_pdf_bytes(file_data)
        if len(pdf_result.images) == 1:
            result = await extractor.extract(
                pdf_result.images[0],
                filename=filename,
                extraction_id=extraction_id,
            )
        else:
            result = await extractor.extract_pages(
                pdf_result.images,
                filename=filename,
                extraction_id=extraction_id,
            )
        result.text_extraction_used = not pdf_result.used_vision
    else:
        img = Image.open(io.BytesIO(file_data))
        result = await extractor.extract(img, filename=filename, extraction_id=extraction_id)

    result.extraction_id = extraction_id
    return result


async def _persist_extraction(
    session: AsyncSession,
    result: ExtractionResult,
) -> None:
    await create_extraction(
        session,
        extraction_id=result.extraction_id,
        filename=result.filename or "",
        document_type=result.document_type.value,
        extracted_data=result.data.model_dump(),
        confidence_score=result.overall_confidence,
        needs_human_review=result.needs_human_review,
        processing_time_ms=result.processing_time_ms,
        page_count=result.page_count,
    )


# ---------------------------------------------------------------------------
# POST /extract
# ---------------------------------------------------------------------------

@app.post(
    "/extract",
    response_model=dict,
    summary="Extract structured data from a single document",
)
async def extract_document(
    file: UploadFile = File(..., description="PDF, PNG, or JPEG file (max 10 MB)"),
    doc_type: str | None = Form(None, description="Optional hint: invoice|purchase_order|receipt|table|general"),
    extractor: VisionExtractor = Depends(get_extractor),
    session: AsyncSession = Depends(get_session),
) -> dict[str, Any]:
    data = await file.read()
    _validate_upload(file, data)

    hint: DocumentType | None = None
    if doc_type:
        try:
            hint = DocumentType(doc_type)
        except ValueError:
            raise HTTPException(status_code=400, detail=f"Unknown doc_type '{doc_type}'")

    extraction_id = str(uuid.uuid4())

    # For hinted extractions override the classifier
    ext = os.path.splitext(file.filename or "")[1].lower()
    if ext == ".pdf":
        pdf_result = process_pdf_bytes(data)
        if len(pdf_result.images) == 1:
            result = await extractor.extract(
                pdf_result.images[0], filename=file.filename or "upload", doc_type=hint,
                extraction_id=extraction_id,
            )
        else:
            result = await extractor.extract_pages(
                pdf_result.images, filename=file.filename or "upload", doc_type=hint,
                extraction_id=extraction_id,
            )
        result.text_extraction_used = not pdf_result.used_vision
    else:
        img = Image.open(io.BytesIO(data))
        result = await extractor.extract(
            img, filename=file.filename or "upload", doc_type=hint, extraction_id=extraction_id,
        )

    result.extraction_id = extraction_id
    await _persist_extraction(session, result)

    return result.model_dump()


# ---------------------------------------------------------------------------
# POST /extract/batch
# ---------------------------------------------------------------------------

class BatchResponse(BaseModel):
    job_id: str
    total_files: int
    status: str = "queued"


@app.post(
    "/extract/batch",
    response_model=BatchResponse,
    status_code=status.HTTP_202_ACCEPTED,
    summary="Queue multiple files for async extraction",
)
async def extract_batch(
    files: list[UploadFile] = File(..., description="Multiple PDF/image files"),
    session: AsyncSession = Depends(get_session),
) -> BatchResponse:
    if not files:
        raise HTTPException(status_code=400, detail="No files provided.")

    # Read + validate synchronously before queueing
    file_records: list[tuple[str, bytes]] = []
    for f in files:
        data = await f.read()
        _validate_upload(f, data)
        file_records.append((f.filename or "upload", data))

    job = await create_batch_job(session, total_files=len(file_records))

    # Write temp files and dispatch Celery tasks
    try:
        from tasks.celery_worker import process_document_task
    except ImportError:
        raise HTTPException(
            status_code=503,
            detail="Celery worker is not available. Ensure Redis and Celery are running.",
        )

    for filename, raw in file_records:
        ext = os.path.splitext(filename)[1]
        with tempfile.NamedTemporaryFile(delete=False, suffix=ext) as tmp:
            tmp.write(raw)
            tmp_path = tmp.name
        extraction_id = str(uuid.uuid4())
        process_document_task.delay(
            file_path=tmp_path,
            filename=filename,
            extraction_id=extraction_id,
            job_id=job.id,
        )

    return BatchResponse(job_id=job.id, total_files=len(file_records))


# ---------------------------------------------------------------------------
# GET /jobs/{job_id}
# ---------------------------------------------------------------------------

@app.get("/jobs/{job_id}", summary="Get batch job status and results")
async def get_job(
    job_id: str,
    session: AsyncSession = Depends(get_session),
) -> dict[str, Any]:
    job = await get_batch_job(session, job_id)
    if not job:
        raise HTTPException(status_code=404, detail="Job not found.")

    response: dict[str, Any] = {
        "job_id": job.id,
        "status": job.status,
        "total_files": job.total_files,
        "completed_files": job.completed_files,
        "failed_files": job.failed_files,
        "created_at": job.created_at.isoformat(),
        "completed_at": job.completed_at.isoformat() if job.completed_at else None,
    }

    if job.status == "completed" and job.extraction_ids:
        extractions = []
        for eid in job.extraction_ids:
            row = await get_extraction(session, eid)
            if row:
                extractions.append({
                    "extraction_id": row.id,
                    "filename": row.filename,
                    "document_type": row.document_type,
                    "confidence_score": row.confidence_score,
                    "needs_human_review": row.needs_human_review,
                    "extracted_data": row.extracted_data,
                })
        response["extractions"] = extractions

    return response


# ---------------------------------------------------------------------------
# GET /review-queue
# ---------------------------------------------------------------------------

@app.get("/review-queue", summary="List extractions flagged for human review")
async def review_queue(
    page: Annotated[int, Query(ge=1)] = 1,
    page_size: Annotated[int, Query(ge=1, le=100)] = 20,
    session: AsyncSession = Depends(get_session),
) -> dict[str, Any]:
    rows, total = await list_review_queue(session, page=page, page_size=page_size)
    return {
        "page": page,
        "page_size": page_size,
        "total": total,
        "pages": (total + page_size - 1) // page_size,
        "items": [
            {
                "extraction_id": r.id,
                "filename": r.filename,
                "document_type": r.document_type,
                "confidence_score": r.confidence_score,
                "created_at": r.created_at.isoformat(),
                "extracted_data": r.extracted_data,
            }
            for r in rows
        ],
    }


# ---------------------------------------------------------------------------
# PATCH /review/{extraction_id}
# ---------------------------------------------------------------------------

class ReviewPayload(BaseModel):
    corrected_data: dict[str, Any] = Field(..., description="Corrected extraction fields")
    reviewed_by: str = Field(..., min_length=1, description="Reviewer identifier (name or email)")


@app.patch("/review/{extraction_id}", summary="Submit human-corrected values")
async def submit_review(
    extraction_id: str,
    payload: ReviewPayload,
    session: AsyncSession = Depends(get_session),
) -> dict[str, Any]:
    row = await apply_human_review(
        session,
        extraction_id,
        corrected_data=payload.corrected_data,
        reviewed_by=payload.reviewed_by,
    )
    if not row:
        raise HTTPException(status_code=404, detail="Extraction not found.")

    return {
        "extraction_id": row.id,
        "reviewed": row.reviewed,
        "reviewed_by": row.reviewed_by,
        "reviewed_at": row.reviewed_at.isoformat() if row.reviewed_at else None,
        "corrected_data": row.corrected_data,
    }


# ---------------------------------------------------------------------------
# Health check
# ---------------------------------------------------------------------------

@app.get("/health", include_in_schema=False)
async def health() -> dict[str, str]:
    return {"status": "ok"}
