"""
Celery worker — async batch document processing.

Each task:
  1. Reads the temp file written by the API
  2. Runs vision extraction
  3. Persists the result to PostgreSQL
  4. Updates the BatchJob progress counters
  5. Cleans up the temp file
"""

from __future__ import annotations

import asyncio
import os
import uuid
from datetime import datetime, timezone
from pathlib import Path

from celery import Celery
from celery.utils.log import get_task_logger

REDIS_URL = os.getenv("REDIS_URL", "redis://localhost:6379/0")
DATABASE_URL = os.getenv(
    "DATABASE_URL",
    "postgresql+asyncpg://docuser:docpass@localhost:5432/docdb",
)
OPENAI_API_KEY = os.getenv("OPENAI_API_KEY", "")

celery_app = Celery(
    "doc_intelligence",
    broker=REDIS_URL,
    backend=REDIS_URL,
)

celery_app.conf.update(
    task_serializer="json",
    result_serializer="json",
    accept_content=["json"],
    timezone="UTC",
    enable_utc=True,
    task_track_started=True,
    task_acks_late=True,               # re-queue on worker crash
    worker_prefetch_multiplier=1,      # one task at a time per worker process
    result_expires=3600,               # results TTL: 1 hour
)

logger = get_task_logger(__name__)


def _run_async(coro):
    """Run an async coroutine from a sync Celery task."""
    try:
        loop = asyncio.get_event_loop()
        if loop.is_closed():
            raise RuntimeError
    except RuntimeError:
        loop = asyncio.new_event_loop()
        asyncio.set_event_loop(loop)
    return loop.run_until_complete(coro)


async def _process_async(
    file_path: str,
    filename: str,
    extraction_id: str,
    job_id: str,
) -> None:
    from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker, create_async_engine

    from api.database import (
        create_extraction,
        get_batch_job,
        update_batch_job,
    )
    from extractor.pdf_processor import process_pdf_bytes
    from extractor.schemas import ExtractionResult
    from extractor.vision_extractor import VisionExtractor
    from PIL import Image
    import io

    engine = create_async_engine(DATABASE_URL, pool_size=2)
    factory = async_sessionmaker(engine, expire_on_commit=False)

    extractor = VisionExtractor(api_key=OPENAI_API_KEY)
    path = Path(file_path)
    ext = path.suffix.lower()

    try:
        raw = path.read_bytes()

        if ext == ".pdf":
            pdf_result = process_pdf_bytes(raw)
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
            img = Image.open(io.BytesIO(raw))
            result = await extractor.extract(img, filename=filename, extraction_id=extraction_id)

        result.extraction_id = extraction_id

        async with factory() as session:
            async with session.begin():
                row = await create_extraction(
                    session,
                    extraction_id=extraction_id,
                    filename=filename,
                    document_type=result.document_type.value,
                    extracted_data=result.data.model_dump(),
                    confidence_score=result.overall_confidence,
                    needs_human_review=result.needs_human_review,
                    processing_time_ms=result.processing_time_ms,
                    page_count=result.page_count,
                )

                job = await get_batch_job(session, job_id)
                if job:
                    new_completed = job.completed_files + 1
                    new_ids = (job.extraction_ids or []) + [extraction_id]
                    is_done = (new_completed + job.failed_files) >= job.total_files
                    await update_batch_job(
                        session,
                        job_id,
                        completed_files=new_completed,
                        extraction_ids=new_ids,
                        status="completed" if is_done else "processing",
                        completed_at=datetime.now(timezone.utc) if is_done else None,
                    )

    except Exception as exc:
        logger.error("Extraction failed for %s: %s", filename, exc, exc_info=True)
        async with factory() as session:
            async with session.begin():
                job = await get_batch_job(session, job_id)
                if job:
                    new_failed = job.failed_files + 1
                    is_done = (job.completed_files + new_failed) >= job.total_files
                    await update_batch_job(
                        session,
                        job_id,
                        failed_files=new_failed,
                        status="completed" if is_done else "processing",
                        error_detail=str(exc)[:1000],
                        completed_at=datetime.now(timezone.utc) if is_done else None,
                    )
        raise

    finally:
        # Clean up temp file
        try:
            path.unlink(missing_ok=True)
        except Exception:
            pass
        await engine.dispose()


@celery_app.task(
    bind=True,
    name="tasks.process_document",
    max_retries=3,
    default_retry_delay=30,
    autoretry_for=(Exception,),
    retry_backoff=True,
)
def process_document_task(
    self,
    *,
    file_path: str,
    filename: str,
    extraction_id: str,
    job_id: str,
) -> dict:
    """
    Celery task: extract a single document and persist the result.

    Args:
        file_path:      Absolute path to the temp file written by the API.
        filename:       Original upload filename (for display).
        extraction_id:  Pre-generated UUID for this extraction row.
        job_id:         Parent batch job UUID.
    """
    logger.info("Processing %s (job=%s)", filename, job_id)
    _run_async(_process_async(file_path, filename, extraction_id, job_id))
    return {"extraction_id": extraction_id, "status": "completed"}
