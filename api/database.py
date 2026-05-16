"""
Async PostgreSQL layer via SQLAlchemy 2.x + asyncpg.

Tables
------
extractions   — one row per processed document
"""

from __future__ import annotations

import os
import uuid
from datetime import datetime, timezone
from typing import Any, AsyncGenerator

from sqlalchemy import Boolean, DateTime, Float, Integer, String, Text, func, select, update
from sqlalchemy.dialects.postgresql import JSONB, UUID
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker, create_async_engine
from sqlalchemy.orm import DeclarativeBase, Mapped, mapped_column

DATABASE_URL = os.getenv(
    "DATABASE_URL",
    "postgresql+asyncpg://docuser:docpass@localhost:5432/docdb",
)

engine = create_async_engine(
    DATABASE_URL,
    pool_size=10,
    max_overflow=20,
    pool_pre_ping=True,
    echo=False,
)

AsyncSessionLocal = async_sessionmaker(engine, expire_on_commit=False)


# ---------------------------------------------------------------------------
# ORM Models
# ---------------------------------------------------------------------------

class Base(DeclarativeBase):
    pass


class Extraction(Base):
    __tablename__ = "extractions"

    id: Mapped[str] = mapped_column(
        UUID(as_uuid=False), primary_key=True, default=lambda: str(uuid.uuid4())
    )
    filename: Mapped[str] = mapped_column(String(512), nullable=False)
    document_type: Mapped[str] = mapped_column(String(64), nullable=False)
    extracted_data: Mapped[dict] = mapped_column(JSONB, nullable=False, default=dict)
    confidence_score: Mapped[float] = mapped_column(Float, nullable=False, default=0.0)
    needs_human_review: Mapped[bool] = mapped_column(Boolean, nullable=False, default=False)
    reviewed: Mapped[bool] = mapped_column(Boolean, nullable=False, default=False)
    reviewed_by: Mapped[str | None] = mapped_column(String(256), nullable=True)
    reviewed_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)
    corrected_data: Mapped[dict | None] = mapped_column(JSONB, nullable=True)
    processing_time_ms: Mapped[float] = mapped_column(Float, nullable=False, default=0.0)
    page_count: Mapped[int] = mapped_column(Integer, nullable=False, default=1)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), server_default=func.now(), nullable=False
    )


class BatchJob(Base):
    __tablename__ = "batch_jobs"

    id: Mapped[str] = mapped_column(
        UUID(as_uuid=False), primary_key=True, default=lambda: str(uuid.uuid4())
    )
    status: Mapped[str] = mapped_column(String(32), nullable=False, default="pending")
    total_files: Mapped[int] = mapped_column(Integer, nullable=False, default=0)
    completed_files: Mapped[int] = mapped_column(Integer, nullable=False, default=0)
    failed_files: Mapped[int] = mapped_column(Integer, nullable=False, default=0)
    extraction_ids: Mapped[list] = mapped_column(JSONB, nullable=False, default=list)
    error_detail: Mapped[str | None] = mapped_column(Text, nullable=True)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), server_default=func.now(), nullable=False
    )
    completed_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)


# ---------------------------------------------------------------------------
# DB lifecycle
# ---------------------------------------------------------------------------

async def init_db() -> None:
    async with engine.begin() as conn:
        await conn.run_sync(Base.metadata.create_all)


async def get_session() -> AsyncGenerator[AsyncSession, None]:
    async with AsyncSessionLocal() as session:
        try:
            yield session
            await session.commit()
        except Exception:
            await session.rollback()
            raise


# ---------------------------------------------------------------------------
# CRUD — Extractions
# ---------------------------------------------------------------------------

async def create_extraction(
    session: AsyncSession,
    *,
    filename: str,
    document_type: str,
    extracted_data: dict[str, Any],
    confidence_score: float,
    needs_human_review: bool,
    processing_time_ms: float = 0.0,
    page_count: int = 1,
    extraction_id: str | None = None,
) -> Extraction:
    row = Extraction(
        id=extraction_id or str(uuid.uuid4()),
        filename=filename,
        document_type=document_type,
        extracted_data=extracted_data,
        confidence_score=confidence_score,
        needs_human_review=needs_human_review,
        processing_time_ms=processing_time_ms,
        page_count=page_count,
    )
    session.add(row)
    await session.flush()
    return row


async def get_extraction(session: AsyncSession, extraction_id: str) -> Extraction | None:
    result = await session.get(Extraction, extraction_id)
    return result


async def list_review_queue(
    session: AsyncSession, *, page: int = 1, page_size: int = 20
) -> tuple[list[Extraction], int]:
    offset = (page - 1) * page_size
    stmt = (
        select(Extraction)
        .where(Extraction.needs_human_review == True, Extraction.reviewed == False)
        .order_by(Extraction.created_at.asc())
        .offset(offset)
        .limit(page_size)
    )
    count_stmt = (
        select(func.count())
        .select_from(Extraction)
        .where(Extraction.needs_human_review == True, Extraction.reviewed == False)
    )
    rows = (await session.execute(stmt)).scalars().all()
    total = (await session.execute(count_stmt)).scalar_one()
    return list(rows), total


async def apply_human_review(
    session: AsyncSession,
    extraction_id: str,
    *,
    corrected_data: dict[str, Any],
    reviewed_by: str,
) -> Extraction | None:
    row = await session.get(Extraction, extraction_id)
    if row is None:
        return None
    row.corrected_data = corrected_data
    row.reviewed = True
    row.reviewed_by = reviewed_by
    row.reviewed_at = datetime.now(timezone.utc)
    row.needs_human_review = False
    await session.flush()
    return row


# ---------------------------------------------------------------------------
# CRUD — Batch Jobs
# ---------------------------------------------------------------------------

async def create_batch_job(session: AsyncSession, *, total_files: int) -> BatchJob:
    job = BatchJob(total_files=total_files, status="pending")
    session.add(job)
    await session.flush()
    return job


async def get_batch_job(session: AsyncSession, job_id: str) -> BatchJob | None:
    return await session.get(BatchJob, job_id)


async def update_batch_job(
    session: AsyncSession,
    job_id: str,
    *,
    status: str | None = None,
    completed_files: int | None = None,
    failed_files: int | None = None,
    extraction_ids: list[str] | None = None,
    error_detail: str | None = None,
    completed_at: datetime | None = None,
) -> None:
    values: dict[str, Any] = {}
    if status is not None:
        values["status"] = status
    if completed_files is not None:
        values["completed_files"] = completed_files
    if failed_files is not None:
        values["failed_files"] = failed_files
    if extraction_ids is not None:
        values["extraction_ids"] = extraction_ids
    if error_detail is not None:
        values["error_detail"] = error_detail
    if completed_at is not None:
        values["completed_at"] = completed_at
    if values:
        stmt = update(BatchJob).where(BatchJob.id == job_id).values(**values)
        await session.execute(stmt)
        await session.flush()
