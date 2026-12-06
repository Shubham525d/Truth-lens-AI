import uuid
from datetime import datetime, timedelta
from typing import Optional, List
from sqlalchemy.ext.asyncio import AsyncSession
from sqlalchemy import select, update
from backend.database.models import DetectionJob, User, JobStatus, DetectionClass
from backend.config.settings import settings


class JobCRUD:

    @staticmethod
    async def create(
        db: AsyncSession,
        filename: Optional[str],
        media_type: Optional[str],
        file_sha256: Optional[str],
        file_size_bytes: Optional[int],
        modalities: List[str],
        xai_level: str,
        generator_id_enabled: bool,
        user_id: Optional[uuid.UUID] = None,
    ) -> DetectionJob:
        expires = datetime.utcnow() + timedelta(seconds=settings.job_ttl_seconds)
        job = DetectionJob(
            id=uuid.uuid4(),
            user_id=user_id,
            filename=filename,
            media_type=media_type,
            file_sha256=file_sha256,
            file_size_bytes=file_size_bytes,
            modalities=modalities,
            xai_level=xai_level,
            generator_id_enabled=generator_id_enabled,
            status=JobStatus.QUEUED,
            expires_at=expires,
        )
        db.add(job)
        await db.commit()
        await db.refresh(job)
        return job

    @staticmethod
    async def get(db: AsyncSession, job_id: uuid.UUID) -> Optional[DetectionJob]:
        result = await db.execute(select(DetectionJob).where(DetectionJob.id == job_id))
        return result.scalar_one_or_none()

    @staticmethod
    async def get_by_hash(db: AsyncSession, sha256: str) -> Optional[DetectionJob]:
        """Check cache — if we've seen this exact file before, return cached result."""
        cutoff = datetime.utcnow() - timedelta(seconds=settings.cache_ttl_seconds)
        result = await db.execute(
            select(DetectionJob)
            .where(
                DetectionJob.file_sha256 == sha256,
                DetectionJob.status == JobStatus.COMPLETE,
                DetectionJob.completed_at >= cutoff,
            )
            .order_by(DetectionJob.completed_at.desc())
            .limit(1)
        )
        return result.scalar_one_or_none()

    @staticmethod
    async def update_status(
        db: AsyncSession,
        job_id: uuid.UUID,
        status: JobStatus,
        celery_task_id: Optional[str] = None,
    ) -> None:
        values = {"status": status}
        if status == JobStatus.DETECTING:
            values["started_at"] = datetime.utcnow()
        if celery_task_id:
            values["celery_task_id"] = celery_task_id
        await db.execute(
            update(DetectionJob).where(DetectionJob.id == job_id).values(**values)
        )
        await db.commit()

    @staticmethod
    async def save_result(db: AsyncSession, job_id: uuid.UUID, result: dict) -> None:
        completed = datetime.utcnow()
        started = result.get("_started_at")
        processing_ms = None
        if started:
            processing_ms = int((completed - started).total_seconds() * 1000)

        await db.execute(
            update(DetectionJob)
            .where(DetectionJob.id == job_id)
            .values(
                status=JobStatus.COMPLETE,
                completed_at=completed,
                processing_time_ms=processing_ms,
                authenticity_score=result.get("authenticity_score"),
                confidence=result.get("confidence"),
                confidence_low=result.get("confidence_interval", [None, None])[0],
                confidence_high=result.get("confidence_interval", [None, None])[1],
                detection_class=result.get("detection_class"),
                manipulation_type=result.get("manipulation_type"),
                generator_hypothesis=result.get("generator_hypothesis"),
                generator_confidence=result.get("generator_confidence"),
                visual_evidence=result.get("visual_evidence"),
                forensic_evidence=result.get("forensic_evidence"),
                cross_modal_evidence=result.get("cross_modal_evidence"),
                provenance_evidence=result.get("provenance_evidence"),
                suspicious_regions=result.get("suspicious_regions"),
                heatmap_path=result.get("heatmap_path"),
                ela_map_path=result.get("ela_map_path"),
            )
        )
        await db.commit()

    @staticmethod
    async def save_error(db: AsyncSession, job_id: uuid.UUID, error: str) -> None:
        await db.execute(
            update(DetectionJob)
            .where(DetectionJob.id == job_id)
            .values(status=JobStatus.FAILED, error_message=error, completed_at=datetime.utcnow())
        )
        await db.commit()

    @staticmethod
    async def list_user_jobs(
        db: AsyncSession, user_id: uuid.UUID, limit: int = 20, offset: int = 0
    ) -> List[DetectionJob]:
        result = await db.execute(
            select(DetectionJob)
            .where(DetectionJob.user_id == user_id)
            .order_by(DetectionJob.created_at.desc())
            .limit(limit)
            .offset(offset)
        )
        return list(result.scalars().all())
