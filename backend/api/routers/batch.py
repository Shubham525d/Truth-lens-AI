import hashlib
import uuid
from pathlib import Path
from typing import List
from fastapi import APIRouter, File, UploadFile, Form, HTTPException, Depends
from sqlalchemy.ext.asyncio import AsyncSession

from backend.api.dependencies import get_db, get_current_user_optional
from backend.database.crud import JobCRUD
from backend.workers.detection_tasks import run_detection
from backend.database.models import JobStatus
from backend.config.settings import settings
from backend.config.logging_config import get_logger

logger = get_logger(__name__)
router = APIRouter()

MAX_BATCH_SIZE = 20


@router.post("/batch/analyze")
async def batch_analyze(
    files: List[UploadFile] = File(...),
    modalities: str = Form(default='["visual","provenance"]'),
    xai_level: str = Form(default="basic"),
    db: AsyncSession = Depends(get_db),
    user=Depends(get_current_user_optional),
):
    """
    Submit up to 20 media files for parallel deepfake analysis.
    Returns a list of job_ids. Poll each individually via GET /results/{job_id}.
    """
    if len(files) > MAX_BATCH_SIZE:
        raise HTTPException(
            status_code=400,
            detail=f"Batch size {len(files)} exceeds maximum {MAX_BATCH_SIZE}",
        )

    import json
    try:
        modality_list = json.loads(modalities)
    except json.JSONDecodeError:
        modality_list = ["visual", "provenance"]

    max_bytes = settings.max_file_size_mb * 1024 * 1024
    job_ids = []

    for file in files:
        contents = await file.read()
        if len(contents) > max_bytes:
            logger.warning(f"Batch: skipping {file.filename} — too large ({len(contents)} bytes)")
            continue

        sha256 = hashlib.sha256(contents).hexdigest()
        cached = await JobCRUD.get_by_hash(db, sha256)
        if cached:
            job_ids.append({"job_id": str(cached.id), "filename": file.filename, "cached": True})
            continue

        job_id = str(uuid.uuid4())
        upload_dir = settings.upload_dir / job_id
        upload_dir.mkdir(parents=True, exist_ok=True)
        suffix = Path(file.filename or "upload").suffix or ".jpg"
        file_path = upload_dir / f"media{suffix}"
        with open(file_path, "wb") as f:
            f.write(contents)

        job = await JobCRUD.create(
            db=db,
            filename=file.filename,
            media_type="image",
            file_sha256=sha256,
            file_size_bytes=len(contents),
            modalities=modality_list,
            xai_level=xai_level,
            generator_id_enabled=True,
            user_id=user.id if user else None,
        )

        task = run_detection.apply_async(
            args=[str(job.id), str(file_path), modality_list, xai_level],
            queue="detection",
        )
        await JobCRUD.update_status(db, job.id, JobStatus.DETECTING, celery_task_id=task.id)

        job_ids.append({"job_id": str(job.id), "filename": file.filename, "cached": False})

    return {
        "batch_size": len(job_ids),
        "jobs": job_ids,
        "message": f"Submitted {len(job_ids)} jobs. Poll each via GET /api/v1/results/{{job_id}}",
    }
