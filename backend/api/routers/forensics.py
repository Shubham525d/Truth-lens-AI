import uuid
from pathlib import Path
from fastapi import APIRouter, HTTPException, Depends
from fastapi.responses import FileResponse
from sqlalchemy.ext.asyncio import AsyncSession

from backend.api.dependencies import get_db
from backend.database.crud import JobCRUD
from backend.database.models import JobStatus
from backend.config.logging_config import get_logger

logger = get_logger(__name__)
router = APIRouter()


@router.get("/forensics/{job_id}/heatmap")
async def get_heatmap(job_id: str, db: AsyncSession = Depends(get_db)):
    """Serve the Grad-CAM++ overlay image for a completed job."""
    job = await _get_complete_job(job_id, db)
    if not job.heatmap_path:
        raise HTTPException(status_code=404, detail="Heatmap not generated for this job")
    path = Path(job.heatmap_path)
    if not path.exists():
        raise HTTPException(status_code=404, detail="Heatmap file not found on disk")
    return FileResponse(path, media_type="image/jpeg", filename=f"heatmap_{job_id}.jpg")


@router.get("/forensics/{job_id}/ela")
async def get_ela_map(job_id: str, db: AsyncSession = Depends(get_db)):
    """Serve the Error Level Analysis map for a completed job."""
    job = await _get_complete_job(job_id, db)
    if not job.ela_map_path:
        raise HTTPException(status_code=404, detail="ELA map not generated for this job")
    path = Path(job.ela_map_path)
    if not path.exists():
        raise HTTPException(status_code=404, detail="ELA file not found on disk")
    return FileResponse(path, media_type="image/jpeg", filename=f"ela_{job_id}.jpg")


@router.get("/forensics/{job_id}/regions")
async def get_suspicious_regions(job_id: str, db: AsyncSession = Depends(get_db)):
    """Return the list of suspicious regions with bounding boxes and descriptions."""
    job = await _get_complete_job(job_id, db)
    return {
        "job_id": job_id,
        "suspicious_regions": job.suspicious_regions or [],
        "total": len(job.suspicious_regions or []),
    }


async def _get_complete_job(job_id: str, db: AsyncSession):
    try:
        jid = uuid.UUID(job_id)
    except ValueError:
        raise HTTPException(status_code=400, detail="Invalid job_id")
    job = await JobCRUD.get(db, jid)
    if not job:
        raise HTTPException(status_code=404, detail="Job not found")
    if job.status != JobStatus.COMPLETE:
        raise HTTPException(status_code=409, detail=f"Job not complete yet (status: {job.status.value})")
    return job
