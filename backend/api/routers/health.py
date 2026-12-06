import time
from fastapi import APIRouter, HTTPException, Depends
from fastapi.responses import FileResponse
from sqlalchemy.ext.asyncio import AsyncSession
import uuid

from backend.api.dependencies import get_db
from backend.api.schemas.response import HealthResponse
from backend.core.ensemble.meta_learner import meta_learner
from backend.config.settings import settings
from backend.config.model_registry import model_registry
from backend.config.logging_config import get_logger

logger = get_logger(__name__)
_started_at = time.time()

router = APIRouter()


@router.get("/health", response_model=HealthResponse)
async def health_check():
    return HealthResponse(
        status="ok",
        version=settings.app_version,
        models=model_registry.status_report(),
        uptime_seconds=round(time.time() - _started_at, 1),
    )


@router.get("/health/ready")
async def readiness():
    """Kubernetes readiness probe — fails if no models are loaded."""
    loaded = [k for k, v in model_registry.status_report().items() if v["loaded"]]
    if not loaded:
        raise HTTPException(status_code=503, detail="No models loaded")
    return {"ready": True, "models_loaded": loaded}
