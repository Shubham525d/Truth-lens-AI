import time
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI, Request, UploadFile, File
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from fastapi.staticfiles import StaticFiles
from backend.api.routers.analyze_router import (
    router as analyze_router
)
from backend.config.settings import settings
from backend.config.logging_config import configure_logging, get_logger
from backend.api.routers import detection, batch, forensics, reports, health, ws

# TEMP disabled until frontend fully stable
# from backend.api.middleware.rate_limiter import RateLimiterMiddleware
# from backend.api.middleware.request_logger import RequestLoggerMiddleware


# =========================
# LOGGING
# =========================
configure_logging()
logger = get_logger(__name__)

_startup_time = time.time()


# =========================
# STARTUP / SHUTDOWN
# =========================
@asynccontextmanager
async def lifespan(app: FastAPI):
    logger.info("TruthLens AI starting — loading ensemble models...")

    try:
        meta_learner.load_all()
        logger.info("All models loaded. API is ready.")

    except Exception as e:
        logger.error(f"Model loading failed: {e} — API starting in degraded mode")

    yield

    logger.info("TruthLens AI shutting down.")


# =========================
# APP
# =========================
app = FastAPI(
    title="TruthLens AI",
    description=(
        "Research-grade synthetic media forensics platform. "
        "Detects deepfakes, AI-generated images, and manipulated media."
    ),
    version=settings.app_version,
    docs_url=f"{settings.api_prefix}/docs",
    redoc_url=f"{settings.api_prefix}/redoc",
    openapi_url=f"{settings.api_prefix}/openapi.json",
    lifespan=lifespan,
)


# =========================
# CORS FIX
# =========================
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


# =========================
# OUTPUTS FOLDER
# =========================
Path("outputs").mkdir(exist_ok=True)
app.mount("/outputs", StaticFiles(directory="outputs"), name="outputs")


# =========================
# ROUTERS
# =========================
app.include_router(
    analyze_router,
    prefix="/api",
    tags=["Analysis"]
)
app.include_router(health.router, prefix=settings.api_prefix, tags=["Health"])
app.include_router(detection.router, prefix=settings.api_prefix, tags=["Detection"])
app.include_router(batch.router, prefix=settings.api_prefix, tags=["Batch"])
app.include_router(forensics.router, prefix=settings.api_prefix, tags=["Forensics"])
app.include_router(reports.router, prefix=settings.api_prefix, tags=["Reports"])
app.include_router(ws.router, prefix=settings.api_prefix, tags=["WebSockets"])


# =========================
# ROOT ROUTE
# =========================
@app.get("/")
def root():
    return {"message": "TruthLens AI API running"}


# =========================
# VIDEO TEST ROUTE
# =========================
@app.post("/api/v1/predict-video-direct")
async def predict_video_direct(file: UploadFile = File(...)):
    return {
        "video": file.filename,
        "status": "working"
    }


# =========================
# DOCS SAFE BYPASS
# =========================
@app.middleware("http")
async def bypass_docs_rate_limit(request: Request, call_next):
    return await call_next(request)


# =========================
# GLOBAL ERROR HANDLER
# =========================
@app.exception_handler(Exception)
async def global_exception_handler(request: Request, exc: Exception):
    logger.error(f"Unhandled exception on {request.url}: {exc}", exc_info=True)

    return JSONResponse(
        status_code=500,
        content={
            "detail": "Internal server error",
            "type": type(exc).__name__,
        },
    )


# =========================
# RUN
# =========================
if __name__ == "__main__":
    import uvicorn

    uvicorn.run(
        "backend.api.main:app",
        host="127.0.0.1",
        port=8000,
        reload=True,
    )
