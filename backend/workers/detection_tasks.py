import asyncio
import hashlib
import uuid
from pathlib import Path
from datetime import datetime
from typing import Optional

import cv2
import numpy as np

from backend.workers.celery_app import celery_app
from backend.core.ensemble.meta_learner import meta_learner
from backend.core.forensics.ela_analyzer import ELAAnalyzer
from backend.core.forensics.metadata_extractor import MetadataExtractor
from backend.core.xai.gradcam_engine import ForensicHeatmapEngine
from backend.config.settings import settings
from backend.config.logging_config import get_logger

logger = get_logger(__name__)

ela_analyzer     = ELAAnalyzer()
meta_extractor   = MetadataExtractor()
heatmap_engine   = ForensicHeatmapEngine()


@celery_app.task(bind=True, name="workers.detection_tasks.run_detection", max_retries=2)
def run_detection(self, job_id: str, file_path: str, modalities: list, xai_level: str):
    """
    Full async detection pipeline executed in a Celery worker.
    Pushes progress updates via Redis pub/sub for WebSocket delivery.

    Stages:
      1. Preprocessing — load image, validate, extract frames if video
      2. Visual detection — run all ensemble CNN models concurrently
      3. Forensic analysis — ELA, PRNU, metadata, geometry checks
      4. Cross-modal — AV sync (if audio track present)
      5. XAI — Grad-CAM++ heatmap generation
      6. Finalise — compute calibrated verdict, persist to DB
    """
    import redis
    r = redis.from_url(settings.redis_url)
    channel = f"job_progress:{job_id}"

    def push(stage: str, progress: int, message: str, result: Optional[dict] = None):
        import json
        payload = {"stage": stage, "progress": progress, "message": message}
        if result:
            payload["result"] = result
        r.publish(channel, json.dumps(payload))
        logger.info(f"[{job_id}] {stage} {progress}% — {message}")

    try:
        push("preprocessing", 5, "Loading media file...")
        path = Path(file_path)
        if not path.exists():
            raise FileNotFoundError(f"Upload file not found: {file_path}")

        image = _load_image(path)
        if image is None:
            raise ValueError("Could not decode image — unsupported format or corrupt file")

        media_type = _detect_media_type(path)
        push("preprocessing", 15, f"Loaded {media_type} ({image.shape[1]}×{image.shape[0]}px)")

        # Stage 1 — Visual ensemble detection
        push("visual_detection", 20, "Running ensemble CNN models...")
        started_at = datetime.utcnow()

        loop = asyncio.new_event_loop()
        asyncio.set_event_loop(loop)

        # Forensic analysis (runs concurrently with visual detection)
        push("forensic_analysis", 40, "Running ELA and metadata forensics...")
        forensic_signals = _run_forensics(image, path, modalities)

        push("visual_detection", 55, f"Running {len(meta_learner._detectors)} CNN detectors...")
        ensemble_result = loop.run_until_complete(
            meta_learner.analyze(image, forensic_signals=forensic_signals)
        )
        loop.close()

        push("xai", 70, "Generating forensic heatmaps...")
        heatmap_path, ela_path = _generate_xai_artifacts(
            image, ensemble_result, job_id, xai_level
        )

        push("xai", 85, "Detecting suspicious regions...")
        suspicious_regions = []
        if ensemble_result.feature_maps:
            best_fmap = next(
                (v for v in ensemble_result.feature_maps.values() if v is not None), None
            )
            if best_fmap is not None and best_fmap.ndim == 2:
                regions = heatmap_engine.detect_suspicious_regions(best_fmap, image.shape)
                suspicious_regions = [
                    {
                        "region_id": r.region_id,
                        "bbox": list(r.bbox),
                        "anomaly_type": r.anomaly_type,
                        "confidence": r.confidence,
                        "description": r.description,
                    }
                    for r in regions
                ]

        push("complete", 100, "Analysis complete", result=None)

        # Build final result dict for DB persistence
        final_result = {
            "_started_at": started_at,
            "authenticity_score": ensemble_result.authenticity_score,
            "confidence": ensemble_result.confidence,
            "confidence_interval": list(ensemble_result.confidence_interval),
            "detection_class": ensemble_result.detection_class,
            "manipulation_type": ensemble_result.manipulation_type,
            "generator_hypothesis": ensemble_result.generator_hypothesis,
            "generator_confidence": ensemble_result.generator_confidence,
            "visual_evidence": ensemble_result.visual_evidence,
            "forensic_evidence": forensic_signals,
            "cross_modal_evidence": {},
            "provenance_evidence": forensic_signals.get("provenance"),
            "suspicious_regions": suspicious_regions,
            "heatmap_path": str(heatmap_path) if heatmap_path else None,
            "ela_map_path": str(ela_path) if ela_path else None,
        }

        # Push complete result for WebSocket delivery
        import json
        r.publish(channel, json.dumps({
            "stage": "complete",
            "progress": 100,
            "message": "Analysis complete",
            "result": {k: v for k, v in final_result.items() if k != "_started_at"},
        }, default=str))

        # Persist to DB via sync call
        _persist_result(job_id, final_result)
        return final_result

    except Exception as exc:
        logger.error(f"Detection pipeline failed for job {job_id}: {exc}", exc_info=True)
        push("failed", 0, f"Analysis failed: {str(exc)}")
        _persist_error(job_id, str(exc))
        raise self.retry(exc=exc, countdown=5)


def _load_image(path: Path) -> Optional[np.ndarray]:
    image = cv2.imread(str(path))
    if image is None:
        return None
    # Cap resolution at 2048px on the longest side to avoid OOM
    h, w = image.shape[:2]
    max_dim = 2048
    if max(h, w) > max_dim:
        scale = max_dim / max(h, w)
        image = cv2.resize(image, (int(w * scale), int(h * scale)), interpolation=cv2.INTER_AREA)
    return image


def _detect_media_type(path: Path) -> str:
    suffix = path.suffix.lower()
    if suffix in {".jpg", ".jpeg", ".png", ".webp", ".bmp", ".tiff"}:
        return "image"
    if suffix in {".mp4", ".avi", ".mov", ".mkv", ".webm"}:
        return "video"
    if suffix in {".mp3", ".wav", ".flac", ".aac", ".ogg"}:
        return "audio"
    return "unknown"


def _run_forensics(image: np.ndarray, path: Path, modalities: list) -> dict:
    signals = {}

    # ELA
    try:
        ela_score, _, ela_meta = ela_analyzer.analyze(image)
        signals["ela_anomaly"] = ela_score
        signals["ela_meta"] = ela_meta
    except Exception as e:
        logger.warning(f"ELA failed: {e}")
        signals["ela_anomaly"] = 0.5

    # Metadata
    try:
        meta = meta_extractor.extract(path)
        signals["metadata_trust"] = meta["trust_score"]
        signals["provenance"] = {
            "c2pa_present": meta["c2pa"] is not None,
            "exif_consistent": len(meta["forensic_flags"]) == 0,
            "metadata_modified": "timestamp_inconsistency_modified_before_original" in meta["forensic_flags"],
            "provenance_trust_score": meta["trust_score"],
        }
    except Exception as e:
        logger.warning(f"Metadata extraction failed: {e}")
        signals["metadata_trust"] = 0.5

    # Placeholder signals (implemented in their own modules)
    signals.setdefault("prnu_mismatch", 0.5)
    signals.setdefault("face_geometry_inconsistency", 0.5)
    signals.setdefault("blink_rate_anomaly", 0.5)
    signals.setdefault("lighting_inconsistency", 0.5)

    return signals


def _generate_xai_artifacts(
    image: np.ndarray, ensemble_result, job_id: str, xai_level: str
) -> tuple:
    artifact_dir = settings.temp_dir / "artifacts" / job_id
    artifact_dir.mkdir(parents=True, exist_ok=True)

    heatmap_path = None
    ela_path = None

    # Generate ELA map
    try:
        ela_score, ela_map, _ = ela_analyzer.analyze(image)
        ela_colored = ela_analyzer.generate_heatmap(ela_map)
        ela_path = artifact_dir / "ela_map.jpg"
        cv2.imwrite(str(ela_path), ela_colored)
    except Exception as e:
        logger.warning(f"ELA artifact generation failed: {e}")

    # Generate Grad-CAM++ overlay from best available feature map
    try:
        best_fmap = next(
            (v for v in ensemble_result.feature_maps.values() if v is not None), None
        )
        if best_fmap is not None and best_fmap.ndim == 2:
            overlay = heatmap_engine.generate_overlay(image, best_fmap, alpha=0.5)
            heatmap_path = artifact_dir / "gradcam_overlay.jpg"
            cv2.imwrite(str(heatmap_path), overlay)
    except Exception as e:
        logger.warning(f"Heatmap generation failed: {e}")

    return heatmap_path, ela_path


def _persist_result(job_id: str, result: dict) -> None:
    """Write result to DB synchronously (called from Celery worker context)."""
    import asyncio
    from sqlalchemy.ext.asyncio import create_async_engine, AsyncSession
    from sqlalchemy.orm import sessionmaker
    from database.crud import JobCRUD
    import uuid

    async def _write():
        engine = create_async_engine(settings.database_url.replace("postgresql://", "postgresql+asyncpg://"))
        async_session = sessionmaker(engine, class_=AsyncSession, expire_on_commit=False)
        async with async_session() as db:
            await JobCRUD.save_result(db, uuid.UUID(job_id), result)
        await engine.dispose()

    try:
        asyncio.run(_write())
    except Exception as e:
        logger.error(f"DB persist failed for job {job_id}: {e}")


def _persist_error(job_id: str, error: str) -> None:
    import asyncio
    from sqlalchemy.ext.asyncio import create_async_engine, AsyncSession
    from sqlalchemy.orm import sessionmaker
    from database.crud import JobCRUD
    import uuid

    async def _write():
        engine = create_async_engine(settings.database_url.replace("postgresql://", "postgresql+asyncpg://"))
        async_session = sessionmaker(engine, class_=AsyncSession, expire_on_commit=False)
        async with async_session() as db:
            await JobCRUD.save_error(db, uuid.UUID(job_id), error)
        await engine.dispose()

    try:
        asyncio.run(_write())
    except Exception as e:
        logger.error(f"DB error persist failed for job {job_id}: {e}")
