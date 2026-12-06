from pydantic import BaseModel, Field, validator
from typing import Optional, List, Dict, Literal
from uuid import UUID
from datetime import datetime
from enum import Enum


# ── Request Schemas ────────────────────────────────────────────────────────────

class AnalysisOptions(BaseModel):
    modalities: List[Literal["visual", "audio", "cross_modal", "provenance"]] = [
        "visual", "provenance"
    ]
    xai_level: Literal["basic", "full", "forensic"] = "full"
    generator_id: bool = True
    report_format: Literal["json", "pdf", "both"] = "json"


class UrlAnalysisRequest(BaseModel):
    url: str = Field(..., description="Direct URL to media file")
    options: AnalysisOptions = AnalysisOptions()


# ── Response Schemas ───────────────────────────────────────────────────────────

class JobCreatedResponse(BaseModel):
    job_id: UUID
    status: str
    estimated_time_seconds: int
    websocket_url: str


class VisualEvidence(BaseModel):
    efficientnet_score: Optional[float] = None
    vit_score: Optional[float] = None
    frequency_score: Optional[float] = None
    autoencoder_score: Optional[float] = None
    resnet_score: Optional[float] = None
    clip_score: Optional[float] = None


class ForensicEvidence(BaseModel):
    ela_anomaly: Optional[float] = None
    prnu_mismatch: Optional[float] = None
    face_geometry_inconsistency: Optional[float] = None
    blink_rate_anomaly: Optional[float] = None
    lighting_inconsistency: Optional[float] = None
    metadata_trust: Optional[float] = None


class CrossModalEvidence(BaseModel):
    av_sync_score: Optional[float] = None
    emotion_coherence: Optional[float] = None
    phoneme_viseme_match: Optional[float] = None


class ProvenanceEvidence(BaseModel):
    c2pa_present: bool = False
    exif_consistent: Optional[bool] = None
    metadata_modified: Optional[bool] = None
    provenance_trust_score: Optional[float] = None


class EvidenceBundle(BaseModel):
    visual: Optional[VisualEvidence] = None
    forensic: Optional[ForensicEvidence] = None
    cross_modal: Optional[CrossModalEvidence] = None
    provenance: Optional[ProvenanceEvidence] = None


class SuspiciousRegion(BaseModel):
    region_id: int
    bbox: List[float] = Field(..., description="[x, y, w, h] normalized 0-1")
    anomaly_type: str
    confidence: float
    description: str


class Verdict(BaseModel):
    authenticity_score: float = Field(..., ge=0.0, le=1.0,
        description="0.0=authentic, 1.0=synthetic/manipulated")
    confidence: float = Field(..., ge=0.0, le=1.0)
    confidence_interval: List[float] = Field(..., description="[low, high] Bayesian bounds")
    classification: Literal["authentic", "manipulated", "synthetic", "uncertain"]
    manipulation_type: Optional[str] = None
    generator_hypothesis: Optional[str] = None
    generator_confidence: Optional[float] = None


class DetectionResultResponse(BaseModel):
    job_id: UUID
    status: str
    media_type: Optional[str] = None
    processing_time_ms: Optional[int] = None
    verdict: Optional[Verdict] = None
    evidence: Optional[EvidenceBundle] = None
    suspicious_regions: Optional[List[SuspiciousRegion]] = None
    heatmap_url: Optional[str] = None
    ela_map_url: Optional[str] = None
    report_url: Optional[str] = None
    meta: Optional[Dict] = None
    error_message: Optional[str] = None


class WebSocketProgressEvent(BaseModel):
    stage: str
    progress: int = Field(..., ge=0, le=100)
    message: str
    result: Optional[Dict] = None


class HealthResponse(BaseModel):
    status: str
    version: str
    models: Dict
    uptime_seconds: float


class TokenResponse(BaseModel):
    access_token: str
    token_type: str = "bearer"


class UserCreate(BaseModel):
    email: str
    password: str = Field(..., min_length=8)


class UserResponse(BaseModel):
    id: UUID
    email: str
    is_active: bool
    created_at: datetime

    class Config:
        from_attributes = True
