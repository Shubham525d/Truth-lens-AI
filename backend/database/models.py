import uuid
from datetime import datetime
from sqlalchemy import (
    Column, String, Float, Boolean, Integer,
    DateTime, Text, JSON, ForeignKey, Enum as SAEnum
)
from sqlalchemy.dialects.postgresql import UUID
from sqlalchemy.orm import DeclarativeBase, relationship
import enum


class Base(DeclarativeBase):
    pass


class JobStatus(str, enum.Enum):
    QUEUED = "queued"
    PREPROCESSING = "preprocessing"
    DETECTING = "detecting"
    FORENSICS = "forensics"
    XAI = "xai"
    COMPLETE = "complete"
    FAILED = "failed"


class DetectionClass(str, enum.Enum):
    AUTHENTIC = "authentic"
    MANIPULATED = "manipulated"
    SYNTHETIC = "synthetic"
    UNCERTAIN = "uncertain"


class User(Base):
    __tablename__ = "users"

    id = Column(UUID(as_uuid=True), primary_key=True, default=uuid.uuid4)
    email = Column(String(255), unique=True, nullable=False, index=True)
    hashed_password = Column(String(255), nullable=False)
    api_key = Column(String(64), unique=True, nullable=True, index=True)
    is_active = Column(Boolean, default=True)
    is_admin = Column(Boolean, default=False)
    created_at = Column(DateTime, default=datetime.utcnow)
    last_login = Column(DateTime, nullable=True)

    jobs = relationship("DetectionJob", back_populates="user", cascade="all, delete-orphan")


class DetectionJob(Base):
    __tablename__ = "detection_jobs"

    id = Column(UUID(as_uuid=True), primary_key=True, default=uuid.uuid4)
    user_id = Column(UUID(as_uuid=True), ForeignKey("users.id"), nullable=True)

    # Media info
    filename = Column(String(512), nullable=True)
    media_type = Column(String(32), nullable=True)           # image/video/audio
    file_sha256 = Column(String(64), nullable=True, index=True)
    file_size_bytes = Column(Integer, nullable=True)

    # Job lifecycle
    status = Column(SAEnum(JobStatus), default=JobStatus.QUEUED, index=True)
    created_at = Column(DateTime, default=datetime.utcnow, index=True)
    started_at = Column(DateTime, nullable=True)
    completed_at = Column(DateTime, nullable=True)
    expires_at = Column(DateTime, nullable=True)             # 24h TTL for privacy
    processing_time_ms = Column(Integer, nullable=True)
    error_message = Column(Text, nullable=True)
    celery_task_id = Column(String(255), nullable=True)

    # Detection options
    modalities = Column(JSON, default=list)                  # ["visual","audio",...]
    xai_level = Column(String(32), default="full")
    generator_id_enabled = Column(Boolean, default=True)

    # Verdict
    authenticity_score = Column(Float, nullable=True)        # 0=real, 1=fake
    confidence = Column(Float, nullable=True)
    confidence_low = Column(Float, nullable=True)
    confidence_high = Column(Float, nullable=True)
    detection_class = Column(SAEnum(DetectionClass), nullable=True)
    manipulation_type = Column(String(128), nullable=True)
    generator_hypothesis = Column(String(128), nullable=True)
    generator_confidence = Column(Float, nullable=True)

    # Evidence (stored as JSON blobs)
    visual_evidence = Column(JSON, nullable=True)
    forensic_evidence = Column(JSON, nullable=True)
    cross_modal_evidence = Column(JSON, nullable=True)
    provenance_evidence = Column(JSON, nullable=True)
    suspicious_regions = Column(JSON, nullable=True)

    # Artifacts
    heatmap_path = Column(String(512), nullable=True)
    ela_map_path = Column(String(512), nullable=True)
    report_path = Column(String(512), nullable=True)

    # Relationships
    user = relationship("User", back_populates="jobs")


class APIKeyLog(Base):
    """Audit log for API key usage — rate limiting and abuse detection."""
    __tablename__ = "api_key_logs"

    id = Column(UUID(as_uuid=True), primary_key=True, default=uuid.uuid4)
    api_key_prefix = Column(String(8), nullable=False, index=True)
    endpoint = Column(String(256), nullable=False)
    ip_address = Column(String(64), nullable=True)
    timestamp = Column(DateTime, default=datetime.utcnow, index=True)
    response_status = Column(Integer, nullable=True)
