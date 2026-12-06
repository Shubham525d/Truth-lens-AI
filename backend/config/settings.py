from pydantic_settings import BaseSettings, SettingsConfigDict
from pydantic import Field
from pathlib import Path


class Settings(BaseSettings):

    app_name: str = "TruthLens AI"
    app_version: str = "1.0.0"
    debug: bool = False
    api_prefix: str = "/api/v1"
    enable_gpu: bool = False
    secret_key: str = Field(..., alias="TRUTHLENS_SECRET_KEY")
    database_url: str = Field(..., alias="DATABASE_URL")

    model_registry_path: Path = Path("saved_models")

    efficientnet_version: str = "v1.0"
    vit_version: str = "v1.0"
    frequency_cnn_version: str = "v1.0"
    autoencoder_version: str = "v1.0"
    resnet_version: str = "v1.0"
    clip_version: str = "v1.0"
    meta_learner_version: str = "v1.0"
    redis_url: str = "redis://localhost:6379/0"
    celery_broker_url: str = "redis://localhost:6379/0"
    celery_result_backend: str = "redis://localhost:6379/1"

    detection_timeout_seconds: int = 120
    max_file_size_mb: int = 500
    cache_ttl_seconds: int = 86400
    rate_limit_per_minute: int = 60
    job_ttl_seconds: int = 86400
    upload_dir: Path = Path("uploads")
    temp_dir: Path = Path("temp")
    access_token_expire_minutes: int = 60
    algorithm: str = "HS256"
    log_level: str = "INFO"
    prometheus_enabled: bool = True
    sentry_dsn: str | None = None

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        protected_namespaces=()
    )

    def ensure_dirs(self):
        Path("uploads").mkdir(parents=True, exist_ok=True)
        Path("temp").mkdir(parents=True, exist_ok=True)


settings = Settings()
settings.ensure_dirs()