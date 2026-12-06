from celery import Celery
from backend.config.settings import settings

celery_app = Celery(
    "truthlens",
    broker=settings.celery_broker_url,
    backend=settings.celery_result_backend,
    include=["workers.detection_tasks", "workers.report_tasks"],
)

celery_app.conf.update(
    task_serializer="json",
    result_serializer="json",
    accept_content=["json"],
    task_acks_late=True,           # Only ack after task completes (crash-safe)
    worker_prefetch_multiplier=1,  # One task per worker at a time for GPU tasks
    task_routes={
        "workers.detection_tasks.run_detection": {"queue": "detection"},
        "workers.report_tasks.generate_pdf_report": {"queue": "reports"},
    },
    task_time_limit=settings.detection_timeout_seconds + 30,
    task_soft_time_limit=settings.detection_timeout_seconds,
    result_expires=settings.job_ttl_seconds,
    broker_connection_retry_on_startup=True,
)
