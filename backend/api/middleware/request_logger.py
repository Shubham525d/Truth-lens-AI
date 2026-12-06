import time
from starlette.middleware.base import BaseHTTPMiddleware
from starlette.requests import Request
from backend.config.logging_config import get_logger

logger = get_logger(__name__)


class RequestLoggerMiddleware(BaseHTTPMiddleware):
    """Structured access logging with per-request latency."""

    async def dispatch(self, request: Request, call_next):
        t0 = time.perf_counter()
        response = await call_next(request)
        ms = round((time.perf_counter() - t0) * 1000, 1)
        logger.info(f"{request.method} {request.url.path} → {response.status_code} [{ms}ms]")
        response.headers["X-Response-Time-Ms"] = str(ms)
        return response
