import time
import hashlib
from collections import defaultdict
from typing import DefaultDict, Deque
from collections import deque
from starlette.middleware.base import BaseHTTPMiddleware
from starlette.requests import Request
from starlette.responses import JSONResponse
from backend.config.settings import settings
from backend.config.logging_config import get_logger

logger = get_logger(__name__)


class RateLimiterMiddleware(BaseHTTPMiddleware):
    """
    Sliding-window rate limiter keyed by API key or IP address.
    Default: 60 requests/minute per key (configurable in settings).
    Health and metrics endpoints are exempt.
    """

    EXEMPT_PATHS = {"/api/v1/health", "/api/v1/health/ready", "/metrics", "/api/v1/docs"}

    def __init__(self, app):
        super().__init__(app)
        self._windows: DefaultDict[str, Deque[float]] = defaultdict(deque)
        self._limit = settings.rate_limit_per_minute
        self._window = 60.0

    async def dispatch(self, request: Request, call_next):
        if request.url.path in self.EXEMPT_PATHS:
            return await call_next(request)

        key = self._extract_key(request)
        now = time.monotonic()

        window = self._windows[key]
        # Evict timestamps outside the sliding window
        while window and window[0] < now - self._window:
            window.popleft()

        if len(window) >= self._limit:
            retry_after = int(self._window - (now - window[0])) + 1
            return JSONResponse(
                status_code=429,
                content={
                    "detail": f"Rate limit exceeded. Max {self._limit} requests/minute.",
                    "retry_after_seconds": retry_after,
                },
                headers={"Retry-After": str(retry_after)},
            )

        window.append(now)
        response = await call_next(request)
        response.headers["X-RateLimit-Limit"] = str(self._limit)
        response.headers["X-RateLimit-Remaining"] = str(self._limit - len(window))
        return response

    def _extract_key(self, request: Request) -> str:
        # Prefer API key header, fall back to client IP
        api_key = request.headers.get("X-API-Key", "")
        if api_key:
            return f"apikey:{hashlib.sha256(api_key.encode()).hexdigest()[:16]}"
        forwarded = request.headers.get("X-Forwarded-For", "")
        ip = forwarded.split(",")[0].strip() if forwarded else request.client.host
        return f"ip:{ip}"


class RequestLoggerMiddleware(BaseHTTPMiddleware):
    """Structured access logging with latency tracking."""

    async def dispatch(self, request: Request, call_next):
        t0 = time.perf_counter()
        response = await call_next(request)
        latency_ms = round((time.perf_counter() - t0) * 1000, 1)
        logger.info(
            f"{request.method} {request.url.path} "
            f"→ {response.status_code} [{latency_ms}ms]"
        )
        response.headers["X-Response-Time-Ms"] = str(latency_ms)
        return response
