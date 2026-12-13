"""Middleware d'observabilité : identifiant de requête, métriques HTTP, log d'accès JSON."""
import time
import uuid

from fastapi.responses import JSONResponse
from starlette.middleware.base import BaseHTTPMiddleware

from app.monitor.logging_config import get_logger, request_id_ctx
from app.monitor.metrics import API_ERRORS, HTTP_IN_PROGRESS, HTTP_LATENCY, HTTP_REQUESTS

logger = get_logger("insurafraud.http")
QUIET_PATHS = {"/health", "/ready", "/metrics"}


class ObservabilityMiddleware(BaseHTTPMiddleware):
    async def dispatch(self, request, call_next):
        request_id = request.headers.get("X-Request-ID") or uuid.uuid4().hex
        token = request_id_ctx.set(request_id)
        HTTP_IN_PROGRESS.inc()
        start = time.perf_counter()
        status = 500
        try:
            response = await call_next(request)
            status = response.status_code
        except Exception:  # erreur non gérée : réponse 500 propre + log avec stack trace
            logger.exception("unhandled_exception", extra={"event": "unhandled_exception", "path": request.url.path})
            API_ERRORS.labels(code="unhandled_exception").inc()
            response = JSONResponse({"error": {"code": "internal_error", "message": "Erreur interne.",
                                               "details": {}, "request_id": request_id}}, status_code=500)
        finally:
            duration = time.perf_counter() - start
            HTTP_IN_PROGRESS.dec()
            route = request.scope.get("route")
            endpoint = getattr(route, "path", "unmatched")  # gabarit de route : cardinalité maîtrisée
            HTTP_REQUESTS.labels(request.method, endpoint, str(status)).inc()
            HTTP_LATENCY.labels(request.method, endpoint).observe(duration)
            level = 10 if request.url.path in QUIET_PATHS else (40 if status >= 500 else 30 if status >= 400 else 20)
            logger.log(level, "http_request", extra={
                "event": "http_request", "method": request.method, "endpoint": endpoint,
                "path": request.url.path, "status_code": status, "duration_ms": round(duration * 1000, 1),
                "client_ip": request.client.host if request.client else None})
            request_id_ctx.reset(token)
        response.headers["X-Request-ID"] = request_id
        return response
