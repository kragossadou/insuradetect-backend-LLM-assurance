"""Point d'entrée : assemble l'application InsuraFraud."""
from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse

from app.core.config import get_settings
from app.core.exceptions import InsuraFraudError
from app.events.event import lifespan
from app.monitor.logging_config import get_logger, request_id_ctx
from app.monitor.metrics import API_ERRORS
from app.monitor.middleware import ObservabilityMiddleware
from app.router.router import api, infra

logger = get_logger("insurafraud.errors")


def _error(status: int, code: str, message: str, details: dict | None = None) -> JSONResponse:
    API_ERRORS.labels(code=code).inc()
    return JSONResponse(status_code=status, content={"error": {
        "code": code, "message": message, "details": details or {}, "request_id": request_id_ctx.get()}})


def create_app() -> FastAPI:
    settings = get_settings()
    app = FastAPI(title="InsuraFraud", version=settings.version, lifespan=lifespan,
                  description="API de détection des risques dans l'assurance (backend d'InsuraDetect).")

    app.add_middleware(CORSMiddleware, allow_origins=settings.cors_origin_list, allow_methods=["*"],
                       allow_headers=["*"], expose_headers=["X-Request-ID", "Content-Disposition"])
    app.add_middleware(ObservabilityMiddleware)  # ajouté en dernier = le plus externe

    @app.exception_handler(InsuraFraudError)
    async def business_error(_: Request, exc: InsuraFraudError):
        logger.warning(exc.message, extra={"event": "api_error", "error_code": exc.code, "status_code": exc.status_code})
        return _error(exc.status_code, exc.code, exc.message, exc.details)

    @app.exception_handler(RequestValidationError)
    async def validation_error(_: Request, exc: RequestValidationError):
        details = [{"champ": ".".join(str(p) for p in e["loc"][1:]), "erreur": e["msg"]} for e in exc.errors()]
        return _error(422, "validation_error", "Les variables envoyées sont invalides.", {"errors": details})

    app.include_router(infra)
    app.include_router(api)
    return app


app = create_app()
