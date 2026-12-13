"""Événements applicatifs (journal d'exécution) et cycle de vie (démarrage / arrêt)."""
import logging
import time
from contextlib import asynccontextmanager
from enum import Enum

from fastapi import FastAPI

from app.core.config import get_settings
from app.core.container import Container
from app.core.exceptions import InsuraFraudError
from app.monitor.logging_config import get_logger, setup_logging

logger = get_logger("insurafraud.events")


class Event(str, Enum):
    APP_STARTED = "app_started"
    APP_STOPPED = "app_stopped"
    MODEL_LOADED = "model_loaded"
    MODEL_LOAD_FAILED = "model_load_failed"
    DATABASE_READY = "database_ready"
    DATABASE_DISABLED = "database_disabled"
    PDF_RECEIVED = "pdf_received"
    EXTRACTION_SUCCEEDED = "extraction_succeeded"
    INVALID_REPORT = "invalid_report"
    EXTRACTION_FAILED = "extraction_failed"
    PREDICTION_DONE = "prediction_done"
    MANUAL_REVIEW_REQUIRED = "manual_review_required"
    EXPLANATION_DONE = "explanation_done"
    EXPLANATION_FAILED = "explanation_failed"
    ANALYSIS_DONE = "analysis_done"
    REPORT_GENERATED = "report_generated"


_RESERVED = set(vars(logging.makeLogRecord({}))) | {"message", "asctime"}


def emit(event: Event, level: str = "info", **fields) -> None:
    """Journalise un événement métier : `emit(Event.PREDICTION_DONE, dossier_id=..., risk_level=...)`."""
    fields = {(f"{k}_" if k in _RESERVED else k): v for k, v in fields.items()}  # évite les clés réservées de logging
    getattr(logger, level)(event.value, extra={"event": event.value, **fields})


@asynccontextmanager
async def lifespan(app: FastAPI):
    settings = get_settings()
    setup_logging(settings)
    container = Container.build(settings)
    app.state.container = container
    emit(Event.APP_STARTED, env=settings.env, cohere_model=settings.cohere_model)
    container.store.init()
    emit(Event.DATABASE_READY if container.store.state == "ok" else Event.DATABASE_DISABLED,
         level="info" if container.store.state != "error" else "error", state=container.store.state, reason=container.store.reason)

    start = time.perf_counter()
    try:
        bundle = container.registry.load(settings)
        emit(Event.MODEL_LOADED, model=bundle.name, source=bundle.source,
             classes=bundle.classes, duration_ms=round((time.perf_counter() - start) * 1000))
    except InsuraFraudError as exc:  # l'API démarre ; /ready renverra 503 tant que le modèle manque
        emit(Event.MODEL_LOAD_FAILED, level="error", reason=exc.message)
    except Exception as exc:
        emit(Event.MODEL_LOAD_FAILED, level="error", reason=str(exc), error_type=type(exc).__name__)
    yield
    container.store.close()
    emit(Event.APP_STOPPED)
