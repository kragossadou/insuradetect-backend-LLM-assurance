"""Logs structurés JSON (une ligne = un événement) prêts pour EFK.

Clés principales : @timestamp, level, service, env, version, event, message,
request_id, + champs métier (dossier_id, risk_level, duration_ms, ...).
"""
import json
import logging
import sys
from contextvars import ContextVar
from datetime import datetime, timezone

request_id_ctx: ContextVar[str | None] = ContextVar("request_id", default=None)

_STANDARD = set(vars(logging.makeLogRecord({}))) | {"message", "asctime", "taskName"}


class JsonFormatter(logging.Formatter):
    def __init__(self, service: str, env: str, version: str):
        super().__init__()
        self.static = {"service": service, "env": env, "version": version}

    def format(self, record: logging.LogRecord) -> str:
        payload = {
            "@timestamp": datetime.fromtimestamp(record.created, timezone.utc).isoformat(timespec="milliseconds"),
            "level": record.levelname,
            **self.static,
            "logger": record.name,
            "event": getattr(record, "event", record.getMessage()),
            "message": record.getMessage(),
            "request_id": request_id_ctx.get(),
        }
        payload.update({k: v for k, v in record.__dict__.items() if k not in _STANDARD and k != "event"})
        if record.exc_info:
            exc_type, exc, _ = record.exc_info
            payload["error.type"] = exc_type.__name__ if exc_type else None
            payload["error.message"] = str(exc)
            payload["error.stack_trace"] = self.formatException(record.exc_info)
        return json.dumps(payload, ensure_ascii=False, default=str)


def setup_logging(settings) -> None:
    handler = logging.StreamHandler(sys.stdout)  # stdout -> collecté par Fluent Bit / Fluentd
    handler.setFormatter(JsonFormatter(settings.service_name, settings.env, settings.version))
    root = logging.getLogger()
    root.handlers = [handler]
    root.setLevel(settings.log_level.upper())
    logging.getLogger("uvicorn.access").setLevel(logging.WARNING)  # remplacé par l'événement http_request
    for name in ("uvicorn", "uvicorn.error"):
        logging.getLogger(name).handlers = []
        logging.getLogger(name).propagate = True


def get_logger(name: str = "insurafraud") -> logging.Logger:
    return logging.getLogger(name)
