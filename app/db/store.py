"""Sauvegarde et lecture des prédictions (PostgreSQL). Une panne de base ne doit JAMAIS casser une prédiction."""
import hashlib
import json
import threading
import time

from sqlalchemy import case, create_engine, func, select, text
from sqlalchemy.orm import Session

from app.core.features import RISK_DISPLAY
from app.db.models import Base, PredictionRecord
from app.monitor.logging_config import get_logger
from app.monitor.metrics import DATABASE_UP, DB_WRITE_LATENCY, DB_WRITES

logger = get_logger("insurafraud.db")


def variables_hash(variables) -> str:
    data = variables.model_dump(mode="json", exclude={"fichier", "mots"})
    return hashlib.sha256(json.dumps(data, sort_keys=True, ensure_ascii=False).encode()).hexdigest()


class PredictionStore:
    def __init__(self, settings):
        self.settings = settings
        self.engine = None
        self.state = "disabled"          # disabled | ok | error
        self.reason: str | None = None
        self._last_attempt = 0.0
        self._lock = threading.Lock()

    # ------------------------------------------------------------------ cycle de vie
    def init(self) -> None:
        """Crée la connexion et la table si besoin. Ne lève jamais : l'API doit démarrer même sans base."""
        url = self.settings.database_url
        if not url:
            self.state = "disabled"
            return
        self._last_attempt = time.monotonic()
        try:
            kwargs = {"pool_pre_ping": True}
            if url.startswith("sqlite"):
                kwargs["connect_args"] = {"check_same_thread": False}
            else:
                kwargs.update(pool_size=self.settings.db_pool_size, max_overflow=5, pool_recycle=1800,
                              connect_args={"connect_timeout": 10, "prepare_threshold": None})   # compatible pooleur PgBouncer (Neon, Supabase)
            engine = create_engine(url, **kwargs)
            Base.metadata.create_all(engine)
            self.engine, self.state, self.reason = engine, "ok", None
            DATABASE_UP.set(1)
        except Exception as exc:
            self.state, self.reason = "error", f"{type(exc).__name__}: {str(exc).splitlines()[0][:300]}"
            DATABASE_UP.set(0)
            logger.error("database_failed", extra={"event": "database_failed", "reason": self.reason})

    def close(self) -> None:
        if self.engine is not None:
            self.engine.dispose()

    def _ready(self) -> bool:
        """Vrai si la base est utilisable ; retente la connexion de temps en temps après une panne."""
        if self.state == "ok":
            return True
        if self.state == "error" and time.monotonic() - self._last_attempt >= self.settings.db_retry_seconds:
            with self._lock:
                if self.state == "error":
                    self.init()
        return self.state == "ok"

    def status(self) -> dict:
        return {"state": self.state, "reason": self.reason}

    # ------------------------------------------------------------------ écriture
    def save(self, *, request_id: str, source: str, variables, prediction, explanation=None, extraction=None) -> bool:
        if not self._ready():
            return False
        start = time.perf_counter()
        v = variables
        row = PredictionRecord(
            request_id=request_id, source=source, variables_hash=variables_hash(v),
            dossier_id=v.id, categorie=v.categorie, sous_type=v.sous_type, region=v.region,
            date_sinistre=v.date_sinistre, montant_declare=v.montant_declare, qualite_preuves=v.qualite_preuves,
            plainte=v.plainte, nb_anomalies=v.nb_anomalies, score=v.score, label=v.label.value if v.label else None,
            risque_fraude=v.risque_fraude, incertitude=v.incertitude, mots=v.mots, fichier=v.fichier,
            pieces_jointes=list(v.pieces_jointes),
            predicted_label=prediction.predicted_label.value, confidence=prediction.confidence,
            prob_faible=prediction.probabilities.get("FAIBLE", 0.0), prob_modere=prediction.probabilities.get("MODERE", 0.0),
            prob_eleve=prediction.probabilities.get("ELEVE", 0.0),
            requires_manual_review=prediction.requires_manual_review, review_reasons=list(prediction.review_reasons),
            model_name=prediction.model.name, model_source=prediction.model.source,
            shap=[c.model_dump() for c in explanation.shap] if explanation and explanation.shap else None,
            lime=[c.model_dump() for c in explanation.lime] if explanation and explanation.lime else None,
            extraction_variables_found=extraction.variables_found if extraction else None,
            pages=extraction.pages if extraction else None)
        try:
            with Session(self.engine) as session:
                session.add(row)
                session.commit()
            DB_WRITES.labels(status="success").inc()
            logger.info("prediction_saved", extra={"event": "prediction_saved", "request_id": request_id,
                                                   "dossier_id": v.id, "risk_level": row.predicted_label})
            return True
        except Exception as exc:
            DB_WRITES.labels(status="error").inc()
            logger.error("prediction_save_failed", extra={"event": "prediction_save_failed", "request_id": request_id,
                                                          "dossier_id": v.id, "reason": f"{type(exc).__name__}: {str(exc)[:300]}"})
            return False
        finally:
            DB_WRITE_LATENCY.observe(time.perf_counter() - start)

    # ------------------------------------------------------------------ lecture (tableau de bord)
    def summary(self, limit: int = 10) -> dict:
        base = {"database": self.state, "total": 0, "by_risk": {"FAIBLE": 0, "MODERE": 0, "ELEVE": 0}, "attention": []}
        if not self._ready():
            return base
        with Session(self.engine) as session:
            counts = session.execute(select(PredictionRecord.predicted_label, func.count()).group_by(PredictionRecord.predicted_label)).all()
            for label, n in counts:
                base["by_risk"][label] = n
            base["total"] = sum(base["by_risk"].values())
            risk_order = case((PredictionRecord.predicted_label == "ELEVE", 0), else_=1)
            rows = session.scalars(select(PredictionRecord).where(PredictionRecord.predicted_label.in_(["ELEVE", "MODERE"]))
                                   .order_by(risk_order, PredictionRecord.created_at.desc()).limit(limit)).all()
            base["attention"] = [self._item(r) for r in rows]
        return base

    @staticmethod
    def _item(r: PredictionRecord) -> dict:
        variables = {"id": r.dossier_id, "categorie": r.categorie, "sous_type": r.sous_type, "region": r.region,
                     "date_sinistre": r.date_sinistre.isoformat() if r.date_sinistre else None,
                     "montant_declare": r.montant_declare, "qualite_preuves": r.qualite_preuves, "plainte": r.plainte,
                     "nb_anomalies": r.nb_anomalies, "score": r.score, "label": r.label, "risque_fraude": r.risque_fraude,
                     "incertitude": r.incertitude, "mots": r.mots, "fichier": r.fichier,
                     "pieces_jointes": r.pieces_jointes or []}
        return {"request_id": r.request_id, "dossier_id": r.dossier_id, "categorie": r.categorie, "sous_type": r.sous_type,
                "region": r.region, "montant_declare": r.montant_declare, "predicted_label": r.predicted_label,
                "risk_level": RISK_DISPLAY[r.predicted_label], "confidence": r.confidence,
                "requires_manual_review": r.requires_manual_review,
                "created_at": r.created_at.isoformat() if r.created_at else None, "variables": variables}

    def ping(self) -> bool:
        try:
            with Session(self.engine) as session:
                session.execute(text("SELECT 1"))
            return True
        except Exception:
            return False
"""Sauvegarde et lecture des prédictions (PostgreSQL). Une panne de base ne doit JAMAIS casser une prédiction."""
import hashlib
import json
import threading
import time

from sqlalchemy import case, create_engine, func, select, text
from sqlalchemy.orm import Session

from app.core.features import RISK_DISPLAY
from app.db.models import Base, PredictionRecord
from app.monitor.logging_config import get_logger
from app.monitor.metrics import DATABASE_UP, DB_WRITE_LATENCY, DB_WRITES

logger = get_logger("insurafraud.db")


def variables_hash(variables) -> str:
    data = variables.model_dump(mode="json", exclude={"fichier", "mots"})
    return hashlib.sha256(json.dumps(data, sort_keys=True, ensure_ascii=False).encode()).hexdigest()


class PredictionStore:
    def __init__(self, settings):
        self.settings = settings
        self.engine = None
        self.state = "disabled"          # disabled | ok | error
        self.reason: str | None = None
        self._last_attempt = 0.0
        self._lock = threading.Lock()

    # ------------------------------------------------------------------ cycle de vie
    def init(self) -> None:
        """Crée la connexion et la table si besoin. Ne lève jamais : l'API doit démarrer même sans base."""
        url = self.settings.database_url
        if not url:
            self.state = "disabled"
            return
        self._last_attempt = time.monotonic()
        try:
            kwargs = {"pool_pre_ping": True}
            if url.startswith("sqlite"):
                kwargs["connect_args"] = {"check_same_thread": False}
            else:
                kwargs.update(pool_size=self.settings.db_pool_size, max_overflow=5, pool_recycle=1800,
                              connect_args={"connect_timeout": 10, "prepare_threshold": None})   # compatible pooleur PgBouncer (Neon, Supabase)
            engine = create_engine(url, **kwargs)
            Base.metadata.create_all(engine)
            self.engine, self.state, self.reason = engine, "ok", None
            DATABASE_UP.set(1)
        except Exception as exc:
            self.state, self.reason = "error", f"{type(exc).__name__}: {str(exc).splitlines()[0][:300]}"
            DATABASE_UP.set(0)
            logger.error("database_failed", extra={"event": "database_failed", "reason": self.reason})

    def close(self) -> None:
        if self.engine is not None:
            self.engine.dispose()

    def _ready(self) -> bool:
        """Vrai si la base est utilisable ; retente la connexion de temps en temps après une panne."""
        if self.state == "ok":
            return True
        if self.state == "error" and time.monotonic() - self._last_attempt >= self.settings.db_retry_seconds:
            with self._lock:
                if self.state == "error":
                    self.init()
        return self.state == "ok"

    def status(self) -> dict:
        return {"state": self.state, "reason": self.reason}

    # ------------------------------------------------------------------ écriture
    def save(self, *, request_id: str, source: str, variables, prediction, explanation=None, extraction=None) -> bool:
        if not self._ready():
            return False
        start = time.perf_counter()
        v = variables
        row = PredictionRecord(
            request_id=request_id, source=source, variables_hash=variables_hash(v),
            dossier_id=v.id, categorie=v.categorie, sous_type=v.sous_type, region=v.region,
            date_sinistre=v.date_sinistre, montant_declare=v.montant_declare, qualite_preuves=v.qualite_preuves,
            plainte=v.plainte, nb_anomalies=v.nb_anomalies, score=v.score, label=v.label.value if v.label else None,
            risque_fraude=v.risque_fraude, incertitude=v.incertitude, mots=v.mots, fichier=v.fichier,
            pieces_jointes=list(v.pieces_jointes),
            predicted_label=prediction.predicted_label.value, confidence=prediction.confidence,
            prob_faible=prediction.probabilities.get("FAIBLE", 0.0), prob_modere=prediction.probabilities.get("MODERE", 0.0),
            prob_eleve=prediction.probabilities.get("ELEVE", 0.0),
            requires_manual_review=prediction.requires_manual_review, review_reasons=list(prediction.review_reasons),
            model_name=prediction.model.name, model_source=prediction.model.source,
            shap=[c.model_dump() for c in explanation.shap] if explanation and explanation.shap else None,
            lime=[c.model_dump() for c in explanation.lime] if explanation and explanation.lime else None,
            extraction_variables_found=extraction.variables_found if extraction else None,
            pages=extraction.pages if extraction else None)
        try:
            with Session(self.engine) as session:
                session.add(row)
                session.commit()
            DB_WRITES.labels(status="success").inc()
            logger.info("prediction_saved", extra={"event": "prediction_saved", "request_id": request_id,
                                                   "dossier_id": v.id, "risk_level": row.predicted_label})
            return True
        except Exception as exc:
            DB_WRITES.labels(status="error").inc()
            logger.error("prediction_save_failed", extra={"event": "prediction_save_failed", "request_id": request_id,
                                                          "dossier_id": v.id, "reason": f"{type(exc).__name__}: {str(exc)[:300]}"})
            return False
        finally:
            DB_WRITE_LATENCY.observe(time.perf_counter() - start)

    # ------------------------------------------------------------------ lecture (tableau de bord)
    def summary(self, limit: int = 10) -> dict:
        base = {"database": self.state, "total": 0, "by_risk": {"FAIBLE": 0, "MODERE": 0, "ELEVE": 0}, "attention": []}
        if not self._ready():
            return base
        with Session(self.engine) as session:
            counts = session.execute(select(PredictionRecord.predicted_label, func.count()).group_by(PredictionRecord.predicted_label)).all()
            for label, n in counts:
                base["by_risk"][label] = n
            base["total"] = sum(base["by_risk"].values())
            risk_order = case((PredictionRecord.predicted_label == "ELEVE", 0), else_=1)
            rows = session.scalars(select(PredictionRecord).where(PredictionRecord.predicted_label.in_(["ELEVE", "MODERE"]))
                                   .order_by(risk_order, PredictionRecord.created_at.desc()).limit(limit)).all()
            base["attention"] = [self._item(r) for r in rows]
        return base

    @staticmethod
    def _item(r: PredictionRecord) -> dict:
        variables = {"id": r.dossier_id, "categorie": r.categorie, "sous_type": r.sous_type, "region": r.region,
                     "date_sinistre": r.date_sinistre.isoformat() if r.date_sinistre else None,
                     "montant_declare": r.montant_declare, "qualite_preuves": r.qualite_preuves, "plainte": r.plainte,
                     "nb_anomalies": r.nb_anomalies, "score": r.score, "label": r.label, "risque_fraude": r.risque_fraude,
                     "incertitude": r.incertitude, "mots": r.mots, "fichier": r.fichier,
                     "pieces_jointes": r.pieces_jointes or []}
        return {"request_id": r.request_id, "dossier_id": r.dossier_id, "categorie": r.categorie, "sous_type": r.sous_type,
                "region": r.region, "montant_declare": r.montant_declare, "predicted_label": r.predicted_label,
                "risk_level": RISK_DISPLAY[r.predicted_label], "confidence": r.confidence,
                "requires_manual_review": r.requires_manual_review,
                "created_at": r.created_at.isoformat() if r.created_at else None, "variables": variables}

    def ping(self) -> bool:
        try:
            with Session(self.engine) as session:
                session.execute(text("SELECT 1"))
            return True
        except Exception:
            return False