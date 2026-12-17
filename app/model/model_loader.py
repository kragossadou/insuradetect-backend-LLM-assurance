"""Chargement du modèle depuis Hugging Face (ou fichier local en développement).

Ordre : meilleur modèle (HF_FILENAME) puis 2e meilleur (HF_FALLBACK_FILENAME). Un candidat n'est
retenu que s'il se charge ET s'il sait prédire (test à blanc). Si le chargement échoue au démarrage,
l'API réessaie toute seule à la prochaine requête (au plus toutes les MODEL_RETRY_SECONDS) et le motif
exact de l'échec est exposé par GET /ready.

Format du fichier joblib : {"pipeline", "label_encoder", "features", "background", "model_name", "metrics"}
ou directement un Pipeline scikit-learn.

SÉCURITÉ : joblib/pickle exécute du code au chargement. Dépôt privé + HF_REVISION fixé sur un commit.
"""
import re
import sys
import threading
import time
import types
from dataclasses import dataclass, field
from pathlib import Path

import joblib
import pandas as pd
import sklearn

from app.core.exceptions import ModelNotReadyError
from app.core.features import MODEL_FEATURES, normalize_risk_label
from app.monitor.logging_config import get_logger
from app.monitor.metrics import MODEL_INFO, MODEL_LOAD_SECONDS, MODEL_LOADED
from app.processing import preprocessor as prep
from app.processing.data_transformer import DataTransformer

logger = get_logger("insurafraud.model")


@dataclass
class ModelBundle:
    pipeline: object
    classes: list[str]                      # noms normalisés, dans l'ordre des probabilités
    features: list[str]
    name: str
    source: str
    background: pd.DataFrame | None = None
    metrics: dict = field(default_factory=dict)
    versions: dict = field(default_factory=dict)       # versions des bibliothèques à l'entraînement
    warnings: list = field(default_factory=list)       # écarts de version non bloquants


def recorded_sklearn_version(path) -> str | None:
    """Version de scikit-learn ayant produit le fichier, lue dans le pickle SANS l'importer."""
    try:
        with open(path, "rb") as fh:
            found = re.findall(rb"_sklearn_version[^0-9]{1,12}(\d+\.\d+(?:\.\d+)?)", fh.read())
        return found[0].decode() if found else None
    except OSError:
        return None


def version_hint(path) -> str:
    """Explication actionnable quand le modèle ne se relit pas avec la version installée."""
    recorded = recorded_sklearn_version(path) if path else None
    if recorded and recorded != sklearn.__version__:
        return (f" || Cause probable : modèle entraîné avec scikit-learn {recorded}, API sous {sklearn.__version__}. "
                f"Épinglez scikit-learn=={recorded} dans requirements.txt puis redéployez (ou réentraînez le modèle avec la version de l'API).")
    return ""


def _installed_version(lib: str) -> str | None:
    from importlib import metadata
    try:
        return metadata.version(lib)
    except metadata.PackageNotFoundError:
        return None


def _register_legacy_pickle_modules() -> None:
    """Un modèle entraîné avec l'ancien script (classes dans __main__ ou assurance_risque)
    reste rechargeable : on redirige vers preprocessor.py."""
    classes = {"DateFeatureExtractor": prep.DateFeatureExtractor,
               "MultiLabelBinarizerTransformer": prep.MultiLabelBinarizerTransformer}
    legacy = sys.modules.setdefault("assurance_risque", types.ModuleType("assurance_risque"))
    for target in (legacy, sys.modules["__main__"]):
        for name, cls in classes.items():
            if not hasattr(target, name):
                setattr(target, name, cls)


class ModelRegistry:
    def __init__(self, settings=None, retry_seconds: float | None = None):
        self._settings = settings
        self._bundle: ModelBundle | None = None
        self._lock = threading.Lock()
        self._last_attempt = 0.0
        self.retry_seconds = retry_seconds if retry_seconds is not None else getattr(settings, "model_retry_seconds", 15.0)
        self.last_error: str | None = None

    @property
    def is_loaded(self) -> bool:
        return self._bundle is not None

    def status(self) -> dict:
        """Informations de diagnostic (sans secret)."""
        s = self._settings
        return {"loaded": self.is_loaded, "reason": self.last_error,
                "hf_repo_id": getattr(s, "hf_repo_id", None), "hf_filenames": self._candidates(s) if s else [],
                "hf_token_defined": bool(getattr(s, "hf_token", None)), "local_path": getattr(s, "model_local_path", None)}

    def get(self) -> ModelBundle:
        """Retourne le modèle ; s'il manque, tente un rechargement (bloquant : à appeler hors boucle async)."""
        if self._bundle is None:
            self._retry()
        if self._bundle is None:
            raise ModelNotReadyError("Le modèle n'est pas chargé. Consultez GET /ready pour le motif.",
                                     details=self.status())
        return self._bundle

    def _retry(self) -> None:
        if self._settings is None:
            return
        with self._lock:
            if self._bundle is not None or time.monotonic() - self._last_attempt < self.retry_seconds:
                return
            try:
                self.load()
            except Exception:
                pass  # le motif est dans self.last_error et déjà journalisé

    def load(self, settings=None) -> ModelBundle:
        """Charge le meilleur modèle, sinon le 2e meilleur."""
        settings = settings or self._settings
        self._settings = settings
        self._last_attempt = time.monotonic()
        start = time.perf_counter()
        errors: list[str] = []
        for filename in self._candidates(settings):
            path = None
            try:
                path, source = self._resolve(settings, filename)
                bundle = self._read(path, source)
                self._warm_up(bundle)
            except Exception as exc:
                errors.append(f"{filename or 'local'} : {type(exc).__name__}: {exc}{version_hint(path)}")
                logger.warning("model_candidate_failed", extra={"event": "model_candidate_failed",
                                                                 "candidate": filename, "reason": errors[-1]})
                continue
            self._bundle, self.last_error = bundle, None
            MODEL_LOADED.set(1)
            MODEL_INFO.labels(name=bundle.name, source=bundle.source).set(1)
            MODEL_LOAD_SECONDS.set(time.perf_counter() - start)
            logger.info("model_loaded", extra={"event": "model_loaded", "model": bundle.name, "source": bundle.source,
                                               "fallback_used": bool(errors)})
            return bundle
        self.last_error = " | ".join(errors) or "aucun candidat configuré"
        raise ModelNotReadyError("Aucun modèle chargeable : " + self.last_error)

    # ------------------------------------------------------------------ étapes internes
    @staticmethod
    def _candidates(settings) -> list[str | None]:
        if settings is None:
            return []
        if settings.model_local_path:
            return [None]
        names = [settings.hf_filename, settings.hf_fallback_filename]
        return [n for i, n in enumerate(names) if n and n not in names[:i]]

    @staticmethod
    def _resolve(settings, filename: str | None) -> tuple[Path, str]:
        if filename is None:  # fichier local (développement / tests)
            path = Path(settings.model_local_path)
            if not path.exists():
                raise ModelNotReadyError(f"Fichier modèle introuvable : {path}")
            return path, f"local:{path.name}"
        if not settings.hf_repo_id:
            raise ModelNotReadyError("HF_REPO_ID n'est pas défini : renseignez-le dans le fichier .env "
                                     "(ex. HF_REPO_ID=mon-pseudo/insurafraud-model).")
        from huggingface_hub import hf_hub_download
        try:
            downloaded = hf_hub_download(repo_id=settings.hf_repo_id, filename=filename, repo_type="model",
                                         revision=settings.hf_revision, token=settings.hf_token or None)
        except Exception as exc:
            hint = " (dépôt privé : renseignez HF_TOKEN)" if not settings.hf_token else ""
            raise ModelNotReadyError(f"Téléchargement Hugging Face impossible : {type(exc).__name__}: {exc}{hint}") from exc
        return Path(downloaded), f"hf:{settings.hf_repo_id}/{filename}@{settings.hf_revision}"

    @staticmethod
    def _read(path: Path, source: str) -> ModelBundle:
        _register_legacy_pickle_modules()
        obj = joblib.load(path)
        if isinstance(obj, dict):
            pipeline, encoder = obj["pipeline"], obj.get("label_encoder")
            features, background = obj.get("features") or MODEL_FEATURES, obj.get("background")
            metrics = obj.get("metrics", {})
            name = obj.get("model_name") or type(pipeline[-1]).__name__
        else:
            pipeline, encoder, features, background, metrics = obj, None, MODEL_FEATURES, None, {}
            name = type(pipeline[-1]).__name__
        raw_classes = encoder.classes_ if encoder is not None else pipeline.classes_
        try:
            classes = [normalize_risk_label(c) for c in raw_classes]
        except ValueError as exc:
            raise ModelNotReadyError(f"Classes du modèle incompatibles : {exc}") from exc
        versions = obj.get("versions", {}) if isinstance(obj, dict) else {}
        if "scikit-learn" not in versions and recorded_sklearn_version(path):
            versions = {**versions, "scikit-learn": recorded_sklearn_version(path)}
        notes = [f"{lib} : entraîné avec {v}, installé {installed}" for lib, v in versions.items()
                 if (installed := _installed_version(lib)) and installed != v and lib in ("scikit-learn", "xgboost", "lightgbm")]
        return ModelBundle(pipeline, classes, list(features), name, source, background, metrics, versions, notes)

    @staticmethod
    def _warm_up(bundle: ModelBundle) -> None:
        """Test à blanc : détecte tout de suite un modèle chargé mais inutilisable (versions de bibliothèques, etc.)."""
        X = DataTransformer().to_frame(pd.DataFrame([{}]))
        bundle.pipeline.predict_proba(X)