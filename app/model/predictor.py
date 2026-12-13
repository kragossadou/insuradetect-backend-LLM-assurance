"""Prédiction du type de risque : classe, probabilité par classe et règles métier."""
import time
from dataclasses import dataclass, field

import pandas as pd

from app.core.features import RISK_LABELS
from app.model.model_loader import ModelRegistry
from app.monitor.metrics import (
    MANUAL_REVIEWS, PREDICTION_CONFIDENCE, PREDICTION_LATENCY, PREDICTIONS,
)


@dataclass
class PredictionResult:
    label: str
    probabilities: dict[str, float]          # 0..1 pour FAIBLE / MODERE / ELEVE
    confidence: float
    margin: float
    needs_review: bool = False
    review_reasons: list[str] = field(default_factory=list)


def apply_business_rules(probabilities: dict[str, float], settings) -> PredictionResult:
    """Règles métier : classe = probabilité maximale ; revue manuelle si le résultat est fragile."""
    ranked = sorted(probabilities.items(), key=lambda kv: kv[1], reverse=True)
    (label, top), (_, second) = ranked[0], ranked[1]
    reasons = []
    if top < settings.confidence_threshold:
        reasons.append(f"confiance faible (< {settings.confidence_threshold:.0%})")
    if top - second < settings.margin_threshold:
        reasons.append("deux niveaux de risque très proches")
    if label == "ELEVE" and settings.review_all_high:
        reasons.append("risque élevé : validation humaine obligatoire")
    return PredictionResult(label, probabilities, top, top - second, bool(reasons), reasons)


class Predictor:
    def __init__(self, registry: ModelRegistry, settings):
        self.registry, self.settings = registry, settings

    def predict(self, X: pd.DataFrame, record: bool = True) -> PredictionResult:
        """`record=False` : recalcul (explain/report) qui ne doit pas gonfler les métriques de prédiction."""
        bundle = self.registry.get()
        start = time.perf_counter()
        proba = bundle.pipeline.predict_proba(X)[0]
        PREDICTION_LATENCY.observe(time.perf_counter() - start)

        probabilities = {label: 0.0 for label in RISK_LABELS}
        for label, p in zip(bundle.classes, proba):
            probabilities[label] = float(p)
        result = apply_business_rules(probabilities, self.settings)

        if not record:
            return result
        category = X.iloc[0].get("categorie")
        PREDICTIONS.labels(risk_level=result.label, categorie=str(category) if pd.notna(category) else "inconnue").inc()
        PREDICTION_CONFIDENCE.observe(result.confidence)
        for reason in result.review_reasons:
            MANUAL_REVIEWS.labels(reason=reason.split(" (")[0].split(" :")[0]).inc()
        return result
