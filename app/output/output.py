"""Construction des réponses normalisées de l'API."""
from datetime import datetime, timezone

from app.core.features import RISK_COLORS, RISK_DISPLAY
from app.model.predictor import PredictionResult
from app.schemas.schemas import (
    ExplanationResponse, ExtractionResponse, FeatureContribution, ModelInfo,
    PredictionResponse, ReportVariables,
)


def _percentages(probabilities: dict[str, float]) -> dict[str, float]:
    """Pourcentages à 1 décimale dont la somme fait exactement 100."""
    rounded = {k: round(v * 100, 1) for k, v in probabilities.items()}
    gap = round(100 - sum(rounded.values()), 1)
    if gap:
        top = max(rounded, key=rounded.get)
        rounded[top] = round(rounded[top] + gap, 1)
    return rounded


def build_prediction_response(*, request_id: str, variables: ReportVariables,
                              result: PredictionResult, model_name: str, model_source: str) -> PredictionResponse:
    percentages = _percentages(result.probabilities)
    return PredictionResponse(
        request_id=request_id,
        timestamp=datetime.now(timezone.utc).isoformat(timespec="seconds"),
        dossier_id=variables.id,
        predicted_label=result.label,
        risk_level=RISK_DISPLAY[result.label],
        color=RISK_COLORS[result.label],
        confidence=percentages[result.label],
        probabilities=percentages,
        requires_manual_review=result.needs_review,
        review_reasons=result.review_reasons,
        variables=variables,
        model=ModelInfo(name=model_name, source=model_source),
    )


def build_extraction_response(*, request_id: str, variables: ReportVariables, found: int,
                              required: int, pages: int) -> ExtractionResponse:
    return ExtractionResponse(request_id=request_id, variables=variables, variables_found=found,
                              variables_required=required, pages=pages)


def build_explanation_response(*, request_id: str, variables: ReportVariables, label: str,
                               shap: list[FeatureContribution] | None,
                               lime: list[FeatureContribution] | None,
                               warnings: list[str]) -> ExplanationResponse:
    return ExplanationResponse(request_id=request_id, dossier_id=variables.id, predicted_label=label,
                               shap=shap, lime=lime, warnings=warnings)
