"""Contrat de l'API : validation des entrées et modèles de réponse."""
import re
from datetime import date, datetime
from enum import Enum
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator

from app.core.exceptions import InvalidReportError
from app.core.features import (
    CATEGORIES, COMPLAINT, CONTENT_VARIABLES, EVIDENCE_QUALITY, LEVELS,
    MIN_VARIABLES_REQUIRED, PIECES, canonical, fold,
)


class RiskLabel(str, Enum):
    FAIBLE = "FAIBLE"
    MODERE = "MODERE"
    ELEVE = "ELEVE"


def _canonical_or_error(value, allowed: list[str], name: str):
    if value is None or str(value).strip() == "":
        return None
    result = canonical(value, allowed)
    if result is None:
        raise ValueError(f"{name} invalide : « {value} » (attendu : {', '.join(allowed)})")
    return result


# =============================================================================
# Variables extraites d'un rapport
# =============================================================================
class ReportVariables(BaseModel):
    """Variables d'un dossier. Tout est optionnel ; la validité globale est
    contrôlée par `ensure_valid_report` (règle de la moitié + 1)."""
    model_config = ConfigDict(extra="ignore", str_strip_whitespace=True)

    id: str | None = None
    categorie: str | None = None
    sous_type: str | None = None
    region: str | None = None
    date_sinistre: date | None = None
    montant_declare: float | None = Field(None, ge=0)
    qualite_preuves: str | None = None
    plainte: str | None = None
    nb_anomalies: int | None = Field(None, ge=0)
    score: int | None = Field(None, ge=0, le=100)
    label: RiskLabel | None = None
    risque_fraude: str | None = None
    incertitude: str | None = None
    mots: int | None = Field(None, ge=0)
    fichier: str | None = None
    pieces_jointes: list[str] = Field(default_factory=list)

    @field_validator("categorie", mode="before")
    @classmethod
    def _categorie(cls, v):
        return _canonical_or_error(v, CATEGORIES, "categorie")

    @field_validator("qualite_preuves", mode="before")
    @classmethod
    def _qualite(cls, v):
        return _canonical_or_error(v, EVIDENCE_QUALITY, "qualite_preuves")

    @field_validator("plainte", mode="before")
    @classmethod
    def _plainte(cls, v):
        return _canonical_or_error(v, COMPLAINT, "plainte")

    @field_validator("risque_fraude", "incertitude", mode="before")
    @classmethod
    def _levels(cls, v):
        return _canonical_or_error(v, LEVELS, "niveau")

    @field_validator("label", mode="before")
    @classmethod
    def _label(cls, v):
        if v is None or str(v).strip() == "":
            return None
        return fold(v).upper()

    @field_validator("date_sinistre", mode="before")
    @classmethod
    def _date(cls, v):
        if isinstance(v, str):
            text = v.strip()[:10]
            for fmt in ("%Y-%m-%d", "%d/%m/%Y", "%d-%m-%Y"):
                try:
                    return datetime.strptime(text, fmt).date()
                except ValueError:
                    continue
            if not text:
                return None
            raise ValueError(f"date_sinistre invalide : « {v} »")
        return v

    @field_validator("montant_declare", mode="before")
    @classmethod
    def _montant(cls, v):
        if isinstance(v, str):
            cleaned = re.sub(r"[^\d,.\-]", "", v.replace("\u202f", "").replace("\xa0", "")).replace(",", ".")
            return float(cleaned) if cleaned else None
        return v

    @field_validator("pieces_jointes", mode="before")
    @classmethod
    def _pieces(cls, v):
        if v is None:
            return []
        items = re.split(r"[;,]", v) if isinstance(v, str) else list(v)
        folded = [fold(i).replace(" ", "_") for i in items if str(i).strip()]
        return [p for p in dict.fromkeys(folded) if p in PIECES]

    def present_variables(self) -> list[str]:
        """Variables « contenu » renseignées (hors mots/fichier, calculées par le code)."""
        data = self.model_dump()
        return [name for name in CONTENT_VARIABLES if data.get(name) not in (None, "")]


def ensure_valid_report(variables: ReportVariables) -> int:
    """Règle de validité : au moins (moitié + 1) des variables doivent être présentes."""
    found = len(variables.present_variables())
    if found < MIN_VARIABLES_REQUIRED:
        raise InvalidReportError(
            "Ce fichier ne semble pas être le bon rapport d'expertise : "
            f"{found} variable(s) trouvée(s) alors que {MIN_VARIABLES_REQUIRED} sont requises. "
            "Veuillez téléverser un rapport d'expertise d'assurance valide.",
            details={"variables_found": found, "variables_required": MIN_VARIABLES_REQUIRED,
                     "present": variables.present_variables()},
        )
    return found


# =============================================================================
# Requêtes
# =============================================================================
class PredictionRequest(BaseModel):
    variables: ReportVariables


class ExplainRequest(BaseModel):
    variables: ReportVariables
    method: Literal["shap", "lime", "both"] = "both"
    top_k: int = Field(8, ge=1, le=20)


class ReportRequest(BaseModel):
    variables: ReportVariables
    top_k: int = Field(8, ge=1, le=20)


# =============================================================================
# Réponses
# =============================================================================
class ExtractionResponse(BaseModel):
    request_id: str
    variables: ReportVariables
    variables_found: int
    variables_required: int
    pages: int
    is_valid_report: bool = True


class ModelInfo(BaseModel):
    name: str
    source: str


class PredictionResponse(BaseModel):
    request_id: str
    timestamp: str
    dossier_id: str | None
    predicted_label: RiskLabel
    risk_level: str                         # « Risque élevé »
    color: str                              # couleur de l'interface
    confidence: float                       # % de la classe prédite (jauge)
    probabilities: dict[str, float]         # % par type de risque
    requires_manual_review: bool
    review_reasons: list[str]
    variables: ReportVariables
    model: ModelInfo


class FeatureContribution(BaseModel):
    feature: str
    contribution: float
    direction: Literal["augmente", "diminue"]


class ExplanationResponse(BaseModel):
    request_id: str
    dossier_id: str | None
    predicted_label: RiskLabel
    shap: list[FeatureContribution] | None = None
    lime: list[FeatureContribution] | None = None
    warnings: list[str] = Field(default_factory=list)


class ExtractionSummary(BaseModel):
    variables_found: int
    variables_required: int
    pages: int


class AnalysisResponse(BaseModel):
    """Résultat complet d'un téléversement : extraction + prédiction + explication."""
    request_id: str
    extraction: ExtractionSummary | None = None   # absent si l'entrée était déjà du JSON
    prediction: PredictionResponse                # contient aussi les variables extraites
    explanation: ExplanationResponse


class DashboardItem(BaseModel):
    request_id: str
    dossier_id: str | None
    categorie: str | None
    sous_type: str | None
    region: str | None
    montant_declare: float | None
    predicted_label: RiskLabel
    risk_level: str
    confidence: float
    requires_manual_review: bool
    created_at: str | None
    variables: ReportVariables          # permet de demander /report sur ce dossier


class DashboardSummary(BaseModel):
    database: str                       # ok | disabled | error
    total: int
    by_risk: dict[str, int]
    attention: list[DashboardItem]


class ErrorBody(BaseModel):
    code: str
    message: str
    details: dict[str, Any] = Field(default_factory=dict)
    request_id: str | None = None


class ErrorResponse(BaseModel):
    error: ErrorBody
