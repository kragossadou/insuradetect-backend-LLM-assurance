"""Conteneur des composants partagés (créés une fois au démarrage)."""
from dataclasses import dataclass

from app.core.config import Settings
from app.db.store import PredictionStore
from app.explain.explain import Explainer
from app.extractor.extractor_var_report import ReportExtractor
from app.model.model_loader import ModelRegistry
from app.model.predictor import Predictor
from app.processing.data_transformer import DataTransformer


@dataclass
class Container:
    settings: Settings
    registry: ModelRegistry
    extractor: ReportExtractor
    transformer: DataTransformer
    predictor: Predictor
    explainer: Explainer
    store: PredictionStore

    @classmethod
    def build(cls, settings: Settings) -> "Container":
        registry = ModelRegistry(settings)
        return cls(settings=settings, registry=registry, extractor=ReportExtractor(settings),
                   transformer=DataTransformer(), predictor=Predictor(registry, settings),
                   explainer=Explainer(registry), store=PredictionStore(settings))
