"""Configuration par variables d'environnement (ou fichier .env)."""
from functools import lru_cache
from pathlib import Path

from pydantic import field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict


PROJECT_ROOT = Path(__file__).resolve().parents[2]


class Settings(BaseSettings):
    # .env cherché à la racine du projet (quel que soit le dossier d'où l'API est lancée), puis dans le dossier courant
    model_config = SettingsConfigDict(env_file=(PROJECT_ROOT / ".env", ".env"), extra="ignore", protected_namespaces=())

    service_name: str = "InsuraFraud"
    version: str = "1.0.0"
    env: str = "dev"
    log_level: str = "INFO"
    cors_origins: str = "*"  # séparées par des virgules

    # Cohere (extraction des variables)
    cohere_api_key: str | None = None
    cohere_model: str = "command-a-03-2025"
    cohere_timeout: float = 60.0
    max_text_chars: int = 30_000

    # Modèle : Hugging Face Hub (chemin local optionnel pour le développement, prioritaire s'il est défini)
    model_local_path: str | None = None
    hf_repo_id: str | None = None
    hf_filename: str = "model_bundle.joblib"                     # meilleur modèle
    hf_fallback_filename: str | None = "model_bundle_second.joblib"  # 2e meilleur, utilisé si le 1er échoue
    model_retry_seconds: float = 15.0                              # délai mini entre deux rechargements automatiques
    hf_revision: str = "main"
    hf_token: str | None = None

    # Règles métier
    confidence_threshold: float = 0.60   # sous ce seuil -> revue manuelle
    margin_threshold: float = 0.15       # écart top1/top2 minimal
    review_all_high: bool = True         # risque élevé -> validation humaine

    max_upload_mb: int = 10

    # Base PostgreSQL (sauvegarde de chaque prédiction pour les futurs entraînements). Vide = désactivée.
    database_url: str | None = None
    db_pool_size: int = 5
    db_retry_seconds: float = 30.0

    @field_validator("database_url", mode="after")
    @classmethod
    def _normalize_db_url(cls, v):
        """Render/Heroku fournissent « postgres:// » : SQLAlchemy + psycopg 3 attendent « postgresql+psycopg:// »."""
        if not v:
            return None
        for prefix in ("postgres://", "postgresql://"):
            if v.startswith(prefix):
                return "postgresql+psycopg://" + v[len(prefix):]
        return v

    @property
    def cors_origin_list(self) -> list[str]:
        return [o.strip() for o in self.cors_origins.split(",") if o.strip()]


@lru_cache
def get_settings() -> Settings:
    return Settings()
