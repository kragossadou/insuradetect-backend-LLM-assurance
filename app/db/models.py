"""Table PostgreSQL des prédictions : une ligne par analyse, conservée pour les futurs entraînements."""
from sqlalchemy import JSON, BigInteger, Boolean, Date, DateTime, Float, Integer, String, func
from sqlalchemy.dialects.postgresql import JSONB
from sqlalchemy.orm import DeclarativeBase, Mapped, mapped_column

JsonType = JSON().with_variant(JSONB(), "postgresql")


class Base(DeclarativeBase):
    pass


class PredictionRecord(Base):
    __tablename__ = "predictions"

    id: Mapped[int] = mapped_column(BigInteger().with_variant(Integer(), "sqlite"), primary_key=True, autoincrement=True)
    request_id: Mapped[str] = mapped_column(String(64), unique=True, index=True)
    created_at: Mapped[object] = mapped_column(DateTime(timezone=True), server_default=func.now(), index=True)
    source: Mapped[str] = mapped_column(String(10))                       # "pdf" ou "json"
    variables_hash: Mapped[str] = mapped_column(String(64), index=True)  # repérer les doublons à l'entraînement

    # --- variables du rapport (mêmes noms que labels.csv) ---
    dossier_id: Mapped[str | None] = mapped_column(String(64), index=True)
    categorie: Mapped[str | None] = mapped_column(String(40))
    sous_type: Mapped[str | None] = mapped_column(String(120))
    region: Mapped[str | None] = mapped_column(String(120))
    date_sinistre: Mapped[object | None] = mapped_column(Date)
    montant_declare: Mapped[float | None] = mapped_column(Float)
    qualite_preuves: Mapped[str | None] = mapped_column(String(20))
    plainte: Mapped[str | None] = mapped_column(String(20))
    nb_anomalies: Mapped[int | None] = mapped_column(Integer)
    score: Mapped[int | None] = mapped_column(Integer)
    label: Mapped[str | None] = mapped_column(String(10))                 # verdict de l'expert lu dans le PDF
    risque_fraude: Mapped[str | None] = mapped_column(String(10))
    incertitude: Mapped[str | None] = mapped_column(String(10))
    mots: Mapped[int | None] = mapped_column(Integer)
    fichier: Mapped[str | None] = mapped_column(String(255))
    pieces_jointes: Mapped[list | None] = mapped_column(JsonType)

    # --- résultat de la prédiction ---
    predicted_label: Mapped[str] = mapped_column(String(10), index=True)
    confidence: Mapped[float] = mapped_column(Float)                      # % de la classe prédite
    prob_faible: Mapped[float] = mapped_column(Float)
    prob_modere: Mapped[float] = mapped_column(Float)
    prob_eleve: Mapped[float] = mapped_column(Float)
    requires_manual_review: Mapped[bool] = mapped_column(Boolean, default=False)
    review_reasons: Mapped[list | None] = mapped_column(JsonType)
    model_name: Mapped[str | None] = mapped_column(String(60))
    model_source: Mapped[str | None] = mapped_column(String(255))
    shap: Mapped[list | None] = mapped_column(JsonType)
    lime: Mapped[list | None] = mapped_column(JsonType)
    extraction_variables_found: Mapped[int | None] = mapped_column(Integer)
    pages: Mapped[int | None] = mapped_column(Integer)

    # --- à remplir après relecture humaine : vérité terrain pour le prochain entraînement ---
    verified_label: Mapped[str | None] = mapped_column(String(10))
    verified_at: Mapped[object | None] = mapped_column(DateTime(timezone=True))
