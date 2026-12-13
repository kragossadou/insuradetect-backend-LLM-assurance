"""Métriques Prometheus d'InsuraFraud (exposées sur GET /metrics).

Convention : préfixe `insurafraud_`, durées en secondes, compteurs en `_total`.
"""
import time
from contextlib import contextmanager

from prometheus_client import Counter, Gauge, Histogram

_HTTP_BUCKETS = (0.01, 0.05, 0.1, 0.25, 0.5, 1, 2.5, 5, 10, 30)
_FAST_BUCKETS = (0.005, 0.01, 0.025, 0.05, 0.1, 0.25, 0.5, 1, 2.5)
_SLOW_BUCKETS = (0.5, 1, 2, 5, 10, 20, 30, 60)

# --- HTTP / latence ------------------------------------------------------------
HTTP_REQUESTS = Counter("insurafraud_http_requests_total", "Requêtes HTTP", ["method", "endpoint", "status"])
HTTP_LATENCY = Histogram("insurafraud_http_request_duration_seconds", "Latence HTTP", ["method", "endpoint"], buckets=_HTTP_BUCKETS)
HTTP_IN_PROGRESS = Gauge("insurafraud_http_requests_in_progress", "Requêtes en cours")
API_ERRORS = Counter("insurafraud_api_errors_total", "Erreurs applicatives", ["code"])

# --- Extraction (PDF -> variables) ---------------------------------------------
EXTRACTIONS = Counter("insurafraud_extractions_total", "Extractions de rapports", ["status"])  # success|invalid_report|error
EXTRACTION_LATENCY = Histogram("insurafraud_extraction_duration_seconds", "Durée d'extraction complète", buckets=_SLOW_BUCKETS)
EXTRACTION_VARIABLES = Histogram("insurafraud_extraction_variables_found", "Variables trouvées par rapport", buckets=tuple(range(0, 16)))
COHERE_REQUESTS = Counter("insurafraud_cohere_requests_total", "Appels à Cohere", ["status"])
COHERE_LATENCY = Histogram("insurafraud_cohere_request_duration_seconds", "Latence Cohere", buckets=_SLOW_BUCKETS)

# --- Prédiction ------------------------------------------------------------------
PREDICTIONS = Counter("insurafraud_predictions_total", "Prédictions", ["risk_level", "categorie"])
PREDICTION_LATENCY = Histogram("insurafraud_prediction_duration_seconds", "Latence du modèle", buckets=_FAST_BUCKETS)
PREDICTION_CONFIDENCE = Histogram("insurafraud_prediction_confidence", "Confiance de la classe prédite",
                                  buckets=(0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 0.95, 1.0))
MANUAL_REVIEWS = Counter("insurafraud_manual_review_total", "Dossiers envoyés en revue manuelle", ["reason"])

# --- Explicabilité & rapport -----------------------------------------------------
EXPLANATIONS = Counter("insurafraud_explanations_total", "Explications", ["method", "status"])
EXPLANATION_LATENCY = Histogram("insurafraud_explanation_duration_seconds", "Latence SHAP/LIME", ["method"], buckets=_HTTP_BUCKETS)
REPORTS = Counter("insurafraud_reports_total", "Rapports PDF générés", ["status"])
REPORT_LATENCY = Histogram("insurafraud_report_generation_duration_seconds", "Durée de génération du PDF", buckets=_HTTP_BUCKETS)

# --- Analyse de bout en bout (extraction + prédiction + explication) -------------
ANALYSES = Counter("insurafraud_analyses_total", "Analyses complètes", ["status"])  # success|invalid_report|error
ANALYSIS_LATENCY = Histogram("insurafraud_analysis_duration_seconds", "Durée d'une analyse complète", buckets=_SLOW_BUCKETS)

# --- Base de données ---------------------------------------------------------------
DB_WRITES = Counter("insurafraud_db_writes_total", "Sauvegardes de prédictions en base", ["status"])
DB_WRITE_LATENCY = Histogram("insurafraud_db_write_duration_seconds", "Durée d'une sauvegarde", buckets=_FAST_BUCKETS)
DATABASE_UP = Gauge("insurafraud_database_up", "1 si la base PostgreSQL est utilisable")

# --- Modèle ----------------------------------------------------------------------
MODEL_LOADED = Gauge("insurafraud_model_loaded", "1 si le modèle est chargé")
MODEL_INFO = Gauge("insurafraud_model_info", "Modèle actif", ["name", "source"])
MODEL_LOAD_SECONDS = Gauge("insurafraud_model_load_duration_seconds", "Durée du chargement du modèle")


@contextmanager
def timed(histogram):
    """Mesure la durée d'un bloc dans un histogramme (déjà étiqueté si besoin)."""
    start = time.perf_counter()
    try:
        yield
    finally:
        histogram.observe(time.perf_counter() - start)
