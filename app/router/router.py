"""Endpoints de l'API InsuraFraud."""
import time

from fastapi import APIRouter, BackgroundTasks, Depends, File, Query, Request, Response, UploadFile
from fastapi.concurrency import run_in_threadpool
from prometheus_client import CONTENT_TYPE_LATEST, generate_latest

from app.core.container import Container
from app.core.exceptions import FileTooLargeError, InvalidFileError, InvalidReportError, ModelNotReadyError
from app.core.features import MIN_VARIABLES_REQUIRED
from app.events.event import Event, emit
from app.monitor.logging_config import request_id_ctx
from app.monitor.metrics import ANALYSES, ANALYSIS_LATENCY
from app.output.output import (
    build_explanation_response, build_extraction_response, build_prediction_response,
)
from app.report.report_generator import build_report_pdf
from app.schemas.schemas import (
    AnalysisResponse, DashboardSummary, ErrorResponse, ExtractionSummary, ExplainRequest, ExplanationResponse, ExtractionResponse, PredictionRequest,
    PredictionResponse, ReportRequest, ReportVariables, ensure_valid_report,
)

api = APIRouter(prefix="/api/v1")
infra = APIRouter(tags=["Infrastructure"])
ERRORS = {400: {"model": ErrorResponse}, 422: {"model": ErrorResponse}, 503: {"model": ErrorResponse}}


def get_container(request: Request) -> Container:
    return request.app.state.container


async def _read_pdf(file: UploadFile, container: Container) -> bytes:
    data = await file.read()
    if not data:
        raise InvalidFileError("Le fichier est vide.")
    if len(data) > container.settings.max_upload_mb * 1024 * 1024:
        raise FileTooLargeError(f"Fichier trop volumineux (maximum {container.settings.max_upload_mb} Mo).")
    if not data.startswith(b"%PDF-"):
        raise InvalidFileError("Seuls les fichiers PDF sont acceptés.")
    emit(Event.PDF_RECEIVED, file_name=file.filename, size_kb=round(len(data) / 1024, 1))
    return data


def _predict(container: Container, variables: ReportVariables, record: bool = True):
    ensure_valid_report(variables)
    X = container.transformer.from_variables(variables)
    result = container.predictor.predict(X, record=record)
    bundle = container.registry.get()
    response = build_prediction_response(request_id=request_id_ctx.get() or "", variables=variables, result=result,
                                         model_name=bundle.name, model_source=bundle.source)
    if record:
        emit(Event.PREDICTION_DONE, dossier_id=variables.id, risk_level=result.label,
             confidence=round(result.confidence, 3), probabilities=response.probabilities)
    if record and result.needs_review:
        emit(Event.MANUAL_REVIEW_REQUIRED, level="warning", dossier_id=variables.id, reasons=result.review_reasons)
    return X, response


def _analyze(container: Container, variables: ReportVariables, top_k: int, extraction: ExtractionSummary | None):
    """Prédiction + explication SHAP/LIME. Si l'explication échoue, la prédiction est quand même renvoyée."""
    X, prediction = _predict(container, variables)
    label = prediction.predicted_label.value
    try:
        shap, lime, warnings = container.explainer.explain(X, label, "both", top_k)
    except Exception as exc:  # l'utilisateur garde sa prédiction
        shap, lime, warnings = None, None, [f"Explicabilité indisponible : {exc}"]
        emit(Event.EXPLANATION_FAILED, level="error", dossier_id=variables.id, reason=str(exc))
    explanation = build_explanation_response(request_id=prediction.request_id, variables=variables, label=label,
                                             shap=shap, lime=lime, warnings=warnings)
    emit(Event.EXPLANATION_DONE, dossier_id=variables.id, method="both", warnings=warnings)
    return AnalysisResponse(request_id=prediction.request_id, extraction=extraction, prediction=prediction,
                            explanation=explanation)


def _save(container: Container, source: str, response, explanation=None, extraction=None) -> None:
    """Sauvegarde PostgreSQL exécutée APRÈS l'envoi de la réponse (tâche d'arrière-plan)."""
    container.store.save(request_id=response.request_id, source=source, variables=response.variables,
                         prediction=response, explanation=explanation, extraction=extraction)


async def _extract(file: UploadFile, container: Container):
    data = await _read_pdf(file, container)
    try:
        result = await container.extractor.extract(data, file.filename or "rapport.pdf")
    except Exception as exc:
        emit(Event.INVALID_REPORT if isinstance(exc, InvalidReportError) else Event.EXTRACTION_FAILED,
             level="warning", file_name=file.filename, reason=str(exc))
        raise
    emit(Event.EXTRACTION_SUCCEEDED, dossier_id=result.variables.id, variables_found=result.found, pages=result.pages)
    return result


# ------------------------------------------------------------------ endpoint principal
@api.post("/analyze", response_model=AnalysisResponse, responses=ERRORS, tags=["Analyse (endpoint principal)"],
          summary="PDF -> extraction + prédiction + explication (tout-en-un)")
async def analyze_pdf(background: BackgroundTasks, file: UploadFile = File(...), top_k: int = Query(8, ge=1, le=20),
                      container: Container = Depends(get_container)):
    """L'utilisateur téléverse le rapport ; les étapes (extraction, validation, prédiction, SHAP, LIME)
    s'enchaînent en arrière-plan. Pour obtenir le PDF d'aide à la décision, envoyer ensuite
    `prediction.variables` à `POST /report`."""
    await run_in_threadpool(container.registry.get)  # 503 immédiat (avec rechargement auto) avant Cohere
    start, status = time.perf_counter(), "error"
    try:
        result = await _extract(file, container)
        summary = ExtractionSummary(variables_found=result.found, variables_required=MIN_VARIABLES_REQUIRED,
                                    pages=result.pages)
        response = await run_in_threadpool(_analyze, container, result.variables, top_k, summary)
        status = "success"
        background.add_task(_save, container, "pdf", response.prediction, response.explanation, response.extraction)
        emit(Event.ANALYSIS_DONE, dossier_id=result.variables.id, risk_level=response.prediction.predicted_label.value,
             duration_ms=round((time.perf_counter() - start) * 1000))
        return response
    except InvalidReportError:
        status = "invalid_report"
        raise
    finally:
        ANALYSES.labels(status=status).inc()
        ANALYSIS_LATENCY.observe(time.perf_counter() - start)


@api.post("/analyze/variables", response_model=AnalysisResponse, responses=ERRORS, tags=["Analyse (endpoint principal)"],
          summary="Variables JSON -> prédiction + explication (tout-en-un)")
def analyze_variables(body: ExplainRequest, background: BackgroundTasks, container: Container = Depends(get_container)):
    start, status = time.perf_counter(), "error"
    try:
        response = _analyze(container, body.variables, body.top_k, None)
        status = "success"
        background.add_task(_save, container, "json", response.prediction, response.explanation, None)
        return response
    except InvalidReportError:
        status = "invalid_report"
        raise
    finally:
        ANALYSES.labels(status=status).inc()
        ANALYSIS_LATENCY.observe(time.perf_counter() - start)


# ------------------------------------------------------------------ étapes séparées (documentation / intégrations)
@api.post("/extract", response_model=ExtractionResponse, responses=ERRORS, tags=["Étapes séparées"], summary="PDF -> variables JSON")
async def extract(file: UploadFile = File(...), container: Container = Depends(get_container)):
    result = await _extract(file, container)
    return build_extraction_response(request_id=request_id_ctx.get() or "", variables=result.variables,
                                     found=result.found, required=MIN_VARIABLES_REQUIRED, pages=result.pages)


@api.post("/predict", response_model=PredictionResponse, responses=ERRORS, tags=["Étapes séparées"], summary="PDF -> prédiction du risque")
async def predict_pdf(background: BackgroundTasks, file: UploadFile = File(...), container: Container = Depends(get_container)):
    await run_in_threadpool(container.registry.get)  # 503 immédiat (avec rechargement auto) avant Cohere
    result = await _extract(file, container)
    _, response = await run_in_threadpool(_predict, container, result.variables)
    background.add_task(_save, container, "pdf", response, None,
                        ExtractionSummary(variables_found=result.found, variables_required=MIN_VARIABLES_REQUIRED, pages=result.pages))
    return response


@api.post("/predict/variables", response_model=PredictionResponse, responses=ERRORS, tags=["Étapes séparées"],
          summary="Variables JSON -> prédiction du risque")
def predict_variables(body: PredictionRequest, background: BackgroundTasks, container: Container = Depends(get_container)):
    response = _predict(container, body.variables)[1]
    background.add_task(_save, container, "json", response)
    return response


@api.post("/explain", response_model=ExplanationResponse, responses=ERRORS, tags=["Étapes séparées"], summary="Explication SHAP / LIME")
def explain(body: ExplainRequest, container: Container = Depends(get_container)):
    X, prediction = _predict(container, body.variables, record=False)
    shap, lime, warnings = container.explainer.explain(X, prediction.predicted_label.value, body.method, body.top_k)
    emit(Event.EXPLANATION_DONE, dossier_id=body.variables.id, method=body.method, warnings=warnings)
    return build_explanation_response(request_id=prediction.request_id, variables=body.variables,
                                      label=prediction.predicted_label.value, shap=shap, lime=lime, warnings=warnings)


@api.post("/report", tags=["Rapport PDF"], responses={200: {"content": {"application/pdf": {}}}, **ERRORS}, summary="Rapport PDF d'aide à la décision")
def report(body: ReportRequest, container: Container = Depends(get_container)):
    X, prediction = _predict(container, body.variables, record=False)
    shap, lime, warnings = container.explainer.explain(X, prediction.predicted_label.value, "both", body.top_k)
    explanation = build_explanation_response(request_id=prediction.request_id, variables=body.variables,
                                             label=prediction.predicted_label.value, shap=shap, lime=lime, warnings=warnings)
    pdf = build_report_pdf(prediction, explanation)
    emit(Event.REPORT_GENERATED, dossier_id=body.variables.id, size_kb=round(len(pdf) / 1024, 1))
    name = f"rapport-{body.variables.id or 'dossier'}.pdf"
    return Response(pdf, media_type="application/pdf", headers={"Content-Disposition": f'attachment; filename="{name}"'})


# ------------------------------------------------------------------ tableau de bord (données PostgreSQL)
@api.get("/dashboard/summary", response_model=DashboardSummary, tags=["Tableau de bord"],
         summary="Totaux par niveau de risque + dossiers nécessitant une attention particulière")
def dashboard_summary(limit: int = Query(10, ge=1, le=50), container: Container = Depends(get_container)):
    """Alimente la « Vue d'ensemble ». Si la base est désactivée ou indisponible, `database` le dit et les totaux sont à 0."""
    return container.store.summary(limit)


# ------------------------------------------------------------------ infrastructure
@infra.get("/health", summary="Liveness")
def health():
    return {"status": "ok"}


@infra.get("/ready", summary="Readiness : modèle chargé ? (détaille le motif en cas d'échec)")
def ready(container: Container = Depends(get_container)):
    bundle = container.registry.get()  # tente un rechargement si le modèle manque ; sinon 503 + motif dans « details »
    s = container.settings
    return {"status": "ready", "version": s.version, "model": bundle.name, "source": bundle.source,
            "classes": bundle.classes, "database": container.store.status(),
            "compatibility": {"trained_with": bundle.versions, "warnings": bundle.warnings},
            "business_rules": {"confidence_threshold": s.confidence_threshold, "margin_threshold": s.margin_threshold,
                               "review_all_high": s.review_all_high}}


@infra.get("/metrics", include_in_schema=False)
def metrics():
    return Response(generate_latest(), media_type=CONTENT_TYPE_LATEST)