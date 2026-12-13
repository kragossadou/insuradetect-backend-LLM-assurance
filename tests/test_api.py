"""Tests de bout en bout (Cohere simulé, modèle entraîné sur données synthétiques)."""
from io import BytesIO

import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient
from reportlab.pdfgen import canvas

from app.core.config import get_settings
from app.core.features import CATEGORIES, MIN_VARIABLES_REQUIRED
from app.extractor.extractor_var_report import ReportExtractor
from models.train import train

VALID = {"id": "EXP-2025-00042", "categorie": "Vol", "sous_type": "cambriolage d'un domicile", "region": "Lyon (Auvergne-Rhône-Alpes)",
         "date_sinistre": "2025-03-14", "montant_declare": 18500, "qualite_preuves": "faible", "plainte": "non déposée",
         "nb_anomalies": 5, "score": 82, "label": "ELEVE", "risque_fraude": "élevé", "incertitude": "moyen",
         "pieces_jointes": ["photos"]}


def make_dataset(n=400, seed=0) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    rows = []
    for i in range(n):
        anomalies = int(rng.integers(0, 7))
        quality = rng.choice(["solide", "partielle", "faible"])
        score = anomalies * 11 + {"solide": 0, "partielle": 12, "faible": 25}[quality] + rng.integers(0, 15)
        label = "FAIBLE" if score <= 30 else "MODERE" if score <= 60 else "ELEVE"
        rows.append(dict(id=f"EXP-{i}", categorie=rng.choice(CATEGORIES), sous_type=rng.choice(["cambriolage", "incendie électrique", "fuite chauffe-eau"]),
                         region=rng.choice(["Paris", "Lyon", "Lille"]), date_sinistre=f"2024-{rng.integers(1, 13):02d}-{rng.integers(1, 28):02d}",
                         montant_declare=float(rng.integers(300, 40000)), qualite_preuves=quality, plainte=rng.choice(["déposée", "non déposée"]),
                         nb_anomalies=anomalies, score=int(score), label=label, risque_fraude=rng.choice(["faible", "moyen", "eleve"]),
                         incertitude=rng.choice(["faible", "moyen", "eleve"]), mots=int(rng.integers(300, 800)), fichier=f"EXP-{i}.pdf"))
    return pd.DataFrame(rows)


def make_pdf(text: str) -> bytes:
    buffer = BytesIO()
    pdf = canvas.Canvas(buffer)
    y = 800
    for line in text.splitlines():
        pdf.drawString(50, y, line)
        y -= 14
    pdf.save()
    return buffer.getvalue()


@pytest.fixture(scope="module")
def client(tmp_path_factory):
    tmp = tmp_path_factory.mktemp("model")
    make_dataset().to_csv(tmp / "data.csv", index=False)
    result = train(str(tmp / "data.csv"), str(tmp))
    import os
    os.environ["MODEL_LOCAL_PATH"] = str(result["path"])
    get_settings.cache_clear()
    from app.main import create_app
    with TestClient(create_app()) as c:
        yield c


def pdf_upload(text="RAPPORT D'EXPERTISE ASSURANCE\n" + "Identifiant dossier : EXP-2025-00042\n" * 3):
    return {"file": ("rapport.pdf", make_pdf(text), "application/pdf")}


def test_health_and_ready(client):
    assert client.get("/health").json() == {"status": "ok"}
    assert client.get("/ready").status_code == 200


def test_predict_variables(client):
    r = client.post("/api/v1/predict/variables", json={"variables": VALID})
    assert r.status_code == 200, r.text
    body = r.json()
    assert body["predicted_label"] in {"FAIBLE", "MODERE", "ELEVE"}
    assert abs(sum(body["probabilities"].values()) - 100) < 0.11
    assert body["risk_level"].startswith("Risque") and r.headers["X-Request-ID"]


def test_rejects_incomplete_json(client):
    r = client.post("/api/v1/predict/variables", json={"variables": {"id": "X", "categorie": "Vol"}})
    assert r.status_code == 422 and r.json()["error"]["code"] == "invalid_report"


def test_rejects_invalid_value(client):
    r = client.post("/api/v1/predict/variables", json={"variables": {**VALID, "categorie": "Piratage"}})
    assert r.status_code == 422 and r.json()["error"]["code"] == "validation_error"


def test_explain_shap_and_lime(client):
    r = client.post("/api/v1/explain", json={"variables": VALID, "method": "both", "top_k": 5})
    assert r.status_code == 200, r.text
    body = r.json()
    assert body["shap"] and body["lime"] and not body["warnings"]


def test_report_pdf(client):
    r = client.post("/api/v1/report", json={"variables": VALID})
    assert r.status_code == 200 and r.content.startswith(b"%PDF")


def test_pdf_pipeline_valid_report(client, monkeypatch):
    async def fake(self, prompt):
        return dict(VALID)
    monkeypatch.setattr(ReportExtractor, "_call_cohere", fake)
    r = client.post("/api/v1/predict", files=pdf_upload())
    assert r.status_code == 200, r.text
    assert r.json()["variables"]["fichier"] == "rapport.pdf" and r.json()["variables"]["mots"] > 0
    ex = client.post("/api/v1/extract", files=pdf_upload()).json()
    assert ex["variables_found"] >= MIN_VARIABLES_REQUIRED


def test_pdf_wrong_report_rejected(client, monkeypatch):
    async def fake(self, prompt):
        return {"id": "X", "categorie": "Vol", "region": "Paris"}   # 3 variables < 8
    monkeypatch.setattr(ReportExtractor, "_call_cohere", fake)
    r = client.post("/api/v1/predict", files=pdf_upload("Facture d'électricité\n" * 10))
    assert r.status_code == 422
    assert "pas être le bon rapport" in r.json()["error"]["message"]


def test_not_a_pdf(client):
    r = client.post("/api/v1/extract", files={"file": ("a.txt", b"hello", "text/plain")})
    assert r.status_code == 400 and r.json()["error"]["code"] == "invalid_file"


def test_metrics_exposed(client):
    text = client.get("/metrics").text
    for name in ("insurafraud_http_requests_total", "insurafraud_predictions_total",
                 "insurafraud_prediction_duration_seconds", "insurafraud_extractions_total", "insurafraud_model_loaded 1.0"):
        assert name in text, name


# ----------------------------------------------------------------- endpoint tout-en-un
def test_analyze_pdf_all_in_one(client, monkeypatch):
    async def fake(self, prompt):
        return dict(VALID)
    monkeypatch.setattr(ReportExtractor, "_call_cohere", fake)
    r = client.post("/api/v1/analyze?top_k=5", files=pdf_upload())
    assert r.status_code == 200, r.text
    body = r.json()
    assert body["extraction"]["variables_found"] >= MIN_VARIABLES_REQUIRED
    assert body["prediction"]["predicted_label"] in {"FAIBLE", "MODERE", "ELEVE"}
    assert body["explanation"]["shap"] and body["explanation"]["lime"]
    # le front peut enchaîner avec /report en renvoyant les variables extraites
    rep = client.post("/api/v1/report", json={"variables": body["prediction"]["variables"]})
    assert rep.status_code == 200 and rep.content.startswith(b"%PDF")


def test_analyze_pdf_wrong_report(client, monkeypatch):
    async def fake(self, prompt):
        return {"id": "X", "region": "Paris"}
    monkeypatch.setattr(ReportExtractor, "_call_cohere", fake)
    r = client.post("/api/v1/analyze", files=pdf_upload("Facture\n" * 10))
    assert r.status_code == 422 and r.json()["error"]["code"] == "invalid_report"


def test_analyze_variables(client):
    r = client.post("/api/v1/analyze/variables", json={"variables": VALID})
    assert r.status_code == 200 and r.json()["extraction"] is None and r.json()["explanation"]["shap"]


# ----------------------------------------------------------------- Hugging Face
@pytest.fixture(scope="module")
def trained(tmp_path_factory):
    tmp = tmp_path_factory.mktemp("hf")
    make_dataset(seed=1).to_csv(tmp / "labels.csv", index=False)
    return tmp, tmp / "labels.csv"


def test_train_saves_two_best_and_uploads(trained, monkeypatch):
    tmp, csv_path = trained
    uploads = []

    class FakeApi:
        def __init__(self, token=None):
            assert token == "hf_test"
        def create_repo(self, **kw):
            assert kw["repo_id"] == "me/insurafraud-model"
        def upload_file(self, **kw):
            uploads.append(kw["path_in_repo"])

    monkeypatch.setattr("huggingface_hub.HfApi", FakeApi)
    out = tmp / "art"
    train(str(csv_path), str(out), hf_repo_id="me/insurafraud-model", hf_token="hf_test")
    assert (out / "model_bundle.joblib").exists() and (out / "model_bundle_second.joblib").exists()
    assert {"model_bundle.joblib", "model_bundle_second.joblib"} <= set(uploads)


def test_loader_downloads_from_hf_with_fallback(trained, monkeypatch):
    from app.core.config import Settings
    from app.model.model_loader import ModelRegistry
    tmp, csv_path = trained
    out = tmp / "art2"
    train(str(csv_path), str(out))
    calls = []

    def fake_download(repo_id, filename, repo_type, revision, token):
        calls.append(filename)
        if filename == "model_bundle.joblib":
            raise OSError("meilleur modèle indisponible")
        return str(out / filename)

    monkeypatch.setattr("huggingface_hub.hf_hub_download", fake_download)
    settings = Settings(_env_file=None, hf_repo_id="me/insurafraud-model", model_local_path=None)
    bundle = ModelRegistry().load(settings)
    assert calls == ["model_bundle.joblib", "model_bundle_second.joblib"]
    assert bundle.source == "hf:me/insurafraud-model/model_bundle_second.joblib@main"


# ----------------------------------------------------------------- robustesse du chargement
def test_registry_retries_after_failed_startup(trained, monkeypatch):
    """Échec au démarrage (réseau, jeton...) puis succès : le modèle se charge tout seul à la requête suivante."""
    from app.core.config import Settings
    from app.core.exceptions import ModelNotReadyError
    from app.model.model_loader import ModelRegistry
    tmp, csv_path = trained
    out = tmp / "art3"
    train(str(csv_path), str(out))
    state = {"down": True}

    def fake_download(repo_id, filename, repo_type, revision, token):
        if state["down"]:
            raise OSError("401 Unauthorized")
        return str(out / filename)

    monkeypatch.setattr("huggingface_hub.hf_hub_download", fake_download)
    settings = Settings(_env_file=None, hf_repo_id="me/insurafraud-model", model_local_path=None)
    registry = ModelRegistry(settings, retry_seconds=0)
    with pytest.raises(ModelNotReadyError) as err:
        registry.load()
    assert "401" in registry.last_error and "HF_TOKEN" in registry.last_error     # motif visible
    with pytest.raises(ModelNotReadyError) as err:
        registry.get()
    assert err.value.details["reason"] and err.value.details["hf_repo_id"] == "me/insurafraud-model"
    state["down"] = False
    assert registry.get().source.startswith("hf:me/insurafraud-model/model_bundle.joblib")


def test_unusable_best_model_falls_back_to_second(trained, monkeypatch):
    """Un modèle qui se charge mais ne sait pas prédire est écarté au profit du 2e meilleur."""
    import joblib
    from sklearn.pipeline import Pipeline
    from sklearn.preprocessing import StandardScaler
    from app.core.config import Settings
    from app.model.model_loader import ModelRegistry
    tmp, csv_path = trained
    out = tmp / "art4"
    train(str(csv_path), str(out))
    good = joblib.load(out / "model_bundle.joblib")
    good["pipeline"] = Pipeline([("scaler", StandardScaler())])          # non entraîné -> predict_proba impossible
    joblib.dump(good, out / "model_bundle.joblib")
    monkeypatch.setattr("huggingface_hub.hf_hub_download", lambda repo_id, filename, **kw: str(out / filename))
    settings = Settings(_env_file=None, hf_repo_id="me/insurafraud-model", model_local_path=None)
    assert ModelRegistry(settings).load().source.endswith("model_bundle_second.joblib@main")


def test_ready_explains_why_model_is_missing(monkeypatch):
    """Sans modèle, /ready renvoie 503 avec le motif exact (au lieu d'un simple « non chargé »)."""
    from app.core.config import Settings
    import app.core.config as cfg
    settings = Settings(_env_file=None, hf_repo_id=None, model_local_path=None)
    monkeypatch.setattr(cfg, "get_settings", lambda: settings)
    monkeypatch.setattr("app.events.event.get_settings", lambda: settings)
    monkeypatch.setattr("app.main.get_settings", lambda: settings)
    from app.main import create_app
    with TestClient(create_app()) as c:
        r = c.get("/ready")
    assert r.status_code == 503
    assert "HF_REPO_ID" in r.json()["error"]["details"]["reason"]
