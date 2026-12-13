# InsuraFraud

API FastAPI de détection des risques dans l'assurance (backend de l'interface InsuraDetect).
PDF d'expertise → variables (Cohere) → validation → prédiction du risque → explicabilité (SHAP/LIME) → rapport PDF.

* [ ] Parcours utilisateur

1. [ ] L'utilisateur téléverse le rapport PDF → **`POST /api/v1/analyze`** : extraction, validation, prédiction, SHAP et LIME s'enchaînent en arrière-plan ; la réponse contient `extraction`, `prediction` (type de risque, probabilités, variables) et `explanation`.
2. [ ] Il demande le rapport → **`POST /api/v1/report`** avec `{"variables": <prediction.variables>}` → PDF d'aide à la décision.

Les endpoints `/extract`, `/predict`, `/predict/variables`, `/explain` restent disponibles (étapes séparées, documentation, intégrations).

## Flux d'un PDF

`extractor_var_report` (texte → nettoyage → Cohere → règle « moitié + 1 ») → `schemas` (validation) →
`data_transformer` (traitement par type) → `preprocessor` (pipeline sklearn, dans le modèle) →
`model_loader` / `predictor` (classe + probabilités + règles métier) → `output` → `explain` → `report_generator`.

## Structure

```
app/
  main.py                      assemble l'application (CORS, middleware, erreurs, routes)
  core/    config.py features.py exceptions.py container.py
  schemas/ schemas.py          contrat d'entrée/sortie + règle de validité
  extractor/ extractor_var_report.py
  processing/ data_transformer.py preprocessor.py
  model/   model_loader.py predictor.py
  output/  output.py
  explain/ explain.py
  report/  report_generator.py
  events/  event.py            événements métier + démarrage/arrêt
  monitor/ metrics.py logging_config.py middleware.py
  router/  router.py
scripts/train.py               entraînement + publication sur Hugging Face
tests/                         tests de bout en bout (Cohere simulé)
```

## Démarrage

```bash
pip install -r requirements.txt
cp .env.example .env                       # renseigner COHERE_API_KEY et le modèle
# renseigner HF_TOKEN et HF_REPO_ID dans .env (jamais dans le code), puis :
python -m scripts.train --data out/labels.csv       # entraîne 4 modèles, garde les 2 meilleurs, les envoie sur Hugging Face
python -m scripts.train --data out/labels.csv --no-upload   # entraînement local seulement
python -m uvicorn app.main:app --reload    # ou : python run.py  (toujours depuis la racine du projet)
#                                            docs : http://localhost:8000/docs
pytest
```

## Endpoints (`/api/v1`)

| Méthode | Route                                 | Rôle                                                                        |
| -------- | ------------------------------------- | ---------------------------------------------------------------------------- |
| POST     | **`/analyze`**                | **PDF → extraction + prédiction + explication (endpoint principal)** |
| POST     | `/analyze/variables`                | JSON → prédiction + explication                                            |
| POST     | `/extract`                          | PDF → JSON des variables (+ contrôle « bon rapport »)                    |
| POST     | `/predict`                          | PDF → extraction → prédiction                                             |
| POST     | `/predict/variables`                | JSON de variables → prédiction                                             |
| POST     | `/explain`                          | JSON → SHAP et/ou LIME (`method`, `top_k`)                              |
| POST     | `/report`                           | JSON → rapport PDF d'aide à la décision                                   |
| GET      | `/health`, `/ready`, `/metrics` | liveness, readiness (modèle), Prometheus                                    |

Règle de validité : 15 variables → **8 minimum** (15 // 2 + 1) parmi les 13 lues dans le texte
(`mots` et `fichier` sont calculées par le code et ne comptent pas). Sinon : HTTP 422, code `invalid_report`.
Erreurs : `{"error": {"code", "message", "details", "request_id"}}`.

## Observabilité

Métriques (préfixe `insurafraud_`) :

- **Analyse complète** : `analysis_duration_seconds`, `analyses_total{status=success|invalid_report|error}`
- **Latence/HTTP** : `http_request_duration_seconds{method,endpoint}`, `http_requests_total{method,endpoint,status}`, `http_requests_in_progress`, `api_errors_total{code}`
- **Extraction** : `extraction_duration_seconds`, `extractions_total{status=success|invalid_report|error}`, `extraction_variables_found`, `cohere_request_duration_seconds`, `cohere_requests_total{status}`
- **Prédiction** : `prediction_duration_seconds`, `predictions_total{risk_level,categorie}`, `prediction_confidence`, `manual_review_total{reason}`
- **Explicabilité/rapport** : `explanation_duration_seconds{method}`, `explanations_total{method,status}`, `report_generation_duration_seconds`, `reports_total{status}`
- **Modèle** : `model_loaded`, `model_info{name,source}`, `model_load_duration_seconds`

Requêtes PromQL pour Grafana :

```promql
histogram_quantile(0.95, sum by (le, endpoint) (rate(insurafraud_http_request_duration_seconds_bucket[5m])))   # latence p95
sum(rate(insurafraud_http_requests_total{status=~"5.."}[5m])) / sum(rate(insurafraud_http_requests_total[5m])) # taux d'erreur
sum by (risk_level) (increase(insurafraud_predictions_total[1h]))                                              # répartition des risques
sum(rate(insurafraud_manual_review_total[1h])) / sum(rate(insurafraud_predictions_total[1h]))                  # taux de revue manuelle
sum(increase(insurafraud_extractions_total{status="invalid_report"}[1h])) / sum(increase(insurafraud_extractions_total[1h]))  # PDF rejetés
histogram_quantile(0.5, rate(insurafraud_prediction_confidence_bucket[1h]))                                    # dérive de confiance
```

Alertes suggérées : `insurafraud_model_loaded == 0`, p95 d'extraction > 20 s, taux 5xx > 2 %, hausse brutale de `invalid_report`.

Logs JSON sur stdout (collectés par Fluent Bit/Fluentd → Elasticsearch → Kibana). Clés :
`@timestamp, level, service, env, version, logger, event, message, request_id, method, endpoint, path, status_code, duration_ms, client_ip, dossier_id, risk_level, confidence, probabilities, variables_found, pages, file_name, size_kb, model, source, reasons, error_code, error.type, error.message, error.stack_trace`.
Événements (`event`) : `app_started, model_loaded, model_load_failed, pdf_received, extraction_succeeded, invalid_report, extraction_failed, prediction_done, manual_review_required, explanation_done, report_generated, http_request, api_error, unhandled_exception`.
`X-Request-ID` est renvoyé dans chaque réponse et repris dans les logs.

## Si « le modèle n'est pas chargé »

1. Lancer `python -m scripts.check_model` : il teste `.env`, le dépôt Hugging Face, les fichiers, le chargement et une prédiction, et dit quoi corriger.
2. `GET /ready` renvoie 503 avec le motif exact (`error.details.reason`). L'API réessaie seule de charger le modèle à chaque requête (au plus toutes les 15 s).
3. Causes fréquentes : `.env` absent ou `HF_REPO_ID` non modifié ; dépôt privé sans `HF_TOKEN` ; noms de fichiers différents de `HF_FILENAME` / `HF_FALLBACK_FILENAME` ; versions de scikit-learn / xgboost / lightgbm différentes entre l'entraînement et l'API.

## Points d'attention

- **Modèles sur Hugging Face** : `model_bundle.joblib` (meilleur F1 macro) et `model_bundle_second.joblib` (2e). L'API charge le premier ; s'il échoue, elle charge le second (voir `model_loader.py`). `MODEL_LOCAL_PATH` permet de forcer un fichier local en développement.
- **Pickle** : le modèle joblib exécute du code au chargement. Dépôt Hugging Face privé, `HF_REVISION` fixé sur un commit.
- **Variables du modèle** : `id`, `fichier`, `score`, `label` sont exclues des variables explicatives (fuite de la cible).
  `risque_fraude` est conservée mais très corrélée au verdict : à retirer de `NUMERIC/CATEGORICAL_FEATURES` si vous voulez une prédiction indépendante de l'avis de l'expert.
- **LIME** requiert la clé `background` dans le modèle (ajoutée par `scripts/train.py`).
- **Authentification** : non incluse ; à placer devant l'API (passerelle ou dépendance FastAPI) avant mise en production.
- **Jeton Hugging Face** : uniquement via `HF_TOKEN` (variable d'environnement ou `.env`). Un jeton collé dans du code ou une conversation doit être révoqué.
- **Plusieurs workers** : utilisez un worker par conteneur, ou configurez `PROMETHEUS_MULTIPROC_DIR`.
