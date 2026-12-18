# InsuraFraud

**API de détection et d'analyse des risques de fraude dans l'assurance.**

`Production` · `v1.0.0` · `Python 3.12` · `FastAPI`

---

## Contexte et périmètre

InsuraFraud transforme un rapport d'expertise d'assurance (PDF) en une évaluation de risque explicable : niveau de risque (faible, modéré, élevé), probabilité par classe, facteurs d'influence (SHAP, LIME) et rapport PDF d'aide à la décision.

C'est un outil d'aide à la décision : tout dossier à risque élevé, ou dont le résultat est jugé fragile, est orienté vers une validation humaine.

| Dans le périmètre livré | Hors périmètre |
|---|---|
| API de serving (FastAPI) | Entraînement du modèle (réalisé à part) |
| Persistance PostgreSQL des analyses | InsuraDetect, interface de démonstration |
| Observabilité (Prometheus, Blackbox, Grafana, logs structurés) | |

## Architecture

![Architecture simplifiée d'InsuraFraud](docs/architecture.png)

Flux d'une analyse :

1. **Contrôle du fichier** : PDF uniquement (signature vérifiée), taille limitée.
2. **Extraction du texte** puis nettoyage.
3. **Extraction des variables par LLM** (Cohere), sortie JSON stricte.
4. **Validation** : au moins 8 des 13 variables de contenu doivent être présentes, sinon le document est rejeté comme n'étant pas un rapport d'expertise (HTTP 422).
5. **Prédiction** : probabilité par classe et règles métier.
6. **Explicabilité** : SHAP et LIME sur la prédiction.
7. **Persistance** : enregistrement PostgreSQL après l'envoi de la réponse (non bloquant).

## Capacités

- **Contrat de données strict** : 15 variables validées par Pydantic (catégorie, sous-type, région, date et montant du sinistre, qualité des preuves, plainte, anomalies, avis de l'expert, etc.), plus les pièces jointes.
- **Prédiction à trois niveaux** : `FAIBLE`, `MODERE`, `ELEVE`, avec la probabilité de chaque classe.
- **Règles métier configurables** : revue humaine si la confiance est inférieure à 60 %, si l'écart entre les deux niveaux les plus probables est inférieur à 15 points, et systématiquement pour le risque élevé.
- **Explicabilité** : SHAP (TreeExplainer pour les modèles à arbres, explainers linéaire ou noyau sinon) et LIME tabulaire.
- **Rapport PDF** d'aide à la décision : résultat, contributions SHAP/LIME, recommandations.
- **Résilience** : une panne de base de données ou d'explicabilité n'empêche jamais de renvoyer une prédiction.

## API

Documentation interactive : `/docs` (OpenAPI).

| Méthode | Route | Rôle |
|---|---|---|
| `POST` | `/api/v1/analyze` | **Endpoint principal** : PDF vers extraction, prédiction et explication |
| `POST` | `/api/v1/analyze/variables` | Idem à partir de variables JSON |
| `POST` | `/api/v1/report` | Rapport PDF d'aide à la décision |
| `POST` | `/api/v1/explain` | Explication SHAP et/ou LIME (`method`, `top_k`) |
| `GET` | `/api/v1/dashboard/summary` | Totaux par niveau de risque et dossiers à surveiller |
| `POST` | `/api/v1/extract`, `/predict`, `/predict/variables` | Étapes séparées (intégrations) |
| `GET` | `/health`, `/ready`, `/metrics` | Liveness, readiness (modèle, base, versions), métriques Prometheus |

Erreurs normalisées : `{"error": {"code", "message", "details", "request_id"}}`. Chaque réponse porte un en-tête `X-Request-ID`, repris dans les logs.

## Modèle et gouvernance

- **Hugging Face Hub** : dépôt privé hébergeant les deux meilleurs modèles de l'entraînement (classement par F1 macro) : `model_bundle.joblib` et `model_bundle_second.joblib`. Les versions des bibliothèques d'entraînement sont mémorisées avec le modèle (`requirements-model.txt`).
- **Chargement au démarrage** depuis le Hub (révision configurable) avec test de prédiction à blanc. Si le meilleur modèle est inutilisable, le second est chargé. En cas d'échec, l'API réessaie seule et `/ready` expose le motif exact.
- **Compatibilité** : le modèle sérialisé exige la version de scikit-learn utilisée à l'entraînement (épinglée dans `requirements.txt`).
- **Entraînement** (`scripts/train.py`) : scikit-learn, XGBoost, LightGBM et Random Forest, sur le jeu de données des dossiers étiquetés. Prétraitement : imputation médiane, normalisation robuste, encodage one-hot, TF-IDF, extraction de composantes de date, binarisation multi-étiquettes.
- Les colonnes `id`, `fichier`, `score` et `label` sont exclues des variables explicatives (fuite de la cible).

## Données et persistance

Chaque analyse est enregistrée dans la table PostgreSQL `predictions` : variables du rapport, probabilités, modèle utilisé, contributions SHAP/LIME, métadonnées d'extraction, empreinte du contenu (détection des doublons) et colonne `verified_label` réservée à la relecture humaine.

`scripts/export_training_data.py` produit un CSV au format d'entraînement. La cible exportée est la valeur relue (`verified_label`) ou, à défaut, le verdict de l'expert lu dans le rapport ; la prédiction du modèle n'est jamais utilisée comme cible. Les PDF ne sont pas conservés.

## Observabilité

| Composant | Contenu |
|---|---|
| **Prometheus** | Métriques `insurafraud_*` : trafic et latence HTTP, erreurs, prédictions par niveau, confiance, revue manuelle, extraction et LLM, SHAP/LIME, rapports, écritures en base, état du modèle |
| **Blackbox exporter** | Sondes `/health` et `/ready`, temps de réponse, validité du certificat HTTPS |
| **Grafana** | Tableau de bord provisionné (disponibilité, trafic, risques, extraction, explicabilité, base) |
| **Alertes** | 10 règles : API injoignable, modèle non chargé, taux de 5xx, analyse lente, erreurs LLM, échec de sauvegarde, certificat |
| **Logs** | JSON sur stdout, prêts pour EFK (`@timestamp`, `level`, `event`, `request_id`, `duration_ms`, `dossier_id`, `risk_level`, etc.) |

La configuration se trouve dans `monitoring/` (`monitoring/stack/` pour Prometheus, Blackbox et Grafana).

## Configuration

Toute la configuration passe par variables d'environnement (modèle fourni : `.env.example`).

| Variable | Rôle |
|---|---|
| `COHERE_API_KEY`, `COHERE_MODEL` | Extraction des variables par LLM |
| `HF_REPO_ID`, `HF_FILENAME`, `HF_FALLBACK_FILENAME`, `HF_REVISION`, `HF_TOKEN` | Modèle sur Hugging Face |
| `DATABASE_URL` | PostgreSQL (vide : sauvegarde désactivée) |
| `CORS_ORIGINS` | Origines autorisées (adresse exacte de l'interface cliente) |
| `CONFIDENCE_THRESHOLD`, `MARGIN_THRESHOLD`, `REVIEW_ALL_HIGH` | Règles métier |
| `MAX_UPLOAD_MB`, `LOG_LEVEL`, `ENV` | Exploitation |
| `MODEL_LOCAL_PATH` | Fichier modèle local (développement uniquement) |

## Exploitation

- **Santé** : `/health` (processus) et `/ready` (modèle chargé, état de la base, versions d'entraînement). Un modèle absent renvoie 503 avec `details.reason`.
- **Mise à jour du modèle** : entraînement hors production, publication sur le Hub, report des versions de `requirements-model.txt` dans `requirements.txt`, puis redéploiement avec reconstruction complète des dépendances.
- **Diagnostic** : `python -m scripts.check_model` contrôle la configuration, l'accès au dépôt, le chargement et une prédiction.
- **Mise à l'échelle** : un worker par instance (les métriques Prometheus sont locales au processus).

## Sécurité et limites connues

- **Pas d'authentification applicative** : l'API doit être placée derrière une passerelle, un WAF ou un contrôle d'accès avant toute exposition à des tiers. Le CORS est restreint aux origines configurées.
- **Données transmises au LLM** : le texte nettoyé du rapport est envoyé au fournisseur du LLM. Le cadre contractuel et réglementaire (dont RGPD) doit être validé ; aucune anonymisation n'est appliquée.
- **Modèle sérialisé (joblib/pickle)** : exécute du code au chargement. Dépôt privé, révision figée en production et jeton en lecture seule recommandés.
- **`/metrics`** est public et ne contient que des compteurs agrégés.
- **Variable `risque_fraude`** : avis de l'expert lu dans le rapport, fortement corrélé au verdict. À réévaluer si la prédiction doit être indépendante de cet avis.
- **Entrées** : PDF textuels uniquement (les scans sans texte sont rejetés), 10 Mo maximum par défaut.

## Stack

Python 3.12 · FastAPI · Pydantic v2 · scikit-learn 1.6 · XGBoost · LightGBM · SHAP · LIME · pypdf · ReportLab · SQLAlchemy 2 + psycopg 3 · PostgreSQL · Hugging Face Hub · Cohere · prometheus-client · Prometheus · Blackbox exporter · Grafana · Docker

## Structure du dépôt

```
app/
  main.py              assemblage de l'application
  core/                configuration, contrat de variables, erreurs, conteneur
  schemas/             validation des entrées et contrat de l'API
  extractor/           PDF, texte, variables (LLM), contrôle de validité
  processing/          traitement par type de variable, prétraitement scikit-learn
  model/               chargement du modèle, prédiction et règles métier
  explain/             SHAP et LIME
  report/              génération du rapport PDF
  output/              réponses normalisées
  db/                  modèle et accès PostgreSQL
  events/              événements métier, cycle de vie
  monitor/             métriques, logs structurés, middleware
  router/              endpoints
scripts/               entraînement, diagnostic, export des données
monitoring/            Prometheus, Blackbox, Grafana, alertes
tests/                 tests automatisés (pytest)
```
