"""
Classification du type_risque des déclarations de sinistres.

Entrée attendue : JSON sous la forme
[
  {"fichier_source": "...", "variables": {"identifiant": "...", ...}}
]

Le script :
1. charge et valide les données ;
2. sépare la cible (type_risque) des variables explicatives ;
3. construit le preprocessing avec Pipeline et ColumnTransformer ;
4. entraîne Logistic Regression, Random Forest, XGBoost et LightGBM ;
5. évalue chaque modèle sur un jeu de test indépendant ;
6. sauvegarde les pipelines, les métriques, les matrices de confusion
   et les prédictions.

Installation :
    pip install pandas numpy scikit-learn scipy joblib matplotlib
    pip install xgboost lightgbm

Exécution :
    python assurance_risque.py --data assurance_variable.json

Prédiction sur un nouveau fichier JSON :
    python assurance_risque.py --predict nouveau_sinistre.json --model-dir artifacts

IMPORTANT :
- La cible est `type_risque` (faible / modéré / élevé).
- `identifiant` est exclu des variables explicatives.
- Les deux dates sont transformées en caractéristiques calendaires.
- `pieces_jointes` est traitée comme une variable multi-étiquette.
- Le préprocesseur est ajusté uniquement sur les données d'entraînement
  afin d'éviter la fuite de données.
"""

from __future__ import annotations

import argparse
import json
import logging
import warnings
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd

from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.compose import ColumnTransformer
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    log_loss,
    precision_score,
    recall_score,
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import LabelEncoder, OneHotEncoder, StandardScaler

try:
    from sklearn.metrics import roc_auc_score
except ImportError:
    roc_auc_score = None

try:
    import matplotlib.pyplot as plt
except ImportError:
    plt = None

try:
    from xgboost import XGBClassifier
except ImportError:
    XGBClassifier = None

try:
    from lightgbm import LGBMClassifier
except ImportError:
    LGBMClassifier = None


# ---------------------------------------------------------------------
# Configuration des variables
# ---------------------------------------------------------------------

TARGET = "type_risque"

NUMERIC_FEATURES = [
    "nombre_jour_apres_sinistre",
    "montant_estime",
]

CATEGORICAL_FEATURES = [
    "categorie_declaree",
    "region",
    "canal_declaration",
    "declaration_realisee_par_suscripteur",
]

TEXT_FEATURE = "description_sinistre"
DATE_FEATURES = ["date_dincident", "date_declaration"]
MULTILABEL_FEATURE = "pieces_jointes"

# L'identifiant n'est pas une information métier généralisable.
EXCLUDED_FEATURES = ["identifiant", TARGET, "fichier_source"]


# ---------------------------------------------------------------------
# Transformateurs personnalisés compatibles scikit-learn
# ---------------------------------------------------------------------

class DateFeatureExtractor(BaseEstimator, TransformerMixin):
    """Convertit une ou plusieurs colonnes date en variables calendaires."""

    def __init__(self, date_columns=None):
        self.date_columns = date_columns or DATE_FEATURES

    def fit(self, X, y=None):
        return self

    def transform(self, X):
        frame = pd.DataFrame(X).copy()
        output = []

        for col in frame.columns:
            dates = pd.to_datetime(frame[col], errors="coerce")
            output.extend([
                dates.dt.year.to_numpy(),
                dates.dt.month.to_numpy(),
                dates.dt.day.to_numpy(),
                dates.dt.dayofweek.to_numpy(),
                dates.dt.dayofyear.to_numpy(),
            ])

        if not output:
            return np.empty((len(frame), 0))

        return np.column_stack(output).astype(float)


class MultiLabelBinarizerTransformer(BaseEstimator, TransformerMixin):
    """Encode une colonne contenant des listes, ex. ['police', 'témoin']."""

    def fit(self, X, y=None):
        from sklearn.preprocessing import MultiLabelBinarizer

        values = self._to_lists(X)
        self.encoder_ = MultiLabelBinarizer()
        self.encoder_.fit(values)
        return self

    @staticmethod
    def _to_lists(X):
        frame = pd.DataFrame(X)
        result = []

        for value in frame.iloc[:, 0].tolist():
            if value is None or (isinstance(value, float) and np.isnan(value)):
                result.append([])
            elif isinstance(value, (list, tuple, set)):
                result.append([str(item) for item in value if item is not None])
            elif isinstance(value, str) and value.strip():
                # Tolère aussi une valeur sérialisée sous forme de texte.
                try:
                    parsed = json.loads(value)
                    if isinstance(parsed, list):
                        result.append([str(item) for item in parsed])
                    else:
                        result.append([value])
                except (json.JSONDecodeError, TypeError):
                    result.append([value])
            else:
                result.append([])

        return result

    def transform(self, X):
        return self.encoder_.transform(self._to_lists(X))


# ---------------------------------------------------------------------
# Chargement et préparation structurelle des données
# ---------------------------------------------------------------------

def load_json_dataset(path: str | Path) -> pd.DataFrame:
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"Fichier introuvable : {path}")

    with path.open("r", encoding="utf-8") as file:
        raw = json.load(file)

    if not isinstance(raw, list):
        raise ValueError("Le JSON doit contenir une liste d'enregistrements.")

    records = []
    for index, item in enumerate(raw):
        if not isinstance(item, dict):
            warnings.warn(f"Enregistrement {index} ignoré : format invalide.")
            continue

        # Format du fichier fourni : les variables sont imbriquées dans
        # la clé 'variables'. Le second cas facilite les prédictions futures.
        variables = item.get("variables", item)
        if isinstance(variables, dict):
            record = variables.copy()
            if "fichier_source" in item:
                record["fichier_source"] = item["fichier_source"]
            records.append(record)

    df = pd.DataFrame(records)
    if df.empty:
        raise ValueError("Aucun enregistrement exploitable dans le JSON.")

    return df


def prepare_features(df: pd.DataFrame, training: bool = True):
    """Vérifie les colonnes et retourne X, y (si disponible)."""
    frame = df.copy()

    if training and TARGET not in frame.columns:
        raise ValueError(
            f"La colonne cible '{TARGET}' est absente du fichier."
        )

    required = (
        NUMERIC_FEATURES
        + CATEGORICAL_FEATURES
        + [TEXT_FEATURE]
        + DATE_FEATURES
        + [MULTILABEL_FEATURE]
    )

    # Pour autoriser les nouveaux dossiers avec champs manquants.
    for col in required:
        if col not in frame.columns:
            frame[col] = np.nan

    y = None
    if training:
        frame = frame.loc[frame[TARGET].notna()].copy()
        y = frame[TARGET].astype(str).str.strip()
        if y.nunique() < 2:
            raise ValueError("Il faut au moins deux classes dans type_risque.")

    X = frame.drop(
        columns=[c for c in EXCLUDED_FEATURES if c in frame.columns],
        errors="ignore",
    )

    # Conversion robuste des champs numériques.
    for col in NUMERIC_FEATURES:
        X[col] = pd.to_numeric(X[col], errors="coerce")

    # Les dates sont laissées en texte ici puis transformées dans le pipeline.
    for col in DATE_FEATURES:
        X[col] = X[col].astype("string")

    # Le TF-IDF attend une chaîne par ligne.
    X[TEXT_FEATURE] = X[TEXT_FEATURE].fillna("").astype(str)

    # Les variables catégorielles sont converties en chaînes nullable.
    for col in CATEGORICAL_FEATURES:
        X[col] = X[col].where(X[col].notna(), np.nan)
        X[col] = X[col].map(
            lambda value: str(value) if pd.notna(value) else np.nan
        )

    return X, y


# ---------------------------------------------------------------------
# Construction du préprocesseur et des modèles
# ---------------------------------------------------------------------

def make_one_hot_encoder():
    """Compatibilité entre versions récentes et anciennes de scikit-learn."""
    try:
        return OneHotEncoder(handle_unknown="ignore", sparse_output=True)
    except TypeError:
        return OneHotEncoder(handle_unknown="ignore", sparse=True)


def build_preprocessor() -> ColumnTransformer:
    numeric_pipeline = Pipeline(steps=[
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
    ])

    categorical_pipeline = Pipeline(steps=[
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("onehot", make_one_hot_encoder()),
    ])

    date_pipeline = Pipeline(steps=[
        ("extract_dates", DateFeatureExtractor()),
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
    ])

    multilabel_pipeline = Pipeline(steps=[
        ("binarizer", MultiLabelBinarizerTransformer()),
    ])

    # TF-IDF est appliqué directement à la colonne textuelle.
    return ColumnTransformer(
        transformers=[
            ("numeric", numeric_pipeline, NUMERIC_FEATURES),
            ("categorical", categorical_pipeline, CATEGORICAL_FEATURES),
            ("dates", date_pipeline, DATE_FEATURES),
            ("text", TfidfVectorizer(
                lowercase=True,
                strip_accents="unicode",
                ngram_range=(1, 2),
                min_df=1,
                max_features=3000,
                sublinear_tf=True,
            ), TEXT_FEATURE),
            ("attachments", multilabel_pipeline, [MULTILABEL_FEATURE]),
        ],
        remainder="drop",
        sparse_threshold=0.3,
        verbose_feature_names_out=False,
    )


def build_models(number_of_classes: int) -> dict[str, Any]:
    models = {
        "LogisticRegression": LogisticRegression(
            max_iter=3000,
            class_weight="balanced",
            solver="lbfgs",
            random_state=42,
        ),
        "RandomForest": __import__("sklearn.ensemble", fromlist=["RandomForestClassifier"])
            .RandomForestClassifier(
                n_estimators=400,
                max_depth=None,
                min_samples_split=2,
                min_samples_leaf=1,
                class_weight="balanced",
                random_state=42,
                n_jobs=-1,
            ),
    }

    if XGBClassifier is not None:
        models["XGBoost"] = XGBClassifier(
            n_estimators=300,
            max_depth=4,
            learning_rate=0.05,
            subsample=0.9,
            colsample_bytree=0.9,
            objective="multi:softprob",
            num_class=number_of_classes,
            eval_metric="mlogloss",
            tree_method="hist",
            random_state=42,
            n_jobs=-1,
        )
    else:
        warnings.warn(
            "XGBoost non installé : modèle ignoré. "
            "Installez-le avec `pip install xgboost`."
        )

    if LGBMClassifier is not None:
        models["LightGBM"] = LGBMClassifier(
            objective="multiclass",
            n_estimators=300,
            learning_rate=0.05,
            num_leaves=15,
            class_weight="balanced",
            random_state=42,
            verbosity=-1,
            n_jobs=-1,
        )
    else:
        warnings.warn(
            "LightGBM non installé : modèle ignoré. "
            "Installez-le avec `pip install lightgbm`."
        )

    return models


# ---------------------------------------------------------------------
# Évaluation
# ---------------------------------------------------------------------

def evaluate_model(name, pipeline, X_test, y_test, label_encoder, output_dir):
    y_pred_encoded = pipeline.predict(X_test)
    y_pred = label_encoder.inverse_transform(
        np.asarray(y_pred_encoded, dtype=int)
    )
    y_true = label_encoder.inverse_transform(
        np.asarray(y_test, dtype=int)
    )

    labels = label_encoder.classes_
    cm = confusion_matrix(y_true, y_pred, labels=labels)

    metrics = {
        "model": name,
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "balanced_accuracy": float(balanced_accuracy_score(y_true, y_pred)),
        "precision_macro": float(
            precision_score(y_true, y_pred, average="macro", zero_division=0)
        ),
        "recall_macro": float(
            recall_score(y_true, y_pred, average="macro", zero_division=0)
        ),
        "f1_macro": float(
            f1_score(y_true, y_pred, average="macro", zero_division=0)
        ),
        "precision_weighted": float(
            precision_score(y_true, y_pred, average="weighted", zero_division=0)
        ),
        "recall_weighted": float(
            recall_score(y_true, y_pred, average="weighted", zero_division=0)
        ),
        "f1_weighted": float(
            f1_score(y_true, y_pred, average="weighted", zero_division=0)
        ),
    }

    if hasattr(pipeline, "predict_proba"):
        probabilities = pipeline.predict_proba(X_test)
        try:
            metrics["log_loss"] = float(
                log_loss(y_test, probabilities, labels=np.arange(len(labels)))
            )
        except ValueError:
            pass

        if roc_auc_score is not None and len(labels) > 2:
            try:
                metrics["roc_auc_ovr_macro"] = float(
                    roc_auc_score(
                        y_test,
                        probabilities,
                        multi_class="ovr",
                        average="macro",
                        labels=np.arange(len(labels)),
                    )
                )
            except ValueError:
                metrics["roc_auc_ovr_macro"] = None

    report = classification_report(
        y_true,
        y_pred,
        labels=labels,
        output_dict=True,
        zero_division=0,
    )

    safe_name = name.lower().replace(" ", "_")
    pd.DataFrame(
        cm,
        index=[f"réel_{label}" for label in labels],
        columns=[f"prédit_{label}" for label in labels],
    ).to_csv(output_dir / f"confusion_matrix_{safe_name}.csv", encoding="utf-8-sig")

    with (output_dir / f"classification_report_{safe_name}.json").open(
        "w", encoding="utf-8"
    ) as file:
        json.dump(report, file, ensure_ascii=False, indent=2)

    if plt is not None:
        fig, ax = plt.subplots(figsize=(6, 5))
        image = ax.imshow(cm, interpolation="nearest")
        ax.figure.colorbar(image, ax=ax)
        ax.set(
            xticks=np.arange(len(labels)),
            yticks=np.arange(len(labels)),
            xticklabels=labels,
            yticklabels=labels,
            xlabel="Classe prédite",
            ylabel="Classe réelle",
            title=f"Matrice de confusion — {name}",
        )
        plt.setp(ax.get_xticklabels(), rotation=30, ha="right")
        threshold = cm.max() / 2 if cm.size else 0
        for i in range(cm.shape[0]):
            for j in range(cm.shape[1]):
                ax.text(
                    j, i, str(cm[i, j]),
                    ha="center", va="center",
                    color="white" if cm[i, j] > threshold else "black",
                )
        fig.tight_layout()
        fig.savefig(output_dir / f"confusion_matrix_{safe_name}.png", dpi=150)
        plt.close(fig)

    return metrics, y_true, y_pred


# ---------------------------------------------------------------------
# Entraînement
# ---------------------------------------------------------------------

def train(data_path: str, output_dir: str, test_size: float = 0.20):
    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)

    df = load_json_dataset(data_path)
    X, y = prepare_features(df, training=True)

    print("\n========== APERÇU DES DONNÉES ==========")
    print(f"Nombre de dossiers : {len(df)}")
    print(f"Nombre de variables explicatives brutes : {X.shape[1]}")
    print("Répartition de la cible :")
    print(y.value_counts().to_string())

    label_encoder = LabelEncoder()
    y_encoded = label_encoder.fit_transform(y)

    class_counts = pd.Series(y_encoded).value_counts()
    if class_counts.min() < 2:
        raise ValueError(
            "Une classe contient moins de deux observations. "
            "Une séparation stratifiée train/test n'est pas possible."
        )

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y_encoded,
        test_size=test_size,
        random_state=42,
        stratify=y_encoded,
    )

    print(f"\nTrain : {len(X_train)} lignes | Test : {len(X_test)} lignes")
    print("Classes :", list(label_encoder.classes_))

    results = []
    predictions = pd.DataFrame({
        "index_source": X_test.index,
        "classe_reelle": label_encoder.inverse_transform(y_test),
    })

    for model_name, estimator in build_models(len(label_encoder.classes_)).items():
        print(f"\n========== ENTRAÎNEMENT : {model_name} ==========")

        pipeline = Pipeline(steps=[
            ("preprocessor", build_preprocessor()),
            ("classifier", estimator),
        ])

        try:
            pipeline.fit(X_train, y_train)
            metrics, y_true, y_pred = evaluate_model(
                model_name,
                pipeline,
                X_test,
                y_test,
                label_encoder,
                output,
            )

            joblib.dump(
                {
                    "pipeline": pipeline,
                    "label_encoder": label_encoder,
                    "target": TARGET,
                    "features": list(X.columns),
                },
                output / f"{model_name.lower()}_pipeline.joblib",
            )

            predictions[f"prediction_{model_name}"] = y_pred
            results.append(metrics)

            print(classification_report(
                y_true, y_pred, zero_division=0
            ))
            print("Matrice de confusion :")
            print(confusion_matrix(
                y_true, y_pred, labels=label_encoder.classes_
            ))
            print(
                f"Accuracy={metrics['accuracy']:.3f} | "
                f"Recall macro={metrics['recall_macro']:.3f} | "
                f"F1 macro={metrics['f1_macro']:.3f}"
            )

        except Exception as exc:
            logging.exception("Échec du modèle %s", model_name)
            print(f"ERREUR pour {model_name} : {exc}")

    if not results:
        raise RuntimeError("Aucun modèle n'a pu être entraîné.")

    results_df = pd.DataFrame(results).sort_values(
        by="f1_macro", ascending=False
    )
    results_df.to_csv(
        output / "comparaison_modeles.csv",
        index=False,
        encoding="utf-8-sig",
    )
    predictions.to_csv(
        output / "predictions_test.csv",
        index=False,
        encoding="utf-8-sig",
    )

    with (output / "metriques.json").open("w", encoding="utf-8") as file:
        json.dump(results, file, ensure_ascii=False, indent=2)

    joblib.dump(label_encoder, output / "label_encoder.joblib")

    print("\n========== COMPARAISON DES MODÈLES ==========")
    print(results_df.to_string(index=False))
    print(f"\nFichiers générés dans : {output.resolve()}")
    print("Modèle recommandé selon le F1 macro :",
          results_df.iloc[0]["model"])

    return results_df


# ---------------------------------------------------------------------
# Prédiction sur de nouveaux dossiers
# ---------------------------------------------------------------------

def predict_new_data(
    input_path: str,
    model_path: str,
    output_path: str = "predictions_nouvelles_donnees.csv",
):
    bundle = joblib.load(model_path)
    pipeline = bundle["pipeline"]
    label_encoder = bundle["label_encoder"]

    new_df = load_json_dataset(input_path)
    X, _ = prepare_features(new_df, training=False)

    predictions_encoded = pipeline.predict(X)
    predictions = label_encoder.inverse_transform(
        np.asarray(predictions_encoded, dtype=int)
    )

    result = new_df.copy()
    result["prediction_type_risque"] = predictions

    if hasattr(pipeline, "predict_proba"):
        probabilities = pipeline.predict_proba(X)
        for index, class_name in enumerate(label_encoder.classes_):
            result[f"probabilite_{class_name}"] = probabilities[:, index]

    result.to_csv(output_path, index=False, encoding="utf-8-sig")
    print(result[[
        col for col in ["identifiant", "prediction_type_risque"]
        if col in result.columns
    ]].to_string(index=False))
    print(f"\nPrédictions enregistrées dans : {Path(output_path).resolve()}")
    return result


def main():
    parser = argparse.ArgumentParser(
        description="Entraînement et prédiction du type de risque assurance."
    )
    parser.add_argument(
        "--data",
        default="assurance_variable.json",
        help="JSON d'entraînement (format fourni).",
    )
    parser.add_argument(
        "--output-dir",
        default="artifacts",
        help="Répertoire de sortie des modèles et métriques.",
    )
    parser.add_argument(
        "--test-size",
        type=float,
        default=0.20,
        help="Proportion du jeu de test (défaut : 0.20).",
    )
    parser.add_argument(
        "--predict",
        help="JSON contenant les nouveaux dossiers à prédire.",
    )
    parser.add_argument(
        "--model",
        default="artifacts/randomforest_pipeline.joblib",
        help="Pipeline joblib à utiliser avec --predict.",
    )
    parser.add_argument(
        "--prediction-output",
        default="predictions_nouvelles_donnees.csv",
        help="CSV de sortie des prédictions.",
    )

    args = parser.parse_args()

    if args.predict:
        predict_new_data(
            args.predict,
            args.model,
            args.prediction_output,
        )
    else:
        if not 0 < args.test_size < 1:
            parser.error("--test-size doit être compris entre 0 et 1.")
        train(args.data, args.output_dir, args.test_size)


if __name__ == "__main__":
    main()