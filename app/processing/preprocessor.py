"""Prétraitement scikit-learn : imputation, normalisation robuste, encodage, vectorisation.

Les transformateurs personnalisés vivent ICI (module stable) afin que le modèle
sérialisé avec joblib puisse être rechargé par l'API.
"""
import warnings

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.compose import ColumnTransformer
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import MultiLabelBinarizer, OneHotEncoder, RobustScaler

from app.core.features import (
    CATEGORICAL_FEATURES, DATE_FEATURES, MULTILABEL_FEATURES, NUMERIC_FEATURES,
    PIECES, TEXT_FEATURES,
)


class DateFeatureExtractor(BaseEstimator, TransformerMixin):
    """Date ISO -> année, mois, jour, jour de semaine, jour de l'année."""
    PARTS = ("year", "month", "day", "dayofweek", "dayofyear")

    def fit(self, X, y=None):
        self.columns_ = list(pd.DataFrame(X).columns)
        return self

    def transform(self, X):
        frame = pd.DataFrame(X)
        columns = []
        for col in frame.columns:
            dates = pd.to_datetime(frame[col], errors="coerce", format="%Y-%m-%d")
            for part in self.PARTS:
                columns.append(getattr(dates.dt, part).to_numpy(dtype=float))
        return np.column_stack(columns) if columns else np.empty((len(frame), 0))

    def get_feature_names_out(self, input_features=None):
        return np.array([f"{c}_{p}" for c in self.columns_ for p in self.PARTS], dtype=object)


class MultiLabelBinarizerTransformer(BaseEstimator, TransformerMixin):
    """Colonne de listes (['photos', 'devis']) -> colonnes 0/1 aux classes fixes."""

    def __init__(self, classes=None):
        self.classes = classes

    def fit(self, X, y=None):
        self.encoder_ = MultiLabelBinarizer(classes=list(self.classes or PIECES))
        self.encoder_.fit([[]])
        return self

    @staticmethod
    def _to_lists(X):
        values = pd.DataFrame(X).iloc[:, 0].tolist()
        return [list(v) if isinstance(v, (list, tuple, set)) else [] for v in values]

    def transform(self, X):
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")  # classes inconnues ignorées
            return self.encoder_.transform(self._to_lists(X))

    def get_feature_names_out(self, input_features=None):
        return np.array([f"piece_{c}" for c in self.encoder_.classes_], dtype=object)


def build_preprocessor() -> ColumnTransformer:
    numeric = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", RobustScaler()),                    # robuste aux montants extrêmes
    ])
    categorical = Pipeline([
        ("imputer", SimpleImputer(strategy="constant", fill_value="inconnu")),
        ("onehot", OneHotEncoder(handle_unknown="ignore", sparse_output=True)),
    ])
    dates = Pipeline([
        ("extract", DateFeatureExtractor()),
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", RobustScaler()),
    ])
    transformers = [
        ("numeric", numeric, NUMERIC_FEATURES),
        ("categorical", categorical, CATEGORICAL_FEATURES),
        ("dates", dates, DATE_FEATURES),
    ]
    for col in TEXT_FEATURES:
        transformers.append((f"text_{col}", TfidfVectorizer(
            strip_accents="unicode", ngram_range=(1, 2), max_features=300, sublinear_tf=True), col))
    for col in MULTILABEL_FEATURES:
        transformers.append((f"multilabel_{col}", MultiLabelBinarizerTransformer(), [col]))
    return ColumnTransformer(transformers, remainder="drop", sparse_threshold=0.3,
                             verbose_feature_names_out=True)
