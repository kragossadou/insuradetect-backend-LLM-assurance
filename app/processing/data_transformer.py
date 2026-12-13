"""Traitement des données brutes par TYPE de variable.

Rôle : transformer les variables (JSON validé ou DataFrame d'entraînement) en un
DataFrame propre, aux types homogènes. Le calcul statistique (imputation,
normalisation, encodage) est fait ensuite par preprocessor.py.
"""
import numpy as np
import pandas as pd

from app.core.features import (
    CATEGORICAL_FEATURES, DATE_FEATURES, MODEL_FEATURES, MULTILABEL_FEATURES,
    NUMERIC_FEATURES, PIECES, TEXT_FEATURES, fold,
)
from app.schemas.schemas import ReportVariables


class DataTransformer:
    def from_variables(self, variables: ReportVariables) -> pd.DataFrame:
        """Un dossier validé -> DataFrame d'une ligne prête pour le modèle."""
        return self.to_frame(pd.DataFrame([variables.model_dump(mode="python")]))

    def to_frame(self, raw: pd.DataFrame) -> pd.DataFrame:
        """Ensemble de dossiers bruts -> DataFrame (colonnes = MODEL_FEATURES)."""
        frame = pd.DataFrame(index=raw.index)
        for col in NUMERIC_FEATURES:
            frame[col] = self._numeric(self._column(raw, col))
        for col in CATEGORICAL_FEATURES:
            frame[col] = self._categorical(self._column(raw, col))
        for col in DATE_FEATURES:
            frame[col] = self._date(self._column(raw, col))
        for col in TEXT_FEATURES:
            frame[col] = self._text(self._column(raw, col))
        for col in MULTILABEL_FEATURES:
            frame[col] = self._multilabel(self._column(raw, col))
        return frame[MODEL_FEATURES]

    # -- utilitaires -----------------------------------------------------------
    @staticmethod
    def _column(raw: pd.DataFrame, col: str) -> pd.Series:
        if col in raw.columns:
            return raw[col]
        return pd.Series([None] * len(raw), index=raw.index, dtype=object)

    # -- numérique : conversion robuste, valeurs négatives -> manquantes ---------
    @staticmethod
    def _numeric(series: pd.Series) -> pd.Series:
        values = pd.to_numeric(series, errors="coerce").astype(float)
        return values.where(values >= 0)

    # -- catégoriel : minuscules sans accents, vide -> manquant ----------------
    @staticmethod
    def _categorical(series: pd.Series) -> pd.Series:
        def clean(value):
            if value is None or (isinstance(value, float) and np.isnan(value)) or str(value).strip() == "":
                return np.nan
            return fold(value)
        return series.map(clean).astype(object)

    # -- date : format ISO, valeur invalide -> manquante -----------------------
    @staticmethod
    def _date(series: pd.Series) -> pd.Series:
        dates = pd.to_datetime(series.astype(object).map(
            lambda v: str(v)[:10] if v is not None and not (isinstance(v, float) and np.isnan(v)) else None),
            errors="coerce", format="%Y-%m-%d")
        return dates.dt.strftime("%Y-%m-%d").astype(object).where(dates.notna(), np.nan)

    # -- texte : nettoyage léger, jamais de valeur manquante ------------------
    @staticmethod
    def _text(series: pd.Series) -> pd.Series:
        return series.map(lambda v: fold(v) if v is not None and not (isinstance(v, float) and np.isnan(v)) else "")

    # -- multi-étiquettes : liste normalisée et dédoublonnée -------------------
    @staticmethod
    def _multilabel(series: pd.Series) -> pd.Series:
        def to_list(value):
            if value is None or (isinstance(value, float) and np.isnan(value)):
                return []
            items = value.replace(";", ",").split(",") if isinstance(value, str) else list(value)
            cleaned = [fold(i).replace(" ", "_") for i in items if str(i).strip()]
            return [p for p in dict.fromkeys(cleaned) if p in PIECES]
        return series.map(to_list)
