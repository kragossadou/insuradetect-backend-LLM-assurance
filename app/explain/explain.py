"""Explicabilité d'UNE prédiction : SHAP (contributions exactes pour les arbres) et LIME."""
import time

import numpy as np
import pandas as pd
from scipy import sparse

from app.core.exceptions import ExplainabilityError
from app.core.features import CATEGORICAL_FEATURES
from app.model.model_loader import ModelRegistry
from app.monitor.metrics import EXPLANATION_LATENCY, EXPLANATIONS
from app.schemas.schemas import FeatureContribution

_TREE_MODULES = ("sklearn.ensemble", "sklearn.tree", "xgboost", "lightgbm")


def pretty_feature_name(name: str) -> str:
    """'categorical__categorie_vol' -> 'categorie = vol' (lisible pour un décideur)."""
    group, _, feat = name.partition("__")
    if group.startswith("text_"):
        return f"{group[5:]} : « {feat} »"
    if group.startswith("multilabel_"):
        return f"pièce jointe : {feat.removeprefix('piece_')}"
    for col in CATEGORICAL_FEATURES:
        if feat.startswith(col + "_"):
            return f"{col} = {feat[len(col) + 1:]}"
    return feat or name


def _to_dense(matrix) -> np.ndarray:
    return matrix.toarray() if sparse.issparse(matrix) else np.asarray(matrix)


def _class_values(values, class_idx: int) -> np.ndarray:
    """Normalise les formats de sortie de SHAP (liste par classe ou tableau 3D)."""
    if isinstance(values, list):
        return np.asarray(values[class_idx])[0].ravel()
    arr = np.asarray(values)
    if arr.ndim == 3:
        return arr[0, :, class_idx]
    return arr.reshape(-1) if arr.ndim == 1 else arr[0]


def _top(names, values, top_k) -> list[FeatureContribution]:
    order = np.argsort(-np.abs(values))
    items = []
    for i in order:
        if len(items) == top_k:
            break
        if abs(values[i]) < 1e-9:
            continue
        items.append(FeatureContribution(
            feature=pretty_feature_name(str(names[i])), contribution=round(float(values[i]), 4),
            direction="augmente" if values[i] > 0 else "diminue"))
    return items


class Explainer:
    def __init__(self, registry: ModelRegistry):
        self.registry = registry

    def explain(self, X: pd.DataFrame, label: str, method: str, top_k: int):
        """Retourne (shap, lime, warnings). `method` : shap | lime | both."""
        bundle = self.registry.get()
        pre, clf = bundle.pipeline[:-1], bundle.pipeline[-1]
        class_idx = bundle.classes.index(label)
        Xt = _to_dense(pre.transform(X))
        try:
            names = list(pre.get_feature_names_out())
        except Exception:
            names = [f"variable_{i}" for i in range(Xt.shape[1])]

        shap_out = lime_out = None
        warnings: list[str] = []
        if method in ("shap", "both"):
            shap_out = self._run("shap", lambda: self._shap(clf, Xt, names, class_idx, top_k, bundle, pre), warnings, method == "shap")
        if method in ("lime", "both"):
            lime_out = self._run("lime", lambda: self._lime(clf, Xt, names, class_idx, top_k, bundle, pre), warnings, method == "lime")
        return shap_out, lime_out, warnings

    @staticmethod
    def _run(name, fn, warnings, strict):
        start = time.perf_counter()
        try:
            result = fn()
            EXPLANATIONS.labels(method=name, status="success").inc()
            return result
        except Exception as exc:
            EXPLANATIONS.labels(method=name, status="error").inc()
            if strict:  # méthode demandée seule : on remonte l'erreur
                raise ExplainabilityError(f"{name.upper()} indisponible : {exc}") from exc
            warnings.append(f"{name.upper()} indisponible : {exc}")
            return None
        finally:
            EXPLANATION_LATENCY.labels(method=name).observe(time.perf_counter() - start)

    @staticmethod
    def _shap(clf, Xt, names, class_idx, top_k, bundle, pre):
        import shap
        if type(clf).__module__.startswith(_TREE_MODULES):
            values = shap.TreeExplainer(clf).shap_values(Xt, check_additivity=False)
        else:  # modèles linéaires et autres : référence = échantillon d'entraînement ou zéros
            ref = _to_dense(pre.transform(bundle.background)) if bundle.background is not None else np.zeros((1, Xt.shape[1]))
            if hasattr(clf, "coef_"):
                values = shap.LinearExplainer(clf, ref).shap_values(Xt)
            else:
                values = shap.KernelExplainer(clf.predict_proba, shap.sample(ref, 30)).shap_values(Xt)
        return _top(names, _class_values(values, class_idx), top_k)

    @staticmethod
    def _lime(clf, Xt, names, class_idx, top_k, bundle, pre):
        if bundle.background is None:
            raise ValueError("échantillon de référence absent du modèle (clé « background »)")
        from lime.lime_tabular import LimeTabularExplainer
        train = _to_dense(pre.transform(bundle.background))
        explainer = LimeTabularExplainer(train, feature_names=names, class_names=bundle.classes,
                                         mode="classification", discretize_continuous=False, random_state=42)
        explanation = explainer.explain_instance(Xt[0], clf.predict_proba, labels=(class_idx,),
                                                 num_features=top_k, num_samples=1000)
        weights = np.zeros(len(names))
        for idx, weight in explanation.as_map()[class_idx]:
            weights[idx] = weight
        return _top(names, weights, top_k)
