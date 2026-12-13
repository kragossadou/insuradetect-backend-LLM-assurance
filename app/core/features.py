"""Contrat des variables InsuraFraud : source unique de vérité.

Toutes les listes de variables (extraction, validation, modèle) sont définies ici.
"""
import unicodedata


def fold(value) -> str:
    """Minuscules, sans accents, espaces normalisés (« Déposée » -> « deposee »)."""
    text = unicodedata.normalize("NFKD", str(value))
    text = "".join(c for c in text if not unicodedata.combining(c))
    return " ".join(text.lower().split())


def canonical(value, allowed: list[str]) -> str | None:
    """Retourne la valeur autorisée correspondant à `value` (insensible aux accents/casse)."""
    target = fold(value)
    return next((item for item in allowed if fold(item) == target), None)


# --- Variables du rapport (contrat avec l'extracteur) -------------------------
CORE_VARIABLES = [
    "id", "categorie", "sous_type", "region", "date_sinistre", "montant_declare",
    "qualite_preuves", "plainte", "nb_anomalies", "score", "label",
    "risque_fraude", "incertitude", "mots", "fichier",
]
# Calculées par le code (présentes dans n'importe quel PDF) : exclues du test de validité.
DERIVED_VARIABLES = ["mots", "fichier"]
CONTENT_VARIABLES = [v for v in CORE_VARIABLES if v not in DERIVED_VARIABLES]
# Règle : au moins la moitié + 1 des variables (15 // 2 + 1 = 8).
MIN_VARIABLES_REQUIRED = len(CORE_VARIABLES) // 2 + 1

# --- Valeurs autorisées -------------------------------------------------------
CATEGORIES = ["Accident", "Vol", "Vandalisme", "Incendie", "Dégâts des eaux", "Catastrophe naturelle"]
EVIDENCE_QUALITY = ["solide", "partielle", "faible"]
COMPLAINT = ["déposée", "non déposée", "non applicable"]
LEVELS = ["faible", "moyen", "élevé"]
PIECES = ["plainte", "photos", "devis", "factures", "temoignages", "rapports_techniques"]

# --- Cible et niveaux de risque -----------------------------------------------
TARGET = "label"
RISK_LABELS = ["FAIBLE", "MODERE", "ELEVE"]
RISK_DISPLAY = {"FAIBLE": "Risque faible", "MODERE": "Risque modéré", "ELEVE": "Risque élevé"}
RISK_COLORS = {"FAIBLE": "#2e9e4f", "MODERE": "#f08a1c", "ELEVE": "#d62d2d"}


def normalize_risk_label(value) -> str:
    label = fold(value).upper()
    if label not in RISK_LABELS:
        raise ValueError(f"Type de risque inconnu : {value!r}")
    return label


# --- Variables du modèle ------------------------------------------------------
NUMERIC_FEATURES = ["montant_declare", "nb_anomalies", "mots"]
CATEGORICAL_FEATURES = ["categorie", "region", "qualite_preuves", "plainte", "risque_fraude", "incertitude"]
DATE_FEATURES = ["date_sinistre"]
TEXT_FEATURES = ["sous_type"]            # texte libre court -> TF-IDF
MULTILABEL_FEATURES = ["pieces_jointes"]  # liste de pièces -> binarisation
# Exclues : identifiants et variables dérivées de la cible (fuite de données).
EXCLUDED_FEATURES = ["id", "fichier", "score", "label"]
MODEL_FEATURES = (NUMERIC_FEATURES + CATEGORICAL_FEATURES + DATE_FEATURES
                  + TEXT_FEATURES + MULTILABEL_FEATURES)
