"""PDF d'expertise -> texte -> nettoyage -> variables (Cohere) -> contrôle de validité.

Règle de validité : au moins (moitié + 1) des variables doivent être trouvées dans
le rapport (8 sur 15). Sinon : InvalidReportError « ce n'est pas le bon fichier ».
"""
import json
import re
import time
import unicodedata
from dataclasses import dataclass
from io import BytesIO

from pydantic import ValidationError
from pypdf import PdfReader

from app.core.exceptions import ExtractionError, InvalidFileError, InvalidReportError
from app.core.features import CATEGORIES, COMPLAINT, EVIDENCE_QUALITY, LEVELS, MIN_VARIABLES_REQUIRED, PIECES
from app.monitor.logging_config import get_logger
from app.monitor.metrics import (
    COHERE_LATENCY, COHERE_REQUESTS, EXTRACTION_LATENCY, EXTRACTION_VARIABLES, EXTRACTIONS,
)
from app.schemas.schemas import ReportVariables, ensure_valid_report

logger = get_logger("insurafraud.extractor")


@dataclass
class ExtractionResult:
    variables: ReportVariables
    found: int
    pages: int


# --- Étape 1 : PDF -> texte brut ------------------------------------------------
def extract_text(pdf_bytes: bytes) -> tuple[str, int]:
    try:
        reader = PdfReader(BytesIO(pdf_bytes))
        if reader.is_encrypted:
            raise InvalidFileError("Le PDF est protégé par mot de passe.")
        pages = [page.extract_text() or "" for page in reader.pages]
    except InvalidFileError:
        raise
    except Exception as exc:
        raise InvalidFileError(f"PDF illisible ou corrompu : {exc}") from exc
    text = "\n".join(pages)
    if len(text.strip()) < 50:
        raise InvalidReportError("Aucun texte exploitable dans ce PDF (document scanné ou vide ?). "
                                 "Ce n'est pas le bon fichier.", details={"variables_found": 0,
                                 "variables_required": MIN_VARIABLES_REQUIRED})
    return text, len(pages)


# --- Étape 2 : nettoyage ---------------------------------------------------------
def clean_text(text: str, max_chars: int = 30_000) -> str:
    text = unicodedata.normalize("NFKC", text).replace("\xa0", " ").replace("\u202f", " ")
    text = re.sub(r"[\x00-\x08\x0b-\x1f\x7f]", "", text)         # caractères de contrôle
    text = re.sub(r"(\w)-\n(\w)", r"\1\2", text)                    # mots coupés en fin de ligne
    lines = [re.sub(r"[ \t]+", " ", line).strip() for line in text.splitlines()]
    lines = [l for l in lines if l and not re.fullmatch(r"(page\s*)?\d+(\s*/\s*\d+)?", l, re.I)]
    return "\n".join(lines)[:max_chars]


# --- Étape 3 : variables via Cohere ---------------------------------------------
PROMPT = """Tu extrais des données d'un rapport d'expertise d'assurance. Réponds UNIQUEMENT par un objet JSON
avec exactement les clés ci-dessous. Si une information n'est pas explicitement présente dans le texte, mets null.
N'invente rien.

Clés :
- id : identifiant du dossier (ex. EXP-2024-00001)
- categorie : une valeur parmi {categories}
- sous_type : nature précise du sinistre, en quelques mots
- region : ville et région du lieu du sinistre
- date_sinistre : date du sinistre au format YYYY-MM-DD
- montant_declare : montant réclamé ou estimé, nombre en euros (sans symbole)
- qualite_preuves : {evidence} (qualité globale des justificatifs)
- plainte : {complaint}
- nb_anomalies : nombre entier d'anomalies / incohérences distinctes relevées par l'expert
- score : score de risque, entier de 0 à 100
- label : type de risque du verdict final : FAIBLE, MODERE ou ELEVE
- risque_fraude : {levels}
- incertitude : niveau d'incertitude, {levels}
- pieces_jointes : liste des pièces présentes parmi {pieces}

TEXTE DU RAPPORT :
\"\"\"
{text}
\"\"\""""


def _parse_json(content: str) -> dict:
    content = re.sub(r"^```(?:json)?|```$", "", content.strip(), flags=re.M).strip()
    start, end = content.find("{"), content.rfind("}")
    if start == -1 or end == -1:
        raise ValueError("pas d'objet JSON dans la réponse")
    data = json.loads(content[start:end + 1])
    if not isinstance(data, dict):
        raise ValueError("la réponse n'est pas un objet JSON")
    return data


def build_variables(raw: dict) -> ReportVariables:
    """Construit ReportVariables ; une valeur invalide devient null au lieu de tout rejeter."""
    data = dict(raw)
    for _ in range(len(data) + 1):
        try:
            return ReportVariables(**data)
        except ValidationError as exc:
            bad = {err["loc"][0] for err in exc.errors() if err["loc"]}
            if not bad:
                raise
            for key in bad:
                data[key] = None
    return ReportVariables()


class ReportExtractor:
    def __init__(self, settings):
        self.settings = settings
        self._client = None

    def _get_client(self):
        if self._client is None:
            if not self.settings.cohere_api_key:
                raise ExtractionError("COHERE_API_KEY non configurée.")
            import cohere
            self._client = cohere.AsyncClientV2(api_key=self.settings.cohere_api_key,
                                                timeout=self.settings.cohere_timeout)
        return self._client

    async def _call_cohere(self, prompt: str) -> dict:
        client = self._get_client()
        last_error = None
        for _ in range(2):  # 2 essais si la réponse n'est pas du JSON valide
            start = time.perf_counter()
            try:
                response = await client.chat(
                    model=self.settings.cohere_model, temperature=0.0, max_tokens=1200,
                    response_format={"type": "json_object"},
                    messages=[{"role": "user", "content": prompt}])
                COHERE_REQUESTS.labels(status="success").inc()
                return _parse_json(response.message.content[0].text)
            except (ValueError, json.JSONDecodeError) as exc:
                last_error = exc
            except Exception as exc:
                COHERE_REQUESTS.labels(status="error").inc()
                raise ExtractionError(f"Appel Cohere en échec : {exc}") from exc
            finally:
                COHERE_LATENCY.observe(time.perf_counter() - start)
        COHERE_REQUESTS.labels(status="invalid_json").inc()
        raise ExtractionError(f"Réponse Cohere inexploitable : {last_error}")

    async def extract(self, pdf_bytes: bytes, filename: str) -> ExtractionResult:
        start = time.perf_counter()
        status = "error"
        try:
            text, pages = extract_text(pdf_bytes)
            cleaned = clean_text(text, self.settings.max_text_chars)
            prompt = PROMPT.format(categories=", ".join(CATEGORIES), evidence=" | ".join(EVIDENCE_QUALITY),
                                   complaint=" | ".join(COMPLAINT), levels=" | ".join(LEVELS),
                                   pieces=", ".join(PIECES), text=cleaned)
            raw = await self._call_cohere(prompt)
            raw["mots"], raw["fichier"] = len(cleaned.split()), filename   # variables calculées par le code
            variables = build_variables(raw)
            found = ensure_valid_report(variables)                          # règle de la moitié + 1
            EXTRACTION_VARIABLES.observe(found)
            status = "success"
            return ExtractionResult(variables, found, pages)
        except InvalidReportError as exc:
            status = "invalid_report"
            EXTRACTION_VARIABLES.observe(exc.details.get("variables_found", 0))
            raise
        finally:
            EXTRACTIONS.labels(status=status).inc()
            EXTRACTION_LATENCY.observe(time.perf_counter() - start)
