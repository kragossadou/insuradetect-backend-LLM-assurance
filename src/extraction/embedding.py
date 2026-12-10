# embedding.py
"""
InsuraDetect - Vectorisation des données textuelles nettoyées avec Cohere.

Entrée :
    data/preprocessing/*.json

Sortie :
    data/embedding/*.json

Chaque fichier JSON d'entrée produit un fichier JSON contenant :
    - Les métadonnées du document
    - Le modèle d'embedding utilisé
    - Les segments textuels (chunks)
    - Les vecteurs numériques correspondants

Installation :
    pip install -U cohere python-dotenv

Configuration du fichier .env :
    COHERE_API_KEY=votre_cle_api
    COHERE_EMBED_MODEL=embed-multilingual-v3.0

Exécution :
    python embedding.py
"""

import os
import json
import logging
import hashlib
from pathlib import Path
from typing import Any

import cohere
from dotenv import load_dotenv


# ============================================================
# CONFIGURATION
# ============================================================

BASE_DIR = Path(__file__).resolve().parents[2]

INPUT_DIR = BASE_DIR / "data" / "preprocessed"
OUTPUT_DIR = BASE_DIR / "data" / "embedding"

BATCH_SIZE = 96
CHUNK_SIZE = 1800
CHUNK_OVERLAP = 200

MODEL = "embed-multilingual-v3.0"

TEXT_KEYS = [
    "cleaned_text",
    "clean_text",
    "texte_nettoye",
    "text",
    "texte",
    "content",
    "contenu",
    "extracted_text",
    "raw_text",
]

load_dotenv()

API_KEY = os.getenv("COHERE_API_KEY")
MODEL = os.getenv("COHERE_EMBED_MODEL", MODEL)


# ============================================================
# LOGGING
# ============================================================

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)


# ============================================================
# INITIALISATION COHERE
# ============================================================

def initialize_cohere():
    if not API_KEY:
        raise ValueError(
            "COHERE_API_KEY est absent. "
            "Ajoutez votre clé API dans le fichier .env."
        )

    return cohere.ClientV2(api_key=API_KEY)


# ============================================================
# LECTURE DES FICHIERS JSON
# ============================================================

def load_json(file_path: Path) -> Any:
    with file_path.open("r", encoding="utf-8") as file:
        return json.load(file)


# ============================================================
# EXTRACTION DU TEXTE
# ============================================================

def extract_text(data: Any) -> str:
    """
    Recherche le texte nettoyé dans les structures JSON usuelles.
    """

    if isinstance(data, str):
        return data.strip()

    if isinstance(data, dict):

        for key in TEXT_KEYS:
            value = data.get(key)

            if isinstance(value, str) and value.strip():
                return value.strip()

        # Recherche récursive dans les objets imbriqués.
        for value in data.values():
            if isinstance(value, (dict, list)):
                result = extract_text(value)

                if result:
                    return result

    elif isinstance(data, list):

        texts = []

        for item in data:
            result = extract_text(item)

            if result:
                texts.append(result)

        return "\n".join(texts)

    return ""


# ============================================================
# DÉCOUPAGE DU TEXTE EN CHUNKS
# ============================================================

def split_text(
    text: str,
    chunk_size: int = CHUNK_SIZE,
    overlap: int = CHUNK_OVERLAP,
) -> list[str]:

    if not text:
        return []

    if chunk_size <= overlap:
        raise ValueError("CHUNK_SIZE doit être supérieur à CHUNK_OVERLAP.")

    chunks = []
    start = 0

    while start < len(text):

        end = min(start + chunk_size, len(text))

        # Évite autant que possible de couper une phrase ou un paragraphe.
        if end < len(text):
            boundary = max(
                text.rfind("\n", start, end),
                text.rfind(". ", start, end),
                text.rfind("? ", start, end),
                text.rfind("! ", start, end),
            )

            if boundary > start + chunk_size // 2:
                end = boundary + 1

        chunk = text[start:end].strip()

        if chunk:
            chunks.append(chunk)

        if end >= len(text):
            break

        start = max(end - overlap, start + 1)

    return chunks


# ============================================================
# VECTORISATION AVEC COHERE
# ============================================================

def generate_embeddings(client, chunks: list[str]) -> list[list[float]]:
    """
    Génère les embeddings par lots pour limiter la taille des requêtes.
    """

    embeddings = []

    for start in range(0, len(chunks), BATCH_SIZE):

        batch = chunks[start:start + BATCH_SIZE]

        response = client.embed(
            model=MODEL,
            texts=batch,
            input_type="search_document",
            embedding_types=["float"],
        )

        batch_embeddings = response.embeddings.float

        embeddings.extend(
            [list(vector) for vector in batch_embeddings]
        )

        logging.info(
            "Vectorisation : %s/%s segments traités",
            min(start + len(batch), len(chunks)),
            len(chunks),
        )

    return embeddings


# ============================================================
# SAUVEGARDE JSON
# ============================================================

def save_embedding(
    output_path: Path,
    source_path: Path,
    original_data: Any,
    chunks: list[str],
    embeddings: list[list[float]],
):

    output = {
        "document": source_path.name,
        "source": str(source_path.relative_to(BASE_DIR)),
        "model": MODEL,
        "embedding_dimension": len(embeddings[0]) if embeddings else 0,
        "number_of_chunks": len(chunks),
        "chunks": [
            {
                "chunk_id": index,
                "text": chunk,
                "embedding": embedding,
            }
            for index, (chunk, embedding) in enumerate(
                zip(chunks, embeddings)
            )
        ],
    }

    # Conservation de certaines métadonnées du fichier source.
    if isinstance(original_data, dict):
        excluded_keys = set(TEXT_KEYS)

        output["metadata"] = {
            key: value
            for key, value in original_data.items()
            if key not in excluded_keys
            and isinstance(value, (str, int, float, bool, type(None)))
        }

    with output_path.open("w", encoding="utf-8") as file:
        json.dump(
            output,
            file,
            ensure_ascii=False,
            indent=2,
        )


# ============================================================
# TRAITEMENT D'UN DOCUMENT
# ============================================================

def process_document(client, file_path: Path) -> bool:

    try:
        logging.info("Traitement de %s", file_path.name)

        original_data = load_json(file_path)
        text = extract_text(original_data)

        if not text:
            logging.warning(
                "Aucun texte exploitable dans %s",
                file_path.name,
            )
            return False

        chunks = split_text(text)

        if not chunks:
            logging.warning(
                "Aucun segment généré pour %s",
                file_path.name,
            )
            return False

        embeddings = generate_embeddings(client, chunks)

        output_path = OUTPUT_DIR / file_path.name

        save_embedding(
            output_path=output_path,
            source_path=file_path,
            original_data=original_data,
            chunks=chunks,
            embeddings=embeddings,
        )

        logging.info(
            "Fichier vectorisé : %s (%s segments)",
            output_path.name,
            len(chunks),
        )

        return True

    except Exception:
        logging.exception(
            "Erreur pendant le traitement de %s",
            file_path.name,
        )
        return False


# ============================================================
# PIPELINE PRINCIPAL
# ============================================================

def main():

    logging.info("Démarrage de la vectorisation InsuraDetect")

    if not INPUT_DIR.exists():
        raise FileNotFoundError(
            f"Le dossier source est introuvable : {INPUT_DIR}"
        )

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    json_files = sorted(INPUT_DIR.glob("*.json"))

    if not json_files:
        logging.warning(
            "Aucun fichier JSON trouvé dans %s",
            INPUT_DIR,
        )
        return

    client = initialize_cohere()

    total = len(json_files)
    success = 0
    failed = 0

    logging.info("%s fichiers JSON détectés", total)

    for index, file_path in enumerate(json_files, start=1):

        logging.info(
            "Document %s/%s : %s",
            index,
            total,
            file_path.name,
        )

        if process_document(client, file_path):
            success += 1
        else:
            failed += 1

    logging.info("=" * 50)
    logging.info("VECTORISATION TERMINÉE")
    logging.info("Total des fichiers : %s", total)
    logging.info("Succès : %s", success)
    logging.info("Échecs : %s", failed)
    logging.info("Dossier de sortie : %s", OUTPUT_DIR)
    logging.info("=" * 50)


if __name__ == "__main__":
    main()

