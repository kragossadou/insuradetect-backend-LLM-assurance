"""Etape 2 — Nettoyage et déduplication des textes extraits."""

from pathlib import Path
import hashlib
import json
import re
import unicodedata

BASE_DIR = Path(__file__).resolve().parents[2]
RAW_DIR = BASE_DIR / "data" / "raw-text"
CLEAN_DIR = BASE_DIR / "data" / "preprocessed"
CLEAN_DIR.mkdir(parents=True, exist_ok=True)


def normalize_line_for_hash(line: str) -> str:
    line = unicodedata.normalize("NFKC", line).lower()
    line = re.sub(r"\s+", " ", line)
    return line.strip()


def clean_text(text: str) -> str:
    """Nettoyage conservateur : préserve le sens utile à l'extraction LLM."""
    text = unicodedata.normalize("NFKC", text)
    text = text.replace("\u00a0", " ").replace("\ufeff", "")

    # Retire les caractères de contrôle, en conservant tabulations et retours ligne.
    text = "".join(
        char for char in text
        if char in "\n\t" or unicodedata.category(char) != "Cc"
    )

    # Recolle les mots coupés en fin de ligne : "décla-\nration" -> "déclaration".
    text = re.sub(r"(?<=\w)-[ \t]*\n[ \t]*(?=\w)", "", text)

    cleaned_lines = []
    seen_lines = set()

    for line in text.splitlines():
        line = re.sub(r"[ \t]+", " ", line).strip()
        if not line:
            continue

        normalized = normalize_line_for_hash(line)

        # Supprime uniquement les lignes répétées à l'identique dans le même rapport.
        if normalized in seen_lines:
            continue

        seen_lines.add(normalized)
        cleaned_lines.append(line)

    text = "\n".join(cleaned_lines)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def content_hash(text: str) -> str:
    normalized = normalize_line_for_hash(text)
    return hashlib.sha256(normalized.encode("utf-8")).hexdigest()


def preprocess_all() -> list[dict]:
    """Nettoie les textes, élimine les doublons de contenu et écrit les JSON nettoyés."""
    if not RAW_DIR.exists():
        raise FileNotFoundError(
            f"{RAW_DIR} introuvable. Lance d'abord enter.py."
        )

    records = []
    seen_content = {}
    duplicate_log = []
    input_files = sorted(RAW_DIR.glob("*.json"))

    for input_path in input_files:
        try:
            record = json.loads(input_path.read_text(encoding="utf-8"))
            raw_text = record.get("raw_text", "")
            cleaned = clean_text(raw_text)

            if not cleaned:
                raise ValueError("Texte vide après nettoyage.")

            digest = content_hash(cleaned)
            if digest in seen_content:
                duplicate_log.append({
                    "duplicate_file": record.get("source_file", input_path.name),
                    "same_as": seen_content[digest],
                    "reason": "Contenu textuel nettoyé identique",
                })
                continue

            source_file = record.get("source_file", input_path.name)
            seen_content[digest] = source_file

            processed = {
                "source_file": source_file,
                "source_path": record.get("source_path"),
                "file_sha256": record.get("file_sha256"),
                "text_sha256": digest,
                "cleaned_text": cleaned,
            }

            output_path = CLEAN_DIR / f"{input_path.stem}.json"
            output_path.write_text(
                json.dumps(processed, ensure_ascii=False, indent=2),
                encoding="utf-8",
            )
            records.append(processed)
            print(f"[OK] Nettoyé : {source_file}")

        except Exception as exc:
            print(f"[ERREUR] {input_path.name}: {exc}")

    (CLEAN_DIR / "duplicates.json").write_text(
        json.dumps(duplicate_log, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    print(
        f"\nTextes lus : {len(input_files)} | "
        f"Textes conservés : {len(records)} | "
        f"Doublons : {len(duplicate_log)}"
    )
    return records


if __name__ == "__main__":
<<<<<<< HEAD
    preprocess_all()
=======
    preprocess_all()
>>>>>>> a9834efee25ceb884d013b38979e36cbaf747fc9
