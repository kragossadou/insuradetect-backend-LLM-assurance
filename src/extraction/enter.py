"""Etape 1 — Extraction du texte des rapports PDF."""

from pathlib import Path
import json
import hashlib
from pypdf import PdfReader

<<<<<<< HEAD
PROJECT_ROOT = Path(__file__).resolve().parents[2]

PDF_DIR = PROJECT_ROOT / "data"
=======
BASE_DIR = Path(__file__).resolve().parents[2]
PDF_DIR = BASE_DIR / "data"
>>>>>>> a9834efee25ceb884d013b38979e36cbaf747fc9
RAW_DIR = PDF_DIR / "raw-text"
RAW_DIR.mkdir(parents=True, exist_ok=True)


def sha256_bytes(content: bytes) -> str:
    return hashlib.sha256(content).hexdigest()


def extract_pdf_text(pdf_path: Path) -> str:
    """Extrait le texte de toutes les pages d'un PDF numérique."""
    reader = PdfReader(str(pdf_path))
    pages = []
    for page_number, page in enumerate(reader.pages, start=1):
        page_text = page.extract_text() or ""
        if page_text.strip():
            pages.append(f"[PAGE {page_number}]\n{page_text}")
    return "\n\n".join(pages).strip()


def extract_all_pdfs(source_dir: Path = PDF_DIR) -> list[dict]:
    """Extrait les PDF trouvés dans data/ et ses sous-dossiers."""
    source_dir = Path(source_dir)
    pdf_files = sorted(
        p for p in source_dir.rglob("*.pdf")
        if RAW_DIR not in p.parents
        and "preprocessed" not in p.parts
        and "extracted-var" not in p.parts
    )

    extracted = []
    for pdf_path in pdf_files:
        try:
            raw_text = extract_pdf_text(pdf_path)
            if not raw_text:
                raise ValueError(
                    "Aucun texte extrait. Ce PDF est peut-être scanné : OCR requis."
                )

            record = {
                "source_file": pdf_path.name,
                "source_path": str(pdf_path.relative_to(source_dir)),
                "file_sha256": sha256_bytes(pdf_path.read_bytes()),
                "raw_text": raw_text,
            }
            output_path = RAW_DIR / f"{pdf_path.stem}.json"
            # Evite d'écraser silencieusement un autre fichier de même nom.
            if output_path.exists():
                output_path = RAW_DIR / f"{pdf_path.stem}_{record['file_sha256'][:8]}.json"

            output_path.write_text(
                json.dumps(record, ensure_ascii=False, indent=2),
                encoding="utf-8",
            )
            extracted.append(record)
            print(f"[OK] {pdf_path.name}")
        except Exception as exc:
            print(f"[ERREUR] {pdf_path.name}: {exc}")

    print(f"\nPDF trouvés : {len(pdf_files)} | Textes extraits : {len(extracted)}")
    print(f"Sortie : {RAW_DIR}")
    return extracted


if __name__ == "__main__":
<<<<<<< HEAD
    extract_all_pdfs()
=======
    extract_all_pdfs()
>>>>>>> a9834efee25ceb884d013b38979e36cbaf747fc9
