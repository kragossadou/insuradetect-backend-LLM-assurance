"""Etape 4 — Orchestration et sauvegarde finale des variables en JSON."""

from pathlib import Path
import json
import importlib.util
from datetime import datetime, timezone

BASE_DIR = Path(__file__).resolve().parent
OUTPUT_DIR = BASE_DIR / "data" / "extracted-var"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


def load_module_from_file(module_name: str, file_path: Path):
    """Permet d'importer extract-llm.py malgré le tiret dans son nom."""
    spec = importlib.util.spec_from_file_location(module_name, file_path)
    if spec is None or spec.loader is None:
        raise ImportError(f"Impossible de charger {file_path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def save_json(data: list[dict], filename: str = "assurance_variables.json"):
    output_path = OUTPUT_DIR / filename
    output_path.write_text(
        json.dumps(data, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    return output_path


def main():
    # Exécute les étapes dans l'ordre demandé.
    from enter import extract_all_pdfs
    from preprocessing import preprocess_all

    print("\n========== ETAPE 1 : EXTRACTION PDF ==========")
    extract_all_pdfs()

    print("\n========== ETAPE 2 : PRETRAITEMENT ==========")
    preprocess_all()

    print("\n========== ETAPE 3 : EXTRACTION COHERE ==========")
    extractor = load_module_from_file(
        "extract_llm",
        BASE_DIR / "extract-llm.py",
    )
    results = extractor.extract_all()
    errors = extractor.extract_all.last_errors

    print("\n========== ETAPE 4 : SAUVEGARDE JSON ==========")
    final_path = save_json(results)

    # Un fichier JSON par rapport.
    individual_dir = OUTPUT_DIR / "individual"
    individual_dir.mkdir(parents=True, exist_ok=True)

    for item in results:
        source = item.get("fichier_source") or "rapport"
        safe_name = Path(source).stem
        (individual_dir / f"{safe_name}.json").write_text(
            json.dumps(item, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )

    processing_report = {
        "date_traitement_utc": datetime.now(timezone.utc).isoformat(),
        "nombre_rapports_extraits": len(results),
        "nombre_erreurs_llm": len(errors),
        "erreurs": errors,
    }
    (OUTPUT_DIR / "processing_report.json").write_text(
        json.dumps(processing_report, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    print(f"\nTerminé. Fichier consolidé : {final_path}")
    print(f"Rapports JSON individuels : {individual_dir}")
    return results


if __name__ == "__main__":
<<<<<<< HEAD
    main()
=======
    main()
>>>>>>> a9834efee25ceb884d013b38979e36cbaf747fc9
