
import os
import re
import json
import hashlib
import unicodedata
from dotenv import load_dotenv

from pathlib import Path
from datetime import datetime

import pandas as pd
from pypdf import PdfReader
from openai import OpenAI

# Import 
# Chargement des variables d'environnement
load_dotenv()

# Initialisation du client OpenAI
api_key = os.getenv("OPENAI_API_KEY")

if not api_key:
    raise ValueError(
        "Clé API OpenAI introuvable. Vérifie ton fichier .env"
    )

client = OpenAI(api_key=api_key)
print("API configurée :", bool(os.getenv("OPENAI_API_KEY")))

# =========================================================
# 1. CONFIGURATION
# =========================================================

DOSSIER_SOURCE = Path("data")
DOSSIER_SORTIE = DOSSIER_SOURCE / "output"

DOSSIER_JSON = DOSSIER_SORTIE / "rapports_individuels"
DOSSIER_TEXTES = DOSSIER_SORTIE / "textes_nettoyes"

MODEL = "gpt-4o-mini"

# La clé API doit être définie dans les variables
# d'environnement du système.
client = OpenAI(api_key=os.environ.get("OPENAI_API_KEY"))

for dossier in [DOSSIER_SORTIE, DOSSIER_JSON, DOSSIER_TEXTES]:
    dossier.mkdir(parents=True, exist_ok=True)


# =========================================================
# 2. EXTRACTION DU TEXTE DES PDF
# =========================================================

def extraire_texte_pdf(chemin_pdf):
    """
    Lit toutes les pages d'un fichier PDF
    et extrait le contenu textuel.
    """

    reader = PdfReader(str(chemin_pdf))

    textes = []

    for numero, page in enumerate(reader.pages, start=1):

        contenu = page.extract_text() or ""

        if contenu.strip():
            textes.append(contenu)

    return "\n".join(textes)


# =========================================================
# 3. PRETRAITEMENT ET NETTOYAGE
# =========================================================

def nettoyer_texte(texte):
    """
    Nettoie les caractères inutiles,
    les espaces et les lignes répétées.
    """

    # Normalisation Unicode
    texte = unicodedata.normalize("NFKC", texte)

    # Suppression des caractères de contrôle
    texte = "".join(
        caractere
        for caractere in texte
        if caractere in "\n\t" or ord(caractere) >= 32
    )

    # Correction des mots coupés en fin de ligne
    texte = re.sub(r"(?<=\w)-\s*\n\s*(?=\w)", "", texte)

    # Normalisation des espaces
    texte = re.sub(r"[ \t]+", " ", texte)

    # Suppression des lignes vides excessives
    lignes = texte.splitlines()

    lignes_nettoyees = []
    lignes_deja_vues = set()

    for ligne in lignes:

        ligne = ligne.strip()

        if not ligne:
            continue

        # Suppression des lignes strictement répétées
        if ligne not in lignes_deja_vues:
            lignes_nettoyees.append(ligne)
            lignes_deja_vues.add(ligne)

    return "\n".join(lignes_nettoyees).strip()


# =========================================================
# 4. DETECTION DES DOUBLONS
# =========================================================

def calculer_hash(contenu):
    """Calcule une empreinte unique du contenu."""

    return hashlib.sha256(contenu).hexdigest()


def verifier_doublon(chemin_pdf, textes_deja_vus):
    """
    Vérifie si un PDF ou son contenu textuel
    a déjà été traité.
    """

    hash_fichier = calculer_hash(chemin_pdf.read_bytes())

    if hash_fichier in textes_deja_vus:
        return True, hash_fichier

    return False, hash_fichier


# =========================================================
# 5. SCHEMA JSON POUR LE LLM
# =========================================================

SCHEMA_EXTRACTION = {
    "type": "object",
    "properties": {

        "categorie_declaree": {
            "type": ["string", "null"],
            "description": "Catégorie du sinistre déclarée."
        },

        "date_declaration": {
            "type": ["string", "null"],
            "description": "Date de déclaration au format AAAA-MM-JJ."
        },

        "date_incident": {
            "type": ["string", "null"],
            "description": "Date de survenance au format AAAA-MM-JJ."
        },

        "chute_grele": {
            "type": "string",
            "enum": ["Oui", "Non", "Non renseigné"]
        },

        "nombre_jours_apres_incident": {
            "type": ["integer", "null"],
            "description": "Nombre de jours entre incident et déclaration. Laisser null si les dates manquent."
        },

        "montant_estime": {
            "type": ["number", "null"],
            "description": "Montant estimé du sinistre en valeur numérique."
        },

        "devise": {
            "type": ["string", "null"],
            "description": "Devise du montant si elle est indiquée."
        },

        "canal_declaration": {
            "type": ["string", "null"],
            "description": "Canal utilisé pour déclarer le sinistre."
        },

        "pieces_jointes": {
            "type": "array",
            "items": {"type": "string"},
            "description": "Liste des pièces justificatives explicitement mentionnées."
        },

        "declaration_souscripteur": {
            "type": "string",
            "enum": ["Oui", "Non", "Non renseigné"],
            "description": "La déclaration a-t-elle été réalisée par le souscripteur ?"
        }
    },

    "required": [
        "categorie_declaree",
        "date_declaration",
        "date_incident",
        "chute_grele",
        "nombre_jours_apres_incident",
        "montant_estime",
        "devise",
        "canal_declaration",
        "pieces_jointes",
        "declaration_souscripteur"
    ],

    "additionalProperties": False
}


# =========================================================
# 6. EXTRACTION DES VARIABLES PAR LLM
# =========================================================

def extraire_variables_llm(texte):
    """
    Utilise un LLM pour comprendre le rapport
    et extraire les variables sous format JSON.
    """

    instructions = """
    Tu es un expert en analyse documentaire et en assurance.

    Analyse le rapport de sinistre fourni et extrais les
    informations demandées dans le schéma JSON.

    REGLES IMPORTANTES :

    1. Ne fabrique aucune information.
    2. Si une information est absente, retourne null.
    3. Pour la grêle, utilise :
       Oui = explicitement présente.
       Non = explicitement absente.
       Non renseigné = aucune information.
    4. Les dates doivent être au format AAAA-MM-JJ.
    5. Le montant doit être numérique, sans symbole monétaire.
    6. Conserve la devise si elle est indiquée.
    7. Les pièces jointes doivent correspondre aux justificatifs
       explicitement mentionnés dans le rapport.
    8. Ne confonds pas le souscripteur, l'assuré, le courtier
       et le gestionnaire.
    9. Si le déclarant n'est pas clairement identifié,
       retourne Non renseigné.
    10. Ne considère pas une absence de mention comme une
        preuve d'absence.
    """

    reponse = client.responses.create(

        model=MODEL,

        input=[
            {
                "role": "system",
                "content": instructions
            },
            {
                "role": "user",
                "content": (
                    "Voici le rapport de sinistre à analyser :\n\n"
                    + texte
                )
            }
        ],

        text={
            "format": {
                "type": "json_schema",
                "name": "extraction_assurance",
                "strict": True,
                "schema": SCHEMA_EXTRACTION
            }
        }
    )

    if not reponse.output_text:
        raise ValueError("Le LLM n'a retourné aucune donnée.")

    return json.loads(reponse.output_text)


# =========================================================
# 7. VALIDATION ET CALCUL DU DELAI
# =========================================================

def calculer_delai(donnees):
    """
    Calcule le nombre de jours entre les deux dates.
    Le calcul est effectué en Python pour garantir
    la cohérence arithmétique.
    """

    date_declaration = donnees.get("date_declaration")
    date_incident = donnees.get("date_incident")

    donnees["nombre_jours_apres_incident"] = None

    if date_declaration and date_incident:

        try:
            declaration = datetime.strptime(
                date_declaration, "%Y-%m-%d"
            )

            incident = datetime.strptime(
                date_incident, "%Y-%m-%d"
            )

            donnees["nombre_jours_apres_incident"] = (
                declaration - incident
            ).days

        except ValueError:
            donnees["date_declaration"] = None
            donnees["date_incident"] = None

    return donnees


# =========================================================
# 8. TRAITEMENT INDIVIDUEL DES RAPPORTS
# =========================================================

def traiter_pdf(chemin_pdf):

    # Extraction
    texte_brut = extraire_texte_pdf(chemin_pdf)

    if not texte_brut.strip():
        raise ValueError(
            "PDF sans texte exploitable : OCR nécessaire."
        )

    # Nettoyage
    texte_propre = nettoyer_texte(texte_brut)

    if not texte_propre:
        raise ValueError("Texte vide après nettoyage.")

    # Sauvegarde du texte nettoyé
    chemin_txt = DOSSIER_TEXTES / (
        chemin_pdf.stem + ".txt"
    )

    chemin_txt.write_text(
        texte_propre,
        encoding="utf-8"
    )

    # Extraction LLM
    donnees = extraire_variables_llm(texte_propre)

    # Calcul déterministe du délai
    donnees = calculer_delai(donnees)

    # Identification du rapport
    resultat = {
        "fichier_source": chemin_pdf.name,
        "variables": donnees
    }

    # Export JSON individuel
    chemin_json = DOSSIER_JSON / (
        chemin_pdf.stem + ".json"
    )

    with open(chemin_json, "w", encoding="utf-8") as fichier:
        json.dump(
            resultat,
            fichier,
            ensure_ascii=False,
            indent=4
        )

    return resultat


# =========================================================
# 9. TRAITEMENT GLOBAL ET SUPPRESSION DES DOUBLONS
# =========================================================

def executer_pipeline():

    resultats = []
    erreurs = []
    doublons = []

    hash_fichiers = set()
    hash_textes = set()

    fichiers_pdf = list(
        DOSSIER_SOURCE.glob("*.pdf")
    )

    # Inclure également les PDF dans les sous-dossiers
    fichiers_pdf = list(
        DOSSIER_SOURCE.rglob("*.pdf")
    )

    # Exclure les PDF qui se trouveraient dans output
    fichiers_pdf = [
        f for f in fichiers_pdf
        if DOSSIER_SORTIE not in f.parents
    ]

    print(f"Nombre de PDF détectés : {len(fichiers_pdf)}")

    for chemin_pdf in fichiers_pdf:

        print(f"Traitement : {chemin_pdf.name}")

        try:

            # Détection des doublons de fichiers
            hash_pdf = calculer_hash(chemin_pdf.read_bytes())

            if hash_pdf in hash_fichiers:

                doublons.append({
                    "fichier": chemin_pdf.name,
                    "motif": "PDF identique à un fichier déjà traité"
                })

                continue

            hash_fichiers.add(hash_pdf)

            # Extraction et nettoyage du texte
            texte_brut = extraire_texte_pdf(chemin_pdf)

            if not texte_brut.strip():
                raise ValueError("PDF scanné ou sans texte exploitable.")

            texte_propre = nettoyer_texte(texte_brut)

            # Détection des doublons de contenu
            hash_texte = calculer_hash(
                texte_propre.encode("utf-8")
            )

            if hash_texte in hash_textes:

                doublons.append({
                    "fichier": chemin_pdf.name,
                    "motif": "Contenu textuel identique"
                })

                continue

            hash_textes.add(hash_texte)

            # Sauvegarde du texte nettoyé
            chemin_txt = DOSSIER_TEXTES / (
                chemin_pdf.stem + ".txt"
            )

            chemin_txt.write_text(
                texte_propre,
                encoding="utf-8"
            )

            # Extraction des variables avec le LLM
            donnees = extraire_variables_llm(
                texte_propre
            )

            # Calcul du délai de déclaration
            donnees = calculer_delai(donnees)

            resultat = {
                "fichier_source": chemin_pdf.name,
                "variables": donnees
            }

            resultats.append(resultat)

            # Export JSON individuel
            chemin_json = DOSSIER_JSON / (
                chemin_pdf.stem + ".json"
            )

            with open(
                chemin_json, "w", encoding="utf-8"
            ) as fichier:

                json.dump(
                    resultat,
                    fichier,
                    ensure_ascii=False,
                    indent=4
                )

        except Exception as e:

            erreurs.append({
                "fichier": chemin_pdf.name,
                "erreur": str(e)
            })

            print(f"Erreur : {e}")

    # -----------------------------------------------------
    # 10. EXPORT DU FICHIER JSON CONSOLIDE
    # -----------------------------------------------------

    with open(
        DOSSIER_SORTIE / "rapports_extraits.json",
        "w",
        encoding="utf-8"
    ) as fichier:

        json.dump(
            resultats,
            fichier,
            ensure_ascii=False,
            indent=4
        )

    # -----------------------------------------------------
    # 11. RAPPORT DE TRAITEMENT
    # -----------------------------------------------------

    rapport = {
        "date_traitement": datetime.now().isoformat(
            timespec="seconds"
        ),

        "nombre_pdf_detectes": len(fichiers_pdf),

        "nombre_rapports_extraits": len(resultats),

        "nombre_doublons": len(doublons),

        "nombre_erreurs": len(erreurs),

        "doublons_detectes": doublons,

        "erreurs": erreurs
    }

    with open(
        DOSSIER_SORTIE / "rapport_traitement.json",
        "w",
        encoding="utf-8"
    ) as fichier:

        json.dump(
            rapport,
            fichier,
            ensure_ascii=False,
            indent=4
        )

    print("\n========== RESULTATS ==========")
    print("PDF détectés :", len(fichiers_pdf))
    print("Rapports extraits :", len(resultats))
    print("Doublons :", len(doublons))
    print("Erreurs :", len(erreurs))
    print("Dossier de sortie :", DOSSIER_SORTIE.resolve())

    return resultats, rapport


# =========================================================
# 12. LANCEMENT DU PIPELINE
# =========================================================

if __name__ == "__main__":

    resultats, rapport = executer_pipeline()