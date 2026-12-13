import json

INPUT_FILE = "assurance_variables.json"
OUTPUT_FILE = "assurance_variables_labellise.json"


def calcul_risque(v):
    score = 0

    montant = v.get("montant_estime", 0) or 0
    délai = v.get("nombre_jour_apres_sinistre", 0) or 0
    catégorie = (v.get("categorie_declaree") or "").lower()
    pièces = v.get("pieces_jointes", []) or []
    région = v.get("region")

    # -------------------------
    # Gravité du sinistre
    # -------------------------

    if catégorie == "incendie":
        score += 4

    elif catégorie == "catastrophe naturelle":
        score += 3

    elif catégorie in ["vol", "accident"]:
        score += 2

    elif catégorie in ["vandalisme", "dégâts des eaux"]:
        score += 1

    # -------------------------
    # Montant estimé
    # -------------------------

    if montant >= 40000:
        score += 4

    elif montant >= 20000:
        score += 3

    elif montant >= 10000:
        score += 2

    elif montant >= 5000:
        score += 1

    # -------------------------
    # Retard de déclaration
    # -------------------------

    if délai > 30:
        score += 3

    elif délai > 15:
        score += 2

    elif délai > 7:
        score += 1

    # -------------------------
    # Qualité documentaire
    # -------------------------

    if len(pièces) == 0:
        score += 2

    elif len(pièces) == 1:
        score += 1

    # -------------------------
    # Données manquantes
    # -------------------------

    if région is None:
        score += 1

    # -------------------------
    # Mapping score -> label
    # -------------------------

    if score >= 8:
        return "élevé"

    elif score >= 4:
        return "modéré"

    else:
        return "faible"


with open(INPUT_FILE, "r", encoding="utf-8") as f:
    data = json.load(f)

for dossier in data:
    variables = dossier["variables"]

    variables["type_risque"] = calcul_risque(variables)

with open(OUTPUT_FILE, "w", encoding="utf-8") as f:
    json.dump(data, f, ensure_ascii=False, indent=4)

print(f"Fichier généré : {OUTPUT_FILE}")