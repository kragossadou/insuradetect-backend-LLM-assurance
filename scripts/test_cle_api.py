import os
from dotenv import load_dotenv
from openai import OpenAI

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