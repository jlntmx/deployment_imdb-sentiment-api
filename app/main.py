"""
API de sentiment de critiques de films (étape H, compétence C4).

Sert le modèle DistilBERT avec dégel complet (models/distilbert-degel).
Adaptée du modèle d'API du cours (branche mlops/template-api) : texte seul.

Lancement, depuis le dossier 11-projet-dl-imdb :
    uv run uvicorn app.main:app --reload
Swagger : http://127.0.0.1:8000/docs
"""

from contextlib import asynccontextmanager

from fastapi import FastAPI, HTTPException

from app.schemas import TextRequest, TextResponse
from app.models.text_model import charger_modele, predire_sentiment

# Le tokenizer et le modèle, chargés une seule fois au démarrage.
ressources = {}


@asynccontextmanager
async def lifespan(app: FastAPI):
    # Avant le yield : exécuté une fois, au démarrage de l'API.
    tokenizer, modele = charger_modele()
    ressources["tokenizer"] = tokenizer
    ressources["modele"] = modele
    yield
    # Après le yield : exécuté à l'arrêt de l'API (Ctrl+C).
    ressources.clear()


app = FastAPI(
    title="API sentiment IMDb",
    description="Analyse de sentiment de critiques de films (anglais) "
    "avec DistilBERT fine-tuné (dégel complet).",
    version="1.0.0",
    lifespan=lifespan,
)


@app.get("/health")
def health():
    # Vérifie simplement que l'API répond.
    return {"status": "ok"}


@app.post("/predict/text", response_model=TextResponse)
def predict_text_route(request: TextRequest):
    # Pydantic a déjà vérifié que la requête contient un champ "text" (sinon : 422).
    # Ici, on refuse en plus un texte vide ou fait seulement d'espaces (400).
    if not request.text.strip():
        raise HTTPException(status_code=400, detail="Le champ 'text' ne peut pas être vide")

    resultat = predire_sentiment(ressources["tokenizer"], ressources["modele"], request.text)

    # ** déballe le dictionnaire : sentiment=..., confidence=...
    return TextResponse(text=request.text, **resultat)