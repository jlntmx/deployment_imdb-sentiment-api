"""
Schémas Pydantic : forme des données qui entrent dans l'API et qui en sortent.

FastAPI s'en sert pour refuser une requête mal formée (code 422)
et pour afficher les exemples dans Swagger.
"""

from pydantic import BaseModel


class TextRequest(BaseModel):
    """Requête : une critique de film en anglais."""

    text: str


class TextResponse(BaseModel):
    """Réponse : la critique, le sentiment prédit et la probabilité de ce sentiment."""

    text: str
    sentiment: str  # "positive" ou "negative" (id2label du modèle)
    confidence: float  # probabilité de la classe prédite, entre 0,5 et 1