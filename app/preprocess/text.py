"""
Nettoyage du texte avant la prédiction.

Fonction recopiée telle quelle de l'étape C2 du notebook : le modèle doit recevoir
un texte préparé exactement comme les critiques d'entraînement.
"""

import re


def nettoyage(texte):
    """Applique à une critique les règles de nettoyage de l'étape C2."""
    # Balises de retour à la ligne HTML -> espace (présentes dans 29 200 critiques).
    texte = texte.replace("<br />", " ")
    # Liens supprimés.
    texte = re.sub(r"https?://\S+", " ", texte)
    # Espaces multiples -> un seul espace.
    texte = " ".join(texte.split())
    return texte