"""
Chargement et prédiction du modèle de sentiment.

Modèle servi : DistilBERT avec dégel complet (étape F9), sauvegardé dans
models/distilbert-degel (étape F10), choisi en G3
(accuracy sur le test : 0,9209 contre 0,8967 pour la baseline).
"""

import torch
from transformers import AutoTokenizer, AutoModelForSequenceClassification

from app.preprocess.text import nettoyage

# Chemin relatif : l'API doit être lancée depuis le dossier 11-projet-dl-imdb.
CHEMIN_MODELE = "models/distilbert-degel"

# Même longueur qu'à l'entraînement (choisie en E4, utilisée en F1).
# Au-delà de 256 tokens, la critique est coupée (troncature).
MAX_LENGTH = 256


def charger_modele():
    """
    Charge le tokenizer et le modèle sauvegardés à l'étape F10.

    Appelée une seule fois, au démarrage de l'API : le chargement prend
    plusieurs secondes, alors qu'une prédiction prend environ 0,06 s sur CPU.
    """
    # Le tokenizer sauvegardé avec le modèle : il découpe le texte en tokens
    # exactement comme à l'entraînement.
    tokenizer = AutoTokenizer.from_pretrained(CHEMIN_MODELE)

    # Architecture (config.json) + poids appris (model.safetensors).
    # config.json contient aussi id2label : 0 -> negative, 1 -> positive.
    modele = AutoModelForSequenceClassification.from_pretrained(CHEMIN_MODELE)

    # Mode prédiction : le dropout est coupé, donc la même critique
    # donne toujours le même résultat.
    modele.eval()

    print("Modèle chargé :", CHEMIN_MODELE)
    return tokenizer, modele








def predire_sentiment(tokenizer, modele, texte):
    """
    Prédit le sentiment d'une critique.

    Mêmes étapes qu'à l'entraînement (C2 puis F1) et qu'à l'évaluation (G1),
    pour une seule critique.
    Renvoie un dictionnaire avec les noms de champs de TextResponse (schemas.py).
    """
    # 1. Même nettoyage qu'à l'étape C2.
    texte_propre = nettoyage(texte)

    # 2. Même tokenisation qu'à l'étape F1 : coupure à 256 tokens,
    #    padding jusqu'à 256, tenseurs PyTorch ("pt").
    entrees = tokenizer(
        texte_propre,
        truncation=True,
        max_length=MAX_LENGTH,
        padding="max_length",
        return_tensors="pt",
    )

    # 3. Forward sans calcul de gradient (on prédit, on n'entraîne pas).
    #    DistilBERT n'utilise que input_ids et attention_mask.
    with torch.no_grad():
        sorties = modele(
            input_ids=entrees["input_ids"],
            attention_mask=entrees["attention_mask"],
        )
    logits = sorties.logits  # forme [1, 2] : une critique, deux classes

    # 4. Softmax : les 2 logits deviennent 2 probabilités (somme = 1).
    probas = torch.softmax(logits, dim=1)[0]

    # 5. La classe la plus probable : 0 ou 1.
    classe = int(torch.argmax(probas))

    # 6. Traduction en mot grâce à id2label (config.json) : 0 -> negative, 1 -> positive.
    sentiment = modele.config.id2label[classe]

    # 7. Confiance = probabilité de la classe choisie (entre 0,5 et 1).
    confiance = round(float(probas[classe]), 4)

    return {"sentiment": sentiment, "confidence": confiance}