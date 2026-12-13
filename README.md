# API de sentiment de critiques de films (IMDb) — DistilBERT fine-tuné

Projet de l'épreuve 2 (bloc 5, deep learning) de la formation Alyra « Développeur IA ».
L'API prédit si une critique de film **en anglais** est positive ou négative, avec un modèle DistilBERT que j'ai fine-tuné (dégel complet) sur le dataset IMDb.

## Résultats (jeu de test, 4 958 critiques)

| Modèle | Accuracy | Erreurs |
|---|---|---|
| Baseline TF-IDF + régression logistique | 0,8967 | 512 |
| DistilBERT, dégel complet (modèle servi par l'API) | 0,9209 | 392 |

## Installation

Prérequis : Python 3.11 et [uv](https://docs.astral.sh/uv/).

Depuis le dossier du projet (celui qui contient `app/` et `pyproject.toml`) :

```powershell
uv sync
```

## Le modèle (non inclus dans le dépôt)

Les poids pèsent environ 268 Mo : ils ne sont pas sur GitHub (limite de 100 Mo par fichier).
L'API les attend dans ce dossier, avec ces 4 fichiers :

```text
models/distilbert-degel/
├── config.json
├── model.safetensors
├── tokenizer.json
└── tokenizer_config.json
```

Pour les recréer : exécuter le notebook `projet_2_dl_imdb.ipynb` du dépôt [deep-learning_imdb-sentiment](https://github.com/jlntmx/deep-learning_imdb-sentiment) de A à F6 (préparation des données, tokenisation, DataLoader), puis F9 et F10 (entraînement et sauvegarde du modèle), sur un GPU : environ 30 minutes sur une NVIDIA T4 (lightning.ai). La note en tête du notebook explique pourquoi ne pas faire Run All.
Données : CSV Kaggle « IMDB Dataset of 50K Movie Reviews », à placer dans `data/raw/imdb/IMDB Dataset.csv` (non inclus non plus).

## Lancement de l'API

Depuis le dossier du projet :

```powershell
uv run uvicorn app.main:app --reload
```

Le modèle est chargé une seule fois, au démarrage (quelques secondes). Ensuite, une prédiction prend environ 0,06 s sur CPU.

- Swagger (documentation interactive) : http://127.0.0.1:8000/docs
- Arrêt : Ctrl+C

## Routes

| Méthode | Route | Rôle |
|---|---|---|
| GET | `/health` | vérifie que l'API répond : `{"status": "ok"}` |
| POST | `/predict/text` | prédit le sentiment d'une critique |

Exemple de requête :

```json
{"text": "The acting was wonderful and the story kept me hooked until the end."}
```

Réponse :

```json
{"text": "The acting was wonderful and the story kept me hooked until the end.", "sentiment": "positive", "confidence": 0.9966}
```

- `sentiment` : `positive` ou `negative`
- `confidence` : probabilité de la classe prédite, entre 0,5 et 1
- Erreurs : `400` si le texte est vide, `422` si le champ `text` manque

Depuis PowerShell, sans Swagger :

```powershell
Invoke-RestMethod -Method Post -Uri http://127.0.0.1:8000/predict/text -ContentType "application/json" -Body '{"text": "I loved this movie"}'
```

## Structure du code

| Fichier | Rôle |
|---|---|
| `app/main.py` | crée l'API FastAPI, charge le modèle au démarrage, déclare les routes |
| `app/schemas.py` | forme des requêtes et des réponses (Pydantic) |
| `app/models/text_model.py` | charge le modèle et prédit : nettoyage → tokenizer (256 tokens) → modèle → softmax → `positive` / `negative` |
| `app/preprocess/text.py` | même nettoyage du texte qu'à l'entraînement (balises `<br />`, liens, espaces) |

## Limites

- Critiques en anglais uniquement.
- Au-delà de 256 tokens, la critique est coupée : un avis donné tout à la fin peut être manqué.
- Les étiquettes du dataset viennent des notes des spectateurs : quelques-unes sont douteuses (ironie, erreurs de note).

## Source des données

Maas, A. L., Daly, R. E., Pham, P. T., Huang, D., Ng, A. Y., & Potts, C. (2011). *Learning Word Vectors for Sentiment Analysis*. ACL 2011. Version utilisée : copie Kaggle « lakshmi25npathi/imdb-dataset-of-50k-movie-reviews ». Aucune licence explicite : usage de formation, non commercial.
