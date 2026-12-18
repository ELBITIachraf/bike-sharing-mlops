# Bike Sharing Demand - MLOps

Projet de prédiction du nombre de locations de vélos à Washington DC à partir du jeu Bike Sharing Demand.

Dépôt GitHub : https://github.com/ELBITIachraf/bike-sharing-mlops

Réalisé par le groupe 5 : Hayat AKBI, Ayoub EL MANSOURI, Zelin DUAN et Achraf ELBITI.

## Vérification rapide

Après extraction du ZIP, ouvrir un terminal dans le dossier du projet.

1. Git : historique et dépôt propre

   ```powershell
   git log --oneline
   git status
   ```

2. DVC : pipeline reproductible (nécessite l'installation décrite plus bas)

   ```powershell
   dvc status
   dvc dag
   dvc repro -f
   ```

   `dvc repro -f` relance la préparation, l'entraînement et le rapport de dérive, et ajoute de nouveaux runs dans MLflow.

3. Docker : lancement de l'API et de MLflow

   ```powershell
   docker compose up --build -d
   ```

4. MLflow : `http://127.0.0.1:5000`, expérience `bike-sharing-demand`, puis **Models** > `bike-sharing-demand` : la version 2 porte l'alias `Production`.
5. API FastAPI : `http://127.0.0.1:8000/docs`, `/health` renvoie 200 et `/predict` une prédiction numérique.
6. Evidently : `http://127.0.0.1:8000/drift-report` affiche la dérive simulée sur `temp`.

## Résultats

Le pipeline compare trois modèles de régression : Random Forest, Extra Trees et HistGradientBoosting.

Le meilleur modèle est `hist_gradient_boosting` :

- MAE : 41.32
- RMSE : 63.65
- R² : 0.9167
- Modèle enregistré dans MLflow avec l'alias `Production`, version 2

## Architecture

1. DVC prépare un split chronologique à partir du fichier brut local.
2. Trois régressions sont comparées sur le même jeu de test.
3. Les paramètres, métriques et artefacts sont suivis dans MLflow.
4. Le meilleur modèle est exporté pour FastAPI.
5. Evidently compare les données de référence à un jeu simulé avec une dérive sur `temp`.
6. Docker sert les endpoints `/health`, `/predict` et `/drift-report`.

## Prérequis

- Python 3.12
- Git
- Docker Desktop
- PowerShell

## Installation

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -e ".[dev]"
```

## Jeu de données

Le fichier utilisé est `data/raw/bike_sharing.csv`, issu du Bike Sharing Dataset UCI. Il contient les données horaires équivalentes au jeu `Bike-Sharing-Demand` utilisé dans OpenML.

Le fichier est suivi par DVC. Le fichier pointeur Git est `data/raw/bike_sharing.csv.dvc` et les données volumineuses restent dans le cache DVC.

## Exécution du pipeline

```powershell
py -m dvc repro
py -m dvc status
```

Le pipeline DVC exécute successivement la préparation des données, l'entraînement des trois modèles, puis la génération du rapport Evidently.

## MLflow

Avec Docker, l'interface MLflow est lancée en même temps que l'API :

```powershell
docker compose up --build -d
```

Ouvrir `http://127.0.0.1:5000` pour comparer les runs de l'expérience `bike-sharing-demand` et vérifier le modèle enregistré en Production. Le service utilise une copie temporaire de `mlflow.db` et les artefacts du dossier `mlruns` ; il ne modifie pas les données MLflow livrées. Si le port 5000 est déjà occupé, choisir un autre port :

```powershell
$env:MLFLOW_PORT = '5001'
docker compose up --build -d
```

L'interface sera alors accessible sur `http://127.0.0.1:5001`.

## Rapport Evidently

```powershell
python -m bike_sharing.drift --reference data/processed/test.csv --output reports/drift_report.html
```

Le rapport est disponible dans `reports/drift_report.html` et simule une dérive sur la variable `temp`.

## API FastAPI

```powershell
py -m uvicorn bike_sharing.api:app --host 127.0.0.1 --port 8000
```

Endpoints disponibles :

- `/health` : vérifie que l'API et le modèle sont disponibles
- `/predict` : retourne une prédiction numérique
- `/drift-report` : sert le rapport Evidently
- `/docs` : documentation Swagger interactive

Exemple de prédiction :

```powershell
$body = @{ features = @{ season = 1; holiday = 0; workingday = 1; weather = 1; temp = 0.4; atemp = 0.4; humidity = 0.5; windspeed = 0.2; hour = 8 } } | ConvertTo-Json
Invoke-RestMethod -Method Post -Uri http://127.0.0.1:8000/predict -ContentType 'application/json' -Body $body
```

## Docker

```powershell
docker compose up --build -d
docker compose ps
Invoke-RestMethod http://127.0.0.1:8000/health
```

Le Dockerfile utilise `python:3.12-slim`, installe l'application et entraîne le modèle dans l'image, puis démarre Uvicorn sur le port 8000. Le service MLflow distinct affiche les expériences fournies dans `mlflow.db` et `mlruns`.

## Tests

```powershell
py -m pytest -q
```

## Livrable

Après avoir vérifié que Git est propre et que DVC est à jour :

```powershell
./scripts/package.ps1 -Team 5
```

Le ZIP sera nommé `201126_MLO_team_5.zip`.
