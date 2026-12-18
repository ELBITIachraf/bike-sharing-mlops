# Bike Sharing Demand - MLOps

Projet de prédiction du nombre de locations de vélos à Washington DC à partir du jeu Bike Sharing Demand.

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

```powershell
py -m mlflow server --backend-store-uri sqlite:///mlflow.db --host 127.0.0.1 --port 5000
```

Ouvrir `http://127.0.0.1:5000` pour comparer les runs de l'expérience `bike-sharing-demand` et vérifier le modèle enregistré en Production.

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

Le Dockerfile utilise `python:3.12-slim`, copie l'application et le modèle, puis démarre Uvicorn sur le port 8000.

## Tests

```powershell
py -m pytest -q
```

## Livrable

Après avoir vérifié que Git est propre et que DVC est à jour :

```powershell
./scripts/package.ps1 -Team X
```

Le ZIP sera nommé `201126_MLO_team_5.zip`.
