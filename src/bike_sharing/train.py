from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

import joblib
import mlflow
import mlflow.sklearn
import pandas as pd
from mlflow.tracking import MlflowClient
from sklearn.ensemble import (
    ExtraTreesRegressor,
    HistGradientBoostingRegressor,
    RandomForestRegressor,
)
from sklearn.impute import SimpleImputer
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.pipeline import make_pipeline

from bike_sharing.features import engineer_features


def train_models(
    train_path: Path,
    test_path: Path,
    feature_names_path: Path,
    model_output: Path,
    metrics_output: Path,
    experiment: str,
    registered_model: str,
    seed: int,
) -> dict[str, object]:
    feature_names = json.loads(feature_names_path.read_text(encoding="utf-8"))
    train = pd.read_csv(train_path)
    test = pd.read_csv(test_path)
    target = next((column for column in ("count", "cnt", "rental_count", "rentals") if column in train), None)
    if target is None:
        raise ValueError("Training data does not contain a recognized demand target")

    train_x = engineer_features(train.drop(columns=[target])).reindex(columns=feature_names)
    test_x = engineer_features(test.drop(columns=[target])).reindex(columns=feature_names)
    train_y = pd.to_numeric(train[target], errors="raise")
    test_y = pd.to_numeric(test[target], errors="raise")

    models = {
        "random_forest": RandomForestRegressor(n_estimators=160, min_samples_leaf=2, n_jobs=-1, random_state=seed),
        "extra_trees": ExtraTreesRegressor(n_estimators=160, min_samples_leaf=2, n_jobs=-1, random_state=seed),
        "hist_gradient_boosting": HistGradientBoostingRegressor(max_iter=150, random_state=seed),
    }
    mlflow.set_tracking_uri(os.getenv("MLFLOW_TRACKING_URI", "sqlite:///mlflow.db"))
    mlflow.set_experiment(experiment)
    scored: list[dict[str, object]] = []

    for name, estimator in models.items():
        pipeline = make_pipeline(SimpleImputer(strategy="median"), estimator)
        with mlflow.start_run(run_name=name) as run:
            pipeline.fit(train_x, train_y)
            predictions = pipeline.predict(test_x)
            metrics = {
                "mae": float(mean_absolute_error(test_y, predictions)),
                "rmse": float(mean_squared_error(test_y, predictions) ** 0.5),
                "r2": float(r2_score(test_y, predictions)),
            }
            mlflow.log_params({"model": name, "seed": seed, "features": len(feature_names)})
            mlflow.log_metrics(metrics)
            mlflow.sklearn.log_model(
                pipeline,
                name="model",
                serialization_format=mlflow.sklearn.SERIALIZATION_FORMAT_CLOUDPICKLE,
            )
            scored.append({"name": name, "run_id": run.info.run_id, "pipeline": pipeline, **metrics})

    best = min(scored, key=lambda row: float(row["rmse"]))
    model_output.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump({"model": best["pipeline"], "feature_names": feature_names}, model_output)

    client = MlflowClient()
    model_uri = f"runs:/{best['run_id']}/model"
    registered = mlflow.register_model(model_uri, registered_model)
    client.transition_model_version_stage(
        registered_model,
        version=registered.version,
        stage="Production",
        archive_existing_versions=True,
    )
    client.set_registered_model_alias(registered_model, "Production", registered.version)

    summary = {
        "best_model": best["name"],
        "registered_model": registered_model,
        "production_version": str(registered.version),
        "models": [{key: value for key, value in row.items() if key not in ("pipeline",)} for row in scored],
    }
    metrics_output.parent.mkdir(parents=True, exist_ok=True)
    metrics_output.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Compare three models and register the best one")
    parser.add_argument("--train", type=Path, required=True)
    parser.add_argument("--test", type=Path, required=True)
    parser.add_argument("--feature-names", type=Path, required=True)
    parser.add_argument("--model-output", type=Path, required=True)
    parser.add_argument("--metrics-output", type=Path, required=True)
    parser.add_argument("--experiment", default="bike-sharing-demand")
    parser.add_argument("--registered-model", default="bike-sharing-demand")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    train_models(
        args.train,
        args.test,
        args.feature_names,
        args.model_output,
        args.metrics_output,
        args.experiment,
        args.registered_model,
        args.seed,
    )


if __name__ == "__main__":
    main()
