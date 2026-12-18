import json

import mlflow
import pandas as pd
from mlflow.tracking import MlflowClient

from bike_sharing.train import train_models


def test_training_logs_three_models_and_registers_production(tmp_path, monkeypatch):
    tracking_uri = f"sqlite:///{(tmp_path / 'mlflow.db').as_posix()}"
    monkeypatch.setenv("MLFLOW_TRACKING_URI", tracking_uri)
    train_path = tmp_path / "train.csv"
    test_path = tmp_path / "test.csv"
    feature_names_path = tmp_path / "feature_names.json"
    feature_names = ["hour", "temp"]
    rows = pd.DataFrame({"hour": range(40), "temp": [value / 40 for value in range(40)]})
    rows["count"] = rows["hour"] * 2 + rows["temp"] * 10
    rows.iloc[:32].to_csv(train_path, index=False)
    rows.iloc[32:].to_csv(test_path, index=False)
    feature_names_path.write_text(json.dumps(feature_names), encoding="utf-8")

    summary = train_models(
        train_path,
        test_path,
        feature_names_path,
        tmp_path / "model.joblib",
        tmp_path / "metrics.json",
        "test-bike-sharing",
        "test-bike-sharing-demand",
        42,
    )

    client = MlflowClient(tracking_uri=tracking_uri)
    production = client.get_model_version_by_alias("test-bike-sharing-demand", "Production")
    runs = mlflow.search_runs(experiment_names=["test-bike-sharing"])
    assert len(summary["models"]) == 3
    assert len(runs) == 3
    assert str(production.version) == summary["production_version"]
    assert production.current_stage == "Production"
    assert (tmp_path / "model.joblib").is_file()