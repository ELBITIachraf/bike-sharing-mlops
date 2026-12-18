from fastapi.testclient import TestClient

from bike_sharing.api import app


def test_health_endpoint_returns_200():
    with TestClient(app) as client:
        response = client.get("/health")

    assert response.status_code == 200
    assert response.json()["status"] == "ok"


def test_predict_returns_503_without_a_trained_model(monkeypatch):
    monkeypatch.setattr("bike_sharing.api.model_bundle", None)
    with TestClient(app) as client:
        response = client.post("/predict", json={"features": {"hour": 8}})

    assert response.status_code == 503


def test_predict_returns_a_numeric_result(monkeypatch):
    class ConstantModel:
        def predict(self, features):
            assert list(features.columns) == ["hour", "temp"]
            return [42.0]

    monkeypatch.setattr(
        "bike_sharing.api.model_bundle",
        {"model": ConstantModel(), "feature_names": ["hour", "temp"]},
    )
    with TestClient(app) as client:
        response = client.post(
            "/predict",
            json={"features": {"hour": 8, "temp": 0.4}},
        )

    assert response.status_code == 200
    assert response.json() == {"prediction": 42.0}


def test_drift_report_is_served_as_html(monkeypatch, tmp_path):
    report_path = tmp_path / "drift_report.html"
    report_path.write_text("<html>drift</html>", encoding="utf-8")
    monkeypatch.setattr("bike_sharing.api.DRIFT_REPORT_PATH", report_path)

    with TestClient(app) as client:
        response = client.get("/drift-report")

    assert response.status_code == 200
    assert "drift" in response.text
