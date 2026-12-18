from __future__ import annotations

import os
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any

import joblib
import pandas as pd
from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field

from bike_sharing.features import engineer_features

MODEL_PATH = Path(os.getenv("MODEL_PATH", "models/production/model.joblib"))
DRIFT_REPORT_PATH = Path(os.getenv("DRIFT_REPORT_PATH", "reports/drift_report.html"))
model_bundle: dict[str, Any] | None = None
_startup_model_loaded = False


@asynccontextmanager
async def lifespan(_: FastAPI) -> AsyncIterator[None]:
    global model_bundle, _startup_model_loaded
    if not _startup_model_loaded:
        if MODEL_PATH.is_file():
            model_bundle = joblib.load(MODEL_PATH)
        _startup_model_loaded = True
    yield


app = FastAPI(title="Bike Sharing Demand API", version="0.1.0", lifespan=lifespan)


class PredictionRequest(BaseModel):
    features: dict[str, int | float | str] = Field(min_length=1)


@app.get("/health")
def health() -> dict[str, str | bool]:
    return {"status": "ok", "model_loaded": model_bundle is not None}


@app.post("/predict")
def predict(request: PredictionRequest) -> dict[str, float]:
    if model_bundle is None:
        raise HTTPException(status_code=503, detail="Model unavailable; run the DVC training pipeline first")
    features = engineer_features(pd.DataFrame([request.features]))
    ordered = features.reindex(columns=model_bundle["feature_names"])
    prediction = float(model_bundle["model"].predict(ordered)[0])
    return {"prediction": max(0.0, prediction)}


@app.get("/drift-report", include_in_schema=False)
def drift_report() -> FileResponse:
    if not DRIFT_REPORT_PATH.is_file():
        raise HTTPException(status_code=404, detail="Drift report not generated yet")
    return FileResponse(DRIFT_REPORT_PATH, media_type="text/html", filename="drift_report.html")
