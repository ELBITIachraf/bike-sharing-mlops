FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    MODEL_PATH=/app/models/production/model.joblib \
    DRIFT_REPORT_PATH=/app/reports/drift_report.html

WORKDIR /app
COPY pyproject.toml README.md ./
COPY src ./src
COPY data/processed ./data/processed
COPY params.yaml ./params.yaml
COPY dvc.yaml ./dvc.yaml
RUN pip install --no-cache-dir . && \
    python -m bike_sharing.train \
      --train data/processed/train.csv \
      --test data/processed/test.csv \
      --feature-names data/processed/feature_names.json \
      --model-output models/production/model.joblib \
      --metrics-output reports/metrics.json \
      --experiment bike-sharing-demand \
      --registered-model bike-sharing-demand \
      --seed 42

COPY reports/drift_report.html ./reports/drift_report.html

EXPOSE 8000
CMD ["uvicorn", "bike_sharing.api:app", "--host", "0.0.0.0", "--port", "8000"]
