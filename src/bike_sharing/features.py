from __future__ import annotations

import pandas as pd

TARGET_CANDIDATES = ("count", "cnt", "rental_count", "rentals")
ALIASES = {
    "hr": "hour",
    "hum": "humidity",
    "weathersit": "weather",
}
LEAKAGE_COLUMNS = ("casual", "registered", "instant")


def canonicalize_columns(frame: pd.DataFrame) -> pd.DataFrame:
    result = frame.copy()
    result.columns = [str(column).strip().lower() for column in result.columns]
    return result.rename(columns=ALIASES)


def split_target(frame: pd.DataFrame, target: str = "count") -> tuple[pd.DataFrame, pd.Series]:
    data = canonicalize_columns(frame)
    target = target.lower()
    candidates = (target, *TARGET_CANDIDATES)
    target_column = next((name for name in candidates if name in data.columns), None)
    if target_column is None:
        raise ValueError(f"Target column not found. Expected one of: {', '.join(candidates)}")

    y = pd.to_numeric(data.pop(target_column), errors="coerce")
    data = data.drop(columns=[name for name in LEAKAGE_COLUMNS if name in data.columns])
    valid_rows = y.notna()
    data = data.loc[valid_rows].reset_index(drop=True)
    y = y.loc[valid_rows].reset_index(drop=True)
    return data, y


def engineer_features(frame: pd.DataFrame) -> pd.DataFrame:
    data = canonicalize_columns(frame)
    for date_column in ("datetime", "date"):
        if date_column in data.columns:
            parsed = pd.to_datetime(data[date_column], errors="coerce")
            data["hour"] = data.get("hour", parsed.dt.hour)
            data["day"] = parsed.dt.day
            data["month"] = parsed.dt.month
            data["weekday"] = data.get("weekday", parsed.dt.dayofweek)
            data = data.drop(columns=[date_column])

    if "dteday" in data.columns:
        parsed = pd.to_datetime(data["dteday"], errors="coerce")
        data["day"] = data.get("day", parsed.dt.day)
        data["month"] = data.get("month", parsed.dt.month)
        data = data.drop(columns=["dteday"])

    return data.drop(columns=[name for name in LEAKAGE_COLUMNS if name in data.columns])
