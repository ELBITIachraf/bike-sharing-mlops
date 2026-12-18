import pandas as pd
import pytest

from bike_sharing.data import download_openml, prepare_data
from bike_sharing.features import engineer_features, split_target


def test_split_target_removes_target_and_leakage_columns():
    data = pd.DataFrame({"hr": [8, 9], "hum": [0.4, 0.5], "casual": [2, 3], "count": [10, 12]})
    features, target = split_target(data)

    assert list(features.columns) == ["hour", "humidity"]
    assert target.tolist() == [10, 12]


def test_engineer_features_extracts_datetime_parts():
    result = engineer_features(pd.DataFrame({"datetime": ["2011-01-02 08:00:00"], "temp": [0.4]}))

    assert result.loc[0, "hour"] == 8
    assert result.loc[0, "month"] == 1
    assert result.loc[0, "weekday"] == 6


def test_split_target_requires_target_column():
    with pytest.raises(ValueError, match="Target column not found"):
        split_target(pd.DataFrame({"temp": [0.2]}))


def test_download_can_reuse_a_local_dataset(tmp_path):
    local_csv = tmp_path / "bike_sharing.csv"
    pd.DataFrame({"temp": [0.2], "count": [5]}).to_csv(local_csv, index=False)

    download_openml("unavailable-offline", local_csv, use_existing=True)

    assert pd.read_csv(local_csv).loc[0, "count"] == 5


def test_prepare_data_splits_rows_chronologically(tmp_path):
    raw_path = tmp_path / "raw.csv"
    output_dir = tmp_path / "processed"
    frame = pd.DataFrame(
        {
            "datetime": pd.date_range("2011-01-01", periods=10, freq="h").astype(str),
            "temp": range(10),
            "count": range(10),
        }
    ).sample(frac=1, random_state=4)
    frame.to_csv(raw_path, index=False)

    prepare_data(raw_path, output_dir, "count", 0.2, 42)

    assert pd.read_csv(output_dir / "train.csv")["count"].tolist() == list(range(8))
    assert pd.read_csv(output_dir / "test.csv")["count"].tolist() == [8, 9]
