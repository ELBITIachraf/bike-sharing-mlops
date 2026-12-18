from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd
from sklearn.datasets import fetch_openml

from bike_sharing.features import canonicalize_columns, engineer_features, split_target


def download_openml(name: str, output: Path, use_existing: bool = False) -> None:
    if use_existing and output.is_file():
        existing = pd.read_csv(output)
        if existing.empty:
            raise ValueError(f"Existing dataset is empty: {output}")
        print(f"Using existing local dataset with {len(existing)} rows from {output}")
        return

    dataset = fetch_openml(name=name, as_frame=True, parser="auto")
    frame = dataset.frame
    if frame is None:
        frame = dataset.data.copy()
        if dataset.target is not None:
            target = dataset.target
            target.name = target.name or "count"
            frame[target.name] = target
    if frame is None or frame.empty:
        raise RuntimeError(f"OpenML returned no rows for dataset {name!r}")
    output.parent.mkdir(parents=True, exist_ok=True)
    frame.to_csv(output, index=False)
    print(f"Downloaded {len(frame)} rows and {len(frame.columns)} columns to {output}")


def prepare_data(input_path: Path, output_dir: Path, target: str, test_fraction: float, seed: int) -> None:
    raw = pd.read_csv(input_path)
    columns = canonicalize_columns(raw)
    date_column = next((name for name in ("datetime", "date", "dteday") if name in columns), None)
    if date_column is not None:
        timestamps = pd.to_datetime(columns[date_column], errors="coerce")
        if date_column == "dteday" and "hour" in columns:
            timestamps = timestamps + pd.to_timedelta(
                pd.to_numeric(columns["hour"], errors="coerce"), unit="h"
            )
        order = timestamps.sort_values(kind="stable", na_position="last").index
        raw = raw.loc[order].reset_index(drop=True)
    features, labels = split_target(raw, target)
    features = engineer_features(features)
    if len(features) < 10:
        raise ValueError(f"Dataset is too small to split safely: {len(features)} rows")

    split_at = max(1, min(len(features) - 1, int(len(features) * (1 - test_fraction))))
    train_x, test_x = features.iloc[:split_at].copy(), features.iloc[split_at:].copy()
    train_y, test_y = labels.iloc[:split_at], labels.iloc[split_at:]
    output_dir.mkdir(parents=True, exist_ok=True)
    train_x.assign(**{target: train_y}).to_csv(output_dir / "train.csv", index=False)
    test_x.assign(**{target: test_y}).to_csv(output_dir / "test.csv", index=False)
    (output_dir / "feature_names.json").write_text(
        json.dumps(list(features.columns), indent=2), encoding="utf-8"
    )
    print(f"Prepared {len(train_x)} training rows and {len(test_x)} test rows")


def main() -> None:
    parser = argparse.ArgumentParser(description="Download and prepare the OpenML dataset")
    subparsers = parser.add_subparsers(dest="action", required=True)
    download = subparsers.add_parser("download")
    download.add_argument("--name", required=True)
    download.add_argument("--output", type=Path, required=True)
    download.add_argument("--use-existing", action="store_true")
    prepare = subparsers.add_parser("prepare")
    prepare.add_argument("--input", type=Path, required=True)
    prepare.add_argument("--output-dir", type=Path, required=True)
    prepare.add_argument("--target", default="count")
    prepare.add_argument("--test-fraction", type=float, default=0.2)
    prepare.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    if args.action == "download":
        download_openml(args.name, args.output, args.use_existing)
    else:
        if not 0.05 <= args.test_fraction <= 0.5:
            parser.error("--test-fraction must be between 0.05 and 0.5")
        prepare_data(args.input, args.output_dir, args.target, args.test_fraction, args.seed)


if __name__ == "__main__":
    main()
