from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd
from evidently import Report
from evidently.presets import DataDriftPreset

from bike_sharing.features import engineer_features, split_target


def generate_report(reference_path: Path, output_path: Path, shift: float) -> None:
    raw = pd.read_csv(reference_path)
    reference, _ = split_target(raw)
    reference = engineer_features(reference)
    current = reference.copy()
    numeric = list(current.select_dtypes(include="number").columns)
    if not numeric:
        raise ValueError("No numeric features available for drift simulation")
    feature = "temp" if "temp" in numeric else numeric[0]
    current[feature] = current[feature].astype(float) + shift
    report = Report([DataDriftPreset()])
    snapshot = report.run(reference_data=reference, current_data=current)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    snapshot.save_html(str(output_path))
    print(f"Generated drift report with a simulated shift on {feature}: {output_path}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Create an Evidently report with simulated drift")
    parser.add_argument("--reference", type=Path, default=Path("data/processed/test.csv"))
    parser.add_argument("--output", type=Path, default=Path("reports/drift_report.html"))
    parser.add_argument("--shift", type=float, default=0.35)
    args = parser.parse_args()
    generate_report(args.reference, args.output, args.shift)


if __name__ == "__main__":
    main()
