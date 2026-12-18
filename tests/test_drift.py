import pandas as pd

from bike_sharing.drift import generate_report


def test_generate_report_writes_html_with_simulated_drift(tmp_path):
    reference_path = tmp_path / "reference.csv"
    output_path = tmp_path / "drift_report.html"
    pd.DataFrame(
        {
            "temp": [value / 100 for value in range(50)],
            "humidity": [0.3 + value / 100 for value in range(50)],
            "count": [value * 3 for value in range(50)],
        }
    ).to_csv(reference_path, index=False)

    generate_report(reference_path, output_path, shift=0.35)

    assert output_path.is_file()
    assert "<html" in output_path.read_text(encoding="utf-8").lower()