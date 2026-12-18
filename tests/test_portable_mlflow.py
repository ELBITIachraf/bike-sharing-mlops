import pytest

from scripts.portable_mlflow import portable_uri, relative_uri


def test_portable_uri_converts_windows_artifact_path():
    assert portable_uri("file:C:/project/mlruns/1/models/m-test/artifacts") == (
        "file:///delivery/mlruns/1/models/m-test/artifacts"
    )


def test_portable_uri_converts_relative_artifact_path():
    assert portable_uri("mlruns/1/run-id/artifacts") == "file:///delivery/mlruns/1/run-id/artifacts"


def test_relative_uri_removes_machine_specific_prefix():
    assert relative_uri("file:C:/Users/someone/project/mlruns/1/run-id/artifacts") == (
        "mlruns/1/run-id/artifacts"
    )


def test_portable_uri_preserves_model_uri():
    assert portable_uri("models:/m-test") == "models:/m-test"
    assert relative_uri("models:/m-test") == "models:/m-test"


def test_portable_uri_rejects_unknown_file_locations():
    with pytest.raises(ValueError, match="Unsupported MLflow artifact location"):
        portable_uri("file:C:/other/artifacts")