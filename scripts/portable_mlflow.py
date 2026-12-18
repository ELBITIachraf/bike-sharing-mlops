import os
import sqlite3
from pathlib import PurePosixPath
from urllib.parse import unquote, urlsplit


def portable_uri(value: str) -> str:
    parsed = urlsplit(value)
    if parsed.scheme != "file":
        return value
    parts = PurePosixPath(unquote(parsed.path).replace("\\", "/")).parts
    if "mlruns" not in parts:
        raise ValueError(f"Unsupported MLflow artifact location: {value}")
    relative = parts[parts.index("mlruns") + 1 :]
    return PurePosixPath("/delivery/mlruns", *relative).as_uri()


def main() -> None:
    source = sqlite3.connect("file:/delivery/mlflow.db?mode=ro", uri=True)
    destination = sqlite3.connect("/tmp/portable-mlflow.db")
    try:
        source.backup(destination)
        for table, column in (
            ("experiments", "artifact_location"),
            ("runs", "artifact_uri"),
            ("logged_models", "artifact_location"),
            ("model_versions", "storage_location"),
            ("model_versions", "source"),
        ):
            rows = destination.execute(
                f"SELECT rowid, {column} FROM {table} WHERE {column} IS NOT NULL"
            ).fetchall()
            for rowid, value in rows:
                updated = portable_uri(value)
                if updated != value:
                    destination.execute(
                        f"UPDATE {table} SET {column} = ? WHERE rowid = ?", (updated, rowid)
                    )
        destination.commit()
    finally:
        destination.close()
        source.close()
    os.execvp(
        "mlflow",
        [
            "mlflow", "server", "--backend-store-uri", "sqlite:////tmp/portable-mlflow.db",
            "--host", "0.0.0.0", "--port", "5000", "--workers", "1",
            "--allowed-hosts", "localhost:*,127.0.0.1:*",
        ],
    )


if __name__ == "__main__":
    main()