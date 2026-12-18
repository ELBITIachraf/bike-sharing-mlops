import os
import sqlite3
import sys
from collections.abc import Callable
from pathlib import PurePosixPath
from urllib.parse import unquote, urlsplit

ARTIFACT_COLUMNS = (
    ("experiments", "artifact_location"),
    ("runs", "artifact_uri"),
    ("logged_models", "artifact_location"),
    ("model_versions", "storage_location"),
    ("model_versions", "source"),
)


def _mlruns_parts(value: str) -> tuple[str, ...] | None:
    parsed = urlsplit(value)
    if parsed.scheme == "file":
        path = unquote(parsed.path)
    elif value.replace("\\", "/").startswith("mlruns/"):
        path = value
    else:
        return None
    parts = PurePosixPath(path.replace("\\", "/")).parts
    if "mlruns" not in parts:
        raise ValueError(f"Unsupported MLflow artifact location: {value}")
    return parts[parts.index("mlruns") + 1 :]


def portable_uri(value: str) -> str:
    parts = _mlruns_parts(value)
    if parts is None:
        return value
    return "file://" + PurePosixPath("/delivery/mlruns", *parts).as_posix()


def relative_uri(value: str) -> str:
    parts = _mlruns_parts(value)
    if parts is None:
        return value
    return PurePosixPath("mlruns", *parts).as_posix()


def rewrite_locations(connection: sqlite3.Connection, convert: Callable[[str], str]) -> None:
    for table, column in ARTIFACT_COLUMNS:
        rows = connection.execute(
            f"SELECT rowid, {column} FROM {table} WHERE {column} IS NOT NULL"
        ).fetchall()
        for rowid, value in rows:
            updated = convert(value)
            if updated != value:
                connection.execute(
                    f"UPDATE {table} SET {column} = ? WHERE rowid = ?", (updated, rowid)
                )
    connection.commit()


def main() -> None:
    if len(sys.argv) == 3 and sys.argv[1] == "--relativize":
        connection = sqlite3.connect(sys.argv[2])
        try:
            rewrite_locations(connection, relative_uri)
        finally:
            connection.close()
        return

    source = sqlite3.connect("file:/delivery/mlflow.db?mode=ro", uri=True)
    destination = sqlite3.connect("/tmp/portable-mlflow.db")
    try:
        source.backup(destination)
        rewrite_locations(destination, portable_uri)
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