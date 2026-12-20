"""Read the bundled display MLflow database without starting an MLflow store."""

from __future__ import annotations

import sqlite3
from contextlib import closing
from pathlib import Path

import pandas as pd

from src.workbench.readonly import open_database


def public_display_database(tracking_uri: str, project_root: Path) -> Path | None:
    """Recognize only the dedicated display database, leaving other stores to existing guards."""
    path = project_root / "outputs" / "display" / "mlflow.db"
    if tracking_uri != f"sqlite:///{path}" or path.is_symlink():
        return None
    return path


def _connect(path: Path) -> sqlite3.Connection:
    return open_database(path, read_only=True)


def fetch_experiments(path: Path) -> list[tuple[str, str]]:
    with closing(_connect(path)) as db:
        return [
            (str(experiment_id), name)
            for experiment_id, name in db.execute(
                "SELECT experiment_id, name FROM experiments WHERE lifecycle_stage = 'active'"
            )
        ]


def fetch_runs(path: Path) -> pd.DataFrame:
    with closing(_connect(path)) as db:
        rows = db.execute(
            "SELECT run_uuid, experiment_id, status, start_time, end_time "
            "FROM runs WHERE lifecycle_stage = 'active' ORDER BY start_time DESC"
        ).fetchall()
        runs = {
            run_id: {
                "run_id": run_id,
                "experiment_id": str(experiment_id),
                "status": status,
                "start_time": pd.to_datetime(start, unit="ms", utc=True),
                "end_time": pd.to_datetime(end, unit="ms", utc=True) if end is not None else None,
            }
            for run_id, experiment_id, status, start, end in rows
        }
        for table, prefix in (("tags", "tags"), ("params", "params")):
            for key, value, run_id in db.execute(f"SELECT key, value, run_uuid FROM {table}"):
                if run_id in runs:
                    runs[run_id][f"{prefix}.{key}"] = value
        for key, value, is_nan, run_id in db.execute(
            "SELECT key, value, is_nan, run_uuid FROM latest_metrics"
        ):
            if run_id in runs:
                runs[run_id][f"metrics.{key}"] = float("nan") if is_nan else value
    return pd.DataFrame(list(runs.values()))


def fetch_metric_history(path: Path, run_id: str, metric: str) -> list[tuple[int, float]]:
    with closing(_connect(path)) as db:
        return [
            (step, float("nan") if is_nan else value)
            for step, value, is_nan in db.execute(
                "SELECT step, value, is_nan FROM metrics WHERE run_uuid = ? AND key = ? "
                "ORDER BY timestamp, step",
                (run_id, metric),
            )
        ]
