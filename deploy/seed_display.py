"""Initialize the display environment with the built-in fictional task."""

from __future__ import annotations

import os
from pathlib import Path


def seed(root: Path) -> None:
    if os.environ.get("TUNESMITH_DISPLAY_ONLY") != "1":
        raise RuntimeError("Seeding is only available in the dedicated display environment.")

    from mlflow.tracking import MlflowClient

    from src.workbench.baseline_analysis import propose_baseline_analysis
    from src.workbench.demo_task import demo_create_payload
    from src.workbench.intake_service import IntakeService

    directory = root / "outputs/display"
    directory.mkdir(parents=True, exist_ok=True)
    uri = os.environ.get("MLFLOW_TRACKING_URI", f"sqlite:///{directory / 'mlflow.db'}")
    # Initialize an empty store; no historical runs are invented or imported.
    MlflowClient(tracking_uri=uri).search_experiments()

    intake = IntakeService(root / "outputs/workbench/intake")
    if intake.list_sessions():
        return
    payload = demo_create_payload(root)
    if payload is None:
        raise ValueError("Repository example data is missing.")
    goal, data, name, description = payload
    session = intake.create(goal, name, data, data_description=description)
    analysis = propose_baseline_analysis(
        session, target_column="类别", excluded_columns=["编号", "处理结果"]
    )
    intake.apply_analysis(session, analysis, model="deterministic-baseline")


if __name__ == "__main__":
    seed(Path(__file__).resolve().parents[1])
