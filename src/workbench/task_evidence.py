"""Read-only resolution of the verified development evidence owned by one task.

Reports are joined to a task through the training run that produced the adapter
(session id, dataset version and the adapter directory), never through a
display name or the newest file in the store. Final acceptance evidence is
deliberately not exposed here; the task review owns it.
"""

from __future__ import annotations

import hashlib
import json
import re
import sqlite3
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from src.workbench.sources import content_digest

SESSION_ID_PATTERN = re.compile(r"[0-9a-f]{32}")
_SESSION_ID_PATTERN = SESSION_ID_PATTERN
_READ_ERRORS = (OSError, ValueError, TypeError, KeyError, AttributeError, sqlite3.Error)


@dataclass(frozen=True)
class TaskEvidence:
    session_id: str | None = None
    session: Any | None = None
    reports: tuple[Any, ...] = ()
    selected: Any | None = None
    error: str | None = None
    review_only: str | None = None
    missing_step: str | None = None
    load_errors: tuple[dict[str, str], ...] = field(default_factory=tuple)
    needs_choice: bool = False


def _same_path(left: object, right: object) -> bool:
    if not isinstance(left, str) or not isinstance(right, str):
        return False
    if not left.strip() or not right.strip():
        return False
    try:
        return Path(left).expanduser().resolve() == Path(right).expanduser().resolve()
    except (OSError, ValueError):
        return False


def run_matches_model(run: dict[str, Any], model: dict[str, Any], identity: dict[str, Any]) -> bool:
    """Join the evaluated model to its successful run by content, not a mutable directory name.

    TrainingRunService has already verified the required artifact hashes on disk
    in the succeeded status. Compare those hashes and the frozen training base
    with the report's recorded model identities instead of rehashing large bases
    on each page render.
    """
    if run.get("status") != "succeeded" or not (
        _same_path(model.get("adapter_path"), run.get("output_dir"))
        and _same_path(model.get("base_model"), run.get("model_path"))
    ):
        return False
    try:
        adapter, base = identity["adapter"], identity["base"]
        output = Path(run["output_dir"]).resolve()
        if (
            output.name != "model"
            or output.parent.name != run["run_id"]
            or not _same_path(adapter["directory"], str(output))
            or not _same_path(base["directory"], run["model_path"])
            or not all(
                isinstance(item["files"], dict)
                and item["content_digest"] == content_digest(item["files"])
                for item in (adapter, base)
            )
        ):
            return False
        manifest_path = Path(run["artifacts"]["manifest"]).resolve()
        if manifest_path != output / "workbench_manifest.json":
            return False
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        if (
            manifest["run_id"] != run["run_id"]
            or manifest["dataset_version"] != run["dataset_version"]
            or manifest["config_digest"] != run["config_digest"]
            or manifest["model_identity"] != run["model_identity"]
        ):
            return False
        for kind in ("adapter_config", "adapter_weights", "tokenizer_config"):
            artifact = manifest["files"][kind]
            path = Path(artifact["path"]).resolve()
            if (
                path.parent != output
                or not _same_path(run["artifacts"][kind], str(path))
                or adapter["files"].get(path.name) != artifact["sha256"]
            ):
                return False
        trained_base = run["model_identity"]
        if not _same_path(trained_base["path"], run["model_path"]):
            return False
        hashes = {
            **trained_base["config_and_tokenizer_hashes"],
            **{entry["name"]: entry["sha256"] for entry in trained_base["weights"]},
        }
        return bool(trained_base["weights"]) and hashes == base["files"]
    except (OSError, ValueError, TypeError, KeyError, AttributeError, RuntimeError):
        return False


def _matches_development_rows(report: Any, dataset: dict[str, Any]) -> bool:
    """Bind observed prompts, answers and sources to immutable development bytes.

    Read the manifest and validation file only. Its signed version commits to
    every split hash; this view needs neither train nor final-test rows.
    """
    from src.data.loaders import render_alpaca_prompt
    from src.workbench.evaluation_suites import verify_suite

    try:
        version = dataset["version"]
        if not isinstance(version, str) or not re.fullmatch(r"[0-9a-f]{64}", version):
            return False
        directory = Path(dataset["registry_root"]).resolve() / dataset["name"] / "splits" / version
        manifest_path = directory / "manifest.json"
        path = directory / "validation.jsonl"
        if (
            directory.is_symlink()
            or manifest_path.is_symlink()
            or path.is_symlink()
            or not _same_path(dataset["paths"]["manifest"], str(manifest_path))
            or not _same_path(dataset["paths"]["validation"], str(path))
        ):
            return False
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        entry = manifest["splits"]["validation"]
        if (
            manifest["version"] != version
            or content_digest({k: v for k, v in manifest.items() if k != "version"}) != version
            or entry["path"] != "validation.jsonl"
            or any(
                manifest["metadata"].get(key) != dataset[key]
                for key in ("source_digest", "recipe_digest")
            )
        ):
            return False
        payload = path.read_bytes()
        if hashlib.sha256(payload).hexdigest() != entry["sha256"] or (
            report.dataset.get("split_sha256") != entry["sha256"]
        ):
            return False
        records = [json.loads(line) for line in payload.splitlines()]
        if len(records) != entry["row_count"]:
            return False
        ref = report.dataset.get("evaluation_suite")
        if ref:
            suite = verify_suite(ref)
            # A report tied to an originally unbound dataset can only use a
            # suite frozen from that exact dataset version.
            anchor_version = suite["anchor_dataset"]["version"]
            if not dataset.get("evaluation_suite") and anchor_version != version:
                return False
            by_id = {
                row["metadata"]["evaluation_case_id"]: row
                for row in records
                if row["metadata"].get("evaluation_case_id")
            }
            by_source = {row["metadata"]["source_row_id"]: row for row in records}
            selected = []
            for case in suite["cases"]["validation"]:
                row = by_id.get(case["case_id"])
                if row is None and anchor_version == version:
                    row = by_source.get(case["metadata"]["source_row_id"])
                if row is None:
                    return False
                selected.append(
                    {
                        **row,
                        "metadata": {**row["metadata"], "evaluation_case_id": case["case_id"]},
                    }
                )
            records = selected
        if report.dataset.get("row_count") != len(records):
            return False
        for model in report.models:
            rows = sorted(model["rows"], key=lambda row: row["index"])
            if len(rows) != len(records):
                return False
            for index, (row, source) in enumerate(zip(rows, records)):
                if (
                    row["index"] != index
                    or row["prompt"] != render_alpaca_prompt({**source, "output": ""})
                    or row["expected"] != source["output"]
                    or row["source"] != source["metadata"]
                ):
                    return False
        return True
    except (OSError, ValueError, TypeError, KeyError, AttributeError, RuntimeError):
        return False


def report_owned_by_task(report: Any, session: Any, runs: list[dict[str, Any]]) -> bool:
    """True when an actual model in the report is bound to this task's recorded data and run."""
    dataset = report.dataset if isinstance(report.dataset, dict) else {}
    if (
        dataset.get("purpose", "development_only") != "development_only"
        or dataset.get("split") != "validation"
    ):
        return False
    version = dataset.get("version")
    if not isinstance(version, str) or not version:
        return False
    if dataset.get("session_id") not in (None, session.session_id):
        return False
    session_runs = [
        run
        for run in runs
        if isinstance(run, dict)
        and run.get("session_id") == session.session_id
        and run.get("dataset_version") == version
    ]
    if not session_runs:
        return False
    models = report.models if isinstance(report.models, list) else []
    for run in session_runs:
        run_dataset = run.get("dataset")
        if not isinstance(run_dataset, dict):
            current = getattr(session, "dataset", None)
            if current is None or current.version != version:
                continue
            run_dataset = current.model_dump()
        if any(
            not isinstance(run_dataset.get(key), str) or dataset.get(key) != run_dataset[key]
            for key in ("name", "version", "source_digest", "recipe_digest")
        ):
            continue
        current = getattr(session, "dataset", None)
        if (
            current is not None
            and current.version == version
            and any(
                run_dataset.get(key) != getattr(current, key)
                for key in ("name", "source_digest", "recipe_digest")
            )
        ):
            continue
        # A bound run must use its frozen suite. A suite created from this
        # dataset after training is also legitimate; C3 verifies the cases.
        frozen_suite = run_dataset.get("evaluation_suite")
        evaluation_suite = dataset.get("evaluation_suite")
        if frozen_suite and (
            not isinstance(evaluation_suite, dict)
            or frozen_suite.get("suite_id") != evaluation_suite.get("suite_id")
        ):
            continue
        if any(
            isinstance(model, dict)
            and isinstance(model.get("requested_model"), dict)
            and isinstance(model.get("identity"), dict)
            and run_matches_model(run, model["requested_model"], model["identity"])
            for model in models
        ):
            return _matches_development_rows(report, run_dataset)
    return False


def _missing_step(session: Any, project_root: Path) -> str:
    try:
        from src.workbench.task_next_action import task_action

        action = task_action(session, project_root=project_root)
        return f"{action.label}：{action.hint}"
    except _READ_ERRORS:
        return "当前任务还没有可核验的开发集对照；请回到任务中查看下一步。"


def _final_review_note() -> str:
    return "最终验收证据只在受保护的任务审阅中查看；这里不展示最终测试题结果。"


def resolve_task_evidence(
    project_root: str | Path,
    *,
    session_id: str | None = None,
    report_id: str | None = None,
) -> TaskEvidence:
    """Resolve one task's owned development reports without writing anything."""
    root = Path(project_root).resolve()
    if not session_id:
        if report_id and report_id.strip():
            return TaskEvidence(error="任务链接缺少任务身份，无法确认这份报告属于哪个任务。")
        return TaskEvidence(needs_choice=True)
    if not SESSION_ID_PATTERN.fullmatch(session_id):
        return TaskEvidence(session_id=session_id, error="任务链接无效：任务 ID 格式不正确。")

    workbench = root / "outputs" / "workbench"
    try:
        from src.workbench.intake_service import IntakeService

        session = IntakeService(workbench / "intake", read_only=True).load(session_id)
    except _READ_ERRORS as exc:
        return TaskEvidence(session_id=session_id, error=f"找不到这个任务，或任务记录不可读：{exc}")

    try:
        from src.workbench.business_evaluation import BusinessEvaluationService

        evaluation_service = BusinessEvaluationService(workbench / "evaluations", read_only=True)
        reports = evaluation_service.list_reports(purpose=None)
        load_errors = tuple(dict(item) for item in evaluation_service.load_errors)
    except _READ_ERRORS as exc:
        return TaskEvidence(
            session_id=session_id,
            session=session,
            error=f"评测报告存储暂不可读，无法确认任务证据：{exc}",
        )

    try:
        from src.workbench.training_runs import TrainingRunService

        runs, _ = TrainingRunService(
            workbench / "training", project_root=root, read_only=True
        ).list_runs_tolerant()
    except _READ_ERRORS as exc:
        return TaskEvidence(
            session_id=session_id,
            session=session,
            load_errors=load_errors,
            error=f"训练记录暂不可读，无法核对评测报告归属：{exc}",
        )

    owned = tuple(
        report
        for report in reports
        if isinstance(report.dataset, dict)
        and report.dataset.get("purpose", "development_only") == "development_only"
        and report_owned_by_task(report, session, runs)
    )
    report_id = report_id.strip() if isinstance(report_id, str) and report_id.strip() else None

    selected: Any | None
    if report_id is not None:
        corrupt = next(
            (item for item in load_errors if item.get("evaluation_id") == report_id),
            None,
        )
        if corrupt is not None:
            reason = corrupt.get("reason", "报告无法核验。")
            return TaskEvidence(
                session_id=session_id,
                session=session,
                reports=owned,
                load_errors=load_errors,
                error=f"评测报告 {report_id[:8]} 无法核验，已隐藏：{reason}",
            )
        found = next((report for report in reports if report.evaluation_id == report_id), None)
        if found is None:
            return TaskEvidence(
                session_id=session_id,
                session=session,
                reports=owned,
                load_errors=load_errors,
                error=f"找不到指定的评测报告 {report_id[:8]}；没有改用其他报告。",
            )
        purpose = found.dataset.get("purpose", "development_only")
        if purpose == "final_acceptance":
            return TaskEvidence(
                session_id=session_id,
                session=session,
                reports=owned,
                load_errors=load_errors,
                review_only=_final_review_note(),
            )
        if found not in owned:
            return TaskEvidence(
                session_id=session_id,
                session=session,
                reports=owned,
                load_errors=load_errors,
                error=f"评测报告 {report_id[:8]} 不属于当前任务，不能作为本任务的证据。",
            )
        selected = found
    else:
        selected = owned[0] if owned else None

    return TaskEvidence(
        session_id=session_id,
        session=session,
        reports=owned,
        selected=selected,
        missing_step=None if selected is not None else _missing_step(session, root),
        load_errors=load_errors,
    )


def list_task_evidence_options(project_root: str | Path) -> tuple[list[Any], int]:
    """Read the tasks available for manual source selection; never creates a store."""
    root = Path(project_root).resolve()
    try:
        from src.workbench.intake_service import IntakeService

        return IntakeService(
            root / "outputs" / "workbench" / "intake", read_only=True
        ).list_sessions_tolerant()
    except _READ_ERRORS:
        return [], 1
