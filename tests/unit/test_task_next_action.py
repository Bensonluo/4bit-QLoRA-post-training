"""Next actions follow verified task and branch identity, never titles or stray files."""

from __future__ import annotations

import json
from dataclasses import asdict
from pathlib import Path

import pytest

from src.workbench.business_evaluation import EvaluationReport
from src.workbench.evaluation_suites import EvalSuiteService, verify_suite
from src.workbench.input_confirmation import InputConfirmation, InputConfirmationBinding
from src.workbench.intake_service import IntakeService, next_action
from src.workbench.sources import content_digest
from src.workbench.task_next_action import (
    SuiteEntry,
    TaskRecords,
    load_task_records,
    task_action,
)
from tests.unit.test_data_materialize import _full

OTHER_SESSION = "s-" + "9" * 32


@pytest.fixture(autouse=True)
def _fixture_record_readers(monkeypatch):
    """Action precedence uses injected records; real identity checks live in task_evidence tests."""
    from src.workbench import comparison_evidence, task_next_action

    monkeypatch.setattr(
        task_next_action,
        "report_owned_by_task",
        lambda report, session, runs: any(
            run["session_id"] == session.session_id
            and run["dataset_version"] == report.dataset["version"]
            and any(
                model["requested_model"]["adapter_path"] == run["output_dir"]
                for model in report.models
            )
            for run in runs
        ),
    )
    monkeypatch.setattr(
        task_next_action,
        "run_matches_model",
        lambda run, model, identity: model["adapter_path"] == run["output_dir"],
    )
    monkeypatch.setattr(
        comparison_evidence,
        "assess_report_models",
        lambda report: comparison_evidence.ComparisonEligibility(allowed=True),
    )


def _run_id(n: int) -> str:
    return "wb-" + f"{n:032x}"


def _report_id(n: int) -> str:
    return f"{n:032x}"


def _iteration_id(n: int) -> str:
    return "it-" + f"{n:032x}"


def _prepared(tmp_path):
    workbench = tmp_path / "outputs/workbench"
    service = IntakeService(workbench / "intake")
    session = _full(service)
    session = service.materialize_dataset(session.session_id, session.revision)
    passed = session.model_copy(update={"training_preflight": {"status": "passed"}})
    assert next_action(passed) == "preflight_passed"
    return workbench, service, session, passed


def _frozen(tmp_path):
    workbench, service, session, passed = _prepared(tmp_path)
    suite_service = EvalSuiteService(workbench / "evaluation-suites")
    reference = suite_service.freeze(passed)
    bound = passed.model_copy(
        update={"dataset": passed.dataset.model_copy(update={"evaluation_suite": reference})}
    )
    manifest = verify_suite(reference)
    suites = {
        reference["suite_id"]: SuiteEntry(
            reference=dict(reference), anchor=manifest["anchor_dataset"]
        )
    }
    return workbench, service, session, bound, reference, suites


def _run(
    session, version, n=1, *, status="succeeded", created="2026-12-20T00:00:00+00:00", **extra
):
    return {
        "run_id": _run_id(n),
        "session_id": session.session_id,
        "dataset_version": version,
        "status": status,
        "output_dir": f"/tmp/adapter-{n}",
        "created_at": created,
        **extra,
    }


def _report(
    version,
    *,
    n=1,
    adapter="/tmp/adapter-1",
    created="2026-12-20T01:00:00+00:00",
    suite=None,
    purpose="development_only",
    status="completed",
    session_id=None,
):
    dataset = {
        "name": "dataset",
        "version": version,
        "split": "validation",
        "purpose": purpose,
        "row_count": 3,
    }
    if suite is not None:
        dataset["evaluation_suite"] = suite
    if session_id is not None:
        dataset["session_id"] = session_id
    return EvaluationReport(
        evaluation_id=_report_id(n),
        created_at=created,
        dataset=dataset,
        protocol={},
        comparison_key="comparison",
        status=status,
        models=[
            {"label": "本轮", "requested_model": {"adapter_path": adapter}},
            {"label": "基座", "requested_model": {"adapter_path": None}},
        ],
        notes=[],
    )


def _acceptance(
    session,
    n=1,
    *,
    adapter="/tmp/adapter-1",
    status="prepared",
    suite_id=None,
    created="2026-12-20T02:00:00+00:00",
    result=None,
    **extra,
):
    record = {
        "acceptance_id": "ac-" + f"{n:032x}",
        "session_id": session.session_id,
        "created_at": created,
        "status": status,
        "model": {"adapter_path": adapter},
        "model_identity": {},
        "evaluation_suite": {"suite_id": suite_id} if suite_id else {},
        "result": result or {"decision": "pending_run"},
        "exposure_note": "",
        **extra,
    }
    return record


def _iteration(session, suite_id, status, n=1, **extra):
    record = {
        "iteration_id": _iteration_id(n),
        "session_id": session.session_id,
        "status": status,
        "evaluation_suite": {"suite_id": suite_id},
        "created_at": f"2026-12-20T0{n}:00:00+00:00",
        "proposal_dataset_digest": content_digest(session.dataset.model_dump()),
        "new_run_id": None,
        "evaluation_id": None,
        "decision": None,
    }
    record.update(extra)
    return record


def test_identical_titles_never_cross_link_records(tmp_path):
    _, _, _, passed = _prepared(tmp_path)
    twin = passed.model_copy(update={"session_id": OTHER_SESSION})
    assert twin.goal == passed.goal
    stale_preview = twin.dataset.model_copy(update={"source_digest": "0" * 64})
    _ = stale_preview  # keeps the twin identical in title but distinct in identity
    records = TaskRecords(
        runs=(_run(twin, twin.dataset.version, 1, status="failed"),),
        acceptances=(_acceptance(twin, 1, status="needs_business_review"),),
        latest_decisions={
            twin.session_id: {
                "state": "current",
                "outcome": "keep_current_process",
                "next_step": "不启动训练。",
                "decision_id": "d" * 64,
            }
        },
    )
    action = task_action(passed, records)
    assert action.key == "preparation"
    assert action.preparation == "preflight_passed"
    # The twin's own records govern the twin, even with an identical title.
    twin_action = task_action(twin, records)
    assert twin_action.key == "recover_run"
    assert twin_action.anchor == _run_id(1)


def test_prior_success_cannot_hide_a_current_failure(tmp_path):
    _, _, _, passed = _prepared(tmp_path)
    version = passed.dataset.version
    records = TaskRecords(
        runs=(
            _run(passed, version, 1, status="succeeded", created="2026-12-20T00:00:00+00:00"),
            _run(passed, version, 2, status="failed", created="2026-12-20T05:00:00+00:00"),
        ),
        reports=(_report(version, n=1, adapter="/tmp/adapter-1"),),
    )
    action = task_action(passed, records)
    assert action.key == "recover_run"
    assert action.attention is True
    assert action.anchor == _run_id(2)
    # A run on another dataset version cannot govern this branch.
    old = _run(
        passed,
        "old-version",
        3,
        status="failed",
        created="2026-12-20T09:00:00+00:00",
    )
    action = task_action(passed, TaskRecords(runs=(*records.runs, old), reports=records.reports))
    assert action.anchor == _run_id(2)


def test_unrelated_artifacts_do_not_change_the_next_action(tmp_path):
    _, _, _, passed = _prepared(tmp_path)
    version = passed.dataset.version
    run = _run(passed, version, 1)
    base = task_action(passed, TaskRecords(runs=(run,)))
    assert base.key == "compare_dev"
    unrelated = TaskRecords(
        runs=(run,),
        reports=(
            _report(version, n=1, adapter="/tmp/other-adapter"),
            _report(version, n=2, purpose="final_acceptance"),
            _report(version, n=3, status="running"),
            _report("other-version", n=4),
        ),
        acceptances=(_acceptance(passed, 1, adapter="/tmp/other-adapter"),),
        iterations=(_iteration(passed, "a" * 64, "proposed", 1),),
    )
    # An iteration bound to an unverified suite is not silently attributed to this branch.
    assert (
        task_action(passed, TaskRecords(runs=(run,), reports=unrelated.reports)).key
        == "compare_dev"
    )
    assert (
        task_action(passed, TaskRecords(runs=(run,), acceptances=unrelated.acceptances)).key
        == "compare_dev"
    )
    assert task_action(passed, unrelated).key == "review_change"


@pytest.mark.parametrize(
    ("status", "key", "attention", "fragment"),
    [
        ("running", "monitor_run", False, "训练"),
        ("stopping", "monitor_run", False, "停止"),
        ("unknown", "recover_run", True, "核对"),
        ("prepared", "confirm_run", False, "启动"),
        ("blocked", "recover_run", True, "阻断"),
        ("failed", "recover_run", True, "未成功"),
        ("stopped", "recover_run", True, "已停止"),
    ],
)
def test_run_statuses_map_to_monitor_confirm_or_recover(tmp_path, status, key, attention, fragment):
    _, _, _, passed = _prepared(tmp_path)
    version = passed.dataset.version
    action = task_action(passed, TaskRecords(runs=(_run(passed, version, 1, status=status),)))
    assert action.key == key
    assert action.attention is attention
    assert fragment in action.label


def test_paused_and_stopped_iterations_offer_monitoring_or_recovery(tmp_path):
    _, _, _, passed, reference, suites = _frozen(tmp_path)
    version = passed.dataset.version
    run = _run(passed, version, 2, status="succeeded")
    warning = _iteration(passed, reference["suite_id"], "confirmed", 1)
    records = TaskRecords(
        runs=(run,),
        iterations=(warning,),
        suites=suites,
        executions={warning["iteration_id"]: {"status": "awaiting_warning_ack"}},
    )
    action = task_action(passed, records)
    assert action.key == "confirm_warning"
    assert action.attention is True
    stopped_execution = {warning["iteration_id"]: {"status": "stopped"}}
    action = task_action(
        passed,
        TaskRecords(
            runs=records.runs,
            iterations=records.iterations,
            suites=suites,
            executions=stopped_execution,
        ),
    )
    assert action.key == "recover_execution"
    assert action.attention is True
    assert "停止" in action.label


@pytest.mark.parametrize(
    ("status", "key", "fragment"),
    [
        ("proposed", "confirm_iteration", "待确认"),
        ("confirmed", "execute_iteration", "执行"),
        ("preparing", "monitor_iteration", "准备"),
        ("prepared", "confirm_run", "启动"),
        ("running", "monitor_iteration", "等待"),
        ("blocked", "recover_iteration", "处理"),
    ],
)
def test_iteration_lifecycle_states_are_preserved(tmp_path, status, key, fragment):
    _, _, _, passed, reference, suites = _frozen(tmp_path)
    iteration = _iteration(passed, reference["suite_id"], status, 1)
    action = task_action(passed, TaskRecords(iterations=(iteration,), suites=suites))
    assert action.key == key
    assert fragment in action.label


def test_stale_proposal_and_branch_drift_require_review(tmp_path):
    _, _, _, passed, reference, suites = _frozen(tmp_path)
    stale = _iteration(
        passed,
        reference["suite_id"],
        "proposed",
        1,
        proposal_dataset_digest="0" * 64,
    )
    action = task_action(passed, TaskRecords(iterations=(stale,), suites=suites))
    assert action.key == "review_change"
    assert action.attention is True

    current = _iteration(passed, reference["suite_id"], "proposed", 2)
    drifted = _iteration(passed, "b" * 64, "confirmed", 3)
    action = task_action(passed, TaskRecords(iterations=(current, drifted), suites=suites))
    assert action.key == "review_change"
    assert "旧" in action.hint


def test_bound_suite_must_exist_and_match_current_data(tmp_path):
    _, _, _, passed, reference, suites = _frozen(tmp_path)
    missing = passed.model_copy(
        update={
            "dataset": passed.dataset.model_copy(
                update={"evaluation_suite": {**reference, "suite_id": "c" * 64}}
            )
        }
    )
    action = task_action(missing, TaskRecords(suites=suites))
    assert action.key == "review_change"
    assert "缺失" in action.hint

    manifest = verify_suite(reference)
    manifest["instruction"] = "改过的指令"
    manifest["suite_id"] = content_digest(
        {key: value for key, value in manifest.items() if key != "suite_id"}
    )
    root = Path(reference["root"])
    path = root / f"{manifest['suite_id']}.json"
    path.write_text(json.dumps(manifest, ensure_ascii=False), encoding="utf-8")
    changed_reference = {
        **reference,
        "suite_id": manifest["suite_id"],
        "manifest_path": str(path),
    }
    changed_suites = {
        manifest["suite_id"]: SuiteEntry(
            reference=changed_reference, anchor=manifest["anchor_dataset"]
        )
    }
    incompatible = passed.model_copy(
        update={
            "dataset": passed.dataset.model_copy(update={"evaluation_suite": changed_reference})
        }
    )
    action = task_action(incompatible, TaskRecords(suites=changed_suites))
    assert action.key == "review_change"
    assert "不一致" in action.hint

    # A missing unique suite is not a broken link; preparation resumes normally.
    unbound = passed.model_copy(
        update={"dataset": passed.dataset.model_copy(update={"evaluation_suite": None})}
    )
    assert task_action(unbound, TaskRecords()).key == "preparation"


def test_changed_input_or_stale_confirmation_requires_review(tmp_path):
    _, _, _, passed = _prepared(tmp_path)
    changed = passed.model_copy(
        update={"dataset": passed.dataset.model_copy(update={"source_digest": "0" * 64})}
    )
    action = task_action(changed, TaskRecords())
    assert action.key == "review_change"
    assert "变化" in action.hint

    binding = InputConfirmationBinding(
        session_id=passed.session_id,
        source_digests={"main": "f" * 64},
        columns=list(passed.source.columns),
        target="label",
        groups=list(passed.analysis.recipe.group_columns),
        revision=passed.revision,
    )
    confirmation = InputConfirmation(
        prediction_moment="预测发生时",
        available_columns=["text"],
        binding=binding,
    )
    stale = passed.model_copy(update={"input_confirmation": confirmation})
    action = task_action(stale, TaskRecords())
    assert action.key == "review_change"
    assert "输入确认" in action.hint


def test_partially_unreadable_records_are_reported_not_ignored(tmp_path):
    _, _, _, passed = _prepared(tmp_path)
    version = passed.dataset.version
    run = _run(passed, version, 1)
    action = task_action(passed, TaskRecords(runs=(run,), unreadable_runs=1, report_errors=2))
    assert action.key == "review_change"
    assert "训练记录 1 条" in action.hint
    assert "评测报告 2 条" in action.hint

    workbench = tmp_path / "outputs/workbench"
    broken = workbench / "training" / (_run_id(7))
    broken.mkdir(parents=True)
    (broken / "run.json").write_text("{not json", encoding="utf-8")
    loaded = load_task_records(tmp_path, sessions=[passed], read_only=True)
    assert loaded.unreadable_runs == 1
    assert task_action(passed, loaded).key == "review_change"


def test_verified_development_report_awaits_decision_and_decision_settles_it(tmp_path):
    _, _, _, passed, reference, suites = _frozen(tmp_path)
    version = passed.dataset.version
    suite_ref = reference
    run = _run(passed, version, 1)
    report = _report(version, n=1, suite=suite_ref)
    action = task_action(passed, TaskRecords(runs=(run,), reports=(report,), suites=suites))
    assert action.key == "record_decision"
    assert action.anchor == report.evaluation_id

    evaluated = _iteration(
        passed,
        reference["suite_id"],
        "evaluated",
        1,
        new_run_id=run["run_id"],
        evaluation_id=report.evaluation_id,
    )
    action = task_action(
        passed,
        TaskRecords(runs=(run,), reports=(report,), iterations=(evaluated,), suites=suites),
    )
    assert action.key == "record_decision"
    assert action.anchor == report.evaluation_id

    for decision, fragment, attention in [
        ("adopt", "采用", False),
        ("continue", "继续", False),
        ("stop", "停止", False),
        ("insufficient_evidence", "证据不足", True),
    ]:
        decided = _iteration(
            passed,
            reference["suite_id"],
            "decided",
            2,
            new_run_id=run["run_id"],
            evaluation_id=report.evaluation_id,
            decision=decision,
        )
        action = task_action(
            passed,
            TaskRecords(runs=(run,), reports=(report,), iterations=(decided,), suites=suites),
        )
        assert action.key == "decided"
        assert fragment in action.label
        assert action.attention is attention


def test_report_with_wrong_suite_or_unverified_suite_is_not_used(tmp_path):
    _, _, _, passed, reference, suites = _frozen(tmp_path)
    version = passed.dataset.version
    run = _run(passed, version, 1)
    wrong_suite = _report(version, n=1, suite={**reference, "suite_id": "d" * 64})
    action = task_action(passed, TaskRecords(runs=(run,), reports=(wrong_suite,), suites=suites))
    assert action.key == "compare_dev"
    missing_entry = _report(version, n=1, suite=reference)
    action = task_action(passed, TaskRecords(runs=(run,), reports=(missing_entry,)))
    assert action.key == "review_change"
    unbound = passed.model_copy(
        update={"dataset": passed.dataset.model_copy(update={"evaluation_suite": None})}
    )
    action = task_action(unbound, TaskRecords(runs=(run,), reports=(missing_entry,)))
    assert action.key == "compare_dev"


def test_final_acceptance_precedes_development_comparison(tmp_path):
    _, _, _, passed, reference, suites = _frozen(tmp_path)
    version = passed.dataset.version
    suite_id = reference["suite_id"]
    run = _run(passed, version, 1)
    report = _report(version, n=1, suite=reference)
    base = TaskRecords(runs=(run,), reports=(report,), suites=suites)

    cases = [
        ({"status": "prepared"}, "final_acceptance_pending", False, "执行最终验收"),
        ({"status": "running"}, "final_acceptance_pending", False, "进行中"),
        ({"status": "needs_business_review"}, "final_acceptance_review", True, "人工复核"),
        (
            {"status": "completed", "result": {"decision": "passed"}},
            "final_acceptance_outcome",
            False,
            "达到运行前冻结的验收标准",
        ),
        (
            {"status": "blocked", "result": {"decision": "insufficient_evidence"}},
            "final_acceptance_outcome",
            True,
            "未完成",
        ),
    ]
    for overrides, key, attention, fragment in cases:
        acceptance = _acceptance(passed, 1, suite_id=suite_id, **overrides)
        records = TaskRecords(
            runs=base.runs,
            reports=base.reports,
            suites=suites,
            acceptances=(acceptance,),
        )
        action = task_action(passed, records)
        assert action.key == key
        assert action.attention is attention
        assert fragment in action.label or fragment in action.hint

    mismatched = _acceptance(passed, 2, suite_id="e" * 64, status="completed")
    action = task_action(
        passed,
        TaskRecords(
            runs=base.runs,
            reports=base.reports,
            suites=suites,
            acceptances=(mismatched,),
        ),
    )
    assert action.key == "review_change"


def test_no_current_run_reopens_first_decision_or_resumes_preparation(tmp_path):
    _, _, _, passed = _prepared(tmp_path)
    action = task_action(passed, TaskRecords())
    assert action.key == "preparation"
    assert action.preparation == "preflight_passed"
    assert action.label == "数据预检已通过"

    current = TaskRecords(
        latest_decisions={
            passed.session_id: {
                "state": "current",
                "outcome": "run_small_trial",
                "next_step": "继续训练前检查；试验按正常审批进行。",
                "decision_id": "d" * 64,
            }
        }
    )
    action = task_action(passed, current)
    assert action.key == "first_decision"
    assert "小规模训练试验" in action.hint
    assert action.anchor == "d" * 64

    historical = TaskRecords(
        latest_decisions={
            passed.session_id: {
                "state": "historical",
                "outcome": "keep_current_process",
                "stale_reason": "固定评测题已更换。",
                "decision_id": "d" * 64,
            }
        }
    )
    action = task_action(passed, historical)
    assert action.key == "preparation"
    assert action.preparation == "preflight_passed"


def test_saved_keep_decision_does_not_require_model_preflight(tmp_path):
    _, _, session, _ = _prepared(tmp_path)
    assert next_action(session) == "ready_for_training_preflight"
    records = TaskRecords(
        latest_decisions={
            session.session_id: {
                "state": "current",
                "outcome": "keep_current_process",
                "next_step": "不启动训练。",
                "decision_id": "d" * 64,
            }
        }
    )
    action = task_action(session, records)
    assert action.key == "first_decision"
    assert "保留现有流程，不训练" in action.hint
    assert action.preparation == "ready_for_training_preflight" and action.step == 4


def test_historical_decision_and_unverified_iteration_do_not_certify_new_branch(tmp_path):
    _, _, _, passed, reference, suites = _frozen(tmp_path)
    old = _iteration(
        passed,
        reference["suite_id"],
        "decided",
        1,
        actual_dataset={"version": "prior-version"},
        decision="adopt",
    )
    action = task_action(passed, TaskRecords(iterations=(old,), suites=suites))
    assert action.key == "preparation"

    current = _iteration(
        passed,
        reference["suite_id"],
        "evaluated",
        2,
        new_run_id=_run_id(2),
        evaluation_id=_report_id(7),
    )
    action = task_action(
        passed,
        TaskRecords(
            iterations=(current,), suites=suites, runs=(_run(passed, passed.dataset.version, 2),)
        ),
    )
    assert action.key == "recover_iteration"
    assert "报告缺失" in action.hint


def test_direct_decision_reopens_bound_report_and_rejects_changed_evidence(tmp_path):
    _, _, _, passed = _prepared(tmp_path)
    version = passed.dataset.version
    run = _run(passed, version, 1)
    report = _report(version, n=1)
    newer = _report(version, n=2, created="2026-12-20T09:00:00+00:00")
    choice = {
        "kind": "direct_development_decision",
        "status": "decided",
        "session_id": passed.session_id,
        "dataset_version": version,
        "run_id": run["run_id"],
        "evaluation_id": report.evaluation_id,
        "comparison_key": report.comparison_key,
        "evaluation_report_digest": content_digest(asdict(report)),
        "decision_id": "dd-" + "a" * 32,
        "decision": "adopt",
    }
    records = TaskRecords(runs=(run,), reports=(newer, report), development_decisions=(choice,))
    action = task_action(passed, records)
    assert action.key == "decided" and action.anchor == report.evaluation_id
    assert "较新的开发对照" in action.hint
    choice["evaluation_report_digest"] = "0" * 64
    action = task_action(passed, records)
    assert action.key == "record_decision" and action.attention is True
    assert action.anchor == newer.evaluation_id


def test_preparation_progress_is_preserved_for_unfinished_tasks(tmp_path):
    service = IntakeService(tmp_path / "outputs/workbench/intake")
    session = service.create("识别类别", "tickets.csv", "描述,答案\n杯子破损,质量\n".encode())
    action = task_action(session, TaskRecords())
    assert action.key == "preparation"
    assert action.preparation == "awaiting_analysis"
    assert action.label == "待分析目标与数据"


def test_browsing_reads_without_creating_files_or_launching_workers(tmp_path, monkeypatch):
    workbench, _, _, passed, _, _ = _frozen(tmp_path)
    run = _run(passed, passed.dataset.version, 1)
    # A read-only scan must tolerate an unreadable record and change nothing on disk.
    training_dir = workbench / "training" / run["run_id"]
    training_dir.mkdir(parents=True)
    (training_dir / "run.json").write_text("{not json", encoding="utf-8")
    before = {
        str(path.relative_to(tmp_path)): path.read_bytes()
        for path in sorted(tmp_path.rglob("*"))
        if path.is_file()
    }

    def forbidden(*_args, **_kwargs):
        raise AssertionError("browsing must not start a worker")

    from src.tracking.runner import TrainingRunner
    from src.workbench.iteration_execution import IterationExecutionService
    from src.workbench.training_runs import TrainingRunService

    monkeypatch.setattr(TrainingRunService, "start", forbidden)
    monkeypatch.setattr(IterationExecutionService, "start", forbidden)
    monkeypatch.setattr(TrainingRunner, "launch_training", forbidden)

    loaded = load_task_records(tmp_path, sessions=[passed], read_only=True)
    action = task_action(passed, loaded, project_root=tmp_path)
    assert action.key == "review_change"
    assert loaded.unreadable_runs == 1

    after = {
        str(path.relative_to(tmp_path)): path.read_bytes()
        for path in sorted(tmp_path.rglob("*"))
        if path.is_file()
    }
    assert after == before


def test_review_change_keeps_actual_preparation_state_visible(tmp_path):
    _, _, _, passed = _prepared(tmp_path)
    action = task_action(
        passed,
        TaskRecords(store_errors=("acceptance",)),
    )
    assert action.key == "review_change"
    assert action.preparation == "preflight_passed"
    assert action.step == 5
