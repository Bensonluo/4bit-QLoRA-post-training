"""D3 rehearsal: a full candidate task and a separate keep-incumbent task survive restart.

The scenario is offline and synthetic; it checks workflow continuity, identity and
preserved evidence, never business quality or real adoption.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from src.workbench.artifact_checks import ArtifactCheckService
from src.workbench.artifact_recheck import ArtifactRecheckService
from src.workbench.baseline_export import BaselineExportService
from src.workbench.baseline_import import BaselineImportService
from src.workbench.baseline_scoring import BaselineScoringService
from src.workbench.business_evaluation import EvaluationProtocol
from src.workbench.correction_apply import CorrectionApplyService
from src.workbench.correction_proposals import ProposalService, resolve_source_binding
from src.workbench.delivery_handoff import DeliveryHandoffService, handoff_lines
from src.workbench.evaluation_suites import (
    EvalSuiteService,
    verify_suite,
    verify_training_membership,
)
from src.workbench.intake_service import IntakeService, next_action
from src.workbench.materialize import dataset_is_current
from src.workbench.model_export import export_model, plan_model_export
from src.workbench.pretraining_decision import PretrainingDecisionService
from src.workbench.task_next_action import load_task_records, task_action
from src.workbench.training_runs import TrainingRunService, model_identity
from tests.unit.test_artifact_recheck import _runtime, _runtime_factory
from tests.unit.test_baseline_export import _csv as _data_csv
from tests.unit.test_baseline_import import _csv as _answer_csv
from tests.unit.test_correction_proposals import _write_succeeded_run
from tests.unit.test_data_materialize import _analysis, _load
from tests.unit.test_model_export import _fake_gguf, _tools
from tests.unit.test_product_journey import build_model


def _workbench(project: Path) -> Path:
    return project / "outputs" / "workbench"


def _rows(offset: int = 0) -> list[list[str]]:
    return [
        [
            f"c{offset + index}",
            f"o{offset + index}",
            f"text {offset + index:02d}",
            "类别甲" if index % 3 else "类别乙",
        ]
        for index in range(40)
    ]


def _intake(project: Path, *, read_only: bool = False) -> IntakeService:
    service = IntakeService(_workbench(project) / "intake", read_only=read_only)
    return service


def _decisions(project: Path, *, read_only: bool = False) -> PretrainingDecisionService:
    workbench = _workbench(project)
    return PretrainingDecisionService(
        workbench / "pretraining-decisions",
        scoring_root=workbench / "business-scoring",
        scores_root=workbench / "baseline-scores",
        suites_root=workbench / "evaluation-suites",
        imports_root=workbench / "baseline-imports",
        exports_root=workbench / "baseline-exports",
        read_only=read_only,
    )


def _create_task(project: Path, rows: list[list[str]], tokenizer):
    intake = _intake(project)
    session = intake.create(
        "根据业务文本分类",
        "sample.csv",
        _data_csv([["sample-c", "sample-o", "sample text", "样例类别"]]),
    )
    session = intake.apply_analysis(session, _analysis(["customer", "order"]))
    session = intake.confirm(session.session_id, session.revision)
    session = intake.validate_full_data(
        session.session_id, session.revision, "full.csv", _data_csv(rows)
    )
    session = intake.confirm_full_data(session.session_id, session.revision)
    session = intake.materialize_dataset(
        session.session_id,
        session.revision,
        registry_root=_workbench(project) / "datasets",
    )
    session = intake.preflight_training(session.session_id, session.revision, tokenizer, 64)
    assert session.training_preflight["status"] == "passed"
    suites = EvalSuiteService(_workbench(project) / "evaluation-suites")
    reference = suites.freeze(session)
    return intake, session, suites, reference


def _score_incumbent(project: Path, reference: dict, answers: list[list[str]]) -> dict:
    workbench = _workbench(project)
    suites_root = workbench / "evaluation-suites"
    exports_root = workbench / "baseline-exports"
    imports_root = workbench / "baseline-imports"
    scores_root = workbench / "baseline-scores"
    export_id = BaselineExportService(exports_root).export(
        reference, EvaluationProtocol("classification_exact")
    )["export_id"]
    imports = BaselineImportService(
        imports_root, suites_root, exports_root=exports_root, read_only=False
    )
    saved = imports.save(export_id, "回答.csv", _answer_csv(answers), allow_incomplete=True)
    return BaselineScoringService(scores_root).score(imports, saved["import_id"])


def _make_candidate_exportable(project: Path, adapter: Path) -> None:
    output = adapter
    base = project / "base"
    (base / "config.json").write_text("{}", encoding="utf-8")
    (base / "model.safetensors").write_text("base", encoding="utf-8")
    identity = model_identity(base)
    manifest_path = output / "workbench_manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    manifest["model_identity"] = identity
    manifest_path.write_text(json.dumps(manifest), encoding="utf-8")
    run_path = output.parent / "run.json"
    record = json.loads(run_path.read_text(encoding="utf-8"))
    record["model_identity"] = identity
    run_path.write_text(json.dumps(record), encoding="utf-8")


def _snapshot_files(root: Path) -> dict[str, bytes]:
    return {
        str(path.relative_to(root)): path.read_bytes()
        for path in sorted(root.rglob("*"))
        if path.is_file()
    }


def test_two_task_rehearsal_survives_restart_and_preserves_frozen_evidence(tmp_path, monkeypatch):
    project = tmp_path
    build_model(project / "tiny-model", n_positions=64)
    from transformers import PreTrainedTokenizerFast

    tokenizer = PreTrainedTokenizerFast.from_pretrained(project / "tiny-model")
    # Task one: compare the incumbent, record a trial decision, prepare a candidate,
    # export it, then return after a restart for a correction batch and handoff.
    _, session, suites, reference = _create_task(project, _rows(), tokenizer)
    validation_cases = suites.load(reference)["cases"]["validation"]
    assert validation_cases
    gap = _score_incumbent(project, reference, [])
    assert gap["summary"]["correct"] == 0
    decisions = _decisions(project)
    first_decision = decisions.save(
        session,
        {
            "outcome": "run_small_trial",
            "reason": "现有流程在固定开发题上没有答对，值得做一次小规模训练验证。",
            "evidence": {"kind": "baseline_score", "score_id": gap["score_id"]},
            "intended_improvement": "用已确认的数据训练一个候选模型。",
            "target": f"开发题答对不少于 {len(validation_cases)}/{len(validation_cases)}。",
            "unacceptable_regression": None,
            "cost_assumptions": None,
        },
    )
    assert first_decision["outcome"] == "run_small_trial"
    assert first_decision["state"] == "current"

    run_id, adapter = _write_succeeded_run(project, session)
    _make_candidate_exportable(project, adapter)
    binding = resolve_source_binding(project, loaded_adapter=str(adapter))
    assert binding.status == "verified"
    target = _workbench(project) / "gguf" / run_id
    import src.models.merger as merger

    def merge(adapter, target, **kwargs):
        directory = Path(target)
        directory.mkdir()
        for name, text in {
            "config.json": "{}",
            "model.safetensors": "weights",
            "tokenizer_config.json": "{}",
            "tokenizer.json": "{}",
            "chat_template.jinja": "saved template",
        }.items():
            (directory / name).write_text(text)
        return str(directory)

    monkeypatch.setattr(merger, "merge_adapter_to_dir", merge)
    monkeypatch.setattr("src.utils.gguf_export.convert_to_gguf", _fake_gguf([]))
    runtime = _runtime(project, monkeypatch)
    training = TrainingRunService(_workbench(project) / "training", project_root=project)
    run = training.get_status(run_id)
    assert run["status"] == "succeeded"
    plan = plan_model_export(run, target, export_format="gguf", llama_cpp_dir=_tools(project))
    assert plan["status"] == "ready"
    exported = export_model(plan)
    assert exported["status"] == "exported"

    # Preserve evidence bytes we expect later reads and revisions to leave intact.
    old_dataset = session.dataset
    old_files = {name: Path(path).read_bytes() for name, path in old_dataset.paths.items()}
    old_cases = verify_suite(reference)["cases"]
    old_snapshot = _intake(project, read_only=True).dataset_snapshot(
        session.session_id, old_dataset.version
    )
    decision_path = next((_workbench(project) / "pretraining-decisions").glob("*.json"))
    decision_bytes = decision_path.read_bytes()
    score_path = next((_workbench(project) / "baseline-scores").glob("*.json"))
    score_bytes = score_path.read_bytes()
    run_manifest = Path(run["artifacts"]["manifest"]).read_bytes()

    # Restart: construct fresh service instances and reopen the candidate task.
    restarted = _intake(project)
    reopened = restarted.load(session.session_id)
    reloaded_decisions = _decisions(project)
    reloaded_decision = reloaded_decisions.latest(reopened)
    assert reloaded_decision["decision_id"] == first_decision["decision_id"]
    assert reloaded_decision["state"] == "current"
    reloaded_run = TrainingRunService(
        _workbench(project) / "training", project_root=project, read_only=True
    ).get_status(run_id)
    assert reloaded_run["status"] == "succeeded"

    before_handoff = DeliveryHandoffService(project).summarize(reloaded_run, artifact_dir=target)
    assert before_handoff["run_id"] == run_id
    assert before_handoff["development_decision"]["status"] == "not_recorded"
    assert before_handoff["acceptance"]["status"] == "not_run"
    assert before_handoff["artifact"]["export_verified"] is True
    assert before_handoff["artifact"]["validation"]["status"] == "not_validated"
    check_groups = len({case["metadata"]["group"]["customer"] for case in validation_cases})
    # Exercise the real same-case evaluation/receipt path with a controlled runtime,
    # instead of claiming a match for an unexecuted HF export.
    artifact_check = ArtifactRecheckService(project).recheck(
        reloaded_run,
        artifact_dir=target,
        runtime_path=runtime,
        protocol=EvaluationProtocol("classification_exact", max_new_tokens=2),
        session=reopened,
        runtime_factory=_runtime_factory(reopened, "match"),
    )
    assert artifact_check["outcome"] == "match", artifact_check["issues"]
    receipt = artifact_check["receipt"]
    assert receipt["report_binding"]["evaluation_id"] == artifact_check["report_id"]
    assert receipt["run"]["run_id"] == run_id
    assert receipt["scope"] == "development_only"

    # A new correction batch arrives after the restart: review clean and protected rows.
    proposals = ProposalService(_workbench(project) / "corrections" / "proposals")
    clean = proposals.create(
        reopened,
        binding,
        input_values={"内容": "全新的业务文本"},
        answer="类别甲",
        group_values={"customer": "c-new", "order": "o-new"},
        model_output="未采用模型输出",
    )
    heldout = _load(old_dataset)["test"][0]
    blocked = proposals.create(
        reopened,
        binding,
        input_values={"内容": heldout["input"].split(": ", 1)[1]},
        answer="另一个答案",
        group_values={"customer": "c-hidden", "order": "o-hidden"},
    )
    assert clean["status"] == "pending" and clean["eligible"] is True
    assert blocked["status"] == "blocked" and blocked["checks"]["protected_overlap"] is True
    blocked_view = json.dumps(blocked, ensure_ascii=False)
    heldout_case = old_cases["test"][0]
    assert heldout_case["output"] not in blocked_view
    assert heldout_case["case_id"] not in blocked_view

    applier = CorrectionApplyService(restarted, project)
    review = applier.review(clean["proposal_id"])
    assert review["status"] == "ready" and review["can_apply"] is True
    applied = applier.apply(
        clean["proposal_id"],
        expected_revision=reopened.revision,
        review_digest=review["review_digest"],
        approved=True,
    )
    assert applied["status"] == "applied"
    next_session = restarted.load(session.session_id)
    assert next_session.dataset.version == applied["after"]["dataset_version"]
    assert next_session.dataset.version != old_dataset.version
    assert next_action(next_session) == "ready_for_training_preflight"
    assert dataset_is_current(next_session)
    # Earlier dataset files, frozen cases, candidate run and decision/score records remain intact.
    assert {name: Path(path).read_bytes() for name, path in old_dataset.paths.items()} == old_files
    assert verify_suite(reference)["cases"] == old_cases
    new_suite = verify_suite(next_session.dataset.evaluation_suite)
    assert new_suite["cases"] == old_cases
    assert verify_training_membership(next_session.dataset.evaluation_suite, old_snapshot)
    assert verify_training_membership(next_session.dataset.evaluation_suite, next_session)
    assert decision_path.read_bytes() == decision_bytes
    assert score_path.read_bytes() == score_bytes
    assert Path(reloaded_run["artifacts"]["manifest"]).read_bytes() == run_manifest
    assert (
        _intake(project, read_only=True).dataset_snapshot(session.session_id, old_dataset.version)
        == old_snapshot
    )
    stale_decision = _decisions(project, read_only=True).latest(next_session)
    assert stale_decision["state"] == "historical"
    replayed = applier.apply(
        clean["proposal_id"],
        expected_revision=reopened.revision,
        review_digest=review["review_digest"],
        approved=True,
    )
    assert replayed["application_digest"] == applied["application_digest"]
    assert restarted.load(session.session_id).revision == next_session.revision

    # Reopen the handoff and ledger from disk; the artifact receipt stays bound to the exact file.
    final_run = TrainingRunService(
        _workbench(project) / "training", project_root=project, read_only=True
    ).get_status(run_id)
    handoff = DeliveryHandoffService(project).summarize(final_run, artifact_dir=target)
    assert handoff["artifact"]["validation"]["status"] == "validated"
    assert handoff["artifact"]["validation"]["receipt_id"] == receipt["receipt_id"]
    assert handoff["artifact"]["validation"]["cases"] == len(validation_cases)
    assert handoff["artifact"]["validation"]["groups"] == check_groups
    assert handoff["development_decision"]["status"] == "not_recorded"
    assert handoff["acceptance"]["status"] == "not_run"
    assert handoff["acceptance"]["does_not_certify_exports"] is True
    assert handoff["artifact"]["does_not_inherit_acceptance"] is True
    assert handoff["excludes_final_test_content"] is True
    lines = handoff_lines(handoff)
    development_line = next(line for line in lines if line.startswith("开发决定"))
    acceptance_line = next(line for line in lines if line.startswith("独立验收"))
    artifact_line = next(line for line in lines if line.startswith("导出产物验证"))
    assert len({development_line, acceptance_line, artifact_line}) == 3
    assert "同题开发核验一致" in artifact_line
    check_store = ArtifactCheckService(_workbench(project) / "handoff-checks", read_only=True)
    stored_checks, unreadable = check_store.list_tolerant(run_id)
    assert unreadable == 0 and [item["receipt_id"] for item in stored_checks] == [
        receipt["receipt_id"]
    ]
    dumped = json.dumps(handoff, ensure_ascii=False)
    assert heldout["output"] not in dumped
    assert heldout_case["output"] not in dumped
    assert heldout_case["case_id"] not in dumped
    assert heldout_case["input"] not in dumped

    # Task two: same title, independent data; the incumbent is good enough, so no candidate starts.
    _, session2, suites2, reference2 = _create_task(project, _rows(offset=100), tokenizer)
    assert session2.session_id != session.session_id
    assert reference2["suite_id"] != reference["suite_id"]
    cases2 = suites2.load(reference2)["cases"]["validation"]
    good = _score_incumbent(
        project,
        reference2,
        [[case["case_id"], case["output"]] for case in cases2],
    )
    assert good["summary"]["correct"] == len(cases2) and good["summary"]["expected"] == len(cases2)
    decisions2 = _decisions(project)
    task1_runs_before = TrainingRunService(
        _workbench(project) / "training", project_root=project, read_only=True
    ).list_runs(session.session_id)
    assert [item["run_id"] for item in task1_runs_before] == [run_id]
    run_files_before = _snapshot_files(_workbench(project) / "training")
    # A score from task one cannot justify a decision on task two.
    with pytest.raises(ValueError, match="不属于当前任务"):
        decisions2.save(
            session2,
            {
                "outcome": "keep_current_process",
                "reason": "错误引用了另一个任务的评分。",
                "evidence": {"kind": "baseline_score", "score_id": gap["score_id"]},
            },
        )
    second_decision = decisions2.save(
        session2,
        {
            "outcome": "keep_current_process",
            "reason": "现有流程已在固定开发题上全部答对，没有值得训练验证的缺口。",
            "evidence": {"kind": "baseline_score", "score_id": good["score_id"]},
        },
    )
    assert second_decision["outcome"] == "keep_current_process"
    task2_cases = verify_suite(reference2)["cases"]
    task2_files = {name: Path(path).read_bytes() for name, path in session2.dataset.paths.items()}

    # Restart once more; the keep decision remains durable and no worker/candidate appeared.
    final_intake = _intake(project, read_only=True)
    final_session2 = final_intake.load(session2.session_id)
    reopened_second = _decisions(project, read_only=True).latest(final_session2)
    assert reopened_second["decision_id"] == second_decision["decision_id"]
    assert reopened_second["state"] == "current"
    assert reopened_second["outcome"] == "keep_current_process"
    assert reopened_second["evidence"]["current_process"]["correct"] == len(cases2)
    records2 = load_task_records(project, sessions=[final_session2], read_only=True)
    action2 = task_action(final_session2, records2, project_root=project)
    assert action2.key == "first_decision"
    assert "保留现有流程" in (action2.label + action2.hint)
    assert (
        TrainingRunService(
            _workbench(project) / "training", project_root=project, read_only=True
        ).list_runs(session2.session_id)
        == []
    )
    assert _snapshot_files(_workbench(project) / "training") == run_files_before
    assert verify_suite(reference2)["cases"] == task2_cases
    assert {name: Path(path).read_bytes() for name, path in session2.dataset.paths.items()} == (
        task2_files
    )
    assert len(decisions2.list_decisions(final_session2)) == 1
    # Both tasks keep distinct suite/frozen-case identities after reopening.
    final_task1 = IntakeService(_workbench(project) / "intake", read_only=True).load(
        session.session_id
    )
    assert final_task1.session_id != final_session2.session_id
    assert final_task1.dataset.evaluation_suite["suite_id"] == reference["suite_id"]
    assert final_task1.dataset.evaluation_suite["suite_id"] != reference2["suite_id"]
    assert verify_suite(final_task1.dataset.evaluation_suite)["cases"] == old_cases
    assert verify_suite(reference2)["cases"] == task2_cases
    assert len(decisions2.list_decisions(final_task1)) == 1
