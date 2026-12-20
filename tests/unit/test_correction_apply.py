"""Approved task corrections become one new revision without mutating evidence."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from src.workbench.correction_apply import CorrectionApplyService
from src.workbench.correction_proposals import ProposalService, resolve_source_binding
from src.workbench.evaluation_suites import (
    EvalSuiteService,
    verify_suite,
    verify_training_membership,
)
from src.workbench.intake_service import IntakeService, next_action
from src.workbench.training_runs import TrainingRunService, _require_verified_labels
from tests.unit.test_correction_proposals import (
    _full,
    _load,
    _write_succeeded_run,
)

PAGE = Path(__file__).resolve().parents[2] / "ui" / "views" / "07_Data_Intake.py"


def _workspace_proposal(tmp_path, **extra):
    intake = IntakeService(tmp_path / "outputs" / "workbench" / "intake")
    session = _full(intake)
    session = intake.materialize_dataset(
        session.session_id,
        session.revision,
        registry_root=tmp_path / "outputs" / "workbench" / "datasets",
    )
    run_id, adapter = _write_succeeded_run(tmp_path, session)
    binding = resolve_source_binding(tmp_path, loaded_adapter=str(adapter))
    assert binding.status == "verified"
    proposals = ProposalService(tmp_path / "outputs" / "workbench" / "corrections" / "proposals")
    values = {
        "input_values": {"内容": "全新的业务文本"},
        "answer": "yes",
        "group_values": {"customer": "c-new", "order": "o-new"},
        "model_output": "no",
    }
    values.update(extra)
    proposal = proposals.create(session, binding, **values)
    service = CorrectionApplyService(intake, tmp_path)
    return intake, session, proposal, service, proposals, run_id, adapter


def _snapshot(root: Path) -> dict[str, bytes]:
    return {
        str(path.relative_to(root)): path.read_bytes()
        for path in sorted(root.rglob("*"))
        if path.is_file()
    }


def _splits(artifact):
    return _load(artifact)


def test_review_is_explicit_and_read_only_then_approved_apply_creates_one_version(tmp_path):
    intake, session, proposal, service, proposals, run_id, adapter = _workspace_proposal(tmp_path)
    before = _snapshot(tmp_path)
    review = service.review(proposal["proposal_id"])
    assert _snapshot(tmp_path) == before
    assert review["status"] == "ready" and review["can_apply"] is True
    assert review["change"]["input"] == "内容: 全新的业务文本"
    assert review["change"]["answer"] == "yes"
    assert review["change"]["answer_origin"] == "explicit_human"
    assert review["source"]["parent_run_id"] == run_id
    assert review["source"]["model_adapter_dir"] == str(adapter)
    assert review["source"]["new_record"]["text"] == "全新的业务文本"
    assert review["source"]["new_row_id"] == "r000010"
    assert review["destination"]["from_version"] == session.dataset.version
    assert review["destination"]["split"] == "train"
    assert review["destination"]["requires_new_preflight"] is True
    assert review["destination"]["requires_label_reverification"] is True
    assert review["destination"]["standalone_new_training_separate"] is True
    assert review["conflicts"] == []

    old_artifact = session.dataset
    old_parts = _splits(old_artifact)
    old_files = {name: Path(path).read_bytes() for name, path in old_artifact.paths.items()}
    old_proposal_files = _snapshot(proposals.root)

    applied = service.apply(
        proposal["proposal_id"],
        expected_revision=session.revision,
        review_digest=review["review_digest"],
        approved=True,
    )
    assert applied["status"] == "applied"
    assert applied["proposal_id"] == proposal["proposal_id"]
    assert applied["after"]["source_row_id"] == "r000010"
    assert applied["after"]["split"] == "train"
    assert applied["after"]["requires_label_reverification"] is True
    assert applied["after"]["requires_new_preflight"] is True
    assert applied["after"]["dataset_version"] != old_artifact.version
    assert applied["after"]["suite_frozen_on_apply"] is True

    final = intake.load(session.session_id)
    assert final.dataset is not None and final.dataset.version != old_artifact.version
    assert next_action(final) == "ready_for_training_preflight"
    assert final.training_preflight is None
    assert not (final.label_verification and final.label_verification.get("verdict") == "verified")
    with pytest.raises(ValueError, match="盲标核验"):
        _require_verified_labels(final, action="准备")

    new_parts = _splits(final.dataset)
    all_new = [row for part in new_parts.values() for row in part]
    assert len(all_new) == len([r for p in old_parts.values() for r in p]) + 1
    matches = [
        row
        for row in new_parts["train"]
        if row["metadata"]["source_row_id"] == "r000010"
        and row["input"] == "内容: 全新的业务文本"
        and row["output"] == "yes"
    ]
    assert len(matches) == 1
    assert not any(
        row["input"] == "内容: 全新的业务文本"
        for split in ("validation", "test")
        for row in new_parts[split]
    )
    # Existing training examples are retained (group rows remain in train).
    old_train_keys = {
        (row["input"], row["output"], row["metadata"]["source_row_id"])
        for row in old_parts["train"]
    }
    new_train_keys = {
        (row["input"], row["output"], row["metadata"]["source_row_id"])
        for row in new_parts["train"]
    }
    assert old_train_keys <= new_train_keys
    # Old immutable files and the parent proposal record remain untouched.
    assert {name: Path(path).read_bytes() for name, path in old_artifact.paths.items()} == old_files
    assert _snapshot(proposals.root) == old_proposal_files

    # Frozen validation/test cases are identical before and after the correction.
    suite_id = applied["after"]["evaluation_suite_id"]
    suite = verify_suite(
        {"suite_id": suite_id, "root": str(final.dataset.evaluation_suite["root"])}
    )
    old_cases = suite["cases"]
    new_cases = verify_suite(final.dataset.evaluation_suite)["cases"]
    assert old_cases == new_cases
    assert new_cases["validation"]
    assert new_cases["test"]

    # The next comparison still anchors on the parent dataset/suite evidence.
    old_snapshot = intake.dataset_snapshot(session.session_id, old_artifact.version)
    assert verify_training_membership(final.dataset.evaluation_suite, old_snapshot)
    assert verify_training_membership(final.dataset.evaluation_suite, final)
    parent_run = TrainingRunService(
        tmp_path / "outputs" / "workbench" / "training",
        project_root=tmp_path,
        read_only=True,
    ).get_status(run_id)
    assert parent_run["status"] == "succeeded"
    assert parent_run["dataset_version"] == old_artifact.version
    assert old_snapshot.dataset.version == old_artifact.version


def test_repeated_clicks_stale_tabs_cancel_and_changed_holdout_cannot_duplicate_or_partially_approve(
    tmp_path,
):
    intake, session, proposal, service, _, _, _ = _workspace_proposal(tmp_path)
    before = _snapshot(tmp_path)
    with pytest.raises(ValueError, match="明确批准"):
        service.apply(
            proposal["proposal_id"],
            expected_revision=session.revision,
            review_digest=service.review(proposal["proposal_id"])["review_digest"],
            approved=False,
        )
    assert _snapshot(tmp_path) == before

    review = service.review(proposal["proposal_id"])
    with pytest.raises(ValueError, match="重新审查"):
        service.apply(
            proposal["proposal_id"],
            expected_revision=session.revision + 7,
            review_digest=review["review_digest"],
            approved=True,
        )
    assert _snapshot(tmp_path) == before
    with pytest.raises(ValueError, match="发生变化|重新审查"):
        service.apply(
            proposal["proposal_id"],
            expected_revision=session.revision,
            review_digest="0" * 64,
            approved=True,
        )
    assert _snapshot(tmp_path) == before

    first = service.apply(
        proposal["proposal_id"],
        expected_revision=session.revision,
        review_digest=review["review_digest"],
        approved=True,
    )
    assert _snapshot(tmp_path) != before
    after_first = _snapshot(tmp_path)
    second = service.apply(
        proposal["proposal_id"],
        expected_revision=session.revision,
        review_digest=review["review_digest"],
        approved=True,
    )
    assert second == first
    assert _snapshot(tmp_path) == after_first
    assert len(service.list_applications(session_id=session.session_id)) == 1
    applied_review = service.review(proposal["proposal_id"])
    assert applied_review["status"] == "already_applied"
    assert applied_review["can_apply"] is False
    assert applied_review["already_applied"]["proposal_id"] == proposal["proposal_id"]
    with pytest.raises(ValueError, match="已经应用"):
        service.apply(
            proposal["proposal_id"],
            expected_revision=intake.load(session.session_id).revision,
            review_digest="f" * 64,
            approved=True,
        )
    assert _snapshot(tmp_path) == after_first
    splits = _splits(intake.load(session.session_id).dataset)
    assert (
        sum(
            1
            for row in splits["train"]
            if row["input"] == "内容: 全新的业务文本" and row["output"] == "yes"
        )
        == 1
    )


def test_changed_holdout_or_task_revision_invalidates_review_before_any_write(tmp_path):
    intake, session, proposal, service, _, _, _ = _workspace_proposal(tmp_path)
    review = service.review(proposal["proposal_id"])
    # Change a frozen validation/test source file after review: holdout membership
    # can no longer be trusted, so the approved digest must be refused.
    old = session.dataset
    test_path = Path(old.paths["test"])
    payload = test_path.read_text(encoding="utf-8").splitlines()
    rows = [json.loads(line) for line in payload if line.strip()]
    rows[0]["output"] = "changed-holdout"
    test_path.write_text(
        "\n".join(json.dumps(row, ensure_ascii=False) for row in rows) + "\n",
        encoding="utf-8",
    )
    before_apply = _snapshot(tmp_path)
    with pytest.raises(ValueError, match="发生变化|重新审查"):
        service.apply(
            proposal["proposal_id"],
            expected_revision=session.revision,
            review_digest=review["review_digest"],
            approved=True,
        )
    assert _snapshot(tmp_path) == before_apply
    assert intake.load(session.session_id).dataset.version == old.version


def test_raw_source_that_cannot_be_reconstructed_stays_pending_and_asks_for_source(tmp_path):
    intake = IntakeService(tmp_path / "outputs" / "workbench" / "intake")
    session = _full(intake, group_columns=["customer"])
    session = intake.materialize_dataset(
        session.session_id,
        session.revision,
        registry_root=tmp_path / "outputs" / "workbench" / "datasets",
    )
    run_id, adapter = _write_succeeded_run(tmp_path, session)
    binding = resolve_source_binding(tmp_path, loaded_adapter=str(adapter))
    proposals = ProposalService(tmp_path / "outputs" / "workbench" / "corrections" / "proposals")
    proposal = proposals.create(
        session,
        binding,
        input_values={"内容": "全新的业务文本"},
        answer="yes",
        group_values={"customer": "c-new"},
    )
    assert proposal["status"] == "pending"
    assert proposal["eligible"] is False
    assert proposal["raw_source"]["supported"] is False
    service = CorrectionApplyService(intake, tmp_path)
    before = _snapshot(tmp_path)
    review = service.review(proposal["proposal_id"])
    assert _snapshot(tmp_path) == before
    assert review["status"] == "blocked"
    assert review["can_apply"] is False
    assert "原始来源" in " ".join(review["blocking_reasons"])
    with pytest.raises(ValueError, match="不能应用"):
        service.apply(
            proposal["proposal_id"],
            expected_revision=session.revision,
            review_digest=review["review_digest"],
            approved=True,
        )
    assert _snapshot(tmp_path) == before


def test_final_test_case_cannot_be_recycled_into_training(tmp_path):
    intake = IntakeService(tmp_path / "outputs" / "workbench" / "intake")
    session = _full(intake)
    registry_root = tmp_path / "outputs" / "workbench" / "datasets"
    session = intake.materialize_dataset(
        session.session_id,
        session.revision,
        registry_root=registry_root,
    )
    # Freeze the current holdout suite before the model exists.
    suite_service = EvalSuiteService(tmp_path / "outputs" / "workbench" / "evaluation-suites")
    reference = suite_service.freeze(session)
    session = intake.materialize_dataset(
        session.session_id,
        session.revision,
        registry_root=registry_root,
        evaluation_suite=reference,
    )
    heldout = _load(session.dataset)["test"][0]
    _, adapter = _write_succeeded_run(tmp_path, session)
    binding = resolve_source_binding(tmp_path, loaded_adapter=str(adapter))
    proposals = ProposalService(tmp_path / "outputs" / "workbench" / "corrections" / "proposals")
    proposal = proposals.create(
        session,
        binding,
        input_values={"内容": heldout["input"].split(": ", 1)[1]},
        answer=heldout["output"],
        group_values={"customer": "c-free", "order": "o-free"},
    )
    assert proposal["checks"]["protected_overlap"] is True
    service = CorrectionApplyService(intake, tmp_path)
    before = _snapshot(tmp_path)
    review = service.review(proposal["proposal_id"])
    assert _snapshot(tmp_path) == before
    assert review["can_apply"] is False
    assert "受保护" in " ".join(review["blocking_reasons"])
    with pytest.raises(ValueError, match="不能应用"):
        service.apply(
            proposal["proposal_id"],
            expected_revision=session.revision,
            review_digest=review["review_digest"],
            approved=True,
        )
    assert _snapshot(tmp_path) == before
    still = _splits(session.dataset)
    assert any(row["input"] == heldout["input"] for row in still["test"])


def test_tampered_proposal_and_application_ledger_are_rejected(tmp_path):
    intake, session, proposal, service, proposals, _, _ = _workspace_proposal(tmp_path)
    path = proposals.root / f"{proposal['proposal_id']}.json"
    raw = json.loads(path.read_text(encoding="utf-8"))
    raw["proposal"]["answer"] = "tampered"
    path.write_text(json.dumps(raw, ensure_ascii=False), encoding="utf-8")
    before = _snapshot(tmp_path)
    with pytest.raises(ValueError, match="哈希"):
        service.review(proposal["proposal_id"])
    assert _snapshot(tmp_path) == before


def test_application_ledger_digest_tamper_is_rejected(tmp_path):
    intake, session, proposal, service, _, _, _ = _workspace_proposal(tmp_path)
    review = service.review(proposal["proposal_id"])
    service.apply(
        proposal["proposal_id"],
        expected_revision=session.revision,
        review_digest=review["review_digest"],
        approved=True,
    )
    ledger_path = service.applications_dir / f"{proposal['proposal_id']}.json"
    raw = json.loads(ledger_path.read_text(encoding="utf-8"))
    raw["after"]["dataset_version"] = "tampered"
    ledger_path.write_text(json.dumps(raw, ensure_ascii=False), encoding="utf-8")
    with pytest.raises(ValueError, match="哈希"):
        service.get_application(proposal["proposal_id"])
    with pytest.raises(ValueError, match="哈希"):
        service.apply(
            proposal["proposal_id"],
            expected_revision=session.revision,
            review_digest=review["review_digest"],
            approved=True,
        )


def _verify_labels(intake, session, *, sample_size=5):
    targets = {row.row_id: row.target for row in session.full_data.preview.rows}
    pending = intake.start_label_verification(
        session.session_id, session.revision, sample_size=sample_size
    )
    answers = {item["row_id"]: targets[item["row_id"]] for item in pending["items"]}
    intake.submit_label_verification(session.session_id, pending["verification_id"], answers)
    loaded = intake.load(session.session_id)
    assert loaded.label_verification["verdict"] == "verified"
    return loaded


def test_applied_correction_stales_old_label_verdict_and_requires_new_checks(tmp_path):
    intake = IntakeService(tmp_path / "outputs" / "workbench" / "intake")
    session = _full(intake)
    session = intake.materialize_dataset(
        session.session_id,
        session.revision,
        registry_root=tmp_path / "outputs" / "workbench" / "datasets",
    )
    session = _verify_labels(intake, session)
    _require_verified_labels(session, action="准备")
    _, adapter = _write_succeeded_run(tmp_path, session)
    binding = resolve_source_binding(tmp_path, loaded_adapter=str(adapter))
    proposals = ProposalService(tmp_path / "outputs" / "workbench" / "corrections" / "proposals")
    proposal = proposals.create(
        session,
        binding,
        input_values={"内容": "全新的业务文本"},
        answer="yes",
        group_values={"customer": "c-new", "order": "o-new"},
    )
    service = CorrectionApplyService(intake, tmp_path)
    review = service.review(proposal["proposal_id"])
    assert review["can_apply"] is True
    service.apply(
        proposal["proposal_id"],
        expected_revision=session.revision,
        review_digest=review["review_digest"],
        approved=True,
    )
    final = intake.load(session.session_id)
    assert final.label_verification is not None
    assert final.label_verification.get("stale") is True
    assert final.label_verification.get("previous_verdict") == "verified"
    with pytest.raises(ValueError, match="盲标核验"):
        _require_verified_labels(final, action="准备")
    assert final.training_preflight is None
    assert next_action(final) == "ready_for_training_preflight"
    # The new independently supplied correction row can serve as fresh blind evidence.
    reverified = _verify_labels(intake, final, sample_size=1)
    _require_verified_labels(reverified, action="准备")


def test_data_intake_page_requires_tick_and_cancel_keeps_data_unchanged(tmp_path, monkeypatch):
    pytest.importorskip("streamlit")
    from streamlit.testing.v1 import AppTest

    import ui.config

    intake, session, proposal, service, _, _, _ = _workspace_proposal(tmp_path)
    monkeypatch.setattr(ui.config, "PROJECT_ROOT", tmp_path)
    page = AppTest.from_file(str(PAGE), default_timeout=30)
    page.run()
    assert not page.exception, [e.message for e in page.exception]
    page.selectbox(key="intake_select").select(session.session_id).run()
    assert not page.exception, [e.message for e in page.exception]
    assert any("审核纠正提案并生成新版本" in item.label for item in page.expander)
    approve = next(b for b in page.button if b.label == "✅ 批准并生成新数据版本")
    assert approve.disabled
    next(c for c in page.checkbox if c.label.startswith("我已核对改动")).check().run()
    assert not page.exception, [e.message for e in page.exception]
    before_cancel = _snapshot(tmp_path)
    next(b for b in page.button if b.label == "取消（保持数据不变）").click().run()
    assert not page.exception, [e.message for e in page.exception]
    assert _snapshot(tmp_path) == before_cancel
    assert intake.load(session.session_id).dataset.version == session.dataset.version
    next(c for c in page.checkbox if c.label.startswith("我已核对改动")).check().run()
    next(b for b in page.button if b.label == "✅ 批准并生成新数据版本").click().run()
    assert not page.exception, [e.message for e in page.exception]
    assert intake.load(session.session_id).dataset.version != session.dataset.version
    assert len(service.list_applications(session_id=session.session_id)) == 1
    assert any("已应用纠正" in item.value for item in page.success)


def test_approved_correction_with_multiline_input_is_appended_as_one_row(tmp_path):
    intake, session, proposal, service, _, _, _ = _workspace_proposal(
        tmp_path, input_values={"内容": "第一行\n第二行"}
    )
    review = service.review(proposal["proposal_id"])
    assert review["can_apply"] is True
    applied = service.apply(
        proposal["proposal_id"],
        expected_revision=session.revision,
        review_digest=review["review_digest"],
        approved=True,
    )
    final = intake.load(session.session_id)
    assert applied["after"]["dataset_version"] == final.dataset.version
    assert any(row["input"] == "内容: 第一行\n第二行" for row in _splits(final.dataset)["train"])


def test_approved_correction_survives_failed_json_receipt_mirror(tmp_path, monkeypatch):
    intake, session, proposal, service, _, _, _ = _workspace_proposal(tmp_path)
    review = service.review(proposal["proposal_id"])

    def fail_mirror(_record):
        raise OSError("simulated mirror failure")

    monkeypatch.setattr(service, "_write_application", fail_mirror)
    first = service.apply(
        proposal["proposal_id"],
        expected_revision=session.revision,
        review_digest=review["review_digest"],
        approved=True,
    )
    restarted = CorrectionApplyService(IntakeService(intake.root), tmp_path)
    assert restarted.get_application(proposal["proposal_id"]) == first
    assert (
        restarted.apply(
            proposal["proposal_id"],
            expected_revision=session.revision,
            review_digest=review["review_digest"],
            approved=True,
        )
        == first
    )
    assert restarted.intake.load(session.session_id).revision == first["after"]["revision"]


def test_correction_revisions_and_receipt_roll_back_together(tmp_path):
    import sqlite3

    intake, session, proposal, service, _, _, _ = _workspace_proposal(tmp_path)
    review = service.review(proposal["proposal_id"])
    with intake._connect() as connection:
        connection.execute(
            "CREATE TABLE correction_applications "
            "(proposal_id TEXT PRIMARY KEY, snapshot TEXT NOT NULL)"
        )
        connection.execute(
            "CREATE TRIGGER fail_receipt BEFORE INSERT ON correction_applications "
            "BEGIN SELECT RAISE(ABORT, 'simulated failure'); END"
        )
    with pytest.raises(sqlite3.IntegrityError, match="simulated failure"):
        service.apply(
            proposal["proposal_id"],
            expected_revision=session.revision,
            review_digest=review["review_digest"],
            approved=True,
        )
    assert intake.load(session.session_id).revision == session.revision
    assert intake.load(session.session_id).dataset.version == session.dataset.version
    assert service.get_application(proposal["proposal_id"]) is None
    with intake._connect() as connection:
        assert (
            connection.execute(
                "SELECT COUNT(*) FROM revisions WHERE id=? AND revision>?",
                (session.session_id, session.revision),
            ).fetchone()[0]
            == 0
        )


def test_clean_sibling_proposals_can_be_freshly_reviewed_without_retraining(tmp_path):
    intake, original, first, service, proposals, run_id, adapter = _workspace_proposal(tmp_path)
    binding = resolve_source_binding(tmp_path, loaded_adapter=str(adapter))
    second = proposals.create(
        original,
        binding,
        input_values={"内容": "第二条独立纠正"},
        answer="no",
        group_values={"customer": "c-second", "order": "o-second"},
    )
    heldout = _splits(original.dataset)["test"][0]
    protected = proposals.create(
        original,
        binding,
        input_values={"内容": "与留出组重叠"},
        answer="yes",
        group_values=heldout["metadata"]["group"],
    )
    assert second["eligible"] is True
    assert protected["status"] == "blocked"

    second_stale_review = service.review(second["proposal_id"])
    review = service.review(first["proposal_id"])
    assert review["can_apply"] and second_stale_review["can_apply"]
    applied = service.apply(
        first["proposal_id"],
        expected_revision=original.revision,
        review_digest=review["review_digest"],
        approved=True,
    )
    middle = intake.load(original.session_id)
    current_cases = verify_suite(middle.dataset.evaluation_suite)["cases"]
    before_second = _snapshot(tmp_path)
    with pytest.raises(ValueError, match="任务已更新"):
        service.apply(
            second["proposal_id"],
            expected_revision=original.revision,
            review_digest=second_stale_review["review_digest"],
            approved=True,
        )
    second_review = service.review(second["proposal_id"])
    assert second_review["can_apply"] is True
    assert second_review["source"]["parent_run_id"] == run_id
    assert second_review["rebase"]["original_revision"] == original.revision
    assert second_review["rebase"]["original_dataset_version"] == original.dataset.version
    assert second_review["rebase"]["current_revision"] == middle.revision
    assert (
        second_review["rebase"]["verified_corrections"][0]["application_digest"]
        == (applied["application_digest"])
    )
    assert second_stale_review["review_digest"] != second_review["review_digest"]
    with pytest.raises(ValueError, match="发生变化"):
        service.apply(
            second["proposal_id"],
            expected_revision=middle.revision,
            review_digest=second_stale_review["review_digest"],
            approved=True,
        )
    with pytest.raises(ValueError, match="明确批准"):
        service.apply(
            second["proposal_id"],
            expected_revision=middle.revision,
            review_digest=second_review["review_digest"],
            approved=False,
        )
    assert not service.review(protected["proposal_id"])["can_apply"]
    assert _snapshot(tmp_path) == before_second

    applied_second = service.apply(
        second["proposal_id"],
        expected_revision=middle.revision,
        review_digest=second_review["review_digest"],
        approved=True,
    )
    final = intake.load(original.session_id)
    assert applied_second["after"]["dataset_version"] == final.dataset.version
    assert applied_second["rebase"] == second_review["rebase"]
    assert verify_suite(final.dataset.evaluation_suite)["cases"] == current_cases
    assert verify_training_membership(final.dataset.evaluation_suite, original)
    assert verify_training_membership(final.dataset.evaluation_suite, final)
    rows = _splits(final.dataset)["train"]
    assert sum(row["input"] == "内容: 全新的业务文本" for row in rows) == 1
    assert sum(row["input"] == "内容: 第二条独立纠正" for row in rows) == 1
    assert len(service.list_applications(session_id=original.session_id)) == 2
    assert not service.review(protected["proposal_id"])["can_apply"]


def test_unrelated_revision_does_not_authorize_correction_rebase(tmp_path):
    intake, original, first, service, proposals, _, adapter = _workspace_proposal(tmp_path)
    second = proposals.create(
        original,
        resolve_source_binding(tmp_path, loaded_adapter=str(adapter)),
        input_values={"内容": "独立纠正"},
        answer="no",
        group_values={"customer": "c-second", "order": "o-second"},
    )
    first_review = service.review(first["proposal_id"])
    service.apply(
        first["proposal_id"],
        expected_revision=original.revision,
        review_digest=first_review["review_digest"],
        approved=True,
    )
    middle = intake.load(original.session_id)
    intake.materialize_dataset(
        middle.session_id,
        middle.revision,
        registry_root=middle.dataset.registry_root,
        evaluation_suite=middle.dataset.evaluation_suite,
    )
    current = intake.load(original.session_id)
    before = _snapshot(tmp_path)
    updated_review = service.review(second["proposal_id"])
    assert not updated_review["can_apply"]
    assert "其他资料修订" in "；".join(updated_review["blocking_reasons"])
    with pytest.raises(ValueError, match="不能应用"):
        service.apply(
            second["proposal_id"],
            expected_revision=current.revision,
            review_digest=updated_review["review_digest"],
            approved=True,
        )
    assert _snapshot(tmp_path) == before


def test_keyless_strip_recipe_can_reconstruct_resubmit_and_apply_correction_batch(
    tmp_path, monkeypatch
):
    from src.workbench import correction_proposals
    from src.workbench.baseline_analysis import propose_baseline_analysis
    from tests.unit.keyless_confirmation import confirm_inputs

    sample = (
        "编号,客户描述,类别\n"
        + "".join(f"S{i},样例问题{i},{'质量' if i % 2 else '物流'}\n" for i in range(8))
    ).encode()
    full = (
        "编号,客户描述,类别\n"
        + "".join(f"F{i},实际问题{i},{'质量' if i % 2 else '物流'}\n" for i in range(12))
    ).encode()
    intake = IntakeService(tmp_path / "outputs" / "workbench" / "intake")
    session = intake.create("根据客户描述判断售后类别", "sample.csv", sample)
    analysis = propose_baseline_analysis(session, target_column="类别", group_columns=("编号",))
    assert [step.operation for step in analysis.recipe.inputs[0].transforms] == ["strip"]
    session = confirm_inputs(intake, session, analysis)
    session = intake.apply_analysis(session, analysis, model="baseline-deterministic")
    session = intake.confirm(session.session_id, session.revision)
    session = intake.validate_full_data(session.session_id, session.revision, "full.csv", full)
    session = intake.confirm_full_data(session.session_id, session.revision)
    session = intake.materialize_dataset(
        session.session_id,
        session.revision,
        registry_root=tmp_path / "outputs" / "workbench" / "datasets",
    )
    _, adapter = _write_succeeded_run(tmp_path, session)
    binding = resolve_source_binding(tmp_path, loaded_adapter=str(adapter))
    proposals = ProposalService(tmp_path / "outputs" / "workbench" / "corrections" / "proposals")
    proposals_input = [
        {
            "input_values": {"客户描述": f"另一条独立问题{i}"},
            "answer": "质量" if i % 2 else "物流",
            "group_values": {"编号": f"N{i}"},
        }
        for i in range(2)
    ]
    with monkeypatch.context() as patch:
        patch.setattr(
            correction_proposals,
            "_raw_support",
            lambda *args: (
                False,
                "当前方案包含字段转换步骤，无法安全还原原始字段值；请补充原始来源资料。",
            ),
        )
        old = [proposals.create(session, binding, **values) for values in proposals_input]
    assert all(record["status"] == "pending" and not record["eligible"] for record in old)
    fresh = [proposals.create(session, binding, **values) for values in proposals_input]
    assert all(record["eligible"] is True for record in fresh)
    assert all(before["proposal_id"] != after["proposal_id"] for before, after in zip(old, fresh))
    assert proposals.create(session, binding, **proposals_input[0]) == fresh[0]
    assert len(proposals.list_proposals()) == 4

    # Supplied text must round-trip to exactly the proposed rendered input.
    padded = proposals.create(
        session,
        binding,
        input_values={"客户描述": "  空白会被去除  "},
        answer="质量",
        group_values={"编号": "PADDED"},
    )
    assert padded["eligible"] is False and not padded["checks"]["recipe_valid"]
    assert "渲染结果不一致" in "；".join(padded["reasons"])

    service = CorrectionApplyService(intake, tmp_path)
    records = []
    version = session
    for proposal in fresh:
        review = service.review(proposal["proposal_id"])
        assert review["can_apply"] is True, review["blocking_reasons"]
        records.append(
            service.apply(
                proposal["proposal_id"],
                expected_revision=version.revision,
                review_digest=review["review_digest"],
                approved=True,
            )
        )
        version = intake.load(session.session_id)
    assert (
        records[1]["rebase"]["verified_corrections"][0]["application_digest"]
        == (records[0]["application_digest"])
    )
    assert records[0]["after"]["frozen_cases_digest"] == records[1]["after"]["frozen_cases_digest"]
    assert all(
        sum(
            row["input"] == f"客户描述: 另一条独立问题{i}"
            for row in _splits(version.dataset)["train"]
        )
        == 1
        for i in range(2)
    )
