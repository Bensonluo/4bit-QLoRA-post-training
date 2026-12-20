"""Task-bound correction proposals: verify source, validate against recipe, never mutate data."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import pytest

from src.workbench.correction_proposals import (
    ProposalService,
    build_proposal,
    resolve_source_binding,
)
from src.workbench.intake_service import IntakeService
from src.workbench.sources import content_digest
from tests.unit.test_data_materialize import _full, _load


def _task(tmp_path):
    intake = IntakeService(tmp_path / "outputs" / "workbench" / "intake")
    session = _full(intake)
    session = intake.materialize_dataset(
        session.session_id,
        session.revision,
        registry_root=tmp_path / "outputs" / "workbench" / "datasets",
    )
    return intake, session


def _lineage(session, *, run_id="wb-" + "a" * 32, status="succeeded"):
    recipe = session.analysis.recipe
    return {
        "model": {
            "loaded_path": f"/models/{run_id}/model",
            "adapter_dir": f"/models/{run_id}/model",
            "base_model": "base-model",
            "verification": "verified",
        },
        "parent_run": {
            "run_id": run_id,
            "status": status,
            "dataset_version": session.dataset.version,
            "session_revision": session.revision,
            "base_model": "base-model",
        },
        "task": {
            "session_id": session.session_id,
            "revision": session.revision,
            "goal": session.goal,
            "dataset_version": session.dataset.version,
            "instruction": recipe.instruction,
            "recipe_digest": content_digest(recipe.model_dump()),
        },
    }


def _clean(session, lineage, **extra):
    values = {
        "input_values": {"内容": "全新的业务文本"},
        "answer": "yes",
        "group_values": {"customer": "c-new", "order": "o-new"},
    }
    values.update(extra)
    return build_proposal(session, lineage, **values)


def _snapshot(root: Path) -> dict[str, bytes]:
    return {
        str(path.relative_to(root)): path.read_bytes()
        for path in sorted(root.rglob("*"))
        if path.is_file()
    }


def test_clean_proposal_carries_lineage_and_stays_pending_without_mutation(tmp_path):
    _, session = _task(tmp_path)
    before_paths = {p for p in tmp_path.rglob("*") if p.is_file()}
    proposal = _clean(session, _lineage(session), model_output="no")
    assert {p for p in tmp_path.rglob("*") if p.is_file()} == before_paths
    assert proposal["status"] == "pending" and proposal["eligible"] is True
    assert proposal["lineage"]["parent_run"]["run_id"] == "wb-" + "a" * 32
    assert proposal["lineage"]["task"]["session_id"] == session.session_id
    assert proposal["lineage"]["task"]["dataset_version"] == session.dataset.version
    assert proposal["lineage"]["task"]["recipe_digest"] == content_digest(
        session.analysis.recipe.model_dump()
    )
    assert proposal["proposal"]["input"] == "内容: 全新的业务文本"
    assert proposal["proposal"]["answer"] == "yes"
    assert proposal["group_provenance"] == {
        "columns": ["customer", "order"],
        "values": {"customer": "c-new", "order": "o-new"},
        "source": "explicit",
    }
    assert proposal["context"]["model_output"] == "no"
    assert proposal["context"]["answer_origin"] == "explicit_human"
    assert proposal["raw_source"]["supported"] is True
    assert proposal["raw_source"]["values"] == {
        "customer": "c-new",
        "order": "o-new",
        "text": "全新的业务文本",
        "label": "yes",
    }
    payload = {k: v for k, v in proposal.items() if k != "proposal_digest"}
    assert content_digest(payload) == proposal["proposal_digest"]


def test_model_output_is_never_promoted_to_the_reference_answer(tmp_path):
    _, session = _task(tmp_path)
    lineage = _lineage(session)
    for answer in (None, "", "   "):
        with pytest.raises(ValueError, match="明确填写正确答案"):
            build_proposal(
                session,
                lineage,
                input_values={"内容": "全新的业务文本"},
                answer=answer,
                group_values={"customer": "c-new", "order": "o-new"},
                model_output="yes",
            )


def test_protected_overlap_blocks_without_disclosing_heldout_content(tmp_path):
    _, session = _task(tmp_path)
    lineage = _lineage(session)
    parts = _load(session.dataset)
    heldout = parts["test"][0]
    case_id = heldout["metadata"].get("evaluation_case_id", "")
    rendered_answer_conflict = build_proposal(
        session,
        lineage,
        input_values={"内容": heldout["input"].split(": ", 1)[1]},
        answer="different-answer",
        group_values={"customer": "c-new-hidden", "order": "o-new-hidden"},
    )
    assert rendered_answer_conflict["status"] == "blocked"
    assert rendered_answer_conflict["eligible"] is False
    assert rendered_answer_conflict["checks"]["protected_overlap"] is True
    visible = json.dumps(
        {
            "reasons": rendered_answer_conflict["reasons"],
            "checks": rendered_answer_conflict["checks"],
        },
        ensure_ascii=False,
    )
    assert heldout["output"] not in visible
    assert heldout["metadata"]["source_row_id"] not in visible
    if case_id:
        assert case_id not in visible

    shared_group = build_proposal(
        session,
        lineage,
        input_values={"内容": "全新的业务文本"},
        answer="yes",
        group_values=heldout["metadata"]["group"],
    )
    assert shared_group["status"] == "blocked"
    assert shared_group["checks"]["shared_group"] is True
    assert shared_group["checks"]["protected_overlap"] is True
    assert "受保护" in " ".join(shared_group["reasons"])


def test_duplicates_conflicts_and_repeated_inputs_need_review(tmp_path):
    _, session = _task(tmp_path)
    lineage = _lineage(session)
    train = _load(session.dataset)["train"][0]
    text = train["input"].split(": ", 1)[1]
    duplicate = build_proposal(
        session,
        lineage,
        input_values={"内容": text},
        answer=train["output"],
        group_values=train["metadata"]["group"],
    )
    assert duplicate["status"] == "needs_review" and duplicate["eligible"] is False
    assert duplicate["checks"]["duplicate"] is True
    assert duplicate["checks"]["repeated_rendered_input"] is True
    assert duplicate["checks"]["protected_overlap"] is False
    conflict = build_proposal(
        session,
        lineage,
        input_values={"内容": text},
        answer="其他答案",
        group_values=train["metadata"]["group"],
    )
    assert conflict["status"] == "needs_review" and conflict["eligible"] is False
    assert conflict["checks"]["conflict"] is True
    assert conflict["checks"]["repeated_rendered_input"] is True
    # A repeated rendered input already in the task data is never silently accepted.
    assert not any(reason.startswith("与受保护") for reason in conflict["reasons"])


def test_missing_or_ambiguous_grouping_and_task_need_review(tmp_path):
    _, session = _task(tmp_path)
    lineage = _lineage(session)
    missing_group = build_proposal(
        session,
        lineage,
        input_values={"内容": "全新的业务文本"},
        answer="yes",
        group_values={"customer": "c-new"},
    )
    assert missing_group["status"] == "needs_review"
    assert missing_group["checks"]["group_complete"] is False
    assert missing_group["group_provenance"] is None
    assert "业务分组" in " ".join(missing_group["reasons"])

    wrong_task = _lineage(session)
    wrong_task["task"]["session_id"] = "0" * 32
    ambiguous = build_proposal(
        session,
        wrong_task,
        input_values={"内容": "全新的业务文本"},
        answer="yes",
        group_values={"customer": "c-new", "order": "o-new"},
    )
    assert ambiguous["status"] == "needs_review"
    assert ambiguous["checks"]["task_binding_verified"] is False
    unverified = _lineage(session)
    unverified["model"]["verification"] = "unverified"
    unverified["parent_run"] = None
    stale = build_proposal(
        session,
        unverified,
        input_values={"内容": "全新的业务文本"},
        answer="yes",
        group_values={"customer": "c-new", "order": "o-new"},
    )
    assert stale["status"] == "needs_review" and stale["eligible"] is False


def test_recipe_validation_rejects_bad_input_and_answer(tmp_path):
    _, session = _task(tmp_path)
    lineage = _lineage(session)
    bad_input = build_proposal(
        session,
        lineage,
        input_values={"其他字段": "x"},
        answer="yes",
        group_values={"customer": "c-new", "order": "o-new"},
    )
    assert bad_input["status"] == "needs_review"
    assert bad_input["checks"]["recipe_valid"] is False
    empty_answer = build_proposal(
        session,
        lineage,
        input_text="内容: 全新的业务文本",
        answer="yes",
        group_values={"customer": "c-new", "order": "o-new"},
    )
    assert empty_answer["status"] == "pending" and empty_answer["eligible"] is True
    bad_text = build_proposal(
        session,
        lineage,
        input_text="前缀不对: 全新的业务文本",
        answer="yes",
        group_values={"customer": "c-new", "order": "o-new"},
    )
    assert bad_text["status"] == "needs_review"
    assert bad_text["checks"]["recipe_valid"] is False


def test_raw_reconstruction_unsupported_stays_pending_and_asks_for_source(tmp_path):
    intake = IntakeService(tmp_path / "outputs" / "workbench" / "intake")
    session = _full(intake, group_columns=["customer"])
    session = intake.materialize_dataset(
        session.session_id,
        session.revision,
        registry_root=tmp_path / "outputs" / "workbench" / "datasets",
    )
    proposal = build_proposal(
        session,
        _lineage(session),
        input_values={"内容": "全新的业务文本"},
        answer="yes",
        group_values={"customer": "c-new"},
    )
    assert proposal["status"] == "pending"
    assert proposal["eligible"] is False
    assert proposal["checks"]["group_complete"] is True
    assert proposal["checks"]["raw_source_supported"] is False
    assert "原始来源" in " ".join(proposal["reasons"])


def test_service_persists_immutably_and_deduplicates_repeat_submission(tmp_path):
    intake, session = _task(tmp_path)
    root = tmp_path / "outputs" / "workbench" / "corrections" / "proposals"
    service = ProposalService(root)
    _, adapter = _write_succeeded_run(tmp_path, session)
    binding = resolve_source_binding(tmp_path, loaded_adapter=str(adapter))
    first = service.create(
        session,
        binding,
        input_values={"内容": "全新的业务文本"},
        answer="yes",
        group_values={"customer": "c-new", "order": "o-new"},
    )
    snapshot = _snapshot(root)
    second = service.create(
        session,
        binding,
        input_values={"内容": "全新的业务文本"},
        answer="yes",
        group_values={"customer": "c-new", "order": "o-new"},
    )
    assert first == second
    assert _snapshot(root) == snapshot
    assert service.list_proposals() == [first]
    assert service.get(first["proposal_id"]) == first
    # Tampering with a stored proposal is rejected instead of silently trusted.
    path = root / f"{first['proposal_id']}.json"
    record = json.loads(path.read_text(encoding="utf-8"))
    record["proposal"]["answer"] = "tampered"
    path.write_text(json.dumps(record, ensure_ascii=False), encoding="utf-8")
    with pytest.raises(ValueError, match="哈希"):
        service.get(first["proposal_id"])


def _write_succeeded_run(
    root: Path, session, *, base_model: str = "base-model"
) -> tuple[str, Path]:
    run_id = "wb-" + "b" * 32
    directory = root / "outputs" / "workbench" / "training" / run_id
    output = directory / "model"
    output.mkdir(parents=True)
    base_dir = root / "base"
    base_dir.mkdir()
    (output / "adapter_config.json").write_text(
        json.dumps({"base_model_name_or_path": str(base_dir)}), encoding="utf-8"
    )
    (output / "adapter_model.bin").write_bytes(b"weights")
    (output / "tokenizer_config.json").write_bytes(b"tokenizer")
    (output / "workbench_metrics.json").write_text("{}", encoding="utf-8")
    files = {}
    for key, name in (
        ("adapter_config", "adapter_config.json"),
        ("adapter_weights", "adapter_model.bin"),
        ("tokenizer_config", "tokenizer_config.json"),
        ("metrics", "workbench_metrics.json"),
    ):
        path = output / name
        files[key] = {
            "path": str(path),
            "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
        }
    manifest = {
        "run_id": run_id,
        "dataset_version": session.dataset.version,
        "config_digest": content_digest({}),
        "model_identity": {"path": str(base_dir), "weights": ["fixture"]},
        "files": files,
    }
    manifest_path = output / "workbench_manifest.json"
    manifest_path.write_text(json.dumps(manifest), encoding="utf-8")
    record = {
        "run_id": run_id,
        "session_id": session.session_id,
        "session_revision": session.revision,
        "dataset_version": session.dataset.version,
        "model_path": str(base_dir),
        "output_dir": str(output),
        "status": "prepared",
        "config": None,
        "preflight": None,
        "artifacts": {},
        "metrics": {},
        "plan_trace": [],
        "failure": None,
        "config_digest": manifest["config_digest"],
        "model_identity": manifest["model_identity"],
    }
    (directory / "run.json").write_text(json.dumps(record), encoding="utf-8")
    result = {
        "run_id": run_id,
        "status": "succeeded",
        "metrics": {},
        "artifacts": {
            **{
                key: str(path)
                for key, path in [
                    ("adapter_config", output / "adapter_config.json"),
                    ("adapter_weights", output / "adapter_model.bin"),
                    ("tokenizer_config", output / "tokenizer_config.json"),
                    ("metrics", output / "workbench_metrics.json"),
                ]
            },
            "manifest": str(manifest_path),
        },
    }
    (directory / "result.json").write_text(json.dumps(result), encoding="utf-8")
    return run_id, output


def test_binding_verifies_run_task_identity_and_merged_source(tmp_path, monkeypatch):
    _, session = _task(tmp_path)
    run_id, adapter = _write_succeeded_run(tmp_path, session)
    binding = resolve_source_binding(tmp_path, loaded_adapter=str(adapter))
    assert binding.status == "verified" and binding.session.session_id == session.session_id
    lineage = binding.lineage()
    assert lineage["parent_run"]["run_id"] == run_id
    assert lineage["task"]["dataset_version"] == session.dataset.version
    assert lineage["task"]["instruction"] == session.analysis.recipe.instruction

    merged = tmp_path / "outputs" / "merged" / "release"
    merged.mkdir(parents=True)
    (merged / "merge_source.json").write_text(
        json.dumps({"adapter_dir": str(adapter), "base_model": str(tmp_path / "base")}),
        encoding="utf-8",
    )
    merged_binding = resolve_source_binding(tmp_path, loaded_base=str(merged))
    assert merged_binding.status == "needs_review"
    assert merged_binding.session is None

    from src.workbench.model_export import export_model, plan_model_export
    from src.workbench.training_runs import TrainingRunService, model_identity
    from tests.unit.test_delivery_handoff import _install_fake_merger

    base = tmp_path / "base"
    (base / "config.json").write_text("{}", encoding="utf-8")
    (base / "model.safetensors").write_text("base", encoding="utf-8")
    identity = model_identity(base)
    for path in (adapter / "workbench_manifest.json", adapter.parent / "run.json"):
        record = json.loads(path.read_text(encoding="utf-8"))
        record["model_identity"] = identity
        path.write_text(json.dumps(record), encoding="utf-8")
    verified = tmp_path / "outputs" / "merged" / "verified"
    _install_fake_merger(monkeypatch)
    run = TrainingRunService(
        tmp_path / "outputs" / "workbench" / "training", project_root=tmp_path
    ).get_status(run_id)
    assert export_model(plan_model_export(run, verified))["status"] == "exported"
    verified_binding = resolve_source_binding(tmp_path, loaded_base=str(verified))
    assert verified_binding.status == "verified"
    assert verified_binding.lineage()["parent_run"]["run_id"] == run_id
    (verified / "model.safetensors").write_text("tampered", encoding="utf-8")
    assert resolve_source_binding(tmp_path, loaded_base=str(verified)).status == "needs_review"


def test_binding_marks_standalone_model_and_mismatched_base_unverified(tmp_path):
    intake, session = _task(tmp_path)
    standalone = tmp_path / "outputs" / "sft" / "run-legacy"
    standalone.mkdir(parents=True)
    (standalone / "adapter_config.json").write_text(
        json.dumps({"base_model_name_or_path": "base-model"}), encoding="utf-8"
    )
    binding = resolve_source_binding(tmp_path, loaded_adapter=str(standalone))
    assert binding.status == "unverified"
    assert binding.lineage()["parent_run"] is None
    assert "未验证" in " ".join(binding.reasons)

    run_id, adapter = _write_succeeded_run(tmp_path, session)
    (adapter / "adapter_config.json").write_text(
        json.dumps({"base_model_name_or_path": "different-base"}), encoding="utf-8"
    )
    mismatch = resolve_source_binding(tmp_path, loaded_adapter=str(adapter))
    assert mismatch.status == "needs_review"
    assert mismatch.session is None


def test_chat_task_proposal_action_saves_pending_without_mutation(tmp_path, monkeypatch):
    """C5 UI action: a verified task model records a pending proposal only."""
    pytest.importorskip("streamlit")
    from streamlit.testing.v1 import AppTest

    import src.inference.chat_engine as chat_engine
    import ui.config

    intake, session = _task(tmp_path)
    _, adapter = _write_succeeded_run(tmp_path, session)
    before = _snapshot(tmp_path / "outputs" / "workbench")
    monkeypatch.setattr(chat_engine, "load_chat_model", lambda base, adapter: (object(), object()))
    at = AppTest.from_file(
        str(Path(__file__).resolve().parents[2] / "ui" / "app.py"), default_timeout=60
    )
    at.run()
    monkeypatch.setattr(ui.config, "PROJECT_ROOT", tmp_path)
    at.session_state["chat_request"] = str(adapter)
    at = at.switch_page("views/06_Chat.py").run()
    assert not at.exception, [e.message for e in at.exception]
    assert any("任务纠正提案" in e.label for e in at.expander)
    next(t for t in at.text_input if "模型输入" in t.label and "内容" in t.label).set_value(
        "全新的业务文本"
    ).run()
    next(t for t in at.text_input if t.label == "正确答案（必须由了解业务的人明确填写）").set_value(
        "yes"
    ).run()
    next(t for t in at.text_input if "业务分组" in t.label and "customer" in t.label).set_value(
        "c-new"
    ).run()
    next(t for t in at.text_input if "业务分组" in t.label and "order" in t.label).set_value(
        "o-new"
    ).run()
    next(b for b in at.button if b.label == "📝 登记纠正提案（待审）").click().run()
    assert not at.exception, [e.message for e in at.exception]
    assert any("待审提案" in s.value for s in at.success)
    root = tmp_path / "outputs" / "workbench" / "corrections" / "proposals"
    stored = list(root.glob("cp-*.json"))
    assert len(stored) == 1
    record = json.loads(stored[0].read_text(encoding="utf-8"))
    assert record["status"] == "pending" and record["eligible"] is True
    # Existing task/training records are unchanged; only the proposal was added.
    after = _snapshot(tmp_path / "outputs" / "workbench")
    new_files = set(after) - set(before)
    assert new_files == {str(stored[0].relative_to(tmp_path / "outputs" / "workbench"))}
    assert all(after[key] == before[key] for key in before)
    assert not (tmp_path / "outputs" / "corrections").exists()


def test_duplicate_check_is_scoped_to_task_and_stale_revision_needs_review(tmp_path):
    _, first = _task(tmp_path / "first")
    _, second = _task(tmp_path / "second")
    other = _clean(first, _lineage(first))
    assert _clean(second, _lineage(second), existing_proposals=[other])["eligible"] is True
    stale = _lineage(second)
    stale["task"]["revision"] -= 1
    assert _clean(second, stale)["status"] == "needs_review"


def test_incomplete_proposal_can_be_reentered_with_correct_group_after_review(tmp_path):
    _, session = _task(tmp_path)
    lineage = _lineage(session)
    incomplete = _clean(session, lineage, group_values={"customer": "c-new"})
    assert incomplete["eligible"] is False
    repaired = _clean(session, lineage, existing_proposals=[incomplete])
    assert repaired["eligible"] is True and repaired["checks"]["duplicate"] is False
    conflicting = _clean(session, lineage, answer="no", existing_proposals=[repaired])
    assert conflicting["checks"]["conflict"] is True
    # A valid contrary human answer is meaningful even if it cannot be appended.
    assert _clean(session, lineage, existing_proposals=[conflicting])["checks"]["conflict"] is True


def test_rehashed_proposal_with_invalid_answer_context_is_refused(tmp_path):
    _, session = _task(tmp_path)
    _, adapter = _write_succeeded_run(tmp_path, session)
    proposals = ProposalService(tmp_path / "outputs" / "workbench" / "corrections" / "proposals")
    proposal = proposals.create(
        session,
        resolve_source_binding(tmp_path, loaded_adapter=str(adapter)),
        input_values={"内容": "测试新的业务记录"},
        answer="yes",
        group_values={"customer": "c-new", "order": "o-new"},
    )
    path = proposals.root / f"{proposal['proposal_id']}.json"
    invalid = dict(proposal)
    invalid["context"] = ["not an object"]
    invalid["proposal_digest"] = content_digest(
        {key: value for key, value in invalid.items() if key != "proposal_digest"}
    )
    path.write_text(json.dumps(invalid, ensure_ascii=False), encoding="utf-8")
    with pytest.raises(ValueError, match="格式不正确"):
        proposals.get(proposal["proposal_id"])
    assert proposals.list_proposals_tolerant() == ([], 1)
