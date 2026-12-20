"""D1 delivery handoff: development, acceptance and exported-artifact facts stay separate."""

from __future__ import annotations

import json
import sys
from dataclasses import asdict
from pathlib import Path
from types import ModuleType

import pytest

from src.workbench.artifact_checks import ArtifactCheckService
from src.workbench.business_evaluation import (
    EvaluationReport,
    _model_identity,
    comparison_key,
    evaluation_metrics,
)
from src.workbench.delivery_handoff import (
    DeliveryHandoffService,
    build_handoff_summary,
    handoff_lines,
)
from src.workbench.model_export import export_model, plan_model_export
from src.workbench.sources import content_digest
from tests.unit.test_model_export import _make_run


def _install_fake_merger(monkeypatch, *, payload: str = "w"):
    module = ModuleType("src.models.merger")

    def merge(adapter_dir, output_dir, base_model_name=None, dtype="bfloat16"):
        out = Path(output_dir)
        out.mkdir(parents=True, exist_ok=True)
        (out / "config.json").write_text("{}", encoding="utf-8")
        (out / "model.safetensors").write_text(payload, encoding="utf-8")
        return str(out)

    module.merge_adapter_to_dir = merge
    monkeypatch.setitem(sys.modules, "src.models.merger", module)


def _export(run, target, monkeypatch, *, payload="w", trial_export=False):
    _install_fake_merger(monkeypatch, payload=payload)
    plan = plan_model_export(run, target, export_format="hf", trial_export=trial_export)
    return plan, export_model(plan)


def _adapter_identity(run):
    base = _model_identity(Path(run["model_path"]).resolve())
    adapter = _model_identity(Path(run["output_dir"]).resolve())
    return {"base": base, "adapter": adapter}


def _dev_report(run, *, report_id="1" * 32, status="completed", rows=None):
    rows = rows or [
        {
            "index": 0,
            "prompt": "q1",
            "source": {"group": {"entity": "A"}},
            "expected": "secret-final-answer",
            "output": "secret-final-answer",
        },
        {
            "index": 1,
            "prompt": "q2",
            "source": {"group": {"entity": "A"}},
            "expected": "secret-final-answer-2",
            "output": "secret-final-answer-2",
        },
        {
            "index": 2,
            "prompt": "q3",
            "source": {"group": {"entity": "B"}},
            "expected": "secret-final-answer-3",
            "output": "secret-final-answer-3",
        },
    ]
    rows = [
        {
            **row,
            "status": "scored",
            "correct": True,
            "field_scores": {},
            "truncated": False,
            "generated_tokens": None,
        }
        for row in rows
    ]
    dataset = {
        "version": run["dataset_version"],
        "purpose": "development_only",
        "split": "validation",
        "row_count": len(rows),
        "evaluation_suite": {"suite_id": "dev-suite", "cases_digest": "cases"},
    }
    protocol = {
        "scorer": "classification_exact",
        "evaluation_key": "key",
        "prompt_digest": content_digest([row["prompt"] for row in rows]),
        "answers_digest": content_digest([row["expected"] for row in rows]),
    }
    return EvaluationReport(
        evaluation_id=report_id,
        created_at="2026-12-20T01:00:00+00:00",
        dataset=dataset,
        protocol=protocol,
        comparison_key=comparison_key(dataset, protocol),
        status=status,
        models=[
            {
                "label": "本轮微调",
                "requested_model": {"adapter_path": run["output_dir"]},
                "identity": _adapter_identity(run),
                "rows": rows,
                "metrics": evaluation_metrics(rows, protocol, len(rows)),
            }
        ],
        notes=[],
    )


def _iteration(run, report, *, decision="adopt", status="decided", digest=None):
    return {
        "iteration_id": "it-" + "2" * 32,
        "session_id": run["session_id"],
        "new_run_id": run["run_id"],
        "evaluation_suite": report.dataset["evaluation_suite"],
        "evaluation_id": report.evaluation_id,
        "evaluation_report_digest": content_digest(asdict(report)) if digest is None else digest,
        "decision": decision,
        "decision_reason": "开发集同题表现符合预期",
        "status": status,
        "created_at": "2026-12-20T02:00:00+00:00",
        "hypothesis": "加入更多样本",
    }


def _acceptance(run, *, status="completed", decision="passed", **extra):
    report = asdict(_dev_report(run))
    report["dataset"].update(purpose="final_acceptance", split="test")
    report["comparison_key"] = comparison_key(report["dataset"], report["protocol"])
    return {
        "acceptance_id": "ac-" + "3" * 32,
        "session_id": run["session_id"],
        "created_at": "2026-12-20T03:00:00+00:00",
        "status": status,
        "model": {
            "label": "待验收模型",
            "base_model": str(Path(run["model_path"]).resolve()),
            "adapter_path": str(Path(run["output_dir"]).resolve()),
        },
        "model_identity": _adapter_identity(run),
        "report": report,
        "report_digest": content_digest(report),
        "criteria": {"metric": "exact_match", "minimum_score": 0.9, "minimum_cases": 4},
        "case_count": 4,
        "result": {
            "decision": decision,
            "accepted_cases": 4,
            "total_cases": 4,
            "score": 1.0,
            "independent_groups": 2,
        },
        **extra,
    }


def _build(
    run,
    *,
    artifact_dir=None,
    iterations=(),
    reports=(),
    acceptances=(),
    checks=(),
    unreadable=0,
    development_decisions=(),
):
    return build_handoff_summary(
        run,
        session_goal="识别工单类别",
        iterations=list(iterations),
        reports=list(reports),
        acceptances=list(acceptances),
        checks=list(checks),
        unreadable_checks=unreadable,
        development_decisions=list(development_decisions),
        artifact_dir=artifact_dir,
    )


def test_summary_keeps_development_acceptance_and_artifact_distinct(tmp_path, monkeypatch):
    run = _make_run(tmp_path)
    target = tmp_path / "merged" / "wb-x"
    _, exported = _export(run, target, monkeypatch)
    assert exported["status"] == "exported"
    report = _dev_report(run)
    summary = _build(
        run,
        artifact_dir=target,
        iterations=[_iteration(run, report)],
        reports=[report],
        acceptances=[_acceptance(run)],
    )
    dev = summary["development_decision"]
    acc = summary["acceptance"]
    art = summary["artifact"]
    assert dev["status"] == "adopted" and dev["decision"] == "adopt"
    assert dev["evaluation"]["cases"] == 3 and dev["evaluation"]["groups"] == 2
    assert acc["status"] == "passed" and acc["identity_current"] is True
    assert acc["does_not_certify_exports"] is True
    assert acc["applies_to"] == "tested_model_only"
    assert art["export_verified"] is True
    assert art["validation"]["status"] == "not_validated"
    assert art["does_not_inherit_acceptance"] is True
    assert "同题开发核验" in summary["next_check"]
    assert summary["excludes_final_test_content"] is True
    dumped = json.dumps(summary, ensure_ascii=False)
    assert "secret-final-answer" not in dumped
    lines = handoff_lines(summary)
    assert any("开发决定" in line and "只针对测试版本" in line for line in lines)
    assert any("独立验收" in line and "不认证合并/量化" in line for line in lines)
    assert any("导出产物验证" in line and "尚未对该导出产物" in line for line in lines)


def test_trial_export_is_clearly_labeled(tmp_path, monkeypatch):
    run = _make_run(tmp_path)
    target = tmp_path / "merged" / "trial"
    plan, result = _export(run, target, monkeypatch, trial_export=True)
    assert plan["trial_export"] is True and result["trial_export"] is True
    evidence = json.loads((target / "export_evidence.json").read_text(encoding="utf-8"))
    assert evidence["trial_export"] is True
    summary = _build(run, artifact_dir=target)
    assert summary["artifact"]["trial_export"] is True
    assert summary["artifact"]["export_verified"] is True
    assert any("试用导出" in line for line in handoff_lines(summary))
    repeat = export_model(
        plan_model_export(run, target, export_format="hf", trial_export=True, _verify_content=True)
    )
    assert repeat["status"] == "already_exported" and repeat["trial_export"] is True
    regular = plan_model_export(run, target, export_format="hf", trial_export=False)
    assert regular["status"] == "target_conflict"


def test_receipt_binds_exact_artifact_and_rejects_other_or_tampered(tmp_path, monkeypatch):
    run = _make_run(tmp_path)
    target = tmp_path / "merged" / "wb-x"
    _export(run, target, monkeypatch)
    base = _build(run, artifact_dir=target)
    identity = base["artifact"]["identity"]
    ledger = ArtifactCheckService(tmp_path / "checks", read_only=False)
    # The old format accepted a standalone claimed match. Recreate that legacy
    # receipt with a consistent digest and ensure it remains readable, never validated.
    with pytest.raises(ValueError, match="已保存"):
        ledger.record(run, identity, outcome="match", cases=3, groups=2)
    receipt = ledger.record(run, identity, outcome="incomplete", cases=3, groups=2)
    receipt["outcome"] = "match"
    receipt["receipt_digest"] = content_digest(
        {k: v for k, v in receipt.items() if k != "receipt_digest"}
    )
    (ledger.root / f"{receipt['receipt_id']}.json").write_text(json.dumps(receipt))
    checks, unreadable = ledger.list_tolerant(run["run_id"])
    assert unreadable == 0 and [item["receipt_id"] for item in checks] == [receipt["receipt_id"]]
    matched = _build(
        run,
        artifact_dir=target,
        checks=checks,
        iterations=[_iteration(run, _dev_report(run))],
        reports=[_dev_report(run)],
        acceptances=[_acceptance(run)],
    )
    assert matched["artifact"]["validation"]["status"] == "not_validated"
    assert any("缺少可复核" in text for text in matched["artifact"]["limitations"])
    assert "单独运行同题开发核验" in matched["next_check"]

    other_target = tmp_path / "merged" / "other"
    _export(run, other_target, monkeypatch, payload="different")
    other = _build(run, artifact_dir=other_target, checks=checks)
    assert other["artifact"]["validation"]["status"] == "not_validated"
    assert any("拒绝沿用" in line for line in other["artifact"]["limitations"])

    (target / "model.safetensors").write_text("tampered", encoding="utf-8")
    tampered = _build(run, artifact_dir=target, checks=checks)
    assert tampered["artifact"]["export_verified"] is False
    assert tampered["artifact"]["validation"]["status"] == "not_validated"

    (target / "model.safetensors").write_text("w", encoding="utf-8")
    receipt_path = ledger.root / f"{receipt['receipt_id']}.json"
    data = json.loads(receipt_path.read_text(encoding="utf-8"))
    data["outcome"] = "divergence"
    receipt_path.write_text(json.dumps(data), encoding="utf-8")
    damaged, bad = ledger.list_tolerant(run["run_id"])
    assert damaged == [] and bad == 1
    after = _build(run, artifact_dir=target, checks=damaged, unreadable=bad)
    assert after["artifact"]["validation"]["status"] == "not_validated"
    assert any("无法验证" in line for line in after["artifact"]["limitations"])


def test_incomplete_evaluation_and_legacy_export_stay_visible(tmp_path):
    run = _make_run(tmp_path)
    legacy = tmp_path / "legacy-merged"
    legacy.mkdir()
    (legacy / "config.json").write_text("{}", encoding="utf-8")
    (legacy / "model.safetensors").write_text("w", encoding="utf-8")
    report = _dev_report(run, status="completed_with_failures")
    pending_iteration = _iteration(run, report, decision=None, status="confirmed")
    pending_acceptance = _acceptance(
        run,
        status="prepared",
        decision="pending_run",
        result={"decision": "pending_run"},
    )
    summary = _build(
        run,
        artifact_dir=legacy,
        iterations=[pending_iteration],
        reports=[report],
        acceptances=[pending_acceptance],
    )
    assert summary["development_decision"]["status"] == "pending"
    assert any("生成失败或截断" in line for line in summary["development_decision"]["limitations"])
    assert summary["acceptance"]["status"] == "prepared"
    assert any("尚未执行" in line for line in summary["acceptance"]["limitations"])
    assert summary["artifact"]["status"] == "legacy_missing_evidence"
    assert summary["artifact"]["export_verified"] is False
    assert summary["artifact"]["validation"]["status"] == "not_validated"
    assert "旧导出" in " ".join(handoff_lines(summary))
    assert "固定开发集" in summary["next_check"]


def test_incomplete_acceptance_statuses_remain_not_passed(tmp_path):
    run = _make_run(tmp_path)
    review = _acceptance(
        run,
        status="needs_business_review",
        decision="pending_review",
        result={"decision": "pending_review", "reviewed_cases": 1, "total_cases": 4},
    )
    summary = _build(run, acceptances=[review])
    assert summary["acceptance"]["status"] == "pending_review"
    assert summary["acceptance"]["label"] == "等待逐题业务判断"
    assert any("逐题业务判断" in line for line in summary["acceptance"]["limitations"])
    assert summary["acceptance"]["does_not_certify_exports"] is True


def test_changed_adapter_or_report_digest_invalidates_old_decision_and_acceptance(tmp_path):
    run = _make_run(tmp_path)
    report = _dev_report(run)
    bad_digest = "0" * 64
    summary = _build(
        run,
        iterations=[_iteration(run, report, digest=bad_digest)],
        reports=[report],
        acceptances=[_acceptance(run)],
    )
    assert summary["development_decision"]["status"] == "stale"
    assert summary["development_decision"]["decision"] == "adopt"
    assert "重新核对" in summary["next_check"]

    acceptance = _acceptance(run)
    (Path(run["output_dir"]) / "adapter_model.safetensors").write_text("changed", encoding="utf-8")
    changed = _build(
        run,
        iterations=[_iteration(run, report)],
        reports=[report],
        acceptances=[acceptance],
    )
    assert changed["development_decision"]["status"] == "stale"
    assert changed["acceptance"]["status"] == "stale"
    assert changed["acceptance"]["identity_current"] is False


def test_review_is_read_only_and_rejects_receipt_writes(tmp_path, monkeypatch):
    run = _make_run(tmp_path)
    project = tmp_path / "project"
    target = project / "outputs/workbench/merged" / run["run_id"]
    _install_fake_merger(monkeypatch)
    run_path = project / "outputs/workbench/training" / run["run_id"]
    run_path.mkdir(parents=True)
    # Build export artifact using the run's actual adapter, then copy nothing: summarize only reads.
    result = export_model(plan_model_export(run, target, export_format="hf"))
    assert result["status"] == "exported"
    (run_path / "run.json").write_text(json.dumps(run), encoding="utf-8")
    before = {
        str(path.relative_to(project)): content_digest(path.read_bytes().hex())
        for path in sorted(project.rglob("*"))
        if path.is_file()
    }
    summary = DeliveryHandoffService(project).summarize(run, artifact_dir=target)
    after = {
        str(path.relative_to(project)): content_digest(path.read_bytes().hex())
        for path in sorted(project.rglob("*"))
        if path.is_file()
    }
    assert before == after
    assert summary["artifact"]["export_verified"] is True
    with pytest.raises(ValueError, match="只读模式"):
        ArtifactCheckService(project / "outputs/workbench/handoff-checks", read_only=True).record(
            run, summary["artifact"]["identity"], outcome="match"
        )


def test_ui_renders_compact_handoff_without_actions(tmp_path):
    pytest.importorskip("streamlit")
    from streamlit.testing.v1 import AppTest

    run = _make_run(tmp_path)
    project = tmp_path / "project"
    project.mkdir()
    script = f"""
from pathlib import Path
from ui.components.delivery_handoff import render_delivery_handoff

run = {run!r}
render_delivery_handoff(run, artifact_dir=None, project_root=Path({str(project)!r}))
"""
    page = AppTest.from_string(script, default_timeout=30)
    page.run()
    assert not page.exception, [e.message for e in page.exception]
    assert any("开发决定" in c.value for c in page.caption)
    assert any("独立验收" in c.value for c in page.caption)
    assert any("导出产物验证" in c.value for c in page.caption)
    assert not page.button


def test_adoption_refuses_report_scope_missing_digest_and_changed_base(tmp_path):
    run = _make_run(tmp_path)
    report = _dev_report(run)
    missing_digest = _iteration(run, report)
    missing_digest.pop("evaluation_report_digest")
    assert (
        _build(run, iterations=[missing_digest], reports=[report])["development_decision"]["status"]
        == "unverifiable"
    )

    final = _dev_report(run)
    final.dataset.update(purpose="final_acceptance", split="test")
    final.comparison_key = comparison_key(final.dataset, final.protocol)
    assert (
        _build(run, iterations=[_iteration(run, final)], reports=[final])["development_decision"][
            "status"
        ]
        == "unverifiable"
    )

    acceptance = _acceptance(run)
    (Path(run["model_path"]) / "model.safetensors").write_text("same", encoding="utf-8")
    changed = _build(
        run, iterations=[_iteration(run, report)], reports=[report], acceptances=[acceptance]
    )
    assert changed["development_decision"]["status"] == "stale"
    assert changed["acceptance"]["status"] == "stale"


def test_passed_record_without_verifiable_report_does_not_certify(tmp_path):
    run = _make_run(tmp_path)
    acceptance = _acceptance(run)
    acceptance.pop("report")
    assert _build(run, acceptances=[acceptance])["acceptance"]["status"] == "unverifiable"


def test_direct_first_decision_handoff_binds_only_verified_same_version_report(tmp_path):
    run = _make_run(tmp_path)
    report = _dev_report(run)
    report.dataset.pop("evaluation_suite")
    report.protocol.pop("evaluation_key")
    report.comparison_key = comparison_key(report.dataset, report.protocol)
    direct = {
        "decision_id": "dd-" + "a" * 32,
        "kind": "direct_development_decision",
        "status": "decided",
        "session_id": run["session_id"],
        "dataset_version": run["dataset_version"],
        "run_id": run["run_id"],
        "evaluation_id": report.evaluation_id,
        "evaluation_report_digest": content_digest(asdict(report)),
        "comparison_key": report.comparison_key,
        "decision": "adopt",
        "decision_reason": "first run evidence confirmed",
        "created_at": "2026-12-20T02:00:00+00:00",
        "decision_metric": "exact_match",
        "suite_id": None,
        "session_revision": 5,
    }
    direct["record_digest"] = content_digest(direct)
    summary = _build(run, reports=[report], development_decisions=[direct])
    assert summary["development_decision"]["status"] == "adopted"
    assert summary["development_decision"]["decision_source"] == "direct"
    assert summary["development_decision"]["decision_id"] == direct["decision_id"]
    assert summary["development_decision"]["iteration_id"] is None
    assert "未绑定跨版本" in " ".join(summary["development_decision"]["limitations"])
    direct["dataset_version"] = "other"
    assert (
        _build(run, reports=[report], development_decisions=[direct])["development_decision"][
            "status"
        ]
        == "stale"
    )


def test_unrecognized_report_object_and_malformed_groups_remain_unknown(tmp_path):
    from types import SimpleNamespace

    from src.workbench.delivery_handoff import _group_count

    run = _make_run(tmp_path)
    report = _dev_report(run)
    malformed = SimpleNamespace(evaluation_id=report.evaluation_id)
    summary = _build(run, iterations=[_iteration(run, report)], reports=[malformed])
    assert summary["development_decision"]["status"] == "stale"
    assert _group_count([{}]) is None
    assert _group_count([{"prompt": "x", "source": {"group": {1: "a", "entity": "b"}}}]) is None
