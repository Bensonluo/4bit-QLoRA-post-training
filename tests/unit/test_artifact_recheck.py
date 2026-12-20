"""D2: same-case GGUF recheck of one exact export, with runtime and failure distinctions."""

from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

import pytest

from src.data.loaders import render_alpaca_prompt
from src.utils import gguf_runtime_tools
from src.workbench.artifact_recheck import (
    ArtifactRecheckService,
    preferred_runtime,
    readiness_lines,
    recheck_lines,
)
from src.workbench.business_evaluation import (
    EvaluationProtocol,
    Generation,
    generation_token_proof,
)
from src.workbench.delivery_handoff import DeliveryHandoffService
from src.workbench.evaluation_suites import EvalSuiteService
from src.workbench.model_export import export_model, plan_model_export
from tests.unit.test_business_evaluation import task as task  # noqa: F401
from tests.unit.test_model_export import _fake_gguf, _make_run, _tools


def _runtime(project: Path, monkeypatch):
    binary = project / "tools" / "native-eval"
    binary.parent.mkdir(parents=True, exist_ok=True)
    payload = b"#!/bin/sh\nexit 0\n"
    binary.write_bytes(payload)
    binary.chmod(0o755)
    sha = hashlib.sha256(payload).hexdigest()
    sidecar = {
        "format_version": 1,
        "revision": gguf_runtime_tools.REVISION,
        "protocol": gguf_runtime_tools.PROTOCOL,
        "linkage": "static_llama_cpp_cpu",
        "sha256": sha,
    }
    (binary.parent / (binary.name + ".json")).write_text(json.dumps(sidecar))

    def identity(path):
        resolved = Path(path).resolve()
        return {**sidecar, "binary_path": str(resolved)}

    monkeypatch.setattr(gguf_runtime_tools, "evaluation_runtime_identity", identity)
    return binary


def _setup(tmp_path: Path, task, monkeypatch):
    intake, session = task
    project = tmp_path / "project"
    (project / "outputs/workbench").mkdir(parents=True)
    suite = EvalSuiteService(project / "outputs/workbench/evaluation-suites").freeze(session)
    assert suite["suite_id"]
    run = _make_run(project)
    run.update(
        session_id=session.session_id,
        dataset_version=session.dataset.version,
        config_digest="a" * 64,
    )
    manifest_path = Path(run["artifacts"]["manifest"])
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    manifest.update(
        {key: run[key] for key in ("run_id", "dataset_version", "config_digest", "model_identity")}
    )
    manifest_path.write_text(json.dumps(manifest), encoding="utf-8")
    Path(run["output_dir"]).parent.joinpath("run.json").write_text(
        json.dumps(run), encoding="utf-8"
    )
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

    tools = _tools(project)
    monkeypatch.setattr(merger, "merge_adapter_to_dir", merge)
    monkeypatch.setattr("src.utils.gguf_export.convert_to_gguf", _fake_gguf([]))
    monkeypatch.setattr(
        "src.workbench.gguf_evaluation.TrainingRunService.get_status",
        lambda self, run_id: run,
    )
    runtime = _runtime(project, monkeypatch)
    target = project / "outputs/workbench/gguf/wb-x-q4_k_m"
    export_model(plan_model_export(run, target, export_format="gguf", llama_cpp_dir=tools))
    service = ArtifactRecheckService(
        project,
        intake_root=intake.root,
        evaluation_root=project / "outputs/workbench/evaluations",
    )
    return project, run, target, runtime, service, session


def _answers(session):
    records = [
        json.loads(line)
        for line in Path(session.dataset.paths["validation"]).read_text().splitlines()
    ]
    return {render_alpaca_prompt({**row, "output": ""}): row["output"] for row in records}


def _runtime_factory(session, mode):
    answers = _answers(session)

    class Runtime:
        def __init__(self, model):
            self.model = model
            self.index = 0

        def generate(self, prompt, protocol):
            expected = answers[prompt]
            if self.model.gguf_path:
                if mode == "timeout":
                    raise ValueError("GGUF 运行器响应超时，已释放本次进程；未把部分输出作为答案。")
                if mode == "partial":
                    raise ValueError("GGUF 运行器提前退出；未获得完整生成证据。")
                if mode == "mismatch_identity":
                    raise ValueError("GGUF 评测请求与记录的产物、工具或训练来源身份不一致。")
                if mode == "protocol":
                    raise ValueError("样本与生成长度超过模型上下文；没有静默截断业务输入。")
                text = expected if mode == "match" else "WRONG"
                truncated = mode == "truncated"
                output_ids = [8, 8] if truncated else [8, 9]
                proof = generation_token_proof(prompt, text, [5, 6], output_ids, 9)
                return Generation(text, truncated, len(output_ids), proof)
            proof = generation_token_proof(prompt, expected, [5, 6], [8, 9], 9)
            return Generation(expected, False, 2, proof)

        def close(self):
            pass

    return Runtime


def test_readiness_is_read_only_and_names_waiting_runtime(tmp_path, task, monkeypatch):
    project, run, target, runtime, service, session = _setup(tmp_path, task, monkeypatch)
    assert not service.check_root.exists()
    readiness = service.readiness(run, artifact_dir=target, runtime_path=runtime, session=session)
    assert readiness["ready"] is True
    assert readiness["status"] == "ready"
    assert readiness["artifact"]["kind"] == "gguf"
    assert readiness["artifact"]["export_verified"] is True
    assert readiness["runtime"]["ready"] is True
    assert "不会自动安装工具" in " ".join(readiness_lines(readiness))
    assert not service.check_root.exists()

    missing = service.readiness(
        run,
        artifact_dir=target,
        runtime_path=project / "not-present",
        session=session,
    )
    assert missing["ready"] is False
    assert "unavailable_tools" in missing["blocking"]
    assert any(issue["kind"] == "unavailable_tools" for issue in missing["issues"])


def test_changed_artifact_and_mismatched_run_are_blocked_without_receipt(
    tmp_path, task, monkeypatch
):
    project, run, target, runtime, service, session = _setup(tmp_path, task, monkeypatch)
    with (target / "model-q4_k_m.gguf").open("ab") as handle:
        handle.write(b"changed")
    changed = service.readiness(run, artifact_dir=target, runtime_path=runtime, session=session)
    assert changed["ready"] is False
    assert "changed_files" in changed["blocking"]
    result = service.recheck(
        run,
        artifact_dir=target,
        runtime_path=runtime,
        protocol=EvaluationProtocol("classification_exact", max_new_tokens=2),
        session=session,
        runtime_factory=_runtime_factory(session, "match"),
    )
    assert result["status"] == "blocked"
    assert result["receipt"] is None
    assert result["outcome"] is None
    assert "changed_files" in {issue["kind"] for issue in result["issues"]}

    other = {**run, "run_id": "wb-other"}
    mismatch = service.readiness(other, artifact_dir=target, runtime_path=runtime, session=session)
    assert mismatch["ready"] is False
    assert "mismatched_identity" in mismatch["blocking"]
    blocked = service.recheck(
        other,
        artifact_dir=target,
        runtime_path=runtime,
        protocol=EvaluationProtocol("classification_exact", max_new_tokens=2),
        session=session,
        runtime_factory=_runtime_factory(session, "match"),
    )
    assert blocked["status"] == "blocked"
    assert blocked["receipt"] is None
    assert "mismatched_identity" in {issue["kind"] for issue in blocked["issues"]}


def test_incompatible_runtime_protocol_is_distinct_and_receipted(tmp_path, task, monkeypatch):
    project, run, target, runtime, service, session = _setup(tmp_path, task, monkeypatch)
    sidecar = runtime.with_name(runtime.name + ".json")
    manifest = json.loads(sidecar.read_text(encoding="utf-8"))
    manifest["protocol"] = "legacy_protocol"
    sidecar.write_text(json.dumps(manifest), encoding="utf-8")
    readiness = service.readiness(run, artifact_dir=target, runtime_path=runtime, session=session)
    assert readiness["ready"] is False
    assert "incompatible_protocol" in readiness["blocking"]
    result = service.recheck(
        run,
        artifact_dir=target,
        runtime_path=runtime,
        protocol=EvaluationProtocol("classification_exact", max_new_tokens=2),
        session=session,
        runtime_factory=_runtime_factory(session, "match"),
    )
    assert result["status"] == "blocked"
    assert result["outcome"] == "incompatible_protocol"
    assert result["receipt"] is not None
    handoff = result["handoff"]
    assert handoff["artifact"]["validation"]["status"] == "incompatible_protocol"


def test_unavailable_tools_records_distinct_receipt_and_can_be_reopened(
    tmp_path, task, monkeypatch
):
    project, run, target, runtime, service, session = _setup(tmp_path, task, monkeypatch)
    result = service.recheck(
        run,
        artifact_dir=target,
        runtime_path=project / "missing-native",
        protocol=EvaluationProtocol("classification_exact", max_new_tokens=2),
        session=session,
        runtime_factory=_runtime_factory(session, "match"),
    )
    assert result["status"] == "blocked"
    assert result["outcome"] == "runtime_unavailable"
    assert result["receipt"] is not None
    assert result["receipt"]["cases"] is None and result["receipt"]["groups"] is None
    reopened = DeliveryHandoffService(project).summarize(run, artifact_dir=target)
    validation = reopened["artifact"]["validation"]
    assert validation["status"] == "runtime_unavailable"
    assert validation["receipt_id"] == result["receipt"]["receipt_id"]
    assert "同题开发核验" in " ".join(validation["limitations"])


@pytest.mark.parametrize(
    "mode,outcome,issue_kind",
    [
        ("match", "match", None),
        ("divergence", "divergence", "divergence"),
        ("truncated", "truncated", "truncation"),
        ("timeout", "incomplete", "timeout"),
        ("partial", "incomplete", "partial_outputs"),
        ("protocol", "incomplete", "incompatible_protocol"),
    ],
)
def test_controlled_recheck_distinguishes_match_divergence_truncation_and_incomplete(
    tmp_path, task, monkeypatch, mode, outcome, issue_kind
):
    project, run, target, runtime, service, session = _setup(tmp_path, task, monkeypatch)
    result = service.recheck(
        run,
        artifact_dir=target,
        runtime_path=runtime,
        protocol=EvaluationProtocol("classification_exact", max_new_tokens=2),
        session=session,
        runtime_factory=_runtime_factory(session, mode),
    )
    assert result["status"] == ("incomplete" if outcome == "incomplete" else "completed")
    assert result["outcome"] == outcome
    assert result["cases"] == len(_answers(session))
    assert result["groups"] >= 1
    assert result["development_only"] is True
    assert result["does_not_inherit_acceptance"] is True
    if issue_kind is None:
        assert result["issues"] == []
    else:
        assert issue_kind in {issue["kind"] for issue in result["issues"]}
    receipt = result["receipt"]
    assert receipt is not None and receipt["outcome"] == outcome
    assert receipt["scope"] == "development_only"
    assert "不含最终测试" in " ".join(receipt["limitations"])
    reopened = DeliveryHandoffService(project).summarize(run, artifact_dir=target)
    validation = reopened["artifact"]["validation"]
    assert validation["receipt_id"] == receipt["receipt_id"]
    assert validation["outcome"] == outcome
    assert validation["status"] == ("validated" if outcome == "match" else outcome)
    assert validation["cases"] == result["cases"]
    assert reopened["artifact"]["does_not_inherit_acceptance"] is True
    assert reopened["acceptance"]["status"] == "not_run"
    dumped = json.dumps(reopened, ensure_ascii=False)
    assert "expected" not in dumped and "token_proof" not in dumped
    assert any("同题" in line for line in recheck_lines(result))
    lines = readiness_lines(result["readiness"])
    assert any("精确产物" in line for line in lines)


def test_mismatched_identity_during_generation_does_not_record_receipt(tmp_path, task, monkeypatch):
    project, run, target, runtime, service, session = _setup(tmp_path, task, monkeypatch)
    result = service.recheck(
        run,
        artifact_dir=target,
        runtime_path=runtime,
        protocol=EvaluationProtocol("classification_exact", max_new_tokens=2),
        session=session,
        runtime_factory=_runtime_factory(session, "mismatch_identity"),
    )
    assert result["status"] == "blocked"
    assert result["outcome"] is None
    assert result["receipt"] is None
    assert "mismatched_identity" in {issue["kind"] for issue in result["issues"]}
    assert result["handoff"]["artifact"]["validation"]["status"] == "not_validated"


def test_preferred_runtime_chooses_most_used_when_known(tmp_path, task, monkeypatch):
    project, run, target, runtime, service, session = _setup(tmp_path, task, monkeypatch)
    assert preferred_runtime(service.evaluation_root) is None
    result = service.recheck(
        run,
        artifact_dir=target,
        runtime_path=runtime,
        protocol=EvaluationProtocol("classification_exact", max_new_tokens=2),
        session=session,
        runtime_factory=_runtime_factory(session, "match"),
    )
    assert result["outcome"] == "match"
    assert preferred_runtime(service.evaluation_root) == str(runtime.resolve())


def test_cli_artifact_recheck_readiness_and_unavailable_runtime(
    tmp_path, task, monkeypatch, capsys
):
    from scripts import data_intake

    project, run, target, runtime, service, session = _setup(tmp_path, task, monkeypatch)
    monkeypatch.setattr(
        "src.workbench.training_runs.TrainingRunService.get_status",
        lambda self, run_id: run,
    )

    def invoke(*argv):
        monkeypatch.setattr(
            sys,
            "argv",
            [
                "data_intake.py",
                "--store",
                str(service.intake_root),
                "--evaluation-root",
                str(service.evaluation_root),
                "--training-root",
                str(project / "training"),
                "--suite-root",
                str(service.suites_root),
                *map(str, argv),
            ],
        )
        return data_intake.main()

    base = (
        "artifact-recheck",
        session.session_id,
        run["run_id"],
        "--revision",
        session.revision,
        "--artifact-dir",
        target,
    )
    assert invoke(*base, "--runtime", runtime, "--readiness-only") == 0
    readiness_out = capsys.readouterr()
    assert json.loads(readiness_out.out)["ready"] is True
    assert "精确产物" in readiness_out.err

    assert invoke(*base, "--check-root", service.check_root, "--max-new-tokens", 2) == 2
    blocked = capsys.readouterr()
    payload = json.loads(blocked.out)
    assert payload["outcome"] == "runtime_unavailable"
    assert payload["receipt"]["outcome"] == "runtime_unavailable"
    assert any(path.name.startswith("chk-") for path in service.check_root.iterdir())
    assert "运行器" in blocked.err


def test_report_binding_survives_reopen_but_refuses_changed_or_removed_report(
    tmp_path, task, monkeypatch
):
    project, run, target, runtime, service, session = _setup(tmp_path, task, monkeypatch)
    result = service.recheck(
        run,
        artifact_dir=target,
        runtime_path=runtime,
        protocol=EvaluationProtocol("classification_exact", max_new_tokens=2),
        session=session,
        runtime_factory=_runtime_factory(session, "match"),
    )
    assert result["handoff"]["artifact"]["validation"]["status"] == "validated", result["issues"]
    assert result["receipt"]["report_binding"]["evaluation_id"] == result["report_id"]
    path = service.evaluation_root / f"{result['report_id']}.json"
    report = json.loads(path.read_text())
    report["notes"].append("changed after receipt")
    path.write_text(json.dumps(report))
    summary = DeliveryHandoffService(project).summarize(run, artifact_dir=target)
    assert summary["artifact"]["validation"]["status"] == "not_validated"
    assert any("缺少可复核" in text for text in summary["artifact"]["limitations"])


def test_session_missing_or_unfrozen_blocks_recheck(tmp_path, task, monkeypatch):
    project, run, target, runtime, service, session = _setup(tmp_path, task, monkeypatch)
    missing = ArtifactRecheckService(project, intake_root=project / "missing")
    assert not missing.readiness(run, artifact_dir=target, runtime_path=runtime)["ready"]
    for path in (project / "outputs/workbench/evaluation-suites").glob("*.json"):
        path.rename(path.with_suffix(".unavailable"))
    assert not service.readiness(run, artifact_dir=target, runtime_path=runtime, session=session)[
        "ready"
    ]
    result = service.recheck(
        run,
        artifact_dir=target,
        runtime_path=runtime,
        protocol=EvaluationProtocol("classification_exact", max_new_tokens=2),
        session=session,
        runtime_factory=_runtime_factory(session, "match"),
    )
    assert result["status"] == "blocked"
    assert result["receipt"]["outcome"] == "incomplete"
