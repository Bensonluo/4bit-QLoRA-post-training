"""Current-task evidence resolution: ownership, safety and read-only browsing."""

from __future__ import annotations

import json
from dataclasses import asdict
from pathlib import Path
from uuid import uuid4

import pytest

pytest.importorskip("datasets")
pytest.importorskip("transformers")

from src.workbench.business_evaluation import (
    BusinessEvaluationService,
    EvaluationModel,
    EvaluationProtocol,
    Generation,
    comparison_key,
)
from src.workbench.intake_service import IntakeService
from src.workbench.sources import content_digest
from src.workbench.task_evidence import (
    list_task_evidence_options,
    resolve_task_evidence,
)
from src.workbench.training_runs import file_digest, model_identity
from tests.unit.test_full_data import approved

ROOT = Path(__file__).resolve().parents[2]
PAGE_EVAL = ROOT / "ui" / "views" / "02_Evaluation.py"
PAGE_COMPARE = ROOT / "ui" / "views" / "03_Model_Comparison.py"


def _materialize(service: IntakeService, root: Path, start: int):
    session = approved(service)
    rows = "编号,客户描述,类别,处理结果\n" + "".join(
        f"{i},第{i}个独立问题,{'质量' if i % 2 else '物流'},补发\n" for i in range(start, start + 9)
    )
    session = service.validate_full_data(
        session.session_id, session.revision, "full.csv", rows.encode()
    )
    session = service.confirm_full_data(session.session_id, session.revision)
    return service.materialize_dataset(
        session.session_id,
        session.revision,
        registry_root=root / "registry",
        validation_fraction=0.34,
        test_fraction=0.22,
    )


def _runtime_factory(session):
    from src.data.loaders import render_alpaca_prompt

    records = [
        json.loads(line)
        for line in Path(session.dataset.paths["validation"]).read_text().splitlines()
    ]
    answers = {render_alpaca_prompt({**row, "output": ""}): row["output"] for row in records}

    class Runtime:
        def __init__(self, model):
            self.model = model
            self.index = 0

        def generate(self, prompt, protocol):
            index = self.index
            self.index += 1
            return Generation(answers[prompt] if index < len(answers) else "")

        def close(self):
            return None

    return Runtime


def _model_dir(path: Path) -> Path:
    path.mkdir(parents=True, exist_ok=True)
    (path / "config.json").write_text("{}")
    (path / "pytorch_model.bin").write_bytes(f"fixture-{path.name}".encode())
    return path


def _write_run(root: Path, session, model_path: Path) -> Path:
    run_id = f"wb-{uuid4().hex}"
    directory = root / "outputs" / "workbench" / "training" / run_id
    adapter = directory / "model"
    adapter.mkdir(parents=True)
    (adapter / "adapter_config.json").write_text("{}")
    (adapter / "adapter_model.bin").write_bytes(f"fixture-{session.session_id}".encode())
    (adapter / "tokenizer_config.json").write_text("{}")
    required = {
        "adapter_config": adapter / "adapter_config.json",
        "adapter_weights": adapter / "adapter_model.bin",
        "tokenizer_config": adapter / "tokenizer_config.json",
    }
    manifest = adapter / "workbench_manifest.json"
    identity = model_identity(model_path)
    manifest.write_text(
        json.dumps(
            {
                "run_id": run_id,
                "dataset_version": session.dataset.version,
                "config_digest": content_digest({}),
                "model_identity": identity,
                "files": {
                    name: {"path": str(path), "sha256": file_digest(path)}
                    for name, path in required.items()
                },
            }
        )
    )
    record = {
        "run_id": run_id,
        "session_id": session.session_id,
        "dataset_version": session.dataset.version,
        "dataset": session.dataset.model_dump(),
        "model_path": str(model_path),
        "output_dir": str(adapter),
        "status": "succeeded",
        "config_digest": content_digest({}),
        "model_identity": identity,
        "artifacts": {
            **{name: str(path) for name, path in required.items()},
            "manifest": str(manifest),
        },
    }
    (directory / "run.json").write_text(json.dumps(record, ensure_ascii=False))
    return adapter


def _compare(evaluation_root: Path, session, base: Path, adapter: Path):
    service = BusinessEvaluationService(evaluation_root)
    models = [
        EvaluationModel("base", str(base)),
        EvaluationModel("tuned", str(base), adapter_path=str(adapter)),
    ]
    return service.compare(
        session,
        models,
        EvaluationProtocol("classification_exact", max_new_tokens=8),
        runtime_factory=_runtime_factory(session),
    )


def _snapshot(root: Path) -> dict[str, bytes]:
    return {
        str(path.relative_to(root)): path.read_bytes() if path.is_file() else b"<dir>"
        for path in sorted(root.rglob("*"))
    }


@pytest.fixture()
def evidence(tmp_path):
    root = tmp_path
    intake = IntakeService(root / "outputs" / "workbench" / "intake")
    base = _model_dir(root / "base")
    task_a = _materialize(intake, root, 10)
    task_b = _materialize(intake, root, 30)
    task_empty = _materialize(intake, root, 50)
    adapter_a = _write_run(root, task_a, base)
    adapter_b = _write_run(root, task_b, base)
    evaluation_root = root / "outputs" / "workbench" / "evaluations"
    report_a = _compare(evaluation_root, task_a, base, adapter_a)
    report_b = _compare(evaluation_root, task_b, base, adapter_b)
    return {
        "root": root,
        "evaluation_root": evaluation_root,
        "base": base,
        "task_a": task_a,
        "task_b": task_b,
        "task_empty": task_empty,
        "adapter_a": adapter_a,
        "adapter_b": adapter_b,
        "report_a": report_a,
        "report_b": report_b,
    }


def test_task_evidence_resolves_only_its_own_verified_report(evidence):
    root = evidence["root"]
    first = resolve_task_evidence(root, session_id=evidence["task_a"].session_id)
    second = resolve_task_evidence(root, session_id=evidence["task_b"].session_id)
    assert first.error is None and first.review_only is None
    assert first.selected.evaluation_id == evidence["report_a"].evaluation_id
    assert [item.evaluation_id for item in first.reports] == [evidence["report_a"].evaluation_id]
    assert second.selected.evaluation_id == evidence["report_b"].evaluation_id
    assert [item.evaluation_id for item in second.reports] == [evidence["report_b"].evaluation_id]
    assert evidence["report_a"].evaluation_id not in {item.evaluation_id for item in second.reports}


def test_report_from_another_task_is_rejected_without_fallback(evidence):
    root = evidence["root"]
    result = resolve_task_evidence(
        root,
        session_id=evidence["task_b"].session_id,
        report_id=evidence["report_a"].evaluation_id,
    )
    assert result.error is not None and "不属于当前任务" in result.error
    assert result.selected is None
    assert report_id_text(evidence["report_b"]) not in (result.error or "")


def test_same_path_and_dataset_version_cannot_certify_different_adapter_bytes(evidence):
    root = evidence["root"]
    task = evidence["task_a"]
    report = evidence["report_a"]
    report.models[1]["identity"]["adapter"]["files"]["adapter_model.bin"] = "9" * 64
    report.models[1]["identity"]["adapter"]["content_digest"] = content_digest(
        report.models[1]["identity"]["adapter"]["files"]
    )
    (evidence["evaluation_root"] / f"{report.evaluation_id}.json").write_text(
        json.dumps(asdict(report), ensure_ascii=False)
    )
    result = resolve_task_evidence(root, session_id=task.session_id, report_id=report.evaluation_id)
    assert result.selected is None and "不属于当前任务" in result.error


def test_self_consistent_altered_prompt_is_not_verified_task_evidence(evidence):
    task = evidence["task_a"]
    report = evidence["report_a"]
    for model in report.models:
        model["rows"][0]["prompt"] = "替换过的提示"
    report.protocol["prompt_digest"] = content_digest(
        [row["prompt"] for row in report.models[0]["rows"]]
    )
    report.comparison_key = comparison_key(report.dataset, report.protocol)
    (evidence["evaluation_root"] / f"{report.evaluation_id}.json").write_text(
        json.dumps(asdict(report), ensure_ascii=False)
    )
    result = resolve_task_evidence(
        evidence["root"], session_id=task.session_id, report_id=report.evaluation_id
    )
    assert result.selected is None and "不属于当前任务" in result.error


def test_failed_run_cannot_claim_an_existing_report(evidence):
    adapter = evidence["adapter_a"]
    path = adapter.parent / "run.json"
    record = json.loads(path.read_text())
    record["status"] = "failed"
    path.write_text(json.dumps(record, ensure_ascii=False))
    result = resolve_task_evidence(
        evidence["root"],
        session_id=evidence["task_a"].session_id,
        report_id=evidence["report_a"].evaluation_id,
    )
    assert result.selected is None and "不属于当前任务" in result.error


def report_id_text(report) -> str:
    return report.evaluation_id[:8]


def test_unknown_invalid_and_missing_task_never_falls_back(evidence):
    root = evidence["root"]
    invalid = resolve_task_evidence(root, session_id="not-a-task-id")
    assert invalid.error is not None and "任务 ID 格式不正确" in invalid.error
    unknown = resolve_task_evidence(root, session_id="f" * 32)
    assert unknown.error is not None and "找不到这个任务" in unknown.error
    no_task = resolve_task_evidence(root, report_id=evidence["report_a"].evaluation_id)
    assert no_task.error is not None and "缺少任务身份" in no_task.error
    assert no_task.selected is None
    choice = resolve_task_evidence(root)
    assert choice.needs_choice is True and choice.error is None


def test_corrupt_and_unknown_reports_are_hidden_not_substituted(evidence):
    root = evidence["root"]
    corrupt_id = uuid4().hex
    (evidence["evaluation_root"] / f"{corrupt_id}.json").write_text("{not json")
    default = resolve_task_evidence(root, session_id=evidence["task_a"].session_id)
    assert default.selected.evaluation_id == evidence["report_a"].evaluation_id
    assert [item["evaluation_id"] for item in default.load_errors] == [corrupt_id]
    explicit = resolve_task_evidence(
        root, session_id=evidence["task_a"].session_id, report_id=corrupt_id
    )
    assert explicit.error is not None and "无法核验，已隐藏" in explicit.error
    assert explicit.selected is None
    missing = resolve_task_evidence(
        root, session_id=evidence["task_a"].session_id, report_id="a" * 32
    )
    assert missing.error is not None and "找不到指定的评测报告" in missing.error
    assert missing.selected is None


def test_final_acceptance_evidence_is_review_only(evidence):
    root = evidence["root"]
    source = evidence["report_a"]
    data = asdict(source)
    final_id = uuid4().hex
    data["evaluation_id"] = final_id
    data["dataset"]["purpose"] = "final_acceptance"
    data["comparison_key"] = comparison_key(data["dataset"], data["protocol"])
    (evidence["evaluation_root"] / f"{final_id}.json").write_text(
        json.dumps(data, ensure_ascii=False)
    )
    result = resolve_task_evidence(
        root, session_id=evidence["task_a"].session_id, report_id=final_id
    )
    assert result.error is None
    assert result.selected is None
    assert result.review_only is not None and "受保护的任务审阅" in result.review_only
    assert final_id[:8] not in (result.review_only or "")
    default = resolve_task_evidence(root, session_id=evidence["task_a"].session_id)
    assert default.selected.evaluation_id == evidence["report_a"].evaluation_id


def test_missing_report_names_missing_step_and_resolution_writes_nothing(evidence):
    root = evidence["root"]
    missing = resolve_task_evidence(root, session_id=evidence["task_empty"].session_id)
    assert missing.error is None and missing.selected is None
    assert missing.reports == ()
    assert missing.missing_step and "：" in missing.missing_step
    before = _snapshot(root)
    resolve_task_evidence(root, session_id=evidence["task_a"].session_id)
    resolve_task_evidence(
        root, session_id=evidence["task_b"].session_id, report_id=evidence["report_a"].evaluation_id
    )
    list_task_evidence_options(root)
    assert _snapshot(root) == before


def test_handoff_helpers_prefer_link_and_apply_once():
    from ui.components.task_evidence import (
        apply_task_handoff_source,
        has_task_handoff,
        task_handoff,
    )

    params = {"task": ["a" * 32], "report": "b" * 32}
    state = {"evidence_task_id": "c" * 32, "evidence_report_id": "d" * 32}
    assert task_handoff(params, state) == ("a" * 32, "b" * 32)
    assert task_handoff({}, state) == ("c" * 32, "d" * 32)
    assert task_handoff({"task": "a" * 32}, state) == ("a" * 32, None)
    assert task_handoff({"report": "b" * 32}, state) == (None, "b" * 32)
    assert has_task_handoff({"report": "b" * 32}, {}) is True
    session_state = {}
    apply_task_handoff_source(
        key="evaluation-history",
        query_params=params,
        session_state=session_state,
        task_label="当前任务证据",
    )
    assert session_state["evaluation-history-source"] == "当前任务证据"
    session_state["evaluation-history-source"] = "公开历史验证"
    apply_task_handoff_source(
        key="evaluation-history",
        query_params=params,
        session_state=session_state,
        task_label="当前任务证据",
    )
    assert session_state["evaluation-history-source"] == "公开历史验证"


def _boot_page(monkeypatch, tmp_path, page_path: Path, query: dict[str, str]):
    import mlflow
    from streamlit.testing.v1 import AppTest

    from ui import config, runtime
    from ui.components import showcase

    monkeypatch.setattr(runtime, "DISPLAY_ONLY", True)
    monkeypatch.setattr(config, "PROJECT_ROOT", tmp_path)
    monkeypatch.setattr(config, "DOMAINS_DIR", tmp_path / "no-domains")
    monkeypatch.setattr(config, "MLFLOW_TRACKING_URI", f"file://{tmp_path / 'mlruns'}")
    monkeypatch.setattr(mlflow, "get_experiment_by_name", lambda *_: None)
    monkeypatch.setattr(mlflow, "search_runs", lambda *_a, **_k: None)
    monkeypatch.setattr(showcase, "render_history", lambda *args, **kwargs: None)
    import streamlit as st

    monkeypatch.setattr(st, "query_params", dict(query))
    return AppTest.from_file(str(page_path), default_timeout=60).run()


def _texts(elements) -> str:
    return "\n".join(str(item.value) for item in elements)


def test_evaluation_page_handoff_opens_intended_task_report(monkeypatch, evidence):
    query = {
        "task": evidence["task_a"].session_id,
        "report": evidence["report_a"].evaluation_id,
    }
    page = _boot_page(monkeypatch, evidence["root"], PAGE_EVAL, query)
    assert not page.exception, [item.message for item in page.exception]
    assert page.segmented_control(key="evaluation-history-source").value == "当前任务证据"
    assert "开发集对照" in _texts(page.subheader)
    captions = _texts(page.caption)
    assert evidence["report_a"].evaluation_id in captions
    assert evidence["report_b"].evaluation_id not in captions
    assert "当前任务" in captions
    assert any(item.label == "返回任务审阅" for item in page.button)
    reloaded = _boot_page(monkeypatch, evidence["root"], PAGE_EVAL, query)
    assert not reloaded.exception
    assert evidence["report_a"].evaluation_id in _texts(reloaded.caption)


def test_comparison_page_handoff_renders_same_report_and_model_controls(monkeypatch, evidence):
    query = {
        "task": evidence["task_a"].session_id,
        "report": evidence["report_a"].evaluation_id,
    }
    page = _boot_page(monkeypatch, evidence["root"], PAGE_COMPARE, query)
    assert not page.exception, [item.message for item in page.exception]
    assert page.segmented_control(key="comparison-history-source").value == "当前任务证据"
    assert "开发集模型对照" in _texts(page.subheader)
    assert evidence["report_a"].evaluation_id in _texts(page.caption)
    assert "模型 A" in _texts(page.selectbox) or any(
        item.label == "模型 A" for item in page.selectbox
    )
    assert any(item.label == "模型 B" for item in page.selectbox)


def test_manual_source_switch_preserves_task_evidence_boundary(monkeypatch, evidence):
    query = {
        "task": evidence["task_a"].session_id,
        "report": evidence["report_a"].evaluation_id,
    }
    page = _boot_page(monkeypatch, evidence["root"], PAGE_EVAL, query)
    page.segmented_control(key="evaluation-history-source").set_value("公开历史验证").run()
    assert not page.exception, [item.message for item in page.exception]
    assert page.segmented_control(key="evaluation-history-source").value == "公开历史验证"
    assert evidence["report_a"].evaluation_id not in _texts(page.caption)
    assert "当前任务" not in _texts(page.caption)
    page.segmented_control(key="evaluation-history-source").set_value("当前任务证据").run()
    assert not page.exception
    assert evidence["report_a"].evaluation_id in _texts(page.caption)


def test_no_handoff_allows_manual_task_choice(monkeypatch, evidence):
    page = _boot_page(monkeypatch, evidence["root"], PAGE_EVAL, {})
    assert not page.exception
    assert page.segmented_control(key="evaluation-history-source").value == "公开历史验证"
    page.segmented_control(key="evaluation-history-source").set_value("当前任务证据").run()
    assert not page.exception, [item.message for item in page.exception]
    selector = next(item for item in page.selectbox if item.label == "选择任务")
    option = next(item for item in selector.options if evidence["task_b"].session_id[:6] in item)
    selector.select(option).run()
    assert not page.exception
    assert evidence["report_b"].evaluation_id in _texts(page.caption)


def test_unknown_or_unrelated_task_link_does_not_fall_back(monkeypatch, evidence):
    page = _boot_page(
        monkeypatch,
        evidence["root"],
        PAGE_EVAL,
        {"task": "f" * 32, "report": evidence["report_a"].evaluation_id},
    )
    assert not page.exception
    assert any("找不到这个任务" in item.value for item in page.error)
    assert evidence["report_a"].evaluation_id not in _texts(page.caption)
    assert evidence["report_b"].evaluation_id not in _texts(page.caption)
    unrelated = _boot_page(
        monkeypatch,
        evidence["root"],
        PAGE_EVAL,
        {"task": evidence["task_b"].session_id, "report": evidence["report_a"].evaluation_id},
    )
    assert not unrelated.exception
    assert any("不属于当前任务" in item.value for item in unrelated.error)
    assert evidence["report_a"].evaluation_id not in _texts(unrelated.caption)
    assert evidence["report_b"].evaluation_id not in _texts(unrelated.caption)


def test_corrupt_report_link_shows_hidden_error_and_valid_report_survives(monkeypatch, evidence):
    corrupt_id = uuid4().hex
    (evidence["evaluation_root"] / f"{corrupt_id}.json").write_text("{bad")
    page = _boot_page(
        monkeypatch,
        evidence["root"],
        PAGE_EVAL,
        {"task": evidence["task_a"].session_id, "report": corrupt_id},
    )
    assert not page.exception
    assert any("无法核验，已隐藏" in item.value for item in page.error)
    assert evidence["report_a"].evaluation_id not in _texts(page.caption)
    fallback = _boot_page(
        monkeypatch,
        evidence["root"],
        PAGE_EVAL,
        {"task": evidence["task_a"].session_id},
    )
    assert not fallback.exception
    assert evidence["report_a"].evaluation_id in _texts(fallback.caption)
    assert any("无法核验，已隐藏" in item.value for item in fallback.warning)


def test_empty_task_names_missing_step_without_launching_or_writing(monkeypatch, evidence):
    from src.workbench.business_evaluation import LocalEvaluationRuntime
    from src.workbench.iteration_execution import IterationExecutionService
    from src.workbench.training_runs import TrainingRunService

    def forbidden(*args, **kwargs):
        pytest.fail("Viewing task evidence must not launch work or load a model.")

    monkeypatch.setattr(TrainingRunService, "start", forbidden)
    monkeypatch.setattr(IterationExecutionService, "start", forbidden)
    monkeypatch.setattr(LocalEvaluationRuntime, "__init__", forbidden)
    before = _snapshot(evidence["root"])
    page = _boot_page(
        monkeypatch,
        evidence["root"],
        PAGE_EVAL,
        {"task": evidence["task_empty"].session_id},
    )
    assert not page.exception, [item.message for item in page.exception]
    infos = _texts(page.info)
    assert "当前任务还没有可核验的开发集对照报告" in infos
    assert "缺少的步骤：" in infos
    assert _snapshot(evidence["root"]) == before
