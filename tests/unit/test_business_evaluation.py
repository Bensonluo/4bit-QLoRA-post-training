"""Comparison protocol tests; injected runtimes do not establish model quality."""

import json
from pathlib import Path

import pytest

pytest.importorskip("datasets")
pytest.importorskip("transformers")

from src.workbench.business_evaluation import (
    BusinessEvaluationService,
    EvaluationModel,
    EvaluationProtocol,
    Generation,
    _score,
    assert_comparable,
)
from src.workbench.intake_service import IntakeService
from tests.unit.test_full_data import approved


@pytest.fixture()
def task(tmp_path):
    service = IntakeService(tmp_path / "intake")
    session = approved(service)
    rows = "编号,客户描述,类别,处理结果\n" + "".join(
        f"{i},第{i}个独立问题,{'质量' if i % 2 else '物流'},补发\n" for i in range(10, 19)
    )
    session = service.validate_full_data(
        session.session_id, session.revision, "full.csv", rows.encode()
    )
    session = service.confirm_full_data(session.session_id, session.revision)
    session = service.materialize_dataset(
        session.session_id,
        session.revision,
        registry_root=tmp_path / "registry",
        validation_fraction=0.34,
        test_fraction=0.22,
    )
    return service, session


@pytest.fixture()
def model_paths(tmp_path):
    paths = []
    for name in ("base", "adapter"):
        directory = tmp_path / name
        directory.mkdir()
        (directory / "config.json").write_text("{}")
        (directory / "pytorch_model.bin").write_bytes(f"protocol-test-{name}".encode())
        paths.append(str(directory))
    return [
        EvaluationModel("base", paths[0]),
        EvaluationModel("tuned", paths[0], adapter_path=paths[1]),
    ]


def fixture_factory(session, events, generate=None, close_error=False):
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
            events.append(("load", model.label))

        def generate(self, prompt, protocol):
            events.append(("generate", self.model.label, prompt, protocol.max_new_tokens))
            index = self.index
            self.index += 1
            return (
                generate(self.model.label, index, answers[prompt])
                if generate
                else Generation(answers[prompt])
            )

        def close(self):
            events.append(("close", self.model.label))
            if close_error:
                raise RuntimeError("fixture release failure")

    return Runtime


def test_identical_prompts_sequential_release_and_failure_denominator(task, model_paths, tmp_path):
    _, session = task
    events = []

    def generation(label, index, expected):
        if label == "base":
            if index == 0:
                raise RuntimeError("fixture generation failure")
            if index == 1:
                return Generation(expected, truncated=True, generated_tokens=8)
            return Generation(expected + "\n### Input:\nextra")
        return Generation(expected)

    service = BusinessEvaluationService(tmp_path / "evaluations")
    report = service.compare(
        session,
        model_paths,
        EvaluationProtocol("classification_exact", max_new_tokens=8),
        runtime_factory=fixture_factory(session, events, generation),
    )
    assert report.status == "completed_with_failures"
    assert report.dataset["split"] == "validation"
    assert events.index(("close", "base")) < events.index(("load", "tuned"))
    base_prompts = [event[2] for event in events if event[:2] == ("generate", "base")]
    tuned_prompts = [event[2] for event in events if event[:2] == ("generate", "tuned")]
    assert base_prompts == tuned_prompts
    assert all(prompt.endswith("### Response:\n") for prompt in base_prompts)
    total = report.dataset["row_count"]
    base, tuned = report.models
    assert len(base["rows"]) == len(tuned["rows"]) == total
    assert base["metrics"]["exact_match"] == 0
    assert base["metrics"]["scorable_coverage"] == (total - 2) / total
    assert tuned["metrics"]["exact_match"] == 1
    assert base["rows"][1]["truncated"] is True
    assert base["rows"][-1]["output"].endswith("extra")
    assert base["rows"][-1]["correct"] is False
    assert base["identity"]["base"]["content_digest"] == tuned["identity"]["base"]["content_digest"]
    assert tuned["identity"]["adapter"]["content_digest"]
    saved = json.loads((service.root / f"{report.evaluation_id}.json").read_text())
    assert saved["models"][0]["rows"] == base["rows"]
    assert service.get_report(report.evaluation_id).comparison_key == report.comparison_key
    assert len(service.list_reports(session.dataset.version)) == 1
    assert service.list_reports("another-version") == []
    with pytest.raises(ValueError, match="无效"):
        service.get_report("../elsewhere")


def test_different_generation_protocols_cannot_be_compared(task, model_paths, tmp_path):
    _, session = task
    service = BusinessEvaluationService(tmp_path / "evaluations")
    first = service.compare(
        session,
        model_paths,
        EvaluationProtocol("classification_exact", max_new_tokens=8),
        runtime_factory=fixture_factory(session, []),
    )
    second = service.compare(
        session,
        model_paths,
        EvaluationProtocol("classification_exact", max_new_tokens=16),
        runtime_factory=fixture_factory(session, []),
    )
    with pytest.raises(ValueError, match="协议不同"):
        assert_comparable(first, second)
    assert_comparable(first, first)


@pytest.mark.parametrize(
    "field,value",
    [("truncated", 1), ("generated_tokens", -1), ("index", True), ("status", "unknown")],
)
def test_loaded_report_rejects_invalid_observation_contract(
    task, model_paths, tmp_path, field, value
):
    service = BusinessEvaluationService(tmp_path / "eval")
    report = service.compare(
        task[1],
        model_paths,
        EvaluationProtocol("classification_exact"),
        runtime_factory=fixture_factory(task[1], []),
    )
    report.models[0]["rows"][0][field] = value
    service._save(report)
    with pytest.raises(ValueError, match="全量评测行"):
        service.get_report(report.evaluation_id)


def test_report_listing_preserves_valid_siblings_and_discloses_invalid_evidence(
    task, model_paths, tmp_path
):
    from copy import deepcopy
    from uuid import uuid4

    service = BusinessEvaluationService(tmp_path / "eval")
    valid = service.compare(
        task[1],
        model_paths,
        EvaluationProtocol("classification_exact"),
        runtime_factory=fixture_factory(task[1], []),
    )
    corrupt = deepcopy(valid)
    corrupt.evaluation_id = uuid4().hex
    corrupt.models[0]["metrics"]["exact_match"] = 0.0
    service._save(corrupt)
    assert [report.evaluation_id for report in service.list_reports()] == [valid.evaluation_id]
    assert len(service.load_errors) == 1
    assert service.load_errors[0]["evaluation_id"] == corrupt.evaluation_id
    assert "全量评测行" in service.load_errors[0]["reason"]
    (service.root / f"{corrupt.evaluation_id}.json").unlink()
    service.list_reports()
    assert service.load_errors == []


def test_running_report_keeps_partial_model_progress_readable(task, model_paths, tmp_path):
    service = BusinessEvaluationService(tmp_path / "eval")
    report = service.compare(
        task[1],
        model_paths,
        EvaluationProtocol("classification_exact", strip_whitespace=False),
        runtime_factory=fixture_factory(
            task[1], [], lambda label, index, expected: Generation(expected + " ")
        ),
    )
    report.status = "running"
    report.models = report.models[:1]
    service._save(report)
    loaded = service.get_report(report.evaluation_id)
    assert loaded.status == "running"
    assert len(loaded.models) == 1
    assert loaded.models[0]["metrics"]["exact_match"] == 0.0
    report.models = []
    service._save(report)
    assert service.get_report(report.evaluation_id).models == []


@pytest.mark.parametrize("mutation", ["prompt", "expected", "prompt_digest", "answers_digest"])
def test_saved_report_binds_observed_questions_to_declared_digests(
    task, model_paths, tmp_path, mutation
):
    from src.workbench.business_evaluation import comparison_key, evaluation_metrics

    service = BusinessEvaluationService(tmp_path / "eval")
    report = service.compare(
        task[1],
        model_paths,
        EvaluationProtocol("classification_exact"),
        runtime_factory=fixture_factory(task[1], []),
    )
    if mutation == "prompt":
        report.models[0]["rows"][0]["prompt"] += "changed question"
    elif mutation == "expected":
        row = report.models[1]["rows"][0]
        row["expected"] = row["output"] = "different answer"
        report.models[1]["metrics"] = evaluation_metrics(
            report.models[1]["rows"], report.protocol, report.dataset["row_count"]
        )
        # Even old reports lacking the answer digest must use identical answers.
        report.protocol.pop("answers_digest")
        report.comparison_key = comparison_key(report.dataset, report.protocol)
    else:
        report.protocol[mutation] = "a" * 64
        report.comparison_key = comparison_key(report.dataset, report.protocol)
    service._save(report)
    with pytest.raises(ValueError, match="提示|标准答案"):
        service.get_report(report.evaluation_id)


def test_in_memory_comparison_cannot_bypass_observed_question_validation(
    task, model_paths, tmp_path
):
    from copy import deepcopy

    from src.workbench.business_evaluation import comparison_key, evaluation_metrics

    service = BusinessEvaluationService(tmp_path / "eval")
    report = service.compare(
        task[1],
        model_paths,
        EvaluationProtocol("classification_exact"),
        runtime_factory=fixture_factory(task[1], []),
    )
    changed = deepcopy(report)
    changed.models[0]["rows"][0]["prompt"] += "different question"
    with pytest.raises(ValueError, match="提示"):
        assert_comparable(changed, changed)
    legacy = deepcopy(report)
    legacy.protocol.pop("answers_digest")
    legacy.comparison_key = comparison_key(legacy.dataset, legacy.protocol)
    changed = deepcopy(legacy)
    for model in changed.models:
        model["rows"][0]["expected"] = model["rows"][0]["output"] = "changed answer"
        model["metrics"] = evaluation_metrics(
            model["rows"], changed.protocol, changed.dataset["row_count"]
        )
    service._save(changed)
    # A legacy report remains readable, but its different answers cannot compare
    # to another report merely because the older protocol lacked their digest.
    service.get_report(changed.evaluation_id)
    with pytest.raises(ValueError, match="标准答案不同"):
        assert_comparable(legacy, changed)


def test_question_digests_follow_indices_and_new_reports_always_bind_answers(
    task, model_paths, tmp_path
):
    from src.workbench.sources import content_digest

    service = BusinessEvaluationService(tmp_path / "eval")
    report = service.compare(
        task[1],
        model_paths,
        EvaluationProtocol("classification_exact"),
        runtime_factory=fixture_factory(task[1], []),
    )
    assert not report.dataset.get("evaluation_suite")
    assert report.protocol["answers_digest"] == content_digest(
        [row["expected"] for row in report.models[0]["rows"]]
    )
    report.models[1]["rows"].reverse()
    service._save(report)
    loaded = service.get_report(report.evaluation_id)
    assert_comparable(loaded, report)


@pytest.mark.parametrize(
    "generation", [Generation("answer", truncated=1), Generation("answer", generated_tokens=-1)]
)
def test_invalid_generation_metadata_is_a_counted_failure(task, model_paths, tmp_path, generation):
    report = BusinessEvaluationService(tmp_path / "eval").compare(
        task[1],
        model_paths,
        EvaluationProtocol("classification_exact"),
        runtime_factory=fixture_factory(task[1], [], lambda label, index, expected: generation),
    )
    assert report.status == "completed_with_failures"
    for model in report.models:
        assert model["metrics"]["exact_match"] == 0.0
        assert model["metrics"]["total"] == report.dataset["row_count"]
        assert all(row["status"] == "failed" for row in model["rows"])


def test_failed_model_load_keeps_all_development_rows(task, model_paths, tmp_path):
    _, session = task
    empty = tmp_path / "empty_model"
    empty.mkdir()
    events = []
    models = [EvaluationModel("broken", str(empty)), model_paths[1]]
    report = BusinessEvaluationService(tmp_path / "eval").compare(
        session,
        models,
        EvaluationProtocol("classification_exact"),
        runtime_factory=fixture_factory(session, events),
    )
    assert report.status == "completed_with_failures"
    broken = report.models[0]
    assert broken["metrics"]["total"] == session.dataset.statistics["row_counts"]["validation"]
    assert broken["metrics"]["exact_match"] == broken["metrics"]["generation_coverage"] == 0
    assert all(row["status"] == "failed" for row in broken["rows"])
    assert events[0] == ("load", "tuned")


def test_uncertain_release_prevents_loading_next_model(task, model_paths, tmp_path):
    _, session = task
    events = []
    report = BusinessEvaluationService(tmp_path / "eval").compare(
        session,
        model_paths,
        EvaluationProtocol("classification_exact"),
        runtime_factory=fixture_factory(session, events, close_error=True),
    )
    assert report.status == "release_failed"
    assert ("load", "tuned") not in events
    with pytest.raises(ValueError, match="尚未完整"):
        assert_comparable(report, report)


@pytest.mark.parametrize("component", ["base", "adapter"])
@pytest.mark.parametrize("release_fails", [False, True])
@pytest.mark.parametrize("mutation", ["modify", "delete"])
def test_hf_model_changed_during_generation_cannot_claim_valid_scores(
    task, model_paths, tmp_path, component, release_fails, mutation
):
    _, session = task
    events = []
    selected = model_paths[1]
    target = Path(selected.base_model if component == "base" else selected.adapter_path)
    base_runtime = fixture_factory(session, events, close_error=release_fails)

    class ChangingRuntime(base_runtime):
        def generate(self, prompt, protocol):
            result = super().generate(prompt, protocol)
            if self.index == 1 and self.model.label == "tuned":
                weights = target / "pytorch_model.bin"
                if mutation == "delete":
                    weights.unlink()
                else:
                    weights.write_bytes(b"changed-during-evaluation")
            return result

    service = BusinessEvaluationService(tmp_path / "eval")
    report = service.compare(
        session,
        [selected, model_paths[0]],
        EvaluationProtocol("classification_exact"),
        runtime_factory=ChangingRuntime,
    )
    result = report.models[0]
    total = report.dataset["row_count"]
    assert report.status == ("release_failed" if release_fails else "completed_with_failures")
    assert result["metrics"]["total"] == total
    assert result["metrics"]["exact_match"] == result["metrics"]["scorable_coverage"] == 0
    assert result["metrics"]["generation_coverage"] == 1
    assert all(row["status"] == "failed" and row["output"] is not None for row in result["rows"])
    assert any(
        ("评测期间发生变化" if mutation == "modify" else "没有可识别的权重文件") in error
        for error in result["errors"]
    )
    assert any("模型释放失败" in error for error in result["errors"]) is release_fails
    if release_fails:
        assert ("load", "base") not in events
    loaded = service.get_report(report.evaluation_id)
    assert loaded.models[0]["metrics"] == result["metrics"]


def test_changed_model_retains_truncation_and_original_error_evidence(task, model_paths, tmp_path):
    session = task[1]
    selected = model_paths[1]
    weights = Path(selected.adapter_path) / "pytorch_model.bin"
    original = weights.read_bytes()

    def generate(label, index, expected):
        if label == "tuned" and index == 0:
            weights.write_bytes(b"changed")
            return Generation(expected, truncated=True, generated_tokens=8)
        return Generation(expected)

    class Runtime(fixture_factory(session, [], generate)):
        def close(self):
            super().close()
            weights.write_bytes(original)

    report = BusinessEvaluationService(tmp_path / "eval").compare(
        session,
        [selected, model_paths[0]],
        EvaluationProtocol("classification_exact", max_new_tokens=8),
        runtime_factory=Runtime,
    )
    first = report.models[0]["rows"][0]
    assert first["status"] == "truncated"
    assert first["truncated"] is True and first["output"] is not None
    assert "达到生成长度限制" in first["error"]
    assert "模型身份无法核验" in first["error"]
    assert report.models[0]["metrics"]["exact_match"] == 0


def test_model_content_change_between_loads_is_not_hidden_by_identity_cache(
    task, model_paths, tmp_path
):
    _, session = task
    events = []
    base_runtime = fixture_factory(session, events)

    class ChangingRuntime(base_runtime):
        def close(self):
            super().close()
            if self.model.label == "base":
                (Path(self.model.base_model) / "pytorch_model.bin").write_bytes(
                    b"changed-after-first-model"
                )

    report = BusinessEvaluationService(tmp_path / "eval").compare(
        session,
        model_paths,
        EvaluationProtocol("classification_exact"),
        runtime_factory=ChangingRuntime,
    )
    assert ("load", "tuned") not in events
    assert report.status == "completed_with_failures"
    assert "模型文件发生变化" in report.models[1]["errors"][0]
    assert report.models[1]["metrics"]["exact_match"] == 0


def test_open_tasks_collect_outputs_without_claiming_quality(task, model_paths, tmp_path):
    _, session = task
    report = BusinessEvaluationService(tmp_path / "eval").compare(
        session,
        model_paths,
        EvaluationProtocol("open_review"),
        runtime_factory=fixture_factory(session, []),
    )
    assert report.status == "completed"
    assert all(model["metrics"]["exact_match"] is None for model in report.models)
    assert all(
        row["status"] == "needs_business_review" for model in report.models for row in model["rows"]
    )
    assert any("不宣称质量达标" in note for note in report.notes)


def test_tampered_dataset_is_rejected_before_loading_models(task, model_paths, tmp_path):
    _, session = task
    path = Path(session.dataset.paths["validation"])
    path.write_text(path.read_text() + "\n")
    events = []
    with pytest.raises(ValueError, match="modified"):
        BusinessEvaluationService(tmp_path / "eval").compare(
            session,
            model_paths,
            EvaluationProtocol("classification_exact"),
            runtime_factory=lambda model: events.append(model),
        )
    assert events == []


def test_structured_score_checks_selected_fields_and_json_types():
    protocol = EvaluationProtocol("json_fields_exact", fields=("quantity", "approved"))
    assert _score(
        '{"quantity": 1, "approved": true}', '{"approved":true,"quantity":1}', protocol
    ) == (True, {"quantity": True, "approved": True})
    correct, fields = _score(
        '{"quantity": true, "approved": true}', '{"approved":true,"quantity":1}', protocol
    )
    assert correct is False and fields["quantity"] is False
    with pytest.raises(ValueError, match="重复"):
        _score(
            '{"quantity":1,"quantity":2,"approved":true}',
            '{"approved":true,"quantity":1}',
            protocol,
        )
    with pytest.raises(ValueError):
        _score('{"quantity":NaN,"approved":true}', '{"approved":true,"quantity":1}', protocol)


def test_unsupported_scorer_is_explicit(task, model_paths, tmp_path):
    _, session = task
    with pytest.raises(ValueError, match="不受支持"):
        BusinessEvaluationService(tmp_path / "eval").compare(
            session, model_paths, EvaluationProtocol("invented_business_score")
        )


def test_structured_protocol_runs_end_to_end(task, model_paths, tmp_path):
    service, session = task
    original = session.full_data.sources["main"]
    payload = (
        service.root / session.session_id / "full" / f"{original.digest}.{original.format}"
    ).read_bytes()
    plan = session.analysis.model_copy(deep=True)
    plan.recipe.output_format = "json"
    session = service.apply_analysis(session, plan)
    session = service.confirm(session.session_id, session.revision)
    session = service.validate_full_data(session.session_id, session.revision, "full.csv", payload)
    session = service.confirm_full_data(session.session_id, session.revision)
    session = service.materialize_dataset(
        session.session_id,
        session.revision,
        registry_root=tmp_path / "registry",
        validation_fraction=0.34,
        test_fraction=0.22,
    )

    def generation(label, index, expected):
        if label == "base":
            return Generation("not-json" if index == 0 else "{}")
        return Generation(expected)

    report = BusinessEvaluationService(tmp_path / "eval").compare(
        session,
        model_paths,
        EvaluationProtocol("json_fields_exact", fields=("类别",)),
        runtime_factory=fixture_factory(session, [], generation),
    )
    base, tuned = report.models
    assert base["rows"][0]["status"] == "failed"
    assert base["rows"][0]["output"] == "not-json"
    assert base["metrics"]["exact_match"] == 0
    assert base["metrics"]["field_accuracy"] == {"类别": 0}
    assert tuned["metrics"]["field_accuracy"] == {"类别": 1}


def test_suite_comparison_excludes_training_provenance_but_binds_actual_answers_and_protocol(
    task, model_paths, tmp_path
):
    from copy import deepcopy

    from src.workbench.business_evaluation import comparison_key
    from src.workbench.sources import content_digest

    service = BusinessEvaluationService(tmp_path / "eval")
    report = service.compare(
        task[1],
        model_paths,
        EvaluationProtocol("classification_exact"),
        runtime_factory=fixture_factory(task[1], []),
    )
    legacy_revised = deepcopy(report)
    legacy_revised.dataset["version"] = "other-training-version"
    legacy_revised.comparison_key = comparison_key(legacy_revised.dataset, legacy_revised.protocol)
    with pytest.raises(ValueError):
        assert_comparable(report, legacy_revised)
    report.dataset["evaluation_suite"] = {
        "suite_id": "fixed-suite",
        "cases_digest": "fixed-cases",
    }
    report.protocol["evaluation_key"] = "fixed-dev"
    report.protocol["answers_digest"] = content_digest(
        [row["expected"] for row in report.models[0]["rows"]]
    )
    report.comparison_key = comparison_key(report.dataset, report.protocol)
    revised = deepcopy(report)
    revised.dataset.update(
        version="next-training-version",
        source_digest="updated-source",
        recipe_digest="next-processing-recipe",
        split_sha256="new-metadata",
    )
    revised.comparison_key = comparison_key(revised.dataset, revised.protocol)
    assert_comparable(report, revised)
    service._save(revised)
    assert service.get_report(revised.evaluation_id).dataset["version"] == "next-training-version"
    assert len(service.list_reports(suite_id="fixed-suite")) == 1
    assert service.list_reports(suite_id="another-suite") == []
    for field in ("answers_digest", "prompt_digest", "max_new_tokens"):
        changed = deepcopy(revised)
        changed.protocol[field] = 17 if field == "max_new_tokens" else "changed"
        changed.comparison_key = comparison_key(changed.dataset, changed.protocol)
        with pytest.raises(ValueError, match="协议不同"):
            assert_comparable(report, changed)
    legacy = deepcopy(report)
    legacy.dataset.pop("evaluation_suite")
    legacy.comparison_key = comparison_key(legacy.dataset, legacy.protocol)
    with pytest.raises(ValueError):
        assert_comparable(legacy, report)


def suite_rounds(task, tmp_path):
    """Real registry versions share fixed questions but gain independent/held-out rows."""
    import csv
    import io

    from src.workbench.evaluation_suites import EvalSuiteService
    from src.workbench.materialize import materialize_dataset

    service, original = task
    reference = EvalSuiteService(tmp_path / "suites").freeze(original)
    anchor = original.model_copy(deep=True)
    anchor.dataset.evaluation_suite = reference
    dev = json.loads(Path(original.dataset.paths["validation"]).read_text().splitlines()[0])
    source_id = dev["metadata"]["source_row_id"]
    related = next(row.values for row in original.full_data.source.rows if row.row_id == source_id)
    columns = list(original.full_data.source.rows[0].values)
    buffer = io.StringIO()
    writer = csv.DictWriter(buffer, fieldnames=columns)
    writer.writeheader()
    writer.writerows(row.values for row in original.full_data.source.rows)
    writer.writerow({**related, "客户描述": "相同客户另一条保留资料"})
    writer.writerow({**related, "编号": "9999", "客户描述": "新增独立训练问题"})
    revised = service.validate_full_data(
        original.session_id, original.revision, "next.csv", buffer.getvalue().encode()
    )
    revised = service.confirm_full_data(revised.session_id, revised.revision)
    revised.dataset = materialize_dataset(
        revised,
        registry_root=original.dataset.registry_root,
        name=original.dataset.name,
        evaluation_suite=reference,
    )
    return anchor, revised


def test_fixed_suite_compares_actual_different_train_versions_without_expanding_cases(
    task, model_paths, tmp_path
):
    from src.workbench.evaluation_diagnostics import EvaluationDiagnostics

    anchor, revised = suite_rounds(task, tmp_path)
    service = BusinessEvaluationService(tmp_path / "eval")
    reports = [
        service.compare(
            session,
            model_paths,
            EvaluationProtocol("classification_exact"),
            runtime_factory=fixture_factory(
                session,
                [],
                lambda label, index, expected: Generation(
                    "错误答案" if label == "base" else expected
                ),
            ),
        )
        for session in (anchor, revised)
    ]
    assert anchor.dataset.version != revised.dataset.version
    assert revised.dataset.statistics["row_counts"]["validation"] > reports[1].dataset["row_count"]
    assert reports[0].dataset["row_count"] == reports[1].dataset["row_count"]
    assert reports[0].dataset["source_digest"] != reports[1].dataset["source_digest"]
    assert_comparable(*reports)
    assert [row["source"]["evaluation_case_id"] for row in reports[0].models[0]["rows"]] == [
        row["source"]["evaluation_case_id"] for row in reports[1].models[0]["rows"]
    ]
    for report, session in zip(reports, (anchor, revised)):
        diagnostics = EvaluationDiagnostics(report, session)
        assert diagnostics.summary()["bad_case_count"] == report.dataset["row_count"]
        case = diagnostics.read_cases()["cases"][0]
        assert case["original_rows"][0]["source_digest"] == session.full_data.sources["main"].digest
    with pytest.raises(ValueError, match="数据版本"):
        EvaluationDiagnostics(reports[0], revised)


def test_short_unique_extraction_can_use_the_default_exact_protocol(tmp_path, model_paths):
    from src.workbench.baseline_analysis import propose_baseline_analysis
    from src.workbench.business_evaluation import default_evaluation_protocol
    from tests.unit.keyless_confirmation import confirm_inputs

    data = (
        "编号,描述,工单号\n"
        + "".join(f"{index},提取工单 ID-{index:03d},ID-{index:03d}\n" for index in range(40))
    ).encode()
    service = IntakeService(tmp_path / "extraction")
    session = service.create("从描述中抽取工单号", "sample.csv", data)
    analysis = propose_baseline_analysis(session, target_column="工单号", group_columns=["编号"])
    assert analysis.recipe.targets[0].value_kind == "unspecified"
    session = confirm_inputs(service, session, analysis)
    session = service.apply_analysis(session, analysis, model="baseline-deterministic")
    session = service.confirm(session.session_id, session.revision)
    session = service.validate_full_data(session.session_id, session.revision, "full.csv", data)
    session = service.confirm_full_data(session.session_id, session.revision)
    session = service.materialize_dataset(session.session_id, session.revision)
    protocol = default_evaluation_protocol(session)
    assert protocol.scorer == "classification_exact"
    result = BusinessEvaluationService(tmp_path / "extraction-reports").compare(
        session, model_paths, protocol, runtime_factory=fixture_factory(session, [])
    )
    assert result.status == "completed"
    assert result.models[-1]["metrics"]["exact_match"] == 1.0


def test_parent_round_must_belong_to_the_task_and_frozen_holdouts(task, tmp_path):
    from src.workbench.evaluation_suites import EvalSuiteService
    from src.workbench.training_runs import verify_comparison_parent

    service, original = task
    reference = EvalSuiteService(tmp_path / "suites").freeze(original)
    current = service.materialize_dataset(
        original.session_id,
        original.revision,
        evaluation_suite=reference,
        registry_root=tmp_path / "registry",
    )
    parent = {
        "run_id": "wb-" + "1" * 32,
        "session_id": original.session_id,
        "dataset_version": original.dataset.version,
        "status": "succeeded",
    }
    candidate = {"run_id": "wb-" + "2" * 32}
    root = tmp_path / "runs"
    directory = root / parent["run_id"]
    directory.mkdir(parents=True)
    (directory / "session.json").write_text(original.model_dump_json())
    verify_comparison_parent(current, candidate, parent, training_root=root)
    with pytest.raises(ValueError, match="当前任务"):
        verify_comparison_parent(
            current, candidate, {**parent, "session_id": "other"}, training_root=root
        )
    with pytest.raises(ValueError, match="无法核验"):
        verify_comparison_parent(
            current, candidate, {**parent, "dataset_version": "changed"}, training_root=root
        )
