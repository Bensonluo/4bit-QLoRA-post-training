"""B3: an incumbent's answers are judged by the workbench's own rules."""

import json

import pytest

pytest.importorskip("datasets")
pytest.importorskip("transformers")

from src.workbench.baseline_export import BaselineExportService
from src.workbench.baseline_import import BaselineImportService
from src.workbench.baseline_scoring import (
    EXCLUDED_FROM,
    USABLE_FOR,
    BaselineScoringService,
    same_rule,
    scoring_rule_digest,
)
from src.workbench.business_evaluation import (
    BusinessEvaluationService,
    EvaluationModel,
    EvaluationProtocol,
    EvaluationReport,
    comparison_key,
    verify_evaluation_report,
)
from src.workbench.evaluation_suites import EvalSuiteService
from src.workbench.intake_service import IntakeService
from tests.unit.test_baseline_export import _confirmed
from tests.unit.test_baseline_import import _csv
from tests.unit.test_business_evaluation import fixture_factory

CLASSIFICATION = EvaluationProtocol("classification_exact")
KEEP_WHITESPACE = EvaluationProtocol("classification_exact", strip_whitespace=False)
STRUCTURED = EvaluationProtocol("json_fields_exact", fields=("类别",))
OPEN = EvaluationProtocol("open_review")


def _workspace(tmp_path, labels):
    """A frozen suite with exactly four development cases, ready for export."""
    rows = [[f"c{index}", f"o{index}", f"text {index:02d}", labels(index)] for index in range(40)]
    service = IntakeService(tmp_path / "intake")
    session = _confirmed(service, rows)
    suites = EvalSuiteService(tmp_path / "suites")
    reference = suites.freeze(session)
    assert reference["case_counts"] == {"validation": 4, "test": 4}
    return {
        "service": service,
        "session": session,
        "suites": tmp_path / "suites",
        "exports": tmp_path / "exports",
        "imports_root": tmp_path / "imports",
        "scores": tmp_path / "scores",
        "reference": reference,
        "cases": suites.load(reference)["cases"]["validation"],
    }


@pytest.fixture
def frozen(tmp_path):
    return _workspace(tmp_path, lambda index: "类别甲" if index % 3 else "类别乙")


@pytest.fixture
def structured(tmp_path):
    return _workspace(tmp_path, lambda index: f'{{"类别": "{"甲" if index % 3 else "乙"}"}}')


def _export(frozen, protocol=CLASSIFICATION):
    return BaselineExportService(frozen["exports"]).export(frozen["reference"], protocol)[
        "export_id"
    ]


def _imports(frozen, **options):
    return BaselineImportService(
        frozen["imports_root"], frozen["suites"], exports_root=frozen["exports"], **options
    )


def _save(frozen, answers, protocol=CLASSIFICATION, **options):
    exports = _imports(frozen)
    saved = exports.save(
        _export(frozen, protocol), "回答.csv", _csv(answers), allow_incomplete=True, **options
    )
    return exports, saved


def _expected(frozen):
    return [case["output"] for case in frozen["cases"]]


def _ids(frozen):
    return [case["case_id"] for case in frozen["cases"]]


def _statuses(score):
    return [case["status"] for case in score["cases"]]


def test_two_correct_one_wrong_one_missing_score_two_of_four_and_three_of_four(frozen):
    ids, expected = _ids(frozen), _expected(frozen)
    answers = [
        [ids[2], f"  {expected[2]}  "],
        [ids[0], expected[0]],
        [ids[1], "完全不相关"],
    ]
    _, saved = _save(frozen, answers)
    scoring = BaselineScoringService(frozen["scores"])
    score = scoring.score(_imports(frozen), saved["import_id"])
    summary = score["summary"]
    assert (summary["expected"], summary["correct"], summary["returned"]) == (4, 2, 3)
    assert summary["exact_match"] == 0.5 and summary["returned_rate"] == 0.75
    assert summary["counts"] == {
        "correct": 2,
        "incorrect": 1,
        "missing": 1,
        "blank": 0,
        "malformed": 0,
        "pending_review": 0,
    }
    assert [case["case_id"] for case in score["cases"]] == ids
    assert _statuses(score) == ["correct", "incorrect", "correct", "missing"]
    # The same answers in another row order, under another file name, score alike.
    _, reordered = _save(frozen, list(reversed(answers)), label="重排")
    other = scoring.score(_imports(frozen), reordered["import_id"])
    assert other["score_id"] == score["score_id"] and other["summary"] == summary
    assert scoring.score(_imports(frozen), saved["import_id"]) == score


def test_blank_and_malformed_answers_are_reported_apart(structured):
    ids, expected = _ids(structured), _expected(structured)
    _, saved = _save(
        structured,
        [[ids[0], expected[0]], [ids[1], "   "], [ids[2], "不是 JSON"]],
        STRUCTURED,
    )
    score = BaselineScoringService(structured["scores"]).score(
        _imports(structured), saved["import_id"]
    )
    assert _statuses(score) == ["correct", "blank", "malformed", "missing"]
    counts = score["summary"]["counts"]
    assert (counts["malformed"], counts["blank"], counts["missing"]) == (1, 1, 1)
    # A blank answer did come back; it is counted apart but inside the returned rate.
    assert score["summary"]["returned"] == 3 and score["summary"]["correct"] == 1
    assert score["cases"][1]["status"] == "blank"


def test_structured_scoring_keeps_the_field_policy(structured):
    ids, expected = _ids(structured), _expected(structured)
    _, saved = _save(
        structured,
        [
            [ids[0], expected[0]],
            [ids[1], expected[1][:-1] + ', "备注": "多出的字段"}'],
            [ids[2], '{"类别": "别的"}'],
            [ids[3], "{}"],
        ],
        STRUCTURED,
    )
    score = BaselineScoringService(structured["scores"]).score(
        _imports(structured), saved["import_id"]
    )
    assert _statuses(score) == ["correct", "correct", "incorrect", "incorrect"]
    assert score["cases"][1]["field_scores"] == {"类别": True}
    assert score["cases"][3]["field_scores"] == {"类别": False}


def test_open_tasks_stay_pending_review(frozen):
    _, saved = _save(frozen, list(zip(_ids(frozen), _expected(frozen))), OPEN)
    score = BaselineScoringService(frozen["scores"]).score(_imports(frozen), saved["import_id"])
    assert score["summary"]["counts"]["pending_review"] == 4
    assert score["summary"]["exact_match"] is None and score["summary"]["returned"] == 4


def test_unknown_generation_stays_unknown_and_the_scope_is_limited(frozen):
    _, saved = _save(frozen, list(zip(_ids(frozen), _expected(frozen))))
    score = BaselineScoringService(frozen["scores"]).score(_imports(frozen), saved["import_id"])
    assert score["generation"] == {
        "truncated": None,
        "reported_failures": None,
        "evidence": "not_reported",
    }
    assert score["model_run"] is None and score["evidence_kind"] == "external_process"
    assert score["method"] == "process_comparison"
    assert score["scope"] == {"usable_for": list(USABLE_FOR), "excluded_from": list(EXCLUDED_FROM)}
    assert "identity" not in score and "adapter" not in json.dumps(score)


def test_imported_outputs_cannot_pose_as_model_evidence(frozen, tmp_path):
    _, saved = _save(frozen, list(zip(_ids(frozen), _expected(frozen))))
    service, session = frozen["service"], frozen["session"]
    task_before = _task_dump(service, session)
    suite_path = frozen["suites"] / f"{frozen['reference']['suite_id']}.json"
    suite_before = suite_path.read_bytes()
    score = BaselineScoringService(frozen["scores"]).score(_imports(frozen), saved["import_id"])
    # Its own store is not an evaluation store: nothing lists it as a model report.
    assert BusinessEvaluationService(tmp_path / "evaluations").list_reports() == []
    # A record carrying no per-question observations is not a model result, even when
    # someone dresses it up as the judged model of an evaluation report.
    assert "rows" not in score and not any("prompt" in case for case in score["cases"])
    with pytest.raises(ValueError, match="业务指标与全量评测行不一致"):
        verify_evaluation_report(
            EvaluationReport(
                evaluation_id=score["score_id"],
                created_at="2026-12-20T00:00:00",
                dataset={"row_count": 4, "split": "validation", "purpose": "final_acceptance"},
                protocol=score["protocol"],
                comparison_key=comparison_key(
                    {"row_count": 4, "split": "validation", "purpose": "final_acceptance"},
                    score["protocol"],
                ),
                status="completed",
                models=[{"label": "现有流程", "rows": []}],
            )
        )
    assert suite_path.read_bytes() == suite_before
    assert _task_dump(service, session) == task_before


def _task_dump(service, session):
    return json.dumps(
        service.load(session.session_id).model_dump(), sort_keys=True, ensure_ascii=False
    )


def test_changing_the_rule_invalidates_old_comparisons(frozen):
    ids, expected = _ids(frozen), _expected(frozen)
    answers = [[ids[0], f" {expected[0]}"], [ids[1], expected[1]], [ids[2], "x"]]
    _, saved = _save(frozen, answers)
    scoring = BaselineScoringService(frozen["scores"])
    old = scoring.score(_imports(frozen), saved["import_id"])
    assert old["summary"]["correct"] == 2 and old["protocol"]["strip_whitespace"] is True
    _, changed = _save(frozen, answers, KEEP_WHITESPACE)
    new = scoring.score(_imports(frozen), changed["import_id"])
    assert new["score_id"] != old["score_id"] and new["summary"]["correct"] == 1
    assert new["scoring_rule_digest"] != old["scoring_rule_digest"]
    with pytest.raises(ValueError, match="评分规则已改变"):
        scoring.compare(old["score_id"], None, expected_rule=new["protocol"])
    rule = {"scorer": "classification_exact", "max_new_tokens": 8}
    assert scoring_rule_digest(rule) != scoring_rule_digest({**rule, "max_new_tokens": 16})
    assert same_rule(new["protocol"], {**new["protocol"], "max_new_tokens": 256})
    assert not same_rule(new["protocol"], {**new["protocol"], "scorer": "open_review"})


def test_reference_comparison_with_a_workbench_report_on_the_same_rule(frozen, tmp_path):
    service, session = frozen["service"], frozen["session"]
    session = service.materialize_dataset(
        session.session_id, session.revision, evaluation_suite=frozen["reference"]
    )
    events: list = []
    evaluations = BusinessEvaluationService(tmp_path / "evaluations")
    report = evaluations.compare(
        session,
        _models(tmp_path),
        CLASSIFICATION,
        runtime_factory=fixture_factory(session, events),
    )
    assert report.status == "completed" and report.dataset["row_count"] == 4
    ids, expected = _ids(frozen), _expected(frozen)
    _, saved = _save(frozen, [[ids[0], expected[0]], [ids[1], "x"]])
    scoring = BaselineScoringService(frozen["scores"])
    score = scoring.score(_imports(frozen), saved["import_id"])
    comparison = scoring.compare(score["score_id"], report)
    assert comparison["baseline"] == {"correct": 1, "returned": 2, "expected": 4}
    assert comparison["model"] == {"label": "tuned", "correct": 4}
    assert comparison["difference"] == {"correct": 3, "per_case": 0.75}
    assert (
        scoring.compare(score["score_id"], report, model_label="base")["model"]["label"] == "base"
    )
    from dataclasses import replace

    final = replace(
        report, dataset={**report.dataset, "purpose": "final_acceptance", "split": "test"}
    )
    with pytest.raises(ValueError, match="最终验收"):
        scoring.compare(score["score_id"], final)
    changed = replace(report, protocol={**report.protocol, "answers_digest": "a" * 64})
    with pytest.raises(ValueError, match="开发题"):
        scoring.compare(score["score_id"], changed)
    other = evaluations.compare(
        session,
        _models(tmp_path),
        KEEP_WHITESPACE,
        runtime_factory=fixture_factory(session, events),
    )
    with pytest.raises(ValueError, match="评分规则不同"):
        scoring.compare(score["score_id"], other)


def test_tampered_or_missing_scores_are_refused(frozen):
    _, saved = _save(frozen, list(zip(_ids(frozen), _expected(frozen))))
    scoring = BaselineScoringService(frozen["scores"])
    score = scoring.score(_imports(frozen), saved["import_id"])
    with pytest.raises(ValueError, match="无效"):
        scoring.load("../../x")
    with pytest.raises(ValueError, match="找不到"):
        scoring.load("f" * 64)
    path = frozen["scores"] / f"{score['score_id']}.json"
    edited = json.loads(path.read_text())
    edited["summary"]["correct"] -= 1
    path.write_text(json.dumps(edited))
    with pytest.raises(ValueError, match="不一致"):
        scoring.load(score["score_id"])


def test_read_only_mode_writes_nothing(frozen):
    _, saved = _save(frozen, list(zip(_ids(frozen), _expected(frozen))))
    with pytest.raises(PermissionError):
        BaselineScoringService(frozen["scores"], read_only=True).score(
            _imports(frozen), saved["import_id"]
        )
    assert not frozen["scores"].exists()


def _models(tmp_path):
    base = tmp_path / "base"
    base.mkdir(exist_ok=True)
    (base / "config.json").write_text("{}")
    (base / "pytorch_model.bin").write_bytes(b"baseline-scoring-fixture")
    return [EvaluationModel("base", str(base)), EvaluationModel("tuned", str(base))]


def test_open_review_with_missing_and_blank_returns_no_accuracy(frozen):
    ids = _ids(frozen)
    _, saved = _save(frozen, [[ids[0], " "], [ids[1], "待人工核对"]], OPEN)
    score = BaselineScoringService(frozen["scores"]).score(_imports(frozen), saved["import_id"])
    assert score["summary"]["exact_match"] is None
    assert score["summary"]["counts"]["blank"] == 1
    assert score["summary"]["counts"]["missing"] == 2
    assert score["summary"]["counts"]["pending_review"] == 1


def test_failure_table_prioritizes_errors_and_shows_reference_answers(frozen):
    from src.workbench.baseline_scoring import failure_rows

    ids, expected = _ids(frozen), _expected(frozen)
    _, saved = _save(frozen, [[ids[0], expected[0]], [ids[1], "wrong"]])
    score = BaselineScoringService(frozen["scores"]).score(_imports(frozen), saved["import_id"])
    rows = failure_rows(score, saved["predictions"], frozen["cases"])
    assert rows[0]["结果"] == "答错" and rows[0]["标准答案"] == expected[1]
    assert rows[-1]["结果"] == "答对"
