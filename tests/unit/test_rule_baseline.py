"""B4: a rule can stand in for the current process without any model weights."""

import csv
from pathlib import Path

import pytest

pytest.importorskip("datasets")
pytest.importorskip("transformers")

from src.workbench.baseline_scoring import BaselineScoringService
from src.workbench.rule_baseline import answer_with_rule, evaluate_rule, rule_csv
from tests.unit import test_baseline_scoring as scoring_tests

EXAMPLES = Path(__file__).resolve().parents[2] / "data/custom/examples/extraction_id_full.csv"
RULE = "GD-[0-9]{3}"


def _cases(texts):
    return [{"case_id": f"id-{index}", "input": text} for index, text in enumerate(texts)]


def test_example_id_rule_recovers_the_id_on_all_twelve_example_rows():
    with EXAMPLES.open(encoding="utf-8-sig", newline="") as handle:
        rows = list(csv.DictReader(handle))
    assert len(rows) == 12
    result = evaluate_rule(
        [{"case_id": row["编号"], "input": row["客户描述"]} for row in rows], RULE
    )
    assert result["counts"] == {"matched": 12, "ambiguous": 0, "unmatched": 0}
    assert [prediction for _, prediction in result["answers"]] == [row["工单号"] for row in rows]
    assert result["problems"] == []


def test_multiple_absent_and_new_format_ids_have_explicit_outcomes():
    result = evaluate_rule(
        _cases(["工单 GD-001，另一张 GD-002", "留言里没有写到单号", "新系统单号 XD-0001"]), RULE
    )
    assert result["counts"] == {"matched": 0, "ambiguous": 1, "unmatched": 2}
    # Several matches answer with the first and are reported as ambiguous.
    assert result["answers"][0] == ("id-0", "GD-001")
    # Nothing matching the rule answers nothing: it stays in the denominator.
    assert result["answers"][1] == ("id-1", None) and result["answers"][2] == ("id-2", None)
    assert [problem.split("：")[0] for problem in result["problems"]] == [
        "ambiguous",
        "unmatched",
        "unmatched",
    ]
    # The same rows under a rule that covers the new format: explicit, not guessed.
    wider = evaluate_rule(_cases(["新系统单号 XD-0001"]), "[A-Z]{2,3}-[0-9]{3,4}")
    assert wider["answers"] == [("id-0", "XD-0001")]


@pytest.mark.parametrize("pattern", ["", "   ", "GD-[0-9", "[" + "x" * 90 + "]"])
def test_a_rule_that_cannot_be_applied_answers_nothing(pattern):
    with pytest.raises(ValueError):
        evaluate_rule(_cases(["GD-001"]), pattern)


def test_at_most_five_problems_are_listed():
    result = evaluate_rule(_cases([f"没有编号 {index}" for index in range(9)]), RULE)
    assert result["counts"]["unmatched"] == 9 and len(result["problems"]) == 5


@pytest.fixture()
def frozen(tmp_path):
    return scoring_tests.frozen.__wrapped__(tmp_path)


def test_rule_answers_take_the_normal_import_and_scoring_path(frozen):
    exports = scoring_tests._imports(frozen)
    export_id = scoring_tests._export(frozen)
    scoring = BaselineScoringService(frozen["scores"])
    result = answer_with_rule(exports, scoring, export_id, "text 0[0-9]")
    saved = result["import"]
    assert saved["origin"]["kind"] == "rule" and saved["method"] == "process_comparison"
    score = result["score"]
    # Three development cases carry a matching text, the fourth (text 14) does not.
    assert result["counts"] == {"matched": 3, "ambiguous": 0, "unmatched": 1}
    assert score["summary"]["correct"] == 0 and score["summary"]["returned"] == 3
    assert score["summary"]["counts"]["missing"] == 1
    assert score["cases"][0]["status"] == "incorrect" and score["model_run"] is None
    assert sorted(case["status"] for case in score["cases"]) == [
        "incorrect",
        "incorrect",
        "incorrect",
        "missing",
    ]
    again = answer_with_rule(exports, scoring, export_id, "text 0[0-9]")
    assert again["import"]["import_id"] == saved["import_id"]
    assert again["score"]["score_id"] == score["score_id"]
    assert len(exports.list_imports()) == 1
    assert list(csv.reader(rule_csv(result).decode().splitlines()))[0] == ["case_id", "prediction"]


def test_rule_matches_at_start_and_has_a_bounded_runtime():
    result = evaluate_rule(_cases(["GD-001 后续 GD-002", "GD-003"]), RULE)
    assert result["answers"] == [("id-0", "GD-001"), ("id-1", "GD-003")]
    assert result["counts"]["ambiguous"] == 1
    with pytest.raises(ValueError, match="超时"):
        evaluate_rule(_cases(["a" * 3900 + "!"]), r"(a+)+$")
    with pytest.raises(ValueError, match="超过"):
        evaluate_rule(_cases(["x" * 4001]), RULE)
