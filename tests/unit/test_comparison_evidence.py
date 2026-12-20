"""C3: controlled comparison eligibility and aligned case outcome accounting."""

from __future__ import annotations

import json
import random
from dataclasses import asdict
from types import SimpleNamespace

from streamlit.testing.v1 import AppTest

from src.workbench.business_evaluation import (
    TOKEN_CONTRACT,
    TOKEN_GENERATION,
    EvaluationReport,
    comparison_key,
    evaluation_metrics,
)
from src.workbench.comparison_evidence import (
    align_outcomes,
    assess_report_models,
    assess_report_pair,
    outcome_summary_lines,
)
from src.workbench.report_summary import summarize_comparison
from src.workbench.sources import content_digest


def _prompt(index: int) -> str:
    return (
        "### Instruction:\n请判断下列记录是否通过。\n\n"
        f"### Input:\n第 {index} 题\n\n### Response:\n"
    )


def _expected(index: int) -> str:
    return "通过" if index % 2 == 0 else "拒绝"


def _row(index: int, correct: bool | None, *, status: str = "scored", **extra):
    expected = _expected(index)
    row = {
        "index": index,
        "source": {
            "source_digest": "source-digest",
            "source_row_id": f"row-{index:03d}",
            "group": {"ticket": f"T-{index:03d}"},
        },
        "prompt": _prompt(index),
        "expected": expected,
        "output": expected if correct else "不确定",
        "status": status,
        "correct": correct,
        "field_scores": {},
        "truncated": False,
        "generated_tokens": 4,
        "error": "",
    }
    if correct is None:
        row["output"] = "待核对答案"
        row["status"] = "needs_business_review"
    row.update(extra)
    return row


def _protocol(total: int, *, scorer: str = "classification_exact") -> dict:
    return {
        "scorer": scorer,
        "fields": [],
        "max_new_tokens": 16,
        "strip_whitespace": True,
        "generation": "greedy_v1",
        "prompt_renderer": "render_alpaca_prompt_without_answer",
        "prompt_digest": content_digest([_prompt(index) for index in range(total)]),
        "answers_digest": content_digest([_expected(index) for index in range(total)]),
    }


def _dataset(total: int, *, purpose: str = "development_only") -> dict:
    return {
        "name": "sample",
        "version": "v1",
        "source_digest": "source-digest",
        "recipe_digest": "recipe-digest",
        "split": "validation",
        "purpose": purpose,
        "split_sha256": "split-sha",
        "row_count": total,
    }


def _report(
    base_correct: set[int],
    tuned_correct: set[int],
    *,
    total: int = 100,
    purpose: str = "development_only",
    protocol: dict | None = None,
    dataset: dict | None = None,
    row_factory=None,
    tuned_row_factory=None,
) -> EvaluationReport:
    protocol = protocol or _protocol(total)
    dataset = dataset or _dataset(total, purpose=purpose)
    if "prompt_digest" not in protocol:
        protocol["prompt_digest"] = content_digest([_prompt(index) for index in range(total)])
    if "answers_digest" not in protocol:
        protocol["answers_digest"] = content_digest([_expected(index) for index in range(total)])
    factory = row_factory or (lambda index, correct: _row(index, correct))
    base_rows = [factory(index, index in base_correct) for index in range(total)]
    tuned_factory = tuned_row_factory or factory
    tuned_rows = [tuned_factory(index, index in tuned_correct) for index in range(total)]
    models = []
    for label, rows in (("基座", base_rows), ("本轮微调", tuned_rows)):
        models.append(
            {
                "label": label,
                "requested_model": {"base_model": "base", "adapter_path": None},
                "identity": {"base": {"content_digest": "base"}, "adapter": None},
                "rows": rows,
                "errors": [],
                "metrics": evaluation_metrics(rows, protocol, total),
            }
        )
    return EvaluationReport(
        evaluation_id="a" * 32,
        created_at="2026-12-20T00:00:00+00:00",
        dataset=dataset,
        protocol=protocol,
        comparison_key=comparison_key(dataset, protocol),
        status="completed",
        models=models,
        notes=[],
    )


def _v08_report() -> EvaluationReport:
    base = set(range(81))
    tuned = (base - {77, 78, 79, 80}) | set(range(81, 90))
    return _report(base, tuned)


def test_v08_outcome_accounting_reconciles_denominator():
    report = _v08_report()
    base, tuned = report.models
    comparison = align_outcomes(base, tuned)
    counts = comparison.counts
    assert counts["total"] == 100
    assert counts["left_correct"] == 81
    assert counts["right_correct"] == 86
    assert counts["corrected"] == 9
    assert counts["newly_wrong"] == 4
    assert counts["still_correct"] == 77
    assert counts["still_wrong"] == 10
    assert counts["pending"] == 0
    assert (
        counts["corrected"]
        + counts["newly_wrong"]
        + counts["still_correct"]
        + counts["still_wrong"]
        + counts["pending"]
        == counts["total"]
    )
    assert "分母 100 题" in outcome_summary_lines(comparison)[0]
    assert "退步 4 题、修正 9 题、仍错 10 题、仍对 77 题" in outcome_summary_lines(comparison)[0]


def test_swapping_sides_reverses_gains_and_regressions():
    report = _v08_report()
    base, tuned = report.models
    forward = align_outcomes(base, tuned).counts
    reverse = align_outcomes(tuned, base).counts
    assert (forward["corrected"], forward["newly_wrong"]) == (9, 4)
    assert (reverse["corrected"], reverse["newly_wrong"]) == (4, 9)
    assert reverse["still_correct"] == forward["still_correct"] == 77
    assert reverse["still_wrong"] == forward["still_wrong"] == 10
    assert reverse["left_correct"] == 86 and reverse["right_correct"] == 81


def test_shuffling_cases_preserves_counts_and_order_independent_identity():
    report = _v08_report()
    base, tuned = report.models
    original = align_outcomes(base, tuned)
    shuffled_base = dict(base)
    shuffled_tuned = dict(tuned)
    shuffled_base["rows"] = list(base["rows"])
    shuffled_tuned["rows"] = list(tuned["rows"])
    random.Random(7).shuffle(shuffled_base["rows"])
    random.Random(11).shuffle(shuffled_tuned["rows"])
    shuffled = align_outcomes(shuffled_base, shuffled_tuned)
    assert shuffled.counts == original.counts
    assert [(case.case_key, case.outcome) for case in shuffled.cases] == [
        (case.case_key, case.outcome) for case in original.cases
    ]


def test_eligible_report_pair_and_same_fixed_suite_across_training_revisions(tmp_path):
    report = _v08_report()
    eligibility = assess_report_models(report)
    assert eligibility.allowed and eligibility.missing == ()
    second = _v08_report()
    second.evaluation_id = "b" * 32
    assert assess_report_pair(report, second).allowed

    root = tmp_path / "suites"
    root.mkdir()
    total = 4
    validation_cases = [
        {
            "case_id": f"case-{index}",
            "instruction": "请判断下列记录是否通过。",
            "input": f"第 {index} 题",
            "output": _expected(index),
            "metadata": {"group": {"ticket": f"T-{index:03d}"}},
        }
        for index in range(total)
    ]
    test_case = {
        "case_id": "test-0",
        "instruction": "请判断下列记录是否通过。",
        "input": "最终测试题",
        "output": "通过",
        "metadata": {"group": {"ticket": "T-test"}},
    }

    def semantic(case):
        return {
            "instruction": case["instruction"],
            "input": case["input"],
            "output": case["output"],
            "group": case["metadata"]["group"],
        }

    cases_digest = content_digest(
        {
            "validation": [
                {"case_id": case["case_id"], **semantic(case)} for case in validation_cases
            ],
            "test": [{"case_id": test_case["case_id"], **semantic(test_case)}],
        }
    )
    identity = {
        "format_version": 1,
        "anchor_dataset": {
            "name": "sample",
            "version": "v1",
            "registry_root": str(tmp_path),
            "source_digest": "source-digest",
            "recipe_digest": "recipe-digest",
        },
        "instruction": "请判断下列记录是否通过。",
        "group_columns": ["ticket"],
        "cases": {"validation": validation_cases, "test": [test_case]},
        "case_counts": {"validation": total, "test": 1},
        "cases_digest": cases_digest,
        "scope_note": "固定题集",
    }
    suite_id = content_digest(identity)
    manifest = {**identity, "suite_id": suite_id}
    path = root / f"{suite_id}.json"
    path.write_text(json.dumps(manifest, ensure_ascii=False))
    suite_ref = {
        "suite_id": suite_id,
        "root": str(root),
        "manifest_path": str(path),
        "case_counts": {"validation": total, "test": 1},
        "cases_digest": cases_digest,
    }

    def suite_row_factory(index, correct):
        row = _row(index, correct)
        row["source"]["evaluation_case_id"] = f"case-{index}"
        return row

    protocol = _protocol(total)
    protocol["evaluation_key"] = content_digest(
        {
            "suite_id": suite_id,
            "split": "validation",
            "cases_digest": content_digest(
                [{"case_id": case["case_id"], **semantic(case)} for case in validation_cases]
            ),
        }
    )
    dataset_v1 = _dataset(total)
    dataset_v1["evaluation_suite"] = suite_ref
    dataset_v2 = {
        **dataset_v1,
        "version": "v2",
        "source_digest": "new-source",
        "recipe_digest": "new-recipe",
    }
    first = _report(
        {0, 1},
        {1, 2},
        total=total,
        protocol=dict(protocol),
        dataset=dataset_v1,
        row_factory=suite_row_factory,
    )

    def revised_source(index, correct):
        row = suite_row_factory(index, correct)
        row["source"]["source_digest"] = "new-source"
        row["source"]["source_row_id"] = f"new-row-{index:03d}"
        return row

    second_revision = _report(
        {0, 1},
        {1, 2},
        total=total,
        protocol=dict(protocol),
        dataset=dataset_v2,
        row_factory=revised_source,
    )
    assert assess_report_pair(first, second_revision).allowed
    assert align_outcomes(first.models[0], second_revision.models[1]).counts["total"] == total

    # Changing the actual question and recomputing the entire report's own
    # comparison key must not make it a verified frozen-suite report.
    for model in second_revision.models:
        model["rows"][0]["prompt"] = "不同的实际题目"
    second_revision.protocol["prompt_digest"] = content_digest(
        [row["prompt"] for row in second_revision.models[0]["rows"]]
    )
    second_revision.comparison_key = comparison_key(
        second_revision.dataset, second_revision.protocol
    )
    changed = assess_report_models(second_revision)
    assert not changed.allowed
    assert any("实际提示" in reason and "固定开发题" in reason for reason in changed.missing)
    # A path presented as an anonymized archive is not local-suite proof.
    first.dataset["evaluation_suite"] = {
        **suite_ref,
        "root": "<REPO_ROOT>/suite",
    }
    first.comparison_key = comparison_key(first.dataset, first.protocol)
    assert not assess_report_models(first).allowed
    first.dataset["evaluation_suite"] = suite_ref
    first.comparison_key = comparison_key(first.dataset, first.protocol)

    path.write_text(json.dumps({**manifest, "scope_note": "被改动"}, ensure_ascii=False))
    stale = assess_report_pair(first, first)
    assert not stale.allowed
    assert any("固定评测套件已变更" in reason for reason in stale.missing)


def test_changed_scorer_stale_generation_duplicate_and_final_block_claim():
    report = _v08_report()
    changed = _v08_report()
    changed.evaluation_id = "b" * 32
    changed.protocol = {**changed.protocol, "scorer": "json_fields_exact", "fields": ["结论"]}
    result = assess_report_pair(report, changed)
    assert not result.allowed
    assert any("评分规则" in reason or "比较身份" in reason for reason in result.missing)

    greedy = _report({0}, {0}, total=2)
    token_protocol = {
        "scorer": "classification_exact",
        "fields": [],
        "max_new_tokens": 16,
        "strip_whitespace": True,
        "generation": TOKEN_GENERATION,
        **TOKEN_CONTRACT,
        "decoder_version": "test",
        "prompt_renderer": "render_alpaca_prompt_without_answer",
        "prompt_digest": content_digest([_prompt(0), _prompt(1)]),
        "answers_digest": content_digest([_expected(0), _expected(1)]),
    }

    def token_row(index, correct):
        row = _row(index, correct)
        output = row["output"]
        row["generated_tokens"] = 2
        row["token_proof"] = {
            "prompt_digest": content_digest(row["prompt"]),
            "output_digest": content_digest(output),
            "prompt_token_ids": [1, 2, 3],
            "generated_token_ids": [4, 9],
            "eos_token_ids": [9],
            "finish_reason": "eos",
        }
        return row

    token_report = _report({0}, {0}, total=2, protocol=token_protocol, row_factory=token_row)
    assert assess_report_models(token_report).allowed
    mismatch = assess_report_pair(greedy, token_report)
    assert not mismatch.allowed
    assert any("生成或提示协议不同" in reason for reason in mismatch.missing)

    duplicate = _v08_report()
    duplicate.models[0]["rows"][1]["source"]["source_row_id"] = duplicate.models[0]["rows"][0][
        "source"
    ]["source_row_id"]
    duplicate.models[0]["metrics"] = evaluation_metrics(
        duplicate.models[0]["rows"], duplicate.protocol, 100
    )
    duplicate_result = assess_report_models(duplicate)
    assert not duplicate_result.allowed
    assert any("题目身份重复" in reason for reason in duplicate_result.missing)

    final = _v08_report()
    final.dataset = _dataset(100, purpose="final_acceptance")
    final.comparison_key = comparison_key(final.dataset, final.protocol)
    final_result = assess_report_models(final)
    assert not final_result.allowed
    assert any("最终验收" in reason for reason in final_result.missing)


def test_failures_truncations_pending_and_missing_scores_stay_bounded():
    report = _v08_report()
    left, right = report.models
    rows_left = [
        _row(0, True),
        _row(1, False, status="truncated", truncated=True, output="半截"),
        _row(2, False, status="failed", output=None),
        _row(3, True),
    ]
    rows_right = [
        _row(0, False, status="truncated", truncated=True, output="半截"),
        _row(1, True),
        _row(2, False),
        _row(3, True),
    ]
    rows_left[2]["source"]["severe"] = True
    rows_right[2]["source"]["severe"] = True
    comparison = align_outcomes(
        {"label": "A", "rows": rows_left}, {"label": "B", "rows": rows_right}
    )
    counts = comparison.counts
    assert counts["total"] == 4
    assert (
        counts["newly_wrong"],
        counts["corrected"],
        counts["still_wrong"],
        counts["still_correct"],
    ) == (
        1,
        1,
        1,
        1,
    )
    assert counts["truncated_subset"] == 2
    assert counts["failed_subset"] == 1
    assert counts["failed_left"] == 1
    assert counts["truncated_left"] == 1 and counts["truncated_right"] == 1
    assert counts["severe_total"] == 1 and counts["severe_still_wrong"] == 1
    assert comparison.cases[0].severe and comparison.cases[0].outcome == "still_wrong"
    assert "子集" in outcome_summary_lines(comparison)[1]

    pending_left = {"label": "A", "rows": [_row(0, False), _row(1, None)]}
    pending_right = {"label": "B", "rows": [_row(0, None), _row(1, True)]}
    pending = align_outcomes(pending_left, pending_right)
    assert pending.counts["total"] == 2
    assert pending.counts["pending"] == 2
    assert pending.counts["corrected"] == 0
    assert pending.counts["missing_scores"] == 2

    missing_key_left = {"label": "A", "rows": [{**_row(0, False), "correct": False}]}
    missing_key_right = {"label": "B", "rows": [_row(0, False)]}
    missing_key_right["rows"][0].pop("correct")
    missing_row = align_outcomes(missing_key_left, missing_key_right)
    assert missing_row.counts["pending"] == 1
    assert missing_row.counts["corrected"] == 0


def test_summary_and_case_ui_remove_claims_when_ineligible():
    report = _v08_report()
    allowed_lines = "\n".join(summarize_comparison(report))
    assert "逐题结果对照（分母 100 题）" in allowed_lines
    clear_gain = _report({0}, set(range(10)), total=10)
    assert "本轮微调比基座答对更多" in "\n".join(summarize_comparison(clear_gain))

    final = _report(set(range(81)), set(range(1, 87)), purpose="final_acceptance")
    final_lines = "\n".join(summarize_comparison(final))
    assert "不能给出受控的改进结论" in final_lines
    assert "本轮微调比基座答对更多" not in final_lines
    assert "微调没有带来可见变化" not in final_lines

    def render(data):
        from ui.components.case_comparison import render_case_comparison

        render_case_comparison(data, key_prefix="c3")

    small = _report({0, 1}, {1, 2}, total=4)
    page = AppTest.from_function(
        render,
        args=({"report": asdict(small), "counts": {"development_groups": None}},),
        default_timeout=45,
    ).run()
    page.segmented_control(key="c3-view").set_value("两模型对照").run()
    assert not page.exception
    assert any("逐题结果对照（分母 4 题）" in c.value for c in page.caption)

    bad = _report({0, 1}, {1, 2}, total=4, purpose="final_acceptance")
    bad_page = AppTest.from_function(
        render,
        args=({"report": asdict(bad), "counts": {"development_groups": None}},),
        default_timeout=45,
    ).run()
    bad_page.segmented_control(key="c3-view").set_value("两模型对照").run()
    assert not bad_page.exception
    assert any(
        "不能给出受控改进结论" in w.value and "最终验收" in w.value for w in bad_page.warning
    )
    assert not any("逐题结果对照（分母" in c.value for c in bad_page.caption)


def test_report_summary_lightweight_fixtures_keep_existing_wording():
    rows = [{"status": "scored", "output": "答案", "prompt": "题", "correct": True}]
    models = [
        {"label": "基座", "metrics": {"total": 1, "exact_match": 0.0}, "rows": rows},
        {"label": "本轮微调", "metrics": {"total": 1, "exact_match": 1.0}, "rows": rows},
    ]
    # SimpleNamespace lacks report metadata; legacy lightweight fixtures remain unchanged.
    joined = "\n".join(summarize_comparison(SimpleNamespace(models=models)))
    assert "不能给出受控的改进结论" not in joined
