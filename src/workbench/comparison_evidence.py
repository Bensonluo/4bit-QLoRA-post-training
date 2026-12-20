"""Eligibility and aligned case outcomes for controlled development comparisons.

A stored report can always be browsed, but an improvement claim requires that
both sides describe the same frozen cases, prompts, answers, scoring rule and
generation contract. This module keeps that decision explicit and separates
binary outcome categories without dropping failures or truncations from the
denominator.
"""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import asdict, dataclass, is_dataclass
from typing import Any

from src.workbench.baseline_scoring import PROCESS_LABEL
from src.workbench.business_evaluation import (
    TOKEN_GENERATION,
    EvaluationReport,
    assert_comparable,
    comparison_key,
    verify_evaluation_report,
)
from src.workbench.sources import canonical, content_digest

CASE_OUTCOMES = ("newly_wrong", "corrected", "still_wrong", "still_correct", "pending")
OUTCOME_LABELS = {
    "newly_wrong": "退步",
    "corrected": "修正",
    "still_wrong": "仍错",
    "still_correct": "仍对",
    "pending": "待人工核对",
}
_SEVERE_VALUES = {"severe", "critical", "high", "严重", "高"}
_CONTROLLED_GENERATION_KEYS = (
    "generation",
    "input_tokenization",
    "decoding",
    "stopping",
    "prompt_renderer",
    "max_new_tokens",
    "decoder_version",
)
_CONTROLLED_SCORING_KEYS = ("scorer", "fields", "strip_whitespace", "custom_scoring")


@dataclass(frozen=True)
class ComparisonEligibility:
    """Whether a controlled improvement comparison is supported, and missing facts."""

    allowed: bool
    missing: tuple[str, ...] = ()
    kind: str = "controlled_model"

    @property
    def reason(self) -> str:
        return "；".join(self.missing)

    @property
    def label(self) -> str:
        return PROCESS_LABEL if self.kind == "process" else "受控模型对照"


@dataclass(frozen=True)
class CaseOutcome:
    case_key: str
    outcome: str
    left_index: int | None
    right_index: int | None
    left_correct: bool | None
    right_correct: bool | None
    left_status: str
    right_status: str
    left_failed: bool
    right_failed: bool
    left_truncated: bool
    right_truncated: bool
    severe: bool
    expected: str
    prompt: str
    source: dict[str, Any]
    left_output: str | None
    right_output: str | None

    @property
    def failed_subset(self) -> bool:
        return self.left_failed or self.right_failed

    @property
    def truncated_subset(self) -> bool:
        return self.left_truncated or self.right_truncated


@dataclass(frozen=True)
class OutcomeComparison:
    counts: dict[str, int]
    cases: tuple[CaseOutcome, ...]
    severe_keys: tuple[str, ...] = ()

    @property
    def regressions(self) -> int:
        return self.counts["newly_wrong"]

    @property
    def corrected(self) -> int:
        return self.counts["corrected"]


def _report_dict(report: Any) -> dict[str, Any] | None:
    if isinstance(report, EvaluationReport):
        return asdict(report)
    if is_dataclass(report) and not isinstance(report, type):
        return asdict(report)
    if isinstance(report, dict):
        return report
    return None


def _as_report(report: Any) -> EvaluationReport | None:
    data = _report_dict(report)
    if data is None or not all(
        isinstance(data.get(key), kind)
        for key, kind in (
            ("evaluation_id", str),
            ("created_at", str),
            ("dataset", dict),
            ("protocol", dict),
            ("comparison_key", str),
            ("status", str),
            ("models", list),
        )
    ):
        return None
    try:
        return EvaluationReport(
            evaluation_id=data["evaluation_id"],
            created_at=data["created_at"],
            dataset=data["dataset"],
            protocol=data["protocol"],
            comparison_key=data["comparison_key"],
            status=data["status"],
            models=data.get("models", []),
            notes=data.get("notes", []),
        )
    except (KeyError, TypeError):
        return None


def _add(issues: list[str], message: str) -> None:
    if message not in issues:
        issues.append(message)


def _row_case_key(row: dict[str, Any]) -> str | None:
    source = row.get("source")
    if not isinstance(source, dict):
        return None
    for field in ("evaluation_case_id", "source_row_id"):
        value = source.get(field)
        if isinstance(value, str) and value.strip():
            return f"{field}:{value.strip()}"
    return None


def _row_is_failed(row: dict[str, Any]) -> bool:
    return row.get("status") == "failed" or (
        row.get("output") is None and row.get("status") != "scored"
    )


def _row_is_truncated(row: dict[str, Any]) -> bool:
    return bool(row.get("truncated")) or row.get("status") == "truncated"


def _source_is_severe(row: dict[str, Any]) -> bool:
    source = row.get("source")
    if not isinstance(source, dict):
        return False
    if source.get("severe") is True:
        return True
    severity = source.get("severity")
    return isinstance(severity, str) and severity.strip().lower() in _SEVERE_VALUES


def _suite_issues(report: EvaluationReport) -> list[str]:
    """Verify a fixed-suite manifest when the report points at a local suite."""
    dataset = report.dataset
    suite = dataset.get("evaluation_suite")
    if suite is None:
        return []
    if not isinstance(suite, dict):
        return ["固定评测套件记录格式无效"]
    root = suite.get("root")
    if isinstance(root, str) and "<REPO_ROOT>" in root:
        return ["公开历史记录未附可核验的固定评测套件，仅可浏览原始对照证据"]
    try:
        from src.data.loaders import render_alpaca_prompt
        from src.workbench.evaluation_suites import _semantic, verify_suite

        manifest = verify_suite(suite)
        cases = manifest["cases"]["validation"]
        by_id = {case["case_id"]: case for case in cases}
        split_digest = content_digest(
            [{"case_id": case["case_id"], **_semantic(case)} for case in cases]
        )
        key = content_digest(
            {"suite_id": manifest["suite_id"], "split": "validation", "cases_digest": split_digest}
        )
        if report.protocol.get("evaluation_key") != key:
            return ["固定开发题的比较身份与实际套件不一致"]
        for model in report.models:
            rows = model["rows"]
            if len(rows) != len(cases) or {
                row["source"].get("evaluation_case_id") for row in rows
            } != set(by_id):
                return ["固定评测套件题目身份与报告记录不一致（套件可能已更新）"]
            for row in rows:
                case = by_id[row["source"]["evaluation_case_id"]]
                source, frozen_source = row["source"], case["metadata"]
                if (
                    row["prompt"] != render_alpaca_prompt({**case, "output": ""})
                    or row["expected"] != case["output"]
                    or any(
                        canonical(source.get(field)) != canonical(frozen_source.get(field))
                        for field in ("group", "temporal")
                    )
                ):
                    return ["报告中的实际提示、标准答案、业务分组或时间信息与固定开发题不一致"]
    except (KeyError, TypeError, ValueError, OSError, AttributeError) as exc:
        return [f"固定评测套件已变更或无法核验：{exc}"]
    return []


def _single_report_issues(report: EvaluationReport) -> list[str]:
    issues: list[str] = []
    if report.dataset.get("purpose") != "development_only":
        _add(issues, "用途不是开发集对照（最终验收报告不能用于改进比较）")
    if report.dataset.get("split") != "validation":
        _add(issues, "数据分区不是开发集，不能用于改进比较")
    if report.status not in {"completed", "completed_with_failures"}:
        _add(issues, "评测尚未完整完成，不能作为已完成对照")
    if report.protocol.get("generation") not in {"greedy_v1", TOKEN_GENERATION}:
        _add(issues, "生成协议缺失或无法核验")
    try:
        expected_key = comparison_key(report.dataset, report.protocol)
    except (KeyError, TypeError, ValueError):
        expected_key = None
    if expected_key is None:
        _add(issues, "评测数据或协议记录不完整，无法核验比较身份")
    elif report.comparison_key != expected_key:
        _add(issues, "评测报告的比较身份与数据/协议内容不一致（评分或生成协议可能已改变）")
    try:
        verify_evaluation_report(report)
    except (KeyError, TypeError, ValueError) as exc:
        _add(issues, f"评测报告完整性校验失败：{exc}")
    if not report.models:
        _add(issues, "评测报告没有模型结果")
    if (
        report.dataset.get("purpose") == "development_only"
        and report.dataset.get("split") == "validation"
    ):
        for issue in _suite_issues(report):
            _add(issues, issue)
    suite = report.dataset.get("evaluation_suite")
    seen_any = False
    for model in report.models:
        if not isinstance(model, dict) or not isinstance(model.get("rows"), list):
            continue
        rows = model["rows"]
        identities: list[str] = []
        for row in rows:
            if not isinstance(row, dict):
                continue
            key = _row_case_key(row)
            if key is None:
                _add(issues, "题目缺少可核验的身份（evaluation_case_id 或 source_row_id）")
                continue
            if isinstance(suite, dict) and suite and not key.startswith("evaluation_case_id:"):
                _add(issues, "固定套件报告缺少 evaluation_case_id，无法核验题目身份")
            identities.append(key)
            seen_any = True
        if len(set(identities)) != len(identities):
            _add(issues, "同一报告内题目身份重复，不能形成逐题对照")
    if report.models and not seen_any:
        _add(issues, "评测报告缺少可核验的逐题记录")
    return issues


def _address(report: EvaluationReport, issues: list[str]) -> list[str]:
    return [f"报告 {report.evaluation_id[:8]}：{issue}" for issue in issues]


def assess_report_models(report: Any) -> ComparisonEligibility:
    """Check whether models inside one report may be presented as controlled evidence."""
    parsed = _as_report(report)
    if parsed is None:
        return ComparisonEligibility(False, ("评测报告格式无效，无法核验比较资格",))
    issues = _single_report_issues(parsed)
    return ComparisonEligibility(not issues, tuple(issues))


def assess_report_pair(left: Any, right: Any) -> ComparisonEligibility:
    """Check whether two reports may be compared for a controlled improvement claim."""
    left_report, right_report = _as_report(left), _as_report(right)
    if left_report is None or right_report is None:
        return ComparisonEligibility(False, ("评测报告格式无效，无法核验比较资格",))
    issues: list[str] = []
    for issue in _address(left_report, _single_report_issues(left_report)):
        _add(issues, issue)
    for issue in _address(right_report, _single_report_issues(right_report)):
        _add(issues, issue)
    left_protocol, right_protocol = left_report.protocol, right_report.protocol
    for key in _CONTROLLED_SCORING_KEYS:
        if canonical(left_protocol.get(key)) != canonical(right_protocol.get(key)):
            _add(issues, "评分规则不同，不能作为受控改进对照")
            break
    for key in _CONTROLLED_GENERATION_KEYS:
        if canonical(left_protocol.get(key)) != canonical(right_protocol.get(key)):
            _add(issues, "生成或提示协议不同，不能作为受控改进对照")
            break
    if left_report.comparison_key != right_report.comparison_key:
        _add(issues, "开发评测套件、提示、答案或评分/生成协议身份不同")
    left_rows = _first_model_rows(left_report)
    right_rows = _first_model_rows(right_report)
    if left_rows is None or right_rows is None:
        _add(issues, "评测报告没有可用于逐题对照的记录")
        return ComparisonEligibility(False, tuple(issues))
    for name, rows in (("左侧", left_rows), ("右侧", right_rows)):
        keys = [_row_case_key(row) for row in rows if isinstance(row, dict)]
        if len(keys) != len(set(key for key in keys if key is not None)):
            _add(issues, f"{name}报告题目身份缺失或重复")
    left_map = {_row_case_key(row): row for row in left_rows if isinstance(row, dict)}
    right_map = {_row_case_key(row): row for row in right_rows if isinstance(row, dict)}
    if set(left_map) != set(right_map) or None in left_map or None in right_map:
        _add(issues, "两侧报告的题目身份集合不同，不能逐题对照")
    common_case_keys = sorted(
        case_key for case_key in left_map.keys() & right_map.keys() if case_key is not None
    )
    for case_key in common_case_keys:
        left_row, right_row = left_map[case_key], right_map[case_key]
        if not _same_case(case_key, left_row, right_row):
            _add(issues, "同一题目的实际提示、标准答案或来源不同")
            break
    try:
        assert_comparable(left_report, right_report)
    except (KeyError, TypeError, ValueError) as exc:
        _add(issues, f"同题对照核验未通过：{exc}")
    return ComparisonEligibility(not issues, tuple(issues))


def _first_model_rows(report: EvaluationReport) -> list[dict[str, Any]] | None:
    if not report.models:
        return None
    first = report.models[0]
    rows = first.get("rows") if isinstance(first, dict) else None
    return rows if isinstance(rows, list) else None


def _row_map(model: dict[str, Any]) -> dict[str, dict[str, Any]]:
    rows = model.get("rows") if isinstance(model, dict) else None
    if not isinstance(rows, list):
        raise ValueError("模型记录缺少逐题结果，无法对照。")
    mapped: dict[str, dict[str, Any]] = {}
    for row in rows:
        if not isinstance(row, dict):
            raise ValueError("逐题记录格式无效，无法对照。")
        key = _row_case_key(row)
        if key is None:
            raise ValueError("题目缺少可核验的身份，不能形成逐题对照。")
        if key in mapped:
            raise ValueError(f"题目身份重复：{key}。")
        mapped[key] = row
    return mapped


def _severity_keys(rows: dict[str, dict[str, Any]]) -> set[str]:
    return {key for key, row in rows.items() if _source_is_severe(row)}


def _same_case(key: str, left: dict[str, Any], right: dict[str, Any]) -> bool:
    if left.get("prompt") != right.get("prompt") or left.get("expected") != right.get("expected"):
        return False
    a, b = left["source"], right["source"]
    if key.startswith("evaluation_case_id:"):
        # A data revision can move an unchanged held-out case to another raw
        # row or source digest. The fixed ID, rendered prompt, target, group
        # and temporal scope still identify the same question.
        return all(
            canonical(a.get(field)) == canonical(b.get(field)) for field in ("group", "temporal")
        )
    return canonical({k: v for k, v in a.items() if k not in {"severe", "severity"}}) == canonical(
        {k: v for k, v in b.items() if k not in {"severe", "severity"}}
    )


def align_outcomes(
    left_model: dict[str, Any],
    right_model: dict[str, Any],
    *,
    severe_keys: Iterable[str] = (),
) -> OutcomeComparison:
    """Align two model records by stable case identity and categorize outcomes."""
    left, right = _row_map(left_model), _row_map(right_model)
    if set(left) != set(right):
        raise ValueError("两侧模型的题目身份不一致，不能形成逐题结果对照。")
    explicit_severe = {key for key in severe_keys if isinstance(key, str)}
    severe = explicit_severe | _severity_keys(left) | _severity_keys(right)
    counts = dict.fromkeys(
        (
            "total",
            "left_correct",
            "right_correct",
            "corrected",
            "newly_wrong",
            "still_wrong",
            "still_correct",
            "pending",
            "left_pending",
            "right_pending",
            "missing_scores",
            "failed_subset",
            "truncated_subset",
            "failed_left",
            "failed_right",
            "truncated_left",
            "truncated_right",
            "severe_total",
            "severe_newly_wrong",
            "severe_still_wrong",
        ),
        0,
    )
    cases: list[CaseOutcome] = []
    for key in sorted(left):
        left_row, right_row = left[key], right[key]
        if not _same_case(key, left_row, right_row):
            raise ValueError(f"同一题目的提示、答案或来源不同：{key}。")
        left_correct, right_correct = left_row.get("correct"), right_row.get("correct")
        if left_correct is not None and type(left_correct) is not bool:
            raise ValueError("左侧题目的正确标记无效。")
        if right_correct is not None and type(right_correct) is not bool:
            raise ValueError("右侧题目的正确标记无效。")
        left_failed, right_failed = _row_is_failed(left_row), _row_is_failed(right_row)
        left_truncated, right_truncated = (
            _row_is_truncated(left_row),
            _row_is_truncated(right_row),
        )
        for side, correct, failed, truncated in (
            ("左", left_correct, left_failed, left_truncated),
            ("右", right_correct, right_failed, right_truncated),
        ):
            if correct is True and (failed or truncated):
                raise ValueError(f"{side}侧失败或截断的题目不能记为正确。")
        if left_correct is None or right_correct is None:
            outcome = "pending"
        elif left_correct and right_correct:
            outcome = "still_correct"
        elif left_correct and not right_correct:
            outcome = "newly_wrong"
        elif not left_correct and right_correct:
            outcome = "corrected"
        else:
            outcome = "still_wrong"
        severe_case = key in severe or _source_is_severe(left_row) or _source_is_severe(right_row)
        source = left_row.get("source")
        case = CaseOutcome(
            case_key=key,
            outcome=outcome,
            left_index=left_row.get("index"),
            right_index=right_row.get("index"),
            left_correct=left_correct,
            right_correct=right_correct,
            left_status=str(left_row.get("status", "")),
            right_status=str(right_row.get("status", "")),
            left_failed=left_failed,
            right_failed=right_failed,
            left_truncated=left_truncated,
            right_truncated=right_truncated,
            severe=severe_case,
            expected=str(left_row.get("expected", "")),
            prompt=str(left_row.get("prompt", "")),
            source=source if isinstance(source, dict) else {},
            left_output=left_row.get("output"),
            right_output=right_row.get("output"),
        )
        cases.append(case)
        counts["total"] += 1
        counts["left_correct"] += int(left_correct is True)
        counts["right_correct"] += int(right_correct is True)
        counts[outcome] += 1
        counts["left_pending"] += int(left_correct is None)
        counts["right_pending"] += int(right_correct is None)
        counts["missing_scores"] += int(left_correct is None or right_correct is None)
        counts["failed_left"] += int(left_failed)
        counts["failed_right"] += int(right_failed)
        counts["truncated_left"] += int(left_truncated)
        counts["truncated_right"] += int(right_truncated)
        counts["failed_subset"] += int(case.failed_subset)
        counts["truncated_subset"] += int(case.truncated_subset)
        if severe_case:
            counts["severe_total"] += 1
            if outcome == "newly_wrong":
                counts["severe_newly_wrong"] += 1
            if outcome == "still_wrong":
                counts["severe_still_wrong"] += 1

    order = {"newly_wrong": 0, "still_wrong": 1, "corrected": 2, "pending": 3, "still_correct": 4}
    cases.sort(key=lambda item: (not item.severe, order[item.outcome], item.case_key))
    return OutcomeComparison(counts=counts, cases=tuple(cases), severe_keys=tuple(sorted(severe)))


def outcome_summary_lines(comparison: OutcomeComparison) -> list[str]:
    """Plain-language outcome facts that keep subsets inside the denominator."""
    counts = comparison.counts
    lines = [
        f"逐题结果对照（分母 {counts['total']} 题）：退步 {counts['newly_wrong']} 题、"
        f"修正 {counts['corrected']} 题、仍错 {counts['still_wrong']} 题、"
        f"仍对 {counts['still_correct']} 题；待人工核对 {counts['pending']} 题。",
        f"失败 {counts['failed_subset']} 题、截断 {counts['truncated_subset']} 题是上述结果的子集，"
        f"仍保留在 {counts['total']} 题分母中；缺失评分的 {counts['missing_scores']} 题不当作修正。",
    ]
    if counts["severe_total"]:
        lines.append(
            f"已标记严重错误 {counts['severe_total']} 题并排在最前：其中退步 "
            f"{counts['severe_newly_wrong']} 题、仍错 {counts['severe_still_wrong']} 题。"
        )
    return lines


def eligibility_lines(eligibility: ComparisonEligibility) -> list[str]:
    if eligibility.allowed:
        return [f"比较资格：{eligibility.label}（题目身份、答案、提示、评分与生成协议已核验）。"]
    return [
        f"不能给出受控改进结论（{eligibility.label}缺失事实）："
        + "；".join(eligibility.missing)
        + "。"
    ]


def case_key_for_index(model: dict[str, Any], index: int) -> str | None:
    rows = model.get("rows") if isinstance(model, dict) else None
    if not isinstance(rows, list):
        return None
    for row in rows:
        if isinstance(row, dict) and row.get("index") == index:
            return _row_case_key(row)
    return None


def outcome_case_key(case: CaseOutcome) -> str:
    return case.case_key


def case_content_signature(case: CaseOutcome) -> str:
    return content_digest({"expected": case.expected, "prompt": case.prompt, "source": case.source})
