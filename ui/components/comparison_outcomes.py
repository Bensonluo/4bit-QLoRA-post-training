"""Render eligible comparison outcomes with regressions and severe cases first."""

from __future__ import annotations

from typing import Any

import pandas as pd
import streamlit as st

from src.workbench.comparison_evidence import (
    OUTCOME_LABELS,
    CaseOutcome,
    ComparisonEligibility,
    align_outcomes,
    eligibility_lines,
    outcome_summary_lines,
)


def _state_text(case: CaseOutcome, side: str) -> str:
    labels = []
    if side == "left":
        if case.left_truncated:
            labels.append("截断")
        if case.left_failed:
            labels.append("失败")
        correct = case.left_correct
        status = case.left_status
    else:
        if case.right_truncated:
            labels.append("截断")
        if case.right_failed:
            labels.append("失败")
        correct = case.right_correct
        status = case.right_status
    if not labels:
        labels.append(status or "已记录")
    if correct is True:
        labels.append("答对")
    elif correct is False:
        labels.append("答错")
    else:
        labels.append("待判断")
    return " · ".join(dict.fromkeys(labels))


def outcome_rows(
    comparison: Any, left_model: dict[str, Any], right_model: dict[str, Any]
) -> pd.DataFrame:
    rows = []
    for case in comparison.cases:
        rows.append(
            {
                "题目": f"第 {case.left_index + 1} 题"
                if isinstance(case.left_index, int)
                else case.case_key[:12],
                "结果": OUTCOME_LABELS.get(case.outcome, case.outcome),
                "严重": "是" if case.severe else "",
                f"左 · {left_model.get('label', 'A')}": _state_text(case, "left"),
                f"右 · {right_model.get('label', 'B')}": _state_text(case, "right"),
                "期望答案": case.expected[:160],
                f"左输出 · {left_model.get('label', 'A')}": (
                    case.left_output[:160] if isinstance(case.left_output, str) else "未生成"
                ),
                f"右输出 · {right_model.get('label', 'B')}": (
                    case.right_output[:160] if isinstance(case.right_output, str) else "未生成"
                ),
            }
        )
    return pd.DataFrame(rows)


def render_eligibility(eligibility: ComparisonEligibility) -> None:
    if eligibility.allowed:
        for line in eligibility_lines(eligibility):
            st.caption(line)
    else:
        for line in eligibility_lines(eligibility):
            st.warning(line)


def render_outcome_comparison(
    left_model: dict[str, Any],
    right_model: dict[str, Any],
    *,
    eligibility: ComparisonEligibility,
    key_prefix: str,
    show_eligibility: bool = True,
    severe_options: list[int] | None = None,
) -> Any | None:
    """Show summary facts and a severe-first case table, only when eligible."""
    if show_eligibility:
        render_eligibility(eligibility)
    if not eligibility.allowed:
        return None
    severe_keys: list[str] = []
    try:
        comparison = align_outcomes(left_model, right_model)
    except ValueError as exc:
        st.warning(f"不能给出受控改进结论：{exc}")
        return None
    options = severe_options
    if options is None:
        rows = left_model.get("rows", [])
        options = [
            row["index"]
            for row in rows
            if isinstance(row, dict) and isinstance(row.get("index"), int)
        ]
    selected_indices = set(options)
    labels = {
        case.case_key: case.left_index
        for case in comparison.cases
        if isinstance(case.left_index, int) and case.left_index in selected_indices
    }
    if labels:
        selected_labels = st.multiselect(
            "标为严重错误的题（业务规则或人工确认，排在最前）",
            list(labels),
            format_func=lambda key: f"第 {labels[key] + 1} 题",
            key=f"{key_prefix}-severe-cases",
        )
        severe_keys = list(selected_labels)
    if severe_keys:
        comparison = align_outcomes(left_model, right_model, severe_keys=severe_keys)
    for line in outcome_summary_lines(comparison):
        st.caption(line)
    with st.expander("逐题结果对照（退步与严重错误优先）"):
        st.caption("逐题证据优先于推断原因；失败与截断保留在分母中，缺失评分单独列为待人工核对。")
        st.dataframe(
            outcome_rows(comparison, left_model, right_model),
            hide_index=True,
            width="stretch",
        )
    return comparison
