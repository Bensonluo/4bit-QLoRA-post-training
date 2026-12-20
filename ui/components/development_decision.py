"""Record an explicit decision for a successful standalone candidate comparison."""

from __future__ import annotations

from dataclasses import asdict
from typing import Any

import streamlit as st

from src.workbench.report_summary import ITERATION_DECISION_NAMES
from src.workbench.sources import content_digest
from ui import runtime


def render_development_decision(
    iterations: Any,
    intake: Any,
    session: Any,
    run_id: str,
    report: Any,
    *,
    eligible: bool,
    current_report: bool,
    read_only: bool,
) -> None:
    st.write("**开发决定（采用、继续、停止或证据不足）**")
    st.caption("决定绑定这个训练版本和本次开发题报告。最终验收仍需单独完成。")
    try:
        records, unreadable = iterations.list_development_decisions_tolerant(session.session_id)
    except (ValueError, OSError, RuntimeError, AttributeError) as exc:
        st.error(f"已有开发决定暂不可读取：{exc}")
        return
    latest = next((item for item in records if item["run_id"] == run_id), None)
    if unreadable:
        st.warning("有开发决定记录无法核验，请先核对记录。")
        return
    if latest:
        name = ITERATION_DECISION_NAMES[latest["decision"]]
        if latest["evaluation_id"] == report.evaluation_id and latest[
            "evaluation_report_digest"
        ] == content_digest(asdict(report)):
            st.info(f"已记录：{name}。理由：{latest['decision_reason']}")
        else:
            st.caption(
                f"本版本最近的决定为「{name}」，依据报告 {latest['evaluation_id'][:8]}。"
                "本页报告与该决定的依据不同，请重新核对后选择是否更新决定。"
            )
    if read_only or not current_report:
        return
    options = list(ITERATION_DECISION_NAMES) if eligible else ["insufficient_evidence"]
    key = f"development-decision-{run_id}-{report.evaluation_id}"
    with st.form(key):
        decision = st.selectbox(
            "本轮开发决定",
            options,
            format_func=lambda value: ITERATION_DECISION_NAMES[value],
            index=None,
        )
        reason = st.text_area("开发决定的业务理由", max_chars=2000)
        submitted = runtime.action_submit("保存开发决定")
    if submitted:
        try:
            current = intake.load(session.session_id)
            if current.revision != session.revision:
                raise ValueError("任务已更新，请重新核对当前数据和报告。")
            iterations.record_development_decision(
                current,
                run_id,
                report.evaluation_id,
                decision,
                reason,
                expected_id=latest["decision_id"] if latest else None,
            )
        except (ValueError, RuntimeError, OSError) as exc:
            st.error(str(exc))
        else:
            st.rerun()
