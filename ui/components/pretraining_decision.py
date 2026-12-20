"""B5 task-page section: record the pre-training decision with its reasons.

The section reads and writes one local record through the service only. It
starts nothing: no worker, no training plan, no frozen acceptance term.
"""

from __future__ import annotations

from typing import Any

import streamlit as st

from src.workbench.baseline_scoring import BaselineScoringService
from src.workbench.pretraining_decision import (
    OUTCOME_NAMES,
    OUTCOMES,
    PretrainingDecisionService,
    decision_lines,
)
from ui import runtime

NO_SCORE = "暂无评分"
INSUFFICIENT = "insufficient_evidence"
TRIAL = "run_small_trial"


def _stores(project_root: Any, read_only: bool, revision: int) -> dict[str, Any]:
    options = {"read_only": True} if read_only else {}
    workbench = project_root / "outputs" / "workbench"
    scores = BaselineScoringService(workbench / "baseline-scores", **options)

    def milestone(session_id: str) -> None:
        # Optional local pilot record; off unless the environment flag asks for it.
        from src.workbench.pilot_milestones import PilotMilestones

        PilotMilestones(workbench / "pilot").record(
            session_id, "initial_decision", "reached", revision=revision
        )

    return {
        "scores": scores,
        "decisions": PretrainingDecisionService(
            workbench / "pretraining-decisions",
            scoring_root=workbench / "business-scoring",
            scores_root=scores.root,
            on_saved=None if read_only else milestone,
            read_only=read_only,
        ),
    }


def render_pretraining_decision(session: Any, *, read_only: bool) -> dict[str, Any] | None:
    """The task-page section. A store problem is reported and the page goes on."""
    from ui import config

    sid = session.session_id
    try:
        stores = _stores(config.PROJECT_ROOT, read_only, session.revision)
    except (OSError, ValueError) as exc:
        st.error(f"训练前的决定暂不可用（原因：{exc}）。不影响任务的其他部分。")
        return None
    decisions = stores["decisions"]

    latest = None
    try:
        latest = decisions.latest(session)
        scores = decisions.available_scores(session)
    except (OSError, ValueError) as exc:
        st.error(f"读取已有决定失败（原因：{exc}）。")
        scores = []

    st.write("**最近一次决定**")
    if latest is None:
        st.caption("还没有记录。训练前先说清做不做、为什么，后面才有可对照的依据。")
    else:
        for line in decision_lines(latest):
            if latest["state"] == "historical":
                st.warning(line)
            else:
                st.write(line)

    if read_only:
        st.caption("展示模式只浏览已有决定，不记录新的。")
        return latest

    st.write("**记下这次的决定**")
    options = {outcome: f"{OUTCOME_NAMES[outcome]}" for outcome in OUTCOMES}
    outcome = st.selectbox(
        "决定", list(options), format_func=lambda key: options[key], key=f"pd_outcome_{sid}"
    )
    reason = st.text_area("理由", key=f"pd_reason_{sid}", max_chars=2000)
    score_options = {NO_SCORE: NO_SCORE}
    for item in scores:
        summary = item["summary"]
        score_options[item["score_id"]] = (
            f"{item['score_id'][:12]} · {summary['expected']} 题"
            + (f"答对 {summary['correct']}" if summary["exact_match"] is not None else "待人工核对")
            + f"，返回 {summary['returned']}"
        )
    chosen = st.selectbox(
        "依据的现有流程评分",
        list(score_options),
        format_func=lambda key: score_options[key],
        key=f"pd_score_{sid}",
    )
    score = next((item for item in scores if item["score_id"] == chosen), None)
    if chosen == NO_SCORE:
        st.caption("还没有评分时，只能记「证据不足」「先改进数据」或「先修改提示词或规则」。")
    draft = decisions.success_draft(session, score)
    measured = draft["current_process"]
    st.caption(
        "成功标准草稿（未冻结）："
        + (
            f"{draft['metric']}，现有流程 {measured['correct']}/{measured['expected']}；目标由下面写明。"
            if measured and measured["correct"] is not None
            else f"{draft['metric']}，现有流程成绩未知；不预设目标或阈值。"
        )
    )
    needs_trial = outcome == TRIAL
    needs_missing = outcome == INSUFFICIENT
    if needs_trial:
        st.caption("做试验前写明：想验证什么、答对多少算够。")
    if needs_missing:
        st.caption("证据不足也要写明缺什么、下一步核查什么。")
    intended = st.text_input("想验证什么（试验必填）", key=f"pd_intended_{sid}")
    target = st.text_input("成功标准的目标（试验必填，由你写明）", key=f"pd_target_{sid}")
    missing_item = st.text_input("缺什么证据（证据不足必填）", key=f"pd_missing_{sid}")
    next_check = st.text_input("下一步核查（证据不足必填）", key=f"pd_next_{sid}")
    regression = st.text_input(
        "不能接受的退步（可留空，留空记为未写明）", key=f"pd_regression_{sid}"
    )
    minutes = st.number_input("候选每条处理分钟（成本假设，可留空）", min_value=0.0, value=None)
    review_rate = st.number_input(
        "候选每条需人工复核的占比（0–1，可留空）", min_value=0.0, max_value=1.0, value=None
    )
    cost = st.session_state.get(f"pb_cost_account_{sid}")
    use_cost = False
    if cost and cost["suite_id"] == decisions.current_suite_id(session):
        use_cost = st.checkbox(
            "同时记录上方已折算的工作量成本", value=True, key=f"pd_use_cost_{sid}"
        )
    if runtime.action_button("记下这份决定", key=f"pd_save_{sid}"):
        assumptions: dict[str, Any] = {
            key: value
            for key, value in (
                ("candidate_minutes_per_item", minutes),
                ("candidate_review_rate", review_rate),
            )
            if value is not None
        }
        if use_cost and cost is not None:
            assumptions["workload"] = cost["account"]
        content = {
            "outcome": outcome,
            "reason": reason,
            "evidence": {"score_id": chosen} if score else None,
            "intended_improvement": intended,
            "target": target,
            "missing_item": missing_item,
            "next_check": next_check,
            "unacceptable_regression": regression,
            "cost_assumptions": assumptions or None,
        }
        try:
            saved = decisions.save(session, content)
        except (ValueError, RuntimeError, OSError) as exc:
            st.error(str(exc))
        else:
            # Rerun so the entry above is this one; saving again adds nothing.
            st.session_state[f"pd_saved_{sid}"] = saved["decision_id"]
            st.rerun()
    shown = st.session_state.pop(f"pd_saved_{sid}", None)
    if shown:
        st.success(f"已记录决定 {shown[:12]}。没有启动训练，也没有冻结验收标准。")
    return latest
