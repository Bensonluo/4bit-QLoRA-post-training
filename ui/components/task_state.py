"""Presentation of the existing intake state; no second workflow state machine."""

from __future__ import annotations

import re
from dataclasses import dataclass
from html import escape

import streamlit as st

from src.workbench.intake_models import IntakeSession
from src.workbench.task_next_action import (
    PREPARATION_STEPS,
    TaskRecords,
    load_task_records,
    task_action,
)


@dataclass(frozen=True)
class TaskState:
    label: str
    hint: str
    step: int | None
    attention: bool = False
    key: str = "preparation"
    anchor: str | None = None


def _records_for(
    session: IntakeSession,
    records: TaskRecords | None,
    project_root: str | None,
) -> TaskRecords:
    if records is not None:
        return records
    from ui import config

    return load_task_records(
        project_root or config.PROJECT_ROOT, sessions=[session], read_only=True
    )


def task_state(
    session: IntakeSession,
    records: TaskRecords | None = None,
    *,
    project_root: str | None = None,
) -> TaskState:
    action = task_action(
        session,
        _records_for(session, records, project_root),
        project_root=project_root,
    )
    return TaskState(
        label=action.label,
        hint=action.hint,
        step=action.step,
        attention=action.attention,
        key=action.key,
        anchor=action.anchor,
    )


def preparation_progress(
    session: IntakeSession,
    records: TaskRecords | None = None,
    *,
    project_root: str | None = None,
) -> TaskState:
    state = task_state(session, records, project_root=project_root)
    eyebrow = "当前准备阶段" if state.key == "preparation" else "当前下一步"
    st.html(
        f'<div class="ts-next"><span class="ts-eyebrow">{eyebrow}</span>'
        f"<h3>{escape(state.label)}</h3><p>{escape(state.hint)}</p></div>"
        '<ol class="ts-preparation" aria-label="数据准备进度">'
        + "".join(
            f'<li class="{"is-current" if i == state.step else ""}"><span>{i + 1:02d}</span>{escape(label)}</li>'
            for i, label in enumerate(PREPARATION_STEPS)
        )
        + "</ol>"
    )
    destination = {
        "first_decision": ("ts-first-decision", "查看训练前决定"),
        "compare_dev": ("ts-training-runs", "前往本轮训练与开发集对照"),
        "monitor_run": ("ts-training-runs", "查看运行进度"),
        "confirm_run": ("ts-training-runs", "查看训练准备记录"),
        "recover_run": ("ts-training-runs", "查看运行问题"),
        "monitor_execution": ("ts-iterations", "查看本轮改进进度"),
        "monitor_iteration": ("ts-iterations", "查看本轮改进进度"),
        "confirm_warning": ("ts-iterations", "查看预检提示"),
        "confirm_iteration": ("ts-iterations", "查看待确认的改进提案"),
        "execute_iteration": ("ts-iterations", "查看本轮改进方案"),
        "recover_iteration": ("ts-iterations", "查看改进轮次证据"),
        "recover_execution": ("ts-iterations", "查看改进执行记录"),
        "decided": ("ts-iterations", "查看已记录的改进决定"),
        "record_decision": ("ts-training-runs", "查看开发集对照与改进记录"),
        "final_acceptance_pending": ("ts-training-runs", "查看最终验收"),
        "final_acceptance_review": ("ts-training-runs", "前往最终验收人工复核"),
        "final_acceptance_outcome": ("ts-training-runs", "查看最终验收结论"),
    }.get(state.key)
    if state.key == "decided" and state.anchor and re.fullmatch(r"[0-9a-f]{32}", state.anchor):
        destination = ("ts-training-runs", "查看已记录的开发对照决定")
    if destination:
        anchor, label = destination
        st.markdown(f"[{label} ↓](#{anchor})")
    if (
        state.key == "record_decision"
        and state.anchor
        and re.fullmatch(r"[0-9a-f]{32}", state.anchor)
    ):
        from ui.components.task_evidence import open_task_report

        if st.button("打开这份开发集模型对照", key=f"next-action-{state.anchor}"):
            open_task_report("views/03_Model_Comparison.py", session.session_id, state.anchor)
    return state


RESUME_LABEL_CHARS = 28


def resume_task(sessions: list) -> IntakeSession | None:
    """The task a returning user continues: the most recently updated readable one.

    Ties keep the stored order (newest creation first), so the choice does not
    depend on how the list was built. A record without an update time is used
    only when no task has one.
    """
    readable = [session for session in sessions if isinstance(session, IntakeSession)]
    dated = [session for session in readable if session.updated_at]
    if not dated:
        return readable[0] if readable else None
    return max(dated, key=lambda session: session.updated_at)


def resume_label(session: IntakeSession) -> str:
    goal = session.goal.strip() or "未命名任务"
    if len(goal) > RESUME_LABEL_CHARS:
        goal = goal[:RESUME_LABEL_CHARS] + "…"
    return f"继续「{goal}」"
