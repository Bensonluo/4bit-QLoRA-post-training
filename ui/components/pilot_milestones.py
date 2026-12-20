"""Sidebar entry for the optional local pilot milestone record.

Shown only when ``TUNESMITH_PILOT_MILESTONES`` turns recording on. It reports
the stage a task has reached from its saved state, lets the observer mark a
request for help or an exit, and offers a manual CSV export. Nothing here can
stop the task page: every failure is reported as a caption or warning.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import streamlit as st

from src.workbench.intake_models import IntakeSession
from src.workbench.pilot_milestones import PilotMilestones, recording_enabled
from ui import runtime

PILOT_DIRECTORY = "outputs/workbench/pilot"


def pilot_root(project_root: str | Path) -> Path:
    return Path(project_root) / PILOT_DIRECTORY


def _try_record(
    service: PilotMilestones, scope: str, stage: str, event: str, **kwargs: Any
) -> dict:
    """Record without ever raising into the task page."""
    try:
        return service.record(scope, stage, event, **kwargs)
    except (OSError, ValueError, KeyError):
        return {"status": "failed"}


def _stage_of(session: IntakeSession | None) -> str | None:
    from src.workbench.pilot_milestones import stage_for_session

    if session is None:
        return None
    try:
        return stage_for_session(session)
    except (ValueError, KeyError, AttributeError):
        return None


def render_pilot_milestones(
    project_root: str | Path, session: IntakeSession | None, *, read_only: bool = False
) -> None:
    """Record the current task's stage and offer help, exit and export actions."""
    if not recording_enabled():
        return
    read_only = read_only or runtime.DISPLAY_ONLY
    try:
        service = PilotMilestones(pilot_root(project_root), read_only=read_only)
    except (OSError, ValueError):  # a broken record store must not break the task page
        st.sidebar.caption("试点记录暂不可用，任务功能不受影响。")
        return
    problem = None
    stage = _stage_of(session)
    if not read_only and service.status()["state"] == "recording":
        # One installation milestone per pilot; repeats are not stored twice.
        _try_record(service, "pilot", "installation", "reached")
        if session is not None and stage:
            outcome = _try_record(
                service, session.session_id, stage, "reached", revision=session.revision
            )
            if outcome["status"] == "failed":
                problem = "试点记录暂时写不进去，任务功能不受影响。"
    status = service.status()
    if status["state"] == "unreadable":
        problem = "试点记录文件无法读取，已暂停记录，任务功能不受影响。"
    try:
        rows = service.export_csv().encode("utf-8")
    except (OSError, ValueError, TypeError, KeyError):
        rows = b""

    with st.sidebar.expander("试点里程碑记录（仅本机）"):
        pilot = str(status["pilot_id"] or "")[:8] or "—"
        st.caption(
            f"试点 {pilot} · 已记录 {status['events']} 个里程碑。"
            "只记阶段、求助与退出，不含业务数据，不上传。"
        )
        if problem:
            st.warning(problem)
        if read_only:
            st.caption("展示环境只浏览，不记录。")
        elif status["state"] == "recording" and session is not None and stage:
            if service.exited(session.session_id):
                if st.button("继续记录", key="pilot-resume", width="stretch"):
                    _try_record(
                        service,
                        session.session_id,
                        stage,
                        "reached",
                        revision=session.revision,
                        resume=True,
                    )
                    st.rerun()
            else:
                help_column, exit_column = st.columns(2)
                if help_column.button("记一次求助", key="pilot-help", width="stretch"):
                    _try_record(
                        service, session.session_id, stage, "help", revision=session.revision
                    )
                    st.rerun()
                if exit_column.button("记一次退出", key="pilot-exit", width="stretch"):
                    _try_record(
                        service, session.session_id, stage, "exit", revision=session.revision
                    )
                    st.rerun()
        st.download_button(
            "导出试点记录（CSV）",
            data=rows,
            file_name="pilot-milestones.csv",
            mime="text/csv",
            key="pilot-export",
            width="stretch",
        )
