"""Select an immutable public archive without mixing it into local run records."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import streamlit as st

from ui import runtime

PUBLIC_SOURCE = "公开历史验证"
TASK_SOURCE = "当前任务证据"


@dataclass(frozen=True)
class EvidenceSource:
    """Source chosen by the shared selector; truthy only for the public archive."""

    name: str

    def __bool__(self) -> bool:
        return self.name == "public"


def render_archive_source(
    *,
    key: str,
    local_label: str,
    task_label: str | None = None,
    default_task: bool = False,
) -> bool | EvidenceSource:
    choices = [local_label]
    if task_label:
        choices.append(task_label)
    choices.append(PUBLIC_SOURCE)
    if default_task and task_label:
        default = task_label
    else:
        default = PUBLIC_SOURCE if runtime.DISPLAY_ONLY else local_label
    selected = st.segmented_control(
        "记录来源",
        choices,
        default=default,
        selection_mode="single",
        required=True,
        key=f"{key}-source",
    )
    if selected == task_label and task_label:
        return EvidenceSource("task")
    if selected != PUBLIC_SOURCE:
        return EvidenceSource("local") if task_label else False
    from ui.components.showcase import render_history

    with st.container(horizontal=True, gap="medium"):
        if st.button(
            "浏览全部历史档案", key=f"{key}-browse-archive", icon=":material/auto_stories:"
        ):
            st.switch_page("views/08_Showcase.py")
        if st.button("打开目标与数据", key=f"{key}-browse-task", icon=":material/assignment:"):
            st.switch_page("views/07_Data_Intake.py")
    render_history(Path(__file__).resolve().parents[2], key_prefix=key)
    return EvidenceSource("public") if task_label else True


def archive_link() -> None:
    if st.button(
        "先看一份完整的历史验证：数据、训练曲线与四模型对照",
        icon=":material/auto_stories:",
        key="empty-open-archive",
    ):
        st.switch_page("views/08_Showcase.py")
