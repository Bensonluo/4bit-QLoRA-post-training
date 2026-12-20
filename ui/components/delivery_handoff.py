"""Read-only delivery handoff summary shared by the intake and registry pages."""

from __future__ import annotations

import json
from pathlib import Path

import streamlit as st

from src.workbench.delivery_handoff import DeliveryHandoffService, handoff_lines
from ui.config import PROJECT_ROOT

_EXPANDER_LABEL = "🧾 交付交接摘要（开发决定 / 独立验收 / 导出产物分开看）"


def render_delivery_handoff(
    run: dict,
    *,
    artifact_dir: str | Path | None = None,
    project_root: Path | None = None,
    inline: bool = False,
) -> None:
    """Show compact facts without writing anything; errors are shown, never hidden."""
    root = project_root or PROJECT_ROOT
    try:
        summary = DeliveryHandoffService(root).summarize(run, artifact_dir=artifact_dir)
    except Exception as exc:  # page boundary: a broken handoff must not break the run list
        st.warning(f"读取交付交接摘要失败：{exc}。本摘要只读，未改动任何模型或注册状态。")
        return
    if inline:
        for line in handoff_lines(summary):
            st.caption(line)
        return
    with st.expander(_EXPANDER_LABEL):
        for line in handoff_lines(summary):
            st.caption(line)
        with st.expander("查看可携带摘要 JSON（不含最终测试内容）"):
            st.json(summary)


def render_merged_handoff(
    merged_dir: Path,
    *,
    project_root: Path | None = None,
) -> None:
    """Find the workbench run that produced a local merged directory and show its handoff."""
    from src.workbench.training_runs import TrainingRunService

    root = project_root or PROJECT_ROOT
    target = merged_dir.expanduser().resolve()
    try:
        evidence = json.loads((target / "export_evidence.json").read_text(encoding="utf-8"))
        if not isinstance(evidence, dict) or not isinstance(evidence.get("run_id"), str):
            raise ValueError("缺少训练来源身份")
        matched = TrainingRunService(
            root / "outputs/workbench/training", project_root=root, read_only=True
        ).get_status(evidence["run_id"])
        if any(
            evidence.get(key) != matched.get(key)
            for key in ("run_id", "session_id", "dataset_version", "config_digest")
        ):
            raise ValueError("导出血缘与本地训练记录不一致")
    except (OSError, ValueError, TypeError, KeyError):
        st.caption("交接摘要：该目录没有可核对的工作台导出来源，只能阅读本地文件。")
        return
    render_delivery_handoff(matched, artifact_dir=target, project_root=root, inline=True)
