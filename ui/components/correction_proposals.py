"""Conversation page: task-bound correction proposals (C5).

This action only records a reviewable proposal. It never edits training data,
never writes legacy corrections and never starts training. Legacy standalone
corrections stay available elsewhere on the page, visibly unverified for tasks.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

STATUS_LABELS = {
    "pending": "待审核（尚未进入训练数据）",
    "needs_review": "需要人工复核",
    "blocked": "被保护规则拦截",
}


def proposal_status_label(record: dict[str, Any]) -> str:
    return STATUS_LABELS.get(str(record.get("status", "")), "状态未知")


def proposals_root(project_root: Path) -> Path:
    return Path(project_root) / "outputs" / "workbench" / "corrections" / "proposals"


def render_task_correction_section(
    *,
    project_root: Path,
    loaded_adapter: str | None,
    loaded_base: str | None,
    model_output: str = "",
) -> None:
    """Render the task-bound proposal form for the currently loaded model."""
    import streamlit as st

    from ui.runtime import action_submit

    if not loaded_adapter and not loaded_base:
        return
    from src.workbench.correction_proposals import (
        ProposalService,
        resolve_source_binding,
    )

    binding = resolve_source_binding(
        project_root,
        loaded_adapter=loaded_adapter,
        loaded_base=loaded_base,
    )
    service = ProposalService(proposals_root(project_root), read_only=True)
    session = binding.session
    existing: list[dict[str, Any]] = []
    unreadable = 0
    if session is not None:
        records, unreadable = service.list_proposals_tolerant()
        existing = [
            record
            for record in records
            if isinstance(record.get("lineage", {}).get("task"), dict)
            and record["lineage"]["task"].get("session_id") == session.session_id
        ]
    label = f"🎯 任务纠正提案（{len(existing)} 条）" if existing else "🎯 任务纠正提案"
    with st.expander(label, expanded=binding.status == "verified"):
        st.caption(
            "这里登记的是绑定当前任务、来源模型和父运行的人工纠正提案：只保存待审记录，"
            "不改训练数据、不写旧的补充数据文件，也不启动训练。"
        )
        if binding.status != "verified" or session is None:
            st.warning(
                "当前模型未通过任务归属核验，不能登记任务纠正提案："
                + "；".join(binding.reasons or ("缺少可核验的训练记录。",))
            )
            st.caption(
                "旧的独立补充数据仍可用在下方「已补的训练数据」里，另起一次独立新训练；"
                "那些数据未验证任务归属，也不会改动当前模型。"
            )
            return
        recipe = session.analysis.recipe if session.analysis else None
        if recipe is None:
            st.warning("当前任务还没有已确认的转换方案，不能登记任务纠正。")
            return
        st.markdown(
            f"来源模型：**{Path(str(binding.adapter_dir or binding.loaded_path or '')).name}** · "
            f"父运行：`{(binding.parent_run or {}).get('run_id', '—')}` · "
            f"数据版本：`{(session.dataset.version if session.dataset else '—')[:12]}`"
        )
        if unreadable:
            st.warning("有旧的纠正提案记录无法读取，请先处理后再登记新的提案。")
        form_key = (
            f"{session.session_id}_{session.revision}_{(binding.parent_run or {}).get('run_id')}"
        )
        with st.form(f"task_prop_form_{form_key}"):
            inputs: dict[str, str] = {}
            for index, field in enumerate(recipe.inputs):
                inputs[field.label] = st.text_input(
                    f"模型输入 · {field.label}",
                    key=f"task_prop_input_{form_key}_{index}_{field.column}",
                )
            answer = st.text_input(
                "正确答案（必须由了解业务的人明确填写）",
                key=f"task_prop_answer_{form_key}",
                help="模型的回答只作参考，不会被自动当作正确答案。",
            )
            group_values: dict[str, str] = {}
            input_columns = {field.column for field in recipe.inputs}
            for index, column in enumerate(recipe.group_columns):
                if column in input_columns:
                    continue
                group_values[column] = st.text_input(
                    f"业务分组 · {column}",
                    key=f"task_prop_group_{form_key}_{index}_{column}",
                )
            if model_output:
                st.caption("本次对话里模型的回答只作为参考上下文保存，不会自动成为参考答案。")
            submit = action_submit("📝 登记纠正提案（待审）")
        if submit:
            cleaned_groups = {k: v for k, v in group_values.items() if v.strip()}
            cleaned_inputs = {k: v for k, v in inputs.items() if v.strip()}
            try:
                writable = ProposalService(proposals_root(project_root))
                record = writable.create(
                    session,
                    binding,
                    input_values=cleaned_inputs,
                    answer=answer,
                    group_values=cleaned_groups or None,
                    model_output=model_output,
                )
            except (OSError, ValueError) as exc:
                st.error(f"没能登记纠正提案：{exc}")
            else:
                if record.get("status") == "pending":
                    st.success("已登记为待审提案，尚未修改训练数据，也不会自动启动训练。")
                elif record.get("status") == "blocked":
                    st.error("这份提案不能进入训练：" + "；".join(record.get("reasons", [])))
                else:
                    st.warning(
                        "提案已登记，但需要人工复核："
                        + "；".join(record.get("reasons", []) or ["请复核提案内容。"])
                    )
        if existing:
            st.caption(f"本任务的纠正提案（{len(existing)} 条），均未自动写入训练数据：")
            st.table(
                [
                    {
                        "编号": record.get("proposal_id", ""),
                        "状态": proposal_status_label(record),
                        "输入": (record.get("proposal") or {}).get("input", ""),
                        "正确答案": (record.get("proposal") or {}).get("answer", ""),
                        "说明": "；".join(record.get("reasons", []) or []),
                    }
                    for record in existing[:10]
                ]
            )
