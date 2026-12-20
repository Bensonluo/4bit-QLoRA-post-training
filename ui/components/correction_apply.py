"""Data Intake page: explicit review and approval of task correction proposals (C6).

Rendering is read-only. A proposal becomes a new data version only when a person
ticks the explicit approval box and clicks the approve button. Cancel, stale tabs,
and read-only display mode leave every file and revision unchanged.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any


def _proposal_rows(project_root: Path, session_id: str) -> tuple[list[dict[str, Any]], int]:
    from src.workbench.correction_proposals import ProposalService
    from ui.components.correction_proposals import proposals_root

    service = ProposalService(proposals_root(project_root), read_only=True)
    records, unreadable = service.list_proposals_tolerant()
    matching = [
        record
        for record in records
        if isinstance(record.get("lineage", {}).get("task"), dict)
        and record["lineage"]["task"].get("session_id") == session_id
    ]
    matching.sort(key=lambda item: str(item.get("created_at", "")), reverse=True)
    return matching, unreadable


def _render_review_fields(review: dict[str, Any]) -> None:
    change = review.get("change") or {}
    source = review.get("source") or {}
    destination = review.get("destination") or {}
    import streamlit as st

    st.markdown("**改动内容（单条纠正）**")
    st.write(
        {
            "模型输入": change.get("input"),
            "正确答案": change.get("answer"),
            "业务分组": change.get("group"),
            "答案来源": "人工明确填写，非模型回答",
        }
    )
    st.markdown("**来源与写入位置**")
    source_view = {
        "来源模型目录": source.get("model_adapter_dir") or source.get("model_loaded_path"),
        "父训练运行": source.get("parent_run_id"),
        "父运行数据版本": source.get("parent_dataset_version"),
        "全量原始来源": source.get("full_source_name"),
        "原始来源格式": source.get("full_source_format"),
        "原始来源摘要": source.get("full_source_digest"),
        "新增前记录数": source.get("source_row_count"),
        "追加原始记录": source.get("new_record"),
        "新原始行编号": source.get("new_row_id"),
        "独立新训练仍分开标注": "是（此纠正不会混入旧独立补充数据）",
    }
    st.write(source_view)
    conflicts = review.get("conflicts") or []
    rebase = review.get("rebase")
    if rebase:
        st.info(
            f"已核验同批次的 {len(rebase['verified_corrections'])} 条先前纠正。"
            f"原提案基于修订 {rebase['original_revision']}，现按修订 "
            f"{rebase['current_revision']} 重新检查；需要重新明确批准。"
        )
    st.markdown("**冲突与保护检查**")
    if conflicts:
        st.error("；".join(conflicts))
    else:
        st.success("未发现重复、冲突、受保护题集重叠或任务归属问题。")
    st.markdown("**目标版本与保留边界**")
    st.write(
        {
            "数据集": destination.get("dataset_name"),
            "原版本": destination.get("from_version"),
            "新版本": destination.get("to_version"),
            "纠正去向": "训练集（恰好出现一次）"
            if destination.get("split") == "train"
            else destination.get("split"),
            "固定开发与测试题集": destination.get("evaluation_suite"),
            "需要重新做训练前检查": "是" if destination.get("requires_new_preflight") else "否",
            "需要重新盲标核验": "是" if destination.get("requires_label_reverification") else "否",
            "旧文件与旧证据": "保留，不覆盖",
        }
    )
    st.caption(
        "应用后会生成同一任务的新数据版本；旧数据文件、父训练证据和固定开发/测试题集保持不变。"
        "在完成新的盲标核验与训练前检查之前，不会允许启动新的训练。"
    )


def render_task_correction_review_section(
    *,
    project_root: Path,
    intake: Any,
    session: Any,
    read_only: bool = False,
) -> None:
    import streamlit as st

    from src.workbench.correction_apply import CorrectionApplyService
    from ui.runtime import action_button

    try:
        records, unreadable = _proposal_rows(project_root, session.session_id)
    except (OSError, ValueError) as exc:
        st.warning(f"纠正提案列表无法读取：{exc}")
        return
    service = CorrectionApplyService(intake, project_root, read_only=read_only)
    try:
        applications = service.list_applications(session_id=session.session_id)
    except (OSError, ValueError):
        applications = []
    applied_ids = {item.get("proposal_id") for item in applications}
    pending = [record for record in records if record.get("proposal_id") not in applied_ids]
    notice = st.session_state.pop("correction_apply_notice", None)
    if notice:
        st.success(notice)
    if unreadable:
        st.warning("有旧的纠正提案记录无法读取，需先处理后再审查。")
    if not pending and not applications:
        return
    outstanding = sum(record.get("proposal_id") not in applied_ids for record in records)
    label = f"✅ 审核纠正提案并生成新版本（{outstanding} 条待处理）"
    with st.expander(label, expanded=bool(pending)):
        st.caption(
            "这里只审查待审的任务纠正提案；审查是只读的，批准后会按正常全量验证、确认与物化流程"
            "生成同任务的新数据版本。取消或切换页面不会修改任何数据。"
        )
        if outstanding > 10:
            last_page = (outstanding + 9) // 10
            page = st.number_input(
                "待处理提案页码",
                min_value=1,
                max_value=last_page,
                key=f"correction_page_{session.session_id}_{outstanding}",
            )
            pending = pending[(int(page) - 1) * 10 : int(page) * 10]
        for record in pending:
            proposal_id = record.get("proposal_id", "")
            proposal_data = record.get("proposal") or {}
            st.divider()
            st.markdown(f"#### 提案 `{proposal_id}`")
            st.caption(
                f"输入：{proposal_data.get('input', '')} · 正确答案：{proposal_data.get('answer', '')}"
            )
            try:
                review = service.review(proposal_id, session=session)
            except (OSError, ValueError) as exc:
                st.error(f"无法审查这份提案：{exc}")
                continue
            _render_review_fields(review)
            if review.get("status") == "already_applied":
                st.info("这份提案已应用，不会重复加入。")
                continue
            if not review.get("can_apply"):
                st.warning(
                    "当前不能应用，提案保持待审："
                    + ("；".join(review.get("blocking_reasons") or []) or "请先处理上述问题。")
                )
                continue
            if read_only:
                st.info("当前为只读展示模式，不能应用纠正。")
                continue
            checked = st.checkbox(
                "我已核对改动、来源、冲突和去向，批准生成新的数据版本",
                key=f"correction_approve_{proposal_id}_{review['review_digest'][:12]}",
            )
            approve_col, cancel_col = st.columns(2)
            with approve_col:
                approve = action_button(
                    "✅ 批准并生成新数据版本",
                    key=f"correction_apply_btn_{proposal_id}",
                    disabled=not checked,
                )
            with cancel_col:
                cancel = action_button(
                    "取消（保持数据不变）",
                    key=f"correction_cancel_btn_{proposal_id}",
                )
            if cancel:
                st.info("已取消，没有修改任何数据，也没有生成新版本。")
            if approve:
                try:
                    applied = service.apply(
                        proposal_id,
                        expected_revision=session.revision,
                        review_digest=review["review_digest"],
                        approved=checked,
                    )
                except (OSError, ValueError) as exc:
                    st.error(f"没有生成新版本：{exc}")
                else:
                    st.session_state["correction_apply_notice"] = (
                        f"已应用纠正，生成新数据版本 `{applied['after']['dataset_version']}`；"
                        "请重新完成盲标核验和训练前检查后再启动训练。"
                    )
                    st.rerun()
        if applications:
            st.markdown("**本任务已应用的纠正（不可重复应用）**")
            st.table(
                [
                    {
                        "提案": item.get("proposal_id", ""),
                        "原版本": (item.get("before") or {}).get("dataset_version", ""),
                        "新版本": (item.get("after") or {}).get("dataset_version", ""),
                        "去向": "训练集",
                        "原始行": (item.get("after") or {}).get("source_row_id", ""),
                    }
                    for item in applications[:10]
                ]
            )
