"""The input confirmation the keyless analysis asks for before it is generated.

The product does not infer when a field exists in the business. For the operator's
own data, the form shows what the model will receive, the first field whose
removal changes the results, and asks for the moment of prediction and the fields
that exist by then. Built-in examples are exempt: their column meanings are the
product's own facts.
"""

from __future__ import annotations

from pathlib import Path

import streamlit as st

import ui.runtime
from src.workbench.baseline_analysis import propose_baseline_analysis
from src.workbench.input_confirmation import input_confirmation_problem, known_demo_mapping
from src.workbench.input_review import name_suggests_review, preview_input_exclusion
from src.workbench.intake_models import IntakeSession
from src.workbench.recipes import preview_recipe
from src.workbench.sources import content_digest
from ui.runtime import action_button

_MOMENT_KEY = "moment"
_EXAMPLE_VALUE_LIMIT = 80
_AUTO_REVIEW_LIMIT = 8


def needs_input_confirmation(
    session: IntakeSession, project_root: Path, target: str, groups: list[str], inputs: list[str]
) -> bool:
    """Whether this task's keyless analysis waits for the operator's confirmation."""
    return not known_demo_mapping(session, target, groups, inputs, project_root)


def _first_case(
    session: IntakeSession,
    target: str,
    groups: list[str],
    excluded: list[str],
    temporal_policy: dict | None,
) -> str:
    """What the model receives for the first sample row, as the real preview renders it."""
    draft = propose_baseline_analysis(
        session,
        target_column=target,
        group_columns=groups,
        excluded_columns=excluded,
        temporal_policy=temporal_policy,
    )
    if draft.recipe is None:  # pragma: no cover - propose_baseline_analysis always builds one
        return ""
    rows = preview_recipe(session.source, draft.recipe).rows
    if not rows:
        return ""
    value = rows[0].input
    limit = _EXAMPLE_VALUE_LIMIT * 2
    if len(value) > limit:
        value = value[:limit] + "…（仅展示前部）"
    return "\n".join([value, f"→ 预测「{target}」: {rows[0].target}"])


def render_input_confirmation(
    session: IntakeSession,
    *,
    target: str,
    groups: list[str],
    excluded: list[str],
    input_columns: list[str],
    temporal_policy: dict | None,
    form_key,  # noqa: ANN001 - the page's own key builder
    project_root: Path,
) -> list[str]:
    """Show the inputs, the first field to review, and ask for the prediction moment.

    「排除」 moves the field into the form's exclusion list; 「保留」 records that the
    operator confirmed the field exists at the moment of prediction. Neither writes
    the task: only 「生成基础分析并预览」 does.
    """
    st.markdown("**生成之前：确认预测时刻与可用输入**")
    st.caption("产品不推断字段在业务上的可得时间。下面是模型输入示例。请逐项核对实际可用字段。")
    try:
        st.code(_first_case(session, target, groups, excluded, temporal_policy), language="text")
    except ValueError as exc:
        st.caption(str(exc))
    confirmed = session.input_confirmation
    moment = st.text_input(
        "预测时刻（例如「客户第一次留言时」）",
        value=confirmed.prediction_moment if confirmed else "",
        key=form_key(_MOMENT_KEY, session.session_id),
        placeholder="说明在业务的哪个时刻作出预测",
        disabled=ui.runtime.DISPLAY_ONLY,
    )
    # Availability choices belong to this moment and mapping. Changing either
    # makes the widget start a fresh confirmation, even if a column name repeats.
    signature = content_digest(
        {
            "revision": session.revision,
            "target": target,
            "groups": groups,
            "inputs": input_columns,
            "moment": moment.strip(),
            "temporal": temporal_policy,
        }
    )
    available_key = form_key(f"available_{signature[:16]}", session.session_id)
    previous_recipe = session.analysis.recipe if session.analysis else None
    previous_temporal = (
        previous_recipe.temporal_split.model_dump()
        if previous_recipe and previous_recipe.temporal_split
        else None
    )
    reuse_confirmation = bool(
        confirmed
        and previous_recipe
        and moment.strip() == confirmed.prediction_moment
        and target == confirmed.binding.target
        and set(groups) == set(confirmed.binding.groups)
        and set(input_columns) == {field.column for field in previous_recipe.inputs}
        and temporal_policy == previous_temporal
        and input_confirmation_problem(session) is None
    )
    available = st.multiselect(
        "预测时已存在的输入字段",
        input_columns,
        default=input_columns if reuse_confirmation else [],
        key=available_key,
        help="逐项选择预测时能够取得的字段，未选择的字段请排除后再生成。",
        disabled=ui.runtime.DISPLAY_ONLY,
    )
    mapping = {"target": target, "groups": groups, "excluded": excluded}
    candidates = sorted(input_columns, key=lambda column: not name_suggests_review(column))
    try:
        risks = [
            preview_input_exclusion(session, mapping, column, temporal_policy=temporal_policy)
            for column in candidates[:_AUTO_REVIEW_LIMIT]
        ]
    except ValueError:
        risks = []
    if len(candidates) > _AUTO_REVIEW_LIMIT:
        st.caption(
            f"自动检查前 {_AUTO_REVIEW_LIMIT} 个输入字段（可疑名称优先）。其他字段可在下方单独检查。"
        )
    risks.sort(key=lambda item: -item["affected_rows"])
    suggested = next(
        (item["column"] for item in risks if item["affected_rows"] or item["name_suggests_review"]),
        candidates[0] if candidates else None,
    )
    if candidates:
        column = st.selectbox(
            "检查移除一个输入字段的影响",
            candidates,
            index=candidates.index(suggested),
            key=form_key(f"review_{signature[:16]}", session.session_id),
        )
        try:
            first = next((item for item in risks if item["column"] == column), None)
            if first is None:
                first = preview_input_exclusion(
                    session, mapping, column, temporal_policy=temporal_policy
                )
        except ValueError:
            first = None
        if column in available:
            st.info(f"已确认「{column}」在预测时确实能拿到。")
        if first is not None and (first["affected_rows"] or first["name_suggests_review"]):
            st.warning(
                f"先核对「{column}」：{first['message']} 共影响 {first['affected_rows']} 行。"
            )
        elif first is not None:
            st.caption(first["message"])
        if first and first["example_pairs"]:
            pair = first["example_pairs"][0]
            st.caption(
                "例："
                + " ／ ".join(
                    f"输入「{item['input'][:60]}」→ 答案「{item['target']}」" for item in pair
                )
            )
        if first is None or first["is_last_input"]:
            st.caption("请至少保留一个实际可用的输入字段。")
        else:
            drop, keep = st.columns(2)
            exclude_key = form_key("exclude", session.session_id)
            chosen = [*excluded, column]

            def exclude() -> None:
                # A callback runs before the page is built again, which is the one
                # moment a widget's state may be set: the list opens with the field in it.
                st.session_state[exclude_key] = chosen

            def confirm_column() -> None:
                st.session_state[available_key] = list(dict.fromkeys([*available, column]))

            action_button(f"排除「{column}」", container=drop, on_click=exclude)
            action_button(
                f"保留「{column}」",
                container=keep,
                help="预测时确实能拿到这个字段",
                on_click=confirm_column,
                disabled=not moment.strip(),
            )
    if confirmed is not None:
        st.caption(
            f"上次确认：{confirmed.prediction_moment}；可用输入："
            f"{'、'.join(confirmed.available_columns)}。重新生成时请核对上方当前选择。"
        )
    return list(available)
