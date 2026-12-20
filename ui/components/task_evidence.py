"""Current-task evidence source shared by the evaluation and comparison pages."""

from __future__ import annotations

import json
from collections import Counter
from collections.abc import Mapping
from pathlib import Path
from typing import Any

import pandas as pd
import streamlit as st

from src.workbench.task_evidence import (
    TaskEvidence,
    list_task_evidence_options,
    resolve_task_evidence,
)

TASK_HANDOFF_KEYS = ("task", "report")


def _first_param(query_params: Any, key: str) -> str | None:
    try:
        value = query_params.get(key)
    except (AttributeError, KeyError, TypeError):
        return None
    if isinstance(value, (list, tuple)):
        value = value[0] if value else None
    if isinstance(value, str) and value.strip():
        return value.strip()
    return None


def task_handoff(query_params: Any, session_state: Any) -> tuple[str | None, str | None]:
    """Explicit task handoff from the link, falling back to same-session state."""
    task_id = _first_param(query_params, "task")
    report_id = _first_param(query_params, "report")
    # Treat an explicit link as one indivisible request. Mixing a new task
    # parameter with a previous task's report (or the reverse) is unsafe.
    if task_id is None and report_id is None:
        try:
            task_id = session_state.get("evidence_task_id")
            report_id = session_state.get("evidence_report_id")
        except (AttributeError, KeyError, TypeError):
            task_id = None
            report_id = None
    task_id = task_id.strip() if isinstance(task_id, str) and task_id.strip() else None
    report_id = report_id.strip() if isinstance(report_id, str) and report_id.strip() else None
    return task_id, report_id


def has_task_handoff(query_params: Any, session_state: Any) -> bool:
    task_id, report_id = task_handoff(query_params, session_state)
    return task_id is not None or report_id is not None


def apply_task_handoff_source(
    *,
    key: str,
    query_params: Mapping[str, Any] | Any,
    session_state: Any,
    task_label: str,
) -> None:
    """On a new explicit handoff, prefer the task source once; later switches stay free."""
    task_id, report_id = task_handoff(query_params, session_state)
    if task_id is None and report_id is None:
        return
    marker = f"{task_id or ''}|{report_id or ''}"
    marker_key = f"{key}-handoff-marker"
    try:
        applied = session_state.get(marker_key)
    except (AttributeError, KeyError, TypeError):
        applied = None
    if applied == marker:
        return
    try:
        session_state[f"{key}-source"] = task_label
        session_state[marker_key] = marker
    except (AttributeError, KeyError, TypeError):
        return


def open_task_review(session_id: str | None = None) -> None:
    st.session_state["agent_remote_consent"] = False
    st.session_state["intake_select"] = session_id or ""
    if session_id:
        st.session_state["intake_id"] = session_id
    else:
        st.session_state.pop("intake_id", None)
    st.switch_page("views/07_Data_Intake.py")


def open_task_report(page_path: str, session_id: str, evaluation_id: str) -> None:
    # A new user action may reopen the same report after a manual source
    # switch. Clear the marker so this handoff selects the requested source.
    source = {
        "views/02_Evaluation.py": "evaluation-history",
        "views/03_Model_Comparison.py": "comparison-history",
    }.get(page_path)
    if source:
        st.session_state.pop(f"{source}-handoff-marker", None)
    st.switch_page(
        page_path,
        query_params={"task": session_id, "report": evaluation_id},
    )


def _short_task_id(session_id: str) -> str:
    return session_id[:6] if session_id else "未记录"


def _task_option_label(session: Any) -> str:
    goal = (getattr(session, "goal", "") or "未命名任务").strip()[:28] or "未命名任务"
    return f"{goal} · {_short_task_id(session.session_id)}"


def _choose_task(key: str, project_root: Path) -> tuple[str | None, bool]:
    sessions, unreadable = list_task_evidence_options(project_root)
    if not sessions:
        message = (
            "还没有可查看的任务。" if not unreadable else "任务记录暂不可读，无法选择当前任务。"
        )
        st.info(message)
        if st.button("打开任务总览", key=f"{key}-empty-task-home"):
            st.switch_page("views/07_Data_Intake.py")
        return None, True
    if unreadable:
        st.warning(f"有 {unreadable} 条任务记录暂不可读，未列入选择。")
    options = [session.session_id for session in sessions]
    labels = {session.session_id: _task_option_label(session) for session in sessions}
    duplicates = Counter(labels.values())
    labels = {
        key: f"{label} · {key}" if duplicates[label] > 1 else label for key, label in labels.items()
    }
    selected = st.selectbox(
        "选择任务",
        options,
        index=0,
        format_func=lambda value: labels.get(value, value),
        key=f"{key}-task-select",
    )
    return selected, False


def _format_metric(value: Any) -> str:
    if value is None:
        return "—"
    if isinstance(value, bool):
        return "是" if value else "否"
    if isinstance(value, float):
        return f"{value:.4f}".rstrip("0").rstrip(".") or "0"
    if isinstance(value, (int, str)):
        return str(value)
    return json.dumps(value, ensure_ascii=False)


_METRIC_LABELS = {
    "total": "题目总数",
    "scored": "已评分",
    "generated": "已生成",
    "scorable_coverage": "可评分覆盖率",
    "generation_coverage": "生成覆盖率",
    "exact_match": "严格匹配率",
    "business_score": "业务分均值",
    "pass_rate": "业务通过率",
    "field_accuracy": "字段准确率",
}


def _metric_label(name: str) -> str:
    return _METRIC_LABELS.get(name, name)


def _metric_keys(models: list[dict[str, Any]]) -> list[str]:
    keys: list[str] = []
    for model in models:
        raw_metrics = model.get("metrics")
        metrics = raw_metrics if isinstance(raw_metrics, dict) else {}
        for key in metrics:
            if key not in keys:
                keys.append(key)
    return keys


def _model_rows(report: Any) -> list[dict[str, Any]]:
    models = [item for item in report.models if isinstance(item, dict)]
    keys = _metric_keys(models)
    rows = []
    for model in models:
        raw_metrics = model.get("metrics")
        metrics = raw_metrics if isinstance(raw_metrics, dict) else {}
        raw_requested = model.get("requested_model")
        requested = raw_requested if isinstance(raw_requested, dict) else {}
        row: dict[str, Any] = {
            "模型": model.get("label", "模型"),
            "产物类型": "GGUF" if requested.get("gguf_path") else "Hugging Face",
        }
        for key in keys:
            row[_metric_label(key)] = _format_metric(metrics.get(key))
        rows.append(row)
    return rows


def _delta_text(left: Any, right: Any) -> str:
    if isinstance(left, bool) or isinstance(right, bool):
        return "—"
    if isinstance(left, (int, float)) and isinstance(right, (int, float)):
        difference = float(right) - float(left)
        return _format_metric(difference)
    return "—"


def _render_report_identity(report: Any) -> None:
    dataset = report.dataset if isinstance(report.dataset, dict) else {}
    status_labels = {
        "completed": "已完成",
        "completed_with_failures": "已完成（含失败或截断）",
        "running": "进行中",
        "release_failed": "阶段未完成",
    }
    st.caption(
        f"报告 {report.evaluation_id} · {report.created_at} · "
        f"数据集 {dataset.get('name', '未记录')} / {dataset.get('version', '未记录')} · "
        f"{dataset.get('split', '未记录')} · {dataset.get('row_count', '—')} 条 · "
        f"状态：{status_labels.get(report.status, report.status)}"
    )
    st.caption("用途：开发集对照（非最终验收）。最终验收证据只在受保护的任务审阅中查看。")
    if report.status == "completed_with_failures":
        st.warning("对照已完成，但包含失败或截断记录；它们保留在评分分母中。")
    elif report.status not in {"completed"}:
        st.error("这份评测报告尚未完整完成，不能作为已经完成的模型对照证据。")
    protocol = report.protocol if isinstance(report.protocol, dict) else {}
    if protocol.get("scorer") == "open_review":
        st.warning("这是开放任务，尚无业务评分规则；以下输出待业务核对，没有认定微调效果通过。")
    for note in report.notes if isinstance(report.notes, list) else []:
        st.caption(str(note))


def _render_evaluation_report(report: Any) -> None:
    from src.workbench.comparison_evidence import assess_report_models
    from ui.components.comparison_outcomes import render_eligibility

    st.subheader(f"开发集对照 · {report.evaluation_id[:8]}")
    _render_report_identity(report)
    render_eligibility(assess_report_models(report))
    rows = _model_rows(report)
    if rows:
        st.dataframe(pd.DataFrame(rows), width="stretch", hide_index=True)
    else:
        st.info("这份报告没有模型指标记录。")


def _number_or_none(value: Any) -> float | None:
    if isinstance(value, bool):
        return None
    if isinstance(value, (int, float)):
        return float(value)
    return None


def _render_comparison_report(report: Any, key: str) -> None:
    st.subheader(f"开发集模型对照 · {report.evaluation_id[:8]}")
    _render_report_identity(report)
    models = [item for item in report.models if isinstance(item, dict)]
    if len(models) < 2:
        st.info("这份报告只有一个模型，无法并排对照；可在“评测证据”页查看单份报告。")
        return
    labels = [
        f"{model.get('label', f'模型 {index + 1}')}（记录 {index + 1}）"
        if len({item.get("label") for item in models}) != len(models)
        else str(model.get("label", f"模型 {index + 1}"))
        for index, model in enumerate(models)
    ]
    columns = st.columns(2)
    with columns[0]:
        a_index = st.selectbox(
            "模型 A",
            range(len(models)),
            index=0,
            format_func=lambda value: labels[value],
            key=f"{key}-model-a-{report.evaluation_id}",
        )
    with columns[1]:
        b_index = st.selectbox(
            "模型 B",
            [index for index in range(len(models)) if index != a_index],
            index=0,
            format_func=lambda value: labels[value],
            key=f"{key}-model-b-{report.evaluation_id}",
        )
    model_a, model_b = models[a_index], models[b_index]
    raw_a, raw_b = model_a.get("metrics"), model_b.get("metrics")
    metrics_a = raw_a if isinstance(raw_a, dict) else {}
    metrics_b = raw_b if isinstance(raw_b, dict) else {}
    from src.workbench.comparison_evidence import assess_report_models
    from ui.components.comparison_outcomes import (
        render_eligibility,
        render_outcome_comparison,
    )

    eligibility = assess_report_models(report)
    rows = []
    for metric_key in _metric_keys(models):
        value_a, value_b = metrics_a.get(metric_key), metrics_b.get(metric_key)
        number_a, number_b = _number_or_none(value_a), _number_or_none(value_b)
        row = {
            "指标": _metric_label(metric_key),
            f"A · {labels[a_index]}": _format_metric(value_a),
            f"B · {labels[b_index]}": _format_metric(value_b),
        }
        if eligibility.allowed:
            row["差值（B − A）"] = _delta_text(number_a, number_b)
        rows.append(row)
    render_eligibility(eligibility)
    if eligibility.allowed:
        st.caption("差值为 B − A；仅在同一份报告内比较，不跨评分规则或数据集改动推断提升。")
    else:
        st.caption("当前记录的受控比较资格待核验；保留两侧各自的记录供浏览。")
    st.dataframe(pd.DataFrame(rows), width="stretch", hide_index=True)
    render_outcome_comparison(
        model_a,
        model_b,
        eligibility=eligibility,
        key_prefix=f"{key}-outcome-{report.evaluation_id}",
        show_eligibility=False,
    )


def _render_report_selector(
    evidence: TaskEvidence,
    *,
    key: str,
    explicit_report_id: str | None,
) -> Any | None:
    reports = list(evidence.reports)
    if not reports:
        return None
    if len(reports) == 1:
        return reports[0]
    labels = {
        report.evaluation_id: (
            f"{report.created_at[:16]} · 数据 {str(report.dataset.get('version', '未记录'))[:8]}"
            f" · {report.evaluation_id[:8]}"
        )
        for report in reports
    }
    duplicates = Counter(labels.values())
    labels = {
        key: f"{label} · {key}" if duplicates[label] > 1 else label for key, label in labels.items()
    }
    options = [report.evaluation_id for report in reports]
    default = evidence.selected.evaluation_id if evidence.selected is not None else options[0]
    state_key = f"{key}-report-{evidence.session_id}-{explicit_report_id or 'auto'}"
    if state_key in st.session_state and st.session_state[state_key] not in options:
        st.session_state.pop(state_key, None)
    chosen = st.selectbox(
        "开发集对照报告",
        options,
        index=options.index(default),
        format_func=lambda value: labels.get(value, value),
        key=state_key,
    )
    return next((report for report in reports if report.evaluation_id == chosen), None)


def _hidden_reports_warning(evidence: TaskEvidence) -> None:
    errors = list(evidence.load_errors)
    if not errors:
        return
    identities = "、".join(str(item.get("evaluation_id", ""))[:8] for item in errors[:5])
    suffix = " 等" if len(errors) > 5 else ""
    st.warning(
        f"有 {len(errors)} 个评测报告无法核验，已隐藏（{identities}{suffix}）；"
        "其余有效证据仍可查看。"
    )


def render_task_evidence(
    page_kind: str,
    *,
    key: str,
    project_root: Path,
    query_params: Mapping[str, Any] | Any,
    session_state: Any,
) -> None:
    """Render the current-task source. Never launches training or writes a record."""
    task_id, explicit_report_id = task_handoff(query_params, session_state)
    explicit = task_id is not None or explicit_report_id is not None
    if not explicit:
        task_id, empty = _choose_task(key, project_root)
        if empty or task_id is None:
            return
    if task_id is not None and st.button(
        "返回任务审阅",
        key=f"{key}-back-task",
        icon=":material/assignment:",
    ):
        open_task_review(task_id)
        return

    evidence = resolve_task_evidence(
        project_root,
        session_id=task_id,
        report_id=explicit_report_id,
    )
    if evidence.needs_choice:
        st.info("请选择一个任务查看其评测证据。")
        return
    if evidence.session is not None:
        st.caption(
            f"当前任务：{evidence.session.goal or '未命名任务'} · "
            f"{_short_task_id(evidence.session.session_id)}"
        )
        if evidence.session_id and st.button(
            "查看任务当前下一步并返回审阅",
            key=f"{key}-open-task",
            icon=":material/assignment:",
        ):
            open_task_review(evidence.session_id)
            return

    if evidence.error is not None:
        st.error(evidence.error)
        _hidden_reports_warning(evidence)
        return
    if evidence.review_only is not None:
        st.info(evidence.review_only)
        return
    _hidden_reports_warning(evidence)

    report = _render_report_selector(
        evidence,
        key=key,
        explicit_report_id=explicit_report_id,
    )
    if report is None:
        st.info("当前任务还没有可核验的开发集对照报告。")
        if evidence.missing_step:
            st.info(f"缺少的步骤：{evidence.missing_step}")
        return
    dataset = getattr(evidence.session, "dataset", None)
    if dataset is None or dataset.version != report.dataset.get("version"):
        st.info("这份报告来自任务的历史数据版本；可回看原始证据，当前下一步以任务的现行记录为准。")
    if page_kind == "comparison":
        _render_comparison_report(report, key)
    else:
        _render_evaluation_report(report)
