"""Compare the current process with later candidates before spending compute.

Everything here runs without model weights: a rule can answer the frozen
development cases, or a returned file can be imported; both are judged by the
workbench's own rules and labelled as an external process. The section is
derived from local stores on every render; it holds no state of its own except
the ID of the last thing the user did.
"""

from __future__ import annotations

from typing import Any

import pandas as pd
import streamlit as st

from src.workbench.baseline_export import (
    BaselineExportService,
    spreadsheet_matches,
)
from src.workbench.baseline_export import (
    current_suite as resolve_current_suite,
)
from src.workbench.baseline_import import BaselineImportService
from src.workbench.baseline_scoring import (
    BaselineScoringService,
    comparison_lines,
    failure_rows,
    same_rule,
    score_lines,
)
from src.workbench.business_evaluation import (
    EvaluationProtocol,
    default_evaluation_protocol,
    protocol_settings,
)
from src.workbench.evaluation_suites import verify_suite
from src.workbench.learnability_probe import load_latest_probe
from src.workbench.rule_baseline import answer_with_rule, rule_summary
from src.workbench.workload_cost import (
    CostOption,
    compare_workload_cost,
    cost_lines,
)
from ui import runtime

SCORER_LABELS = {
    "classification_exact": "类别严格匹配",
    "json_fields_exact": "已声明 JSON 字段逐项严格匹配",
    "open_review": "开放任务：保留输出，等待人工核对",
}
COST_INPUTS = (
    ("seconds_per_item", "每条处理用时（秒）", "实测处理时间"),
    ("tokens_per_item", "每条 token 数", "估算用量费用"),
    ("price_per_million_tokens", "每百万 token 单价（元）", "估算用量费用"),
    ("review_rate", "需要人工复核的占比（0-1）", "人工复核时间"),
    ("seconds_per_review", "每次复核用时（秒）", "人工复核时间"),
    ("rework_rate", "需要返工的占比（0-1）", "返工时间"),
    ("seconds_per_rework", "每次返工用时（秒）", "返工时间"),
    ("setup_minutes", "一次性准备时间（分钟）", "一次性准备"),
)
COST_SIDES = (("current", "现有流程"), ("candidate", "候选做法（模型或其他）"))
EVIDENCE_ORDER = ("process", "probe", "candidate")


def default_protocol(session: Any) -> EvaluationProtocol | None:
    """The same built-in rule the task page uses for its own model comparison."""
    return default_evaluation_protocol(session)


def evidence_rows(
    scores: list[dict[str, Any]], probe: dict[str, Any] | None, reports: list[Any]
) -> list[dict[str, str]]:
    """Four separately labelled kinds of evidence, present or absent."""
    latest = scores[0]["summary"] if scores else None
    process = (
        f"已有 {len(scores)} 份评分；最近一份：{latest['expected']} 题"
        + (f"答对 {latest['correct']}" if latest["exact_match"] is not None else "待人工核对")
        + "，"
        f"返回 {latest['returned']}。"
        if latest
        else "尚无现有流程结果。没有对照也能继续训练，但无法说明训练是否值得。"
    )
    probe_text = "未运行（可选；需要本地模型权重）"
    if probe is not None:
        probe_text = f"已运行：{probe.get('model_path', '未知模型')} 的零样本结果。"
    candidate = f"已有 {len(reports)} 份同题开发对照报告。" if reports else "尚无候选模型对照。"
    return [
        {"证据": "现有流程结果", "状态": "已有" if scores else "尚无", "说明": process},
        {"证据": "零样本探针（可选）", "状态": "已有" if probe else "未运行", "说明": probe_text},
        {"证据": "候选模型对照", "状态": "已有" if reports else "尚无", "说明": candidate},
        {
            "证据": "最终验收",
            "状态": "未进行",
            "说明": "独立测试题保留给最终验收；现有流程结果不参与。",
        },
    ]


def current_suite(session: Any, suites_root: Any, *, read_only: bool) -> dict[str, Any] | None:
    """The frozen development suite this task's data is bound to, or None.

    A suite already bound to the dataset version wins. Otherwise a stored suite
    is used only when it is compatible with this exact data and recipe, so a
    task cannot pick up another task's questions. Nothing is written.
    """
    return resolve_current_suite(session, suites_root)


def _score_label(score: dict[str, Any]) -> str:
    summary = score["summary"]
    judged = (
        f"答对 {summary['correct']}/{summary['expected']}"
        if summary["exact_match"] is not None
        else "待人工核对"
    )
    return f"{score['score_id'][:12]} · {judged} · 返回 {summary['returned']}"


def render_process_baseline(session: Any, *, read_only: bool) -> dict[str, Any] | None:
    """The task-page section. Any store problem is reported and the page goes on."""
    from ui import config

    sid = session.session_id
    root = config.PROJECT_ROOT / "outputs" / "workbench"
    suites_root = root / "evaluation-suites"
    fixed_suite = current_suite(session, suites_root, read_only=read_only)
    if fixed_suite is None:
        st.caption(
            "先固定当前开发与测试题集，再在这里评估；无需安装模型。"
            if _partition_ready(session)
            else "生成独立分区并固定题集后，可以在这里对比现有流程；无需安装模型。"
        )
        return None
    suite_id = fixed_suite["suite_id"]
    protocol = default_protocol(session)
    try:
        exports = BaselineExportService(root / "baseline-exports", read_only=read_only)
        imports = BaselineImportService(
            root / "baseline-imports", suites_root, exports_root=exports.root, read_only=read_only
        )
        scoring = BaselineScoringService(root / "baseline-scores", read_only=read_only)
        scores = [
            item
            for item in scoring.list_scores()
            if item["suite_id"] == suite_id
            and item["task"]["session_id"] == sid
            and protocol is not None
            and same_rule(item["protocol"], protocol_settings(protocol))
            and _source_available(imports, item)
        ]
        reports = _reports(root / "evaluations", suite_id)
        probe = None
        if session.dataset is not None:
            probe = load_latest_probe(root / "probes", session.dataset.version)
    except (OSError, ValueError) as exc:
        st.error(f"现有流程对照暂不可用（原因：{exc}）。不影响任务的其他部分。")
        return fixed_suite

    st.write("**手上的证据（各自独立，不互相替代）**")
    st.table(evidence_rows(scores, probe, reports))
    if protocol is None:
        st.caption("任务尚未确认转换含义，暂不能导出开发题。")
        return fixed_suite

    _render_rule(sid, fixed_suite, exports, imports, scoring, protocol, session, read_only)
    _render_export(sid, fixed_suite, exports, protocol, session, read_only)
    expected = exports.preview(fixed_suite, protocol, session=session)
    _render_import(sid, imports, scoring, expected["export_id"], read_only)
    chosen_score = _render_scores(sid, suite_id, imports, scoring, scores, suites_root)
    _render_comparison(sid, chosen_score, scoring, reports, read_only)
    _render_cost(sid, suite_id, read_only)
    return fixed_suite


def _partition_ready(session: Any) -> bool:
    from src.workbench.intake_service import next_action

    return next_action(session) in {"ready_for_training_preflight", "preflight_passed"}


def _source_available(imports: Any, score: dict) -> bool:
    try:
        record = imports.load(score["import_id"], verify_source=True)
        return all(
            record[key] == score[key] for key in ("suite_id", "export_id", "task", "protocol")
        )
    except (ValueError, OSError):
        return False


def _reports(directory: Any, suite_id: str) -> list[Any]:
    from src.workbench.business_evaluation import BusinessEvaluationService

    try:
        return [
            report
            for report in BusinessEvaluationService(directory, read_only=True).list_reports(
                suite_id=suite_id
            )
            if report.dataset.get("purpose") == "development_only"
        ]
    except (OSError, ValueError):
        return []


def _try(action: Any) -> Any:
    try:
        return action()
    except (ValueError, RuntimeError, OSError) as exc:
        st.error(str(exc))
        return None


def _render_rule(
    sid: str,
    fixed_suite: dict,
    exports: Any,
    imports: Any,
    scoring: Any,
    protocol: Any,
    session: Any,
    read_only: bool,
) -> None:
    st.write("**① 不装模型：用一条规则试答**")
    st.caption(
        "规则是正则表达式，取题目输入中第一处命中作为答案；命中多处会标出，没有命中记为未返回。"
    )
    pattern = st.text_input(
        "规则", key=f"pb_rule_{sid}", placeholder="例如 GD-[0-9]{3}", disabled=read_only
    )
    if runtime.action_button(
        "用规则作答开发题", key=f"pb_rule_run_{sid}", disabled=not pattern.strip() or read_only
    ):
        result = _try(
            lambda: answer_with_rule(
                imports,
                scoring,
                exports.export(fixed_suite, protocol, session=session)["export_id"],
                pattern.strip(),
            )
        )
        if result is not None:
            st.session_state[f"pb_rule_result_{sid}"] = {
                "summary": rule_summary(result),
                "problems": result["problems"],
                "score_id": result["score"]["score_id"],
                "suite_id": fixed_suite["suite_id"],
            }
            st.rerun()
    shown = st.session_state.get(f"pb_rule_result_{sid}")
    if shown and shown["suite_id"] == fixed_suite["suite_id"]:
        st.write(shown["summary"])
        for problem in shown["problems"]:
            st.caption(f"· {problem}")
        score = next(
            (item for item in scoring.list_scores() if item["score_id"] == shown["score_id"]), None
        )
        if score:
            for line in score_lines(score):
                st.write(line)


def _render_export(
    sid: str,
    fixed_suite: dict[str, Any],
    exports: Any,
    protocol: Any,
    session: Any,
    read_only: bool,
) -> None:
    st.write("**② 交给现有流程：导出开发题**")
    if runtime.action_button("生成开发题导出", key=f"pb_export_{sid}", disabled=read_only):
        result = _try(lambda: exports.export(fixed_suite, protocol, session=session))
        if result is not None:
            st.session_state[f"pb_export_id_{sid}"] = result
            st.rerun()
    result = st.session_state.get(f"pb_export_id_{sid}")
    expected = exports.preview(fixed_suite, protocol, session=session)
    if not result or result["export_id"] != expected["export_id"]:
        st.caption("导出只含 case_id、instruction、input 三列；参考答案与独立测试题不导出。")
        return
    from src.workbench.baseline_export import export_files

    verified = _try(lambda: exports.load(result["export_id"], fixed_suite["root"]))
    if verified is None:
        return
    files = export_files(exports.root, result["export_id"])
    st.write(
        f"已导出 {result['expected_count']} 道开发题，离开本机的内容只有题目输入；"
        "文件标识由题集与评分规则决定，换规则需要重新导出。"
    )
    st.download_button(
        "下载题目 CSV",
        files["csv"].read_bytes(),
        file_name=files["csv"].name,
        key=f"pb_download_csv_{sid}",
    )
    if spreadsheet_matches(files["xlsx"], verify_suite(fixed_suite)):
        st.download_button(
            "下载题目表格（文本格式）",
            files["xlsx"].read_bytes(),
            file_name=files["xlsx"].name,
            key=f"pb_download_xlsx_{sid}",
            mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
        )
    else:
        st.caption(result.get("spreadsheet_note") or "未生成表格版。")


def _uploaded_file(sid: str) -> Any:
    return runtime.action_upload("选择作答结果 CSV", type=["csv"], key=f"pb_upload_file_{sid}")


def _render_import(sid: str, imports: Any, scoring: Any, expected_id: str, read_only: bool) -> None:
    st.write("**③ 收回作答：导入结果**")
    st.caption("表头必须是 case_id,prediction 两列；先预览对齐情况，再明确保存。")
    uploaded = _uploaded_file(sid)
    if uploaded is not None:
        # An uploaded file lives only for the run it triggered; keep its bytes so
        # pressing "save" (another widget) still has them. Kept in memory only.
        st.session_state[f"pb_upload_{sid}"] = {"name": uploaded.name, "data": uploaded.getvalue()}
    held = st.session_state.get(f"pb_upload_{sid}")
    export_id = (st.session_state.get(f"pb_export_id_{sid}") or {}).get("export_id")
    if export_id != expected_id:
        export_id = None
    if not export_id:
        st.caption("请先在 ② 生成开发题导出，或输入一份导出的标识。")
        export_id = st.text_input(
            "导出标识", key=f"pb_export_typed_{sid}", disabled=read_only
        ).strip()
    saved_state = st.session_state.pop(f"pb_saved_{sid}", None)
    if saved_state:
        st.success(saved_state)
    if not held or not export_id:
        return
    if export_id != expected_id:
        st.error("此导出标识不属于当前任务、开发题集与评分规则。")
        return
    preview = _try(lambda: imports.preview(export_id, held["name"], held["data"]))
    if preview is None:
        return
    st.write(
        f"{held['name']} · 共 {preview['expected_count']} 题：已对齐 {preview['aligned_count']}，"
        f"空答案 {preview['blank_count']}，缺 {preview['missing_count']}。"
    )
    for problem in preview["problems"]:
        st.write(f"· {problem}")
    accept = st.checkbox(
        "接受不完整的作答结果（缺题与空答案仍计入分母）",
        key=f"pb_accept_{sid}",
        disabled=read_only,
    )
    if runtime.action_button(
        "保存这份结果", key=f"pb_save_{sid}", disabled=preview["rejected"] or read_only
    ):
        saved = _try(
            lambda: imports.save(
                export_id, held["name"], held["data"], allow_incomplete=accept, label="页面导入"
            )
        )
        if saved is not None:
            # The score list is read at the top of the section: rerun so ④ shows it now.
            try:
                scoring.score(imports, saved["import_id"])
            except (ValueError, RuntimeError, OSError) as exc:
                st.error(f"结果已保存，但评分失败：{exc}。可修正问题后再次保存以重试评分。")
            else:
                st.session_state[f"pb_saved_{sid}"] = (
                    f"已保存，标识 {saved['import_id'][:12]}。见 ④ 的评分。"
                )
                st.session_state.pop(f"pb_upload_{sid}", None)
                st.rerun()
    if runtime.action_button("移除这份待导入的文件", key=f"pb_drop_{sid}", disabled=read_only):
        st.session_state.pop(f"pb_upload_{sid}", None)
        st.rerun()


def _render_scores(
    sid: str,
    suite_id: str,
    imports: Any,
    scoring: Any,
    scores: list[dict[str, Any]],
    suites_root: Any,
) -> dict | None:
    st.write("**④ 看评分与出错位置**")
    if not scores:
        st.caption("还没有评分。用 ① 的规则或 ③ 的导入产生一份后，这里会按工作台评分规则给出结果。")
        return None
    options = {item["score_id"]: _score_label(item) for item in scores}
    chosen = st.selectbox(
        "已保存的评分", list(options), format_func=lambda key: options[key], key=f"pb_score_{sid}"
    )
    if not chosen:
        return None
    score = next(item for item in scores if item["score_id"] == chosen)
    for line in score_lines(score):
        st.write(line)
    record = _try(lambda: imports.load(score["import_id"], verify_source=True))
    suite = _try(lambda: verify_suite({"root": str(suites_root), "suite_id": suite_id}))
    if record is None or suite is None:
        return None
    rows = failure_rows(score, record["predictions"], suite["cases"]["validation"])
    st.write("**逐题结果（答错与未返回的排在前面）**")
    st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch")
    return score


def _render_comparison(
    sid: str, score: dict | None, scoring: Any, reports: list[Any], read_only: bool
) -> None:
    st.write("**⑤ 与候选模型同题对照**")
    if not score:
        st.caption("先有一份现有流程评分，才能与模型同题对照。")
        return
    if not reports:
        st.caption("尚无同一固定开发题上的模型评测报告；训练后在训练记录里运行对照。")
        return

    def label(report: Any) -> str:
        names = "、".join(model["label"] for model in report.models)
        return f"{report.created_at[:16]} · {names} · {report.evaluation_id[:8]}"

    options = {report.evaluation_id: label(report) for report in reports}
    chosen = st.selectbox(
        "模型评测报告", list(options), format_func=lambda key: options[key], key=f"pb_report_{sid}"
    )
    report = next(item for item in reports if item.evaluation_id == chosen)
    labels = [model["label"] for model in report.models]
    if not labels:
        return
    model_label = st.selectbox(
        "候选模型", labels, index=len(labels) - 1, key=f"pb_model_{sid}_{chosen}"
    )
    identity = (score["score_id"], chosen, model_label)
    if runtime.action_button("并列对照", key=f"pb_compare_{sid}", disabled=read_only):
        st.session_state.pop(f"pb_comparison_{sid}", None)
        result = _try(lambda: scoring.compare(score["score_id"], report, model_label=model_label))
        if result is not None:
            st.session_state[f"pb_comparison_{sid}"] = identity
    if st.session_state.get(f"pb_comparison_{sid}") == identity:
        result = _try(lambda: scoring.compare(score["score_id"], report, model_label=model_label))
        if result:
            for line in comparison_lines(result):
                st.write(line)


def _render_cost(sid: str, suite_id: str, read_only: bool) -> None:
    st.write("**⑥ 同一工作量下的成本**")
    st.caption("按同一工作量与周期折算，单位统一为分钟和元；留空表示未提供，不按 0 计。")
    with st.form(f"pb_cost_{sid}"):
        items = st.number_input("这一周期内要处理的条数", min_value=1, value=1000, step=100)
        period = st.selectbox("周期", ["天", "周", "月", "年"], index=2)
        inputs: dict[tuple[str, str], Any] = {}
        for side, title in COST_SIDES:
            st.markdown(f"**{title}**")
            for name, text, _ in COST_INPUTS:
                inputs[side, name] = st.number_input(
                    f"{title}：{text}",
                    min_value=0.0,
                    value=None,
                    step=0.1,
                    key=f"pb_cost_{side}_{name}_{sid}",
                )
        submitted = st.form_submit_button("折算成本", disabled=read_only)

    def build(side: str, title: str) -> CostOption:
        return CostOption(side, title, **{name: inputs[side, name] for name, _, _ in COST_INPUTS})

    state_key = f"pb_cost_account_{sid}"
    if submitted:
        account = _try(
            lambda: compare_workload_cost(
                int(items),
                period,
                [build(side, title) for side, title in COST_SIDES],
                current="current",
                candidate="candidate",
            )
        )
        if account is not None:
            st.session_state[state_key] = {"suite_id": suite_id, "account": account}
        else:
            st.session_state.pop(state_key, None)
    held = st.session_state.get(state_key)
    if held and held["suite_id"] == suite_id:
        for line in cost_lines(held["account"]):
            st.write(line)
        with st.expander("原始成本数据"):
            st.json(held["account"])
