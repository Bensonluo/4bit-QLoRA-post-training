"""Experiments — Browse and compare all training/eval runs."""

from __future__ import annotations

import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))

import streamlit as st

from ui.components.archive_navigation import archive_link, render_archive_source
from ui.components.run_ids import RUN_STATUS_ZH
from ui.components.shell import display_navigation
from ui.config import MLFLOW_TRACKING_URI, PROJECT_ROOT
from ui.runtime import DISPLAY_ONLY, action_button

st.set_page_config(page_title="实验记录", page_icon="📊", layout="wide")
st.title("📊 实验记录")

if render_archive_source(key="experiments-history", local_label="本地实验"):
    st.stop()

display_database = None
if DISPLAY_ONLY:
    from ui.public_display_tracking import public_display_database
    from ui.tracking_readonly import TrackingStoreUnavailable, inspect_tracking_uri

    try:
        display_database = public_display_database(MLFLOW_TRACKING_URI, PROJECT_ROOT)
        tracking_state = (
            "public_sqlite"
            if display_database is not None
            else inspect_tracking_uri(MLFLOW_TRACKING_URI)
        )
    except TrackingStoreUnavailable:
        st.warning("实验存储暂无法安全浏览，请在本地工作台检查后重试。")
        archive_link()
        display_navigation("仍可浏览示例任务与公开历史。", experiments=False)
        st.stop()
    if tracking_state == "missing":
        archive_link()
        display_navigation(
            "展示环境暂无实验记录，可先浏览示例任务的数据与核验过程。", experiments=False
        )
        st.stop()

try:
    import mlflow  # noqa: F401  (still needed: delete_run + metric history)
    import pandas as pd

    from ui.queries import fetch_experiments, fetch_runs
except ImportError:
    st.error("本页需要 mlflow：`pip install mlflow`")
    st.stop()

# Fetch all runs (cached 30s — see ui/queries.py)
try:
    if display_database is not None:
        from ui.public_display_tracking import fetch_experiments as fetch_public_experiments
        from ui.public_display_tracking import fetch_runs as fetch_public_runs

        all_experiments = fetch_public_experiments(display_database)
        runs = fetch_public_runs(display_database)
    else:
        all_experiments = fetch_experiments(MLFLOW_TRACKING_URI)
        runs = fetch_runs(MLFLOW_TRACKING_URI)
except Exception:
    if not DISPLAY_ONLY:
        raise
    st.warning("实验记录暂不可读，请在本地工作台检查存储后重试。")
    archive_link()
    display_navigation("仍可浏览示例任务与公开历史。", experiments=False)
    st.stop()
exp_id_by_name = {name: eid for eid, name in all_experiments}

# MLflow 状态枚举 → 中文显示(选项值仍为原始枚举,筛选逻辑不动)
# RUNNING 只表示记录没有结束标记:进程被杀的旧运行也一直是这个状态(R283)。
# 实验页不查进程,所以叫「未结束」;训练是否还在跑以训练实验室的训练动态为准。
# 对照表和首页共用（R296），KILLED 是本页「标记为已中断」写入的状态（R293）。
_STATUS_ZH = RUN_STATUS_ZH


def _status_label(value: str) -> str:
    return _STATUS_ZH.get(str(value), str(value))


if runs.empty:
    archive_link()
    if DISPLAY_ONLY:
        display_navigation(
            "展示环境暂无实验记录，可先浏览示例任务的数据与核验过程。", experiments=False
        )
        st.stop()
    st.info("暂无实验记录。请先在训练实验室（Training Lab）发起训练。")
    # st.stop 封页前给出最后一条出路（R108 06 页范式）：否则用户只能靠侧栏自救
    if st.button("🏋️ 去训练实验室", type="primary"):
        st.switch_page("views/00_Training_Lab.py")
    st.stop()

if (
    "run_id" not in runs.columns
    or not runs["run_id"].map(lambda value: isinstance(value, str) and bool(value.strip())).all()
    or runs["run_id"].duplicated().any()
):
    st.error("实验记录缺少唯一的运行 ID，无法可靠选择详情或操作；请检查实验存储。")
    archive_link()
    st.stop()

all_run_ids = runs["run_id"].tolist()
names = {
    row["run_id"]: name.strip() if isinstance(name, str) and name.strip() else "未命名运行"
    for _, row in runs.iterrows()
    for name in [row.get("tags.mlflow.runName")]
}
name_counts = Counter(names.values())
short_ids = {identity: identity[:8] for identity in all_run_ids}
while True:
    prefix_counts = Counter(short_ids.values())
    collisions = {prefix for prefix, count in prefix_counts.items() if count > 1}
    if not collisions:
        break
    short_ids = {
        identity: identity[: len(prefix) + 1] if prefix in collisions else prefix
        for identity, prefix in short_ids.items()
    }
run_labels = {}
for identity in all_run_ids:
    name = names[identity]
    run_labels[identity] = (
        f"{name}（{short_ids[identity]}）"
        if name_counts[name] > 1 or name == "未命名运行"
        else name
    )


def run_label(identity: str) -> str:
    return run_labels[identity]


# ── KPI Cards ───────────────────────────────────────────────────

total = len(runs)
finished = len(runs[runs["status"] == "FINISHED"]) if "status" in runs.columns else 0
running = len(runs[runs["status"] == "RUNNING"]) if "status" in runs.columns else 0
failed = len(runs[runs["status"] == "FAILED"]) if "status" in runs.columns else 0

kpi = st.columns(4)
with kpi[0]:
    st.metric("运行总数", total)
with kpi[1]:
    st.metric("已完成", finished)
with kpi[2]:
    st.metric("未结束", running)
    if running:
        st.caption(
            "这些记录没有结束标记——可能还在跑，也可能是被中断的旧运行。"
            "训练是否还在进行，以训练实验室的「训练动态」为准。"
        )
        if action_button("查看训练动态"):
            st.switch_page("views/00_Training_Lab.py", query_params={"tab": "activity"})
with kpi[3]:
    st.metric("失败", failed, delta=f"-{failed}" if failed else None)

st.divider()

# ── Filters ─────────────────────────────────────────────────────

with st.expander("🔍 筛选", expanded=False):
    f1, f2, f3 = st.columns(3)
    with f1:
        statuses = runs["status"].unique().tolist() if "status" in runs.columns else []
        selected_status = st.multiselect(
            "状态",
            statuses,
            default=statuses,
            format_func=_status_label,
            placeholder="未选状态，不显示任何运行",
            help="只显示选中的状态；全部取消时没有匹配的运行。",
        )
    with f2:
        model_vals = (
            runs["params.model.name"].dropna().unique().tolist()
            if "params.model.name" in runs.columns
            else []
        )
        selected_models = st.multiselect(
            "模型",
            model_vals,
            default=[],
            placeholder="不选 = 全部模型",
            help="不选择时显示所有模型。",
        )
    with f3:
        exp_names = [name for _, name in all_experiments]
        selected_exps = st.multiselect(
            "实验",
            exp_names,
            default=exp_names,
            placeholder="未选实验，不显示任何运行",
            help="只显示选中的实验；全部取消时没有匹配的运行。",
        )

    if "status" in runs.columns:
        runs = runs[runs["status"].isin(selected_status)]
    if selected_models and "params.model.name" in runs.columns:
        runs = runs[runs["params.model.name"].isin(selected_models)]
    if exp_names and "experiment_id" in runs.columns:
        wanted_ids = [exp_id_by_name[n] for n in selected_exps if n in exp_id_by_name]
        runs = runs[runs["experiment_id"].isin(wanted_ids)]

st.subheader(f"全部运行（{len(runs)}）")
if runs.empty:
    st.info("没有符合筛选条件的实验记录，请调整状态、模型或实验筛选。")
    st.stop()

# ── Runs Table ──────────────────────────────────────────────────

display_map = {
    "tags.mlflow.runName": "运行名",
    "run_id": "运行 ID",
    "status": "状态",
    "start_time": "开始时间",
    "params.model.name": "模型",
    "params.training.num_epochs": "轮数",
    "params.training.learning_rate": "学习率",
    "params.lora.r": "LoRA r",
    "metrics.train_loss": "训练损失",
    "metrics.eval/eval_loss": "验证损失",
    "params.data.dataset_name": "数据集",
}
display_cols = {k: v for k, v in display_map.items() if k in runs.columns}
if display_cols:
    df_display = runs[list(display_cols.keys())].rename(columns=display_cols)
    if "状态" in df_display.columns:
        df_display["状态"] = df_display["状态"].map(_STATUS_ZH).fillna(df_display["状态"])
    st.dataframe(df_display, width="stretch", hide_index=True)
else:
    st.dataframe(runs.head(20), width="stretch", hide_index=True)

st.divider()

# ── Compare Runs ────────────────────────────────────────────────

st.subheader("对比运行")

run_ids = runs["run_id"].tolist()
run_rows = runs.set_index("run_id", drop=False)
selected = st.multiselect(
    "选择 2–5 个运行进行对比",
    run_ids,
    format_func=run_label,
    max_selections=5,
    placeholder="还没选，选 2–5 个运行",
)

if len(selected) >= 2:
    selected_runs = run_rows.loc[selected]

    # Metric comparison
    metric_cols = [c for c in runs.columns if c.startswith("metrics.")]
    if metric_cols:
        compare_metrics = st.multiselect("指标", metric_cols, default=metric_cols[:3])
        if compare_metrics:
            models = [run_label(identity) for identity in selected]
            metrics_data = {}
            for mc in compare_metrics:
                # None (not 0.0) for missing metrics — never fabricate data points.
                metrics_data[mc.replace("metrics.", "")] = [
                    None if pd.isna(v) else float(v) for v in selected_runs[mc].tolist()
                ]
            from ui.components.charts import make_bar_comparison

            fig = make_bar_comparison(models, metrics_data, "指标对比")
            st.plotly_chart(fig, width="stretch")

    # Param diff
    param_cols = [c for c in runs.columns if c.startswith("params.")]
    if param_cols:
        with st.expander("参数差异"):
            diff_data = {}
            for pc in param_cols:
                vals = selected_runs[pc].tolist()
                if len(set(str(v) for v in vals)) > 1:
                    diff_data[pc.replace("params.", "")] = vals
            if diff_data:
                diff_df = pd.DataFrame(
                    diff_data, index=[run_label(identity) for identity in selected]
                )
                st.dataframe(diff_df.T, width="stretch")
            else:
                st.info("所选运行的参数完全相同。")

st.divider()

# ── Run Details ─────────────────────────────────────────────────

st.subheader("运行详情")
selected_run = st.selectbox("选择一个运行", run_ids, format_func=run_label)
if selected_run:
    run_row = run_rows.loc[selected_run]
    run_id = selected_run
    source = run_row.get("tags.evidence.source")
    source_label = "公开历史验证" if isinstance(source, str) and source.strip() else "本地实验"
    # 标签里已经带短 ID 时（重名或未命名的运行），小字不再重复一遍
    _id_part = (
        ""
        if f"（{short_ids[run_id]}）" in run_label(run_id)
        else f" · 运行 ID：{short_ids[run_id]}"
    )
    st.caption(f"{run_label(run_id)} · {source_label}{_id_part}")
    with st.popover("完整运行 ID"):  # 与训练实验室的运行卡同一做法（R274）
        st.code(run_id)

    d1, d2 = st.columns(2)
    with d1, st.expander("参数"):
        params = {
            k.replace("params.", ""): v for k, v in run_row.items() if k.startswith("params.")
        }
        if params:
            st.dataframe(
                pd.DataFrame(list(params.items()), columns=["参数", "值"]),
                width="stretch",
                hide_index=True,
            )
    with d2, st.expander("指标"):
        metrics = {
            k.replace("metrics.", ""): v for k, v in run_row.items() if k.startswith("metrics.")
        }
        if metrics:
            st.dataframe(
                pd.DataFrame(list(metrics.items()), columns=["指标", "值"]),
                width="stretch",
                hide_index=True,
            )

    with st.expander("指标曲线"):
        try:
            from ui.queries import fetch_metric_history_by_run_id

            metric_names = [
                c.replace("metrics.", "") for c in runs.columns if c.startswith("metrics.")
            ]
            if metric_names:
                default_idx = metric_names.index("loss") if "loss" in metric_names else 0
                chosen = st.selectbox("指标", metric_names, index=default_idx)
                if display_database is not None:
                    from ui.public_display_tracking import fetch_metric_history

                    history = fetch_metric_history(display_database, run_id, chosen)
                else:
                    history = fetch_metric_history_by_run_id(MLFLOW_TRACKING_URI, run_id, chosen)
                if history:
                    from ui.components.charts import make_metric_timeseries

                    fig = make_metric_timeseries({run_label(selected_run): history}, chosen)
                    st.plotly_chart(fig, width="stretch")
        except Exception as e:
            if DISPLAY_ONLY:
                st.warning("指标历史暂不可读，请查看公开历史档案。")
            else:
                st.warning(f"加载指标历史失败：{e}")

    if not DISPLAY_ONLY:
        # 单运行删除:软删除(入 .trash,UI 无恢复入口)——必须二次确认,
        # 00 页 Activity 删除的 popover 范式(caption 如实说明影响范围)。
        with st.popover("🗑 删除此运行", use_container_width=True):
            st.caption(
                "软删除：运行记录将从界面移除（底层进入 MLflow 回收站 .trash），"
                "config 与日志文件不受影响。"
            )
            if action_button("确认删除", type="primary"):
                mlflow.delete_run(run_id)
                fetch_runs.clear()  # 30s TTL 缓存不清会让被删运行残留,与 caption 承诺矛盾(04 页 idiom)
                st.success("已删除。")
                st.rerun()

        # 训练进程被强制结束时 MLflow 不会自动收尾，记录会一直是「未结束」（R283）。
        # 这里只能由人确认后改状态：本页不查进程，无法判断是否真的还在跑（R293）。
        if run_row.get("status") == "RUNNING":
            with st.popover("✅ 标记为已中断", use_container_width=True):
                st.caption(
                    "训练进程被强制结束后，记录会一直停在「未结束」。"
                    "先到「训练动态」确认这次训练已经不在跑了再标记："
                    "状态会改成「已中断」，参数和指标保持不变；改回去需要命令行。"
                )
                if action_button("标记为已中断", type="primary"):
                    from mlflow.tracking import MlflowClient

                    MlflowClient(MLFLOW_TRACKING_URI).set_terminated(run_id, status="KILLED")
                    fetch_runs.clear()
                    st.success("已标记为已中断。")
                    st.rerun()
