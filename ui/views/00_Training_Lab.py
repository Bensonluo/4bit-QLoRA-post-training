"""Training Lab — Configure, Launch, and Monitor training runs."""

from __future__ import annotations

import logging
import os
import re
import sys
from contextlib import suppress
from pathlib import Path
from typing import TYPE_CHECKING

sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))

import streamlit as st
import yaml

from src.tracking.next_steps import describe_run
from src.utils.platform_utils import get_platform
from ui.components.charts import make_metric_timeseries
from ui.components.preflight_handoff import (
    LENGTH_INPUT_KEY,
    apply_handoff_length,
    resolve_preflight_handoff,
)
from ui.components.reward_labels import reward_label
from ui.components.run_ids import TRAINING_MIN_PREFIX, distinct_run_id_prefixes
from ui.components.shell import display_navigation
from ui.config import CONFIGS_DIR, MLFLOW_TRACKING_URI, MODEL_OPTIONS, PROJECT_ROOT
from ui.runtime import DISPLAY_ONLY, action_button, action_submit

if TYPE_CHECKING:
    from src.data.length_check import DPOLengthReport
from ui.views._lab_tab import ACTIVITY_TAB, CONFIGURE_TAB, default_lab_tab

logger = logging.getLogger("qlora")

st.set_page_config(page_title="训练实验室", page_icon="🏋️", layout="wide")


_RESUBMIT_HINT = "表单里的改动要点「开始训练」才生效；改好后请再点一次，这条红框才会更新。"
# GRPO 奖励函数读取的字段：缺了不报错，只是该奖励恒为 0（reward_engine）。
_GRPO_REWARD_FIELDS = {"accuracy": "answer", "cosine": "reference"}


MAX_LENGTH_STEP = 64
MAX_LENGTH_LIMIT = 8192
ADVANCED_TOGGLE_KEY = "lab_advanced"


def length_that_fits(*longest: int) -> int | None:
    """能放下这些长度的最小合法「最大长度」（步长 64 的整数倍）；超过上限就放不下。"""
    need = max(longest)
    fit = -(-need // MAX_LENGTH_STEP) * MAX_LENGTH_STEP
    return fit if fit <= MAX_LENGTH_LIMIT else None


def _apply_length(value: int) -> None:
    """「调到这个长度」按钮的点击回调：回调先于脚本运行，这时才能改控件值。

    同时展开高级参数：收起时脚本用的是预设长度、不读那个控件，不展开的话提示说
    「调到了」而提交的仍是旧值。
    """
    st.session_state[LENGTH_INPUT_KEY] = value
    st.session_state[ADVANCED_TOGGLE_KEY] = True
    st.session_state["_length_applied"] = value


def _length_button(fit: int) -> None:
    action_button(f"把最大长度调到 {fit}", key="len_fit_btn", on_click=_apply_length, args=(fit,))


def _show_dpo_lengths(report: DPOLengthReport, max_length: int, model_name: str) -> None:
    """DPO 的问题截到最大长度的三分之一，两个回答各截到最大长度（与训练时同一套规则）。"""
    fit = length_that_fits(report.worst_completion, 3 * report.worst_prompt)
    if report.prompts_over or report.completions_over:
        st.warning(
            f"长度检查（用 {model_name} 的分词器）：前 {report.n_checked} 条里，{report.prompts_over} 条的问题超过 "
            f"{report.prompt_limit} tokens（最大长度的三分之一；最长 {report.worst_prompt} tokens），"
            f"{report.completions_over} 个回答超过 {max_length} tokens。"
            f"训练时问题或回答的结尾会被截掉——问题被截时，模型看到的是半截问题。"
            + (
                f"调到 {fit} tokens 就能放下前 {report.n_checked} 条里最长的问题和回答"
                f"（在「高级参数」里改）。"
                if fit
                else "最长的样本超出可设的最大长度 8192，只能精简这些样本。"
            )
        )
        if fit:
            _length_button(fit)
    else:
        st.caption(
            f"长度检查（用 {model_name} 的分词器）：前 {report.n_checked} 条的问题都不超过 "
            f"{report.prompt_limit} tokens，"
            f"回答都不超过 {max_length} tokens。"
        )


def _check_lengths(
    dataset_path: str,
    model_name: str,
    max_length: int,
    technique: str = "sft",
    *,
    allow_download: bool = False,
    download: bool = False,
) -> None:
    """SFT / DPO：用所选底座的分词器数一遍样本长度，超过上限的部分训练时会被截掉。

    默认只读本机已有的分词器，不联网；找不到就说明没做，不猜。在线模型名可以由用户
    点按钮下载分词器（只下分词器文件）；allow_download 只在「体检」按钮下开放。
    """
    from src.data.length_check import (
        DEFAULT_HF_ENDPOINT,
        download_tokenizer,
        looks_like_repo_id,
    )
    from src.workbench.training_preflight import load_local_tokenizer

    tokenizer = None
    with suppress(Exception):  # 没缓存、路径不对、文件损坏——都只是「这次查不了」
        tokenizer = load_local_tokenizer(model_name)
    if tokenizer is None and download:
        try:
            with st.spinner(f"正在下载「{model_name}」的分词器（只下分词器，不下载模型）…"):
                endpoint = download_tokenizer(model_name)
            tokenizer = load_local_tokenizer(model_name)
            first = os.environ.get("HF_ENDPOINT") or DEFAULT_HF_ENDPOINT
            if endpoint != first:
                st.info(
                    f"{first} 连不上，分词器改从 {endpoint} 下载成功。"
                    "训练启动时用的也是这个地址；如果下载模型失败，启动面板前先执行 "
                    "`export HF_ENDPOINT=https://huggingface.co`。"
                )
        except Exception as exc:  # 网络、镜像、名称写错——如实说，体检结论不受影响
            reason = (str(exc) or type(exc).__name__)[:300]
            # 库的报错常以句号结尾：有标点就接一个空格，没有才补中文句号
            end = " " if reason[-1:] in (".", "。", "!", "?") else "。"
            st.error(
                f"分词器下载失败：{reason}{end}"
                f"检查网络和模型名；国内网络默认走 hf-mirror.com，也可以自己设置 HF_ENDPOINT。"
            )
    if tokenizer is None:
        st.caption(
            f"没有做长度检查：本机找不到「{model_name}」的分词器。训练时超长的样本仍会被截掉结尾。"
        )
        if not (allow_download and looks_like_repo_id(model_name)):
            return
        # 记下这次的检查对象：下载按钮只在点了「体检」的那一跑出现，而按钮点下去的
        # 那一跑「体检」并没有被点——所以要记住对象，下一跑把按钮再画出来。
        st.session_state["_length_offer"] = (dataset_path, model_name, max_length, technique)
        if action_button(
            "⬇️ 下载分词器并检查长度",
            key="len_dl_btn",
            help="只下载分词器文件（通常几 MB），不下载模型；下载后留在本机缓存里，"
            "训练时直接复用。国内网络默认走 hf-mirror.com。",
        ):
            _check_lengths(dataset_path, model_name, max_length, technique, download=True)
        return
    from src.data.length_check import (
        MAX_RECORDS_CHECKED,
        report_dpo_lengths,
        report_lengths,
    )
    from src.data.preflight import load_preview_records

    records, err = load_preview_records(Path(dataset_path), limit=MAX_RECORDS_CHECKED)
    if err:
        st.caption(f"没有做长度检查：{err}")
        return
    try:
        with st.spinner(f"正在用 {model_name} 的分词器检查样本长度…"):
            if technique == "dpo":
                _show_dpo_lengths(
                    report_dpo_lengths(records, tokenizer, max_length), max_length, model_name
                )
                return
            report = report_lengths(records, tokenizer, max_length)
            fit = length_that_fits(report.worst)
    except Exception as exc:  # 分词器与数据不配（缺结束标记等）：不影响体检结论
        st.caption(f"没有做长度检查：分词器用不了（{type(exc).__name__}）。")
        return
    if report.over:
        st.warning(
            f"长度检查（用 {model_name} 的分词器）：前 {report.n_checked} 条里有 "
            f"{len(report.over)} 条超过最大长度 "
            f"{max_length} tokens（最长的一条 {report.worst} tokens）。训练时超出的结尾会被截掉，"
            f"也就是回答的后半段和结束标记学不到。"
            + (
                f"调到 {fit} tokens 就能放下前 {report.n_checked} 条里最长的一条"
                f"（在「高级参数」里改，显存占用会随之增加）；或者精简这些样本。"
                if fit
                else "最长的一条超出可设的最大长度 8192，只能精简这些样本。"
            )
        )
        if fit:
            _length_button(fit)
    else:
        st.caption(
            f"长度检查（用 {model_name} 的分词器）：前 {report.n_checked} 条都不超过 "
            f"{max_length} tokens。"
        )


def _note_small_dataset(
    n_records: int | None, limit: int | None = None, *, already_noted: bool = False
) -> None:
    """样本很少时补一句实际用到的条数（不拦，由训练者自己判断）。

    already_noted：摘要行已经写了「只够试跑」时不再重复。
    """
    from src.data.preflight import small_sample_note

    note = None if already_noted else small_sample_note(n_records, limit=limit)
    if note:
        st.caption(note)


def _validate_run_name(name: str) -> str | None:
    """Return error message if run_name is unsafe for filesystem use."""
    if not name:
        return "运行名不能为空。填一个名字，例如 `my-first-run`。"
    if len(name) > 128:
        return f"运行名太长（现在 {len(name)} 个字符，最多 128 个）。改短一些。"
    if name.startswith((".", "-")):
        return f"运行名不能以「.」或「-」开头（现在是「{name}」）。换一个开头，例如 `run-{name.lstrip('.-') or '1'}`。"
    if not re.fullmatch(r"[a-zA-Z0-9_\-]+", name):
        return (
            f"运行名只能用英文字母、数字、下划线和短横线（现在是「{name}」）。"
            "中文、空格和其他符号都不能用；换个名字，例如 `run-001`。"
        )
    return None


# ── 失败 run 非专家急救包（R124）──────────────────────────────────
# 红徽章之后不能是死胡同：「为什么失败 / 怎么重试」在卡片内就地回答。
# 签名→对策按通用训练失败设计（OOM 恢复口径与 CLAUDE.md 一致），不绑任何域。

_FAILURE_TRIAGE: list[tuple[tuple[str, ...], str, str]] = [
    (
        ("out of memory", "outofmemoryerror", "cuda oom"),
        "显存/内存不足",
        "配置页降一档再启动：max_length 1024→512、LoRA r 16→8，或换更小模型（如 Qwen 0.5B/0.6B）。",
    ),
    (
        ("filenotfounderror", "no such file", "jsondecodeerror"),
        "文件/数据路径问题",
        "确认数据集路径存在且为合法 JSON（Alpaca 格式）；提交前用配置页「🩺 数据集体检与预览」预检。",
    ),
    (
        ("importerror", "modulenotfounderror", "bitsandbytes"),
        "依赖/环境问题",
        '4-bit 量化仅 CUDA 可用（MPS/CPU 会自动切 bf16）；缺依赖用 `pip install -e ".[ui]"` 补齐。',
    ),
    (
        ("gated repo", "401", "restricted", "you are trying to access a gated"),
        "模型需要登录授权",
        "这个模型在 Hugging Face 上要先同意协议并登录：执行 `hf auth login`（或到模型主页申请"
        "访问权），再重新启动。",
    ),
    (
        ("localentrynotfounderror", "cannot find the requested files in the local cache"),
        "模型或分词器没下载下来（镜像站连不上或跳转）",
        "日志里的地址是 hf-mirror.com 时，说明镜像站把请求跳转到了官方站而下载库跟不过去："
        "启动面板前先试 `export HF_ENDPOINT=https://huggingface.co`；官方站连不上再换回 "
        "`https://hf-mirror.com`。也可以先手动下载：`hf download <模型名> --local-dir models/<名字>`。",
    ),
    (
        ("connectionerror", "timed out", "readtimeout", "huggingface.co", "hf-mirror"),
        "模型下载/网络问题",
        "国内网络先设 `export HF_ENDPOINT=https://hf-mirror.com` 再启动；已经设着镜像仍失败，"
        "就换成 `https://huggingface.co` 试一次（有的网络下镜像站会整站跳转）。",
    ),
]


def _diagnose_failure(log_text: str) -> list[tuple[str, str]]:
    """按签名从最近日志匹配失败原因，返回 (诊断, 对策) 列表——无命中返回空。

    签名统一小写匹配（大小写不敏感）；日志为空（无日志文件/未写盘）同样
    返回空，由调用侧走未命中分支的通用三步。
    """
    lowered = log_text.lower()
    return [(diag, fix) for sigs, diag, fix in _FAILURE_TRIAGE if any(s in lowered for s in sigs)]


def _shown_path(path: Path) -> str:
    """项目内的路径显示成相对路径（R271）：绝对路径在提示框里要折两三行，
    真正有用的 outputs/… 部分反而不显眼。项目外的路径原样显示。"""
    try:
        return path.resolve().relative_to(PROJECT_ROOT.resolve()).as_posix()
    except (ValueError, OSError):
        return str(path)


def _remember_reference_confirmation() -> None:
    """确认框在「待确认」消失后不再渲染，勾选状态要自己存。"""
    if st.session_state.get("dpo_ref_confirm_box"):
        st.session_state["dpo_ref_confirmed"] = st.session_state.get("dpo_ref_pending")
    else:
        st.session_state.pop("dpo_ref_confirmed", None)


class _SubmitBlocked(Exception):
    """表单校验/预检没过：本次不启动训练，页面其余部分照常渲染。"""


def _render_next_steps(run_id: str, info: dict) -> None:
    """训练完成 ≠ 终点：定位产物，给出评测/注册/导出的下一步动作。"""
    from src.tracking.next_steps import summarize_run_artifacts

    try:
        arts = summarize_run_artifacts(Path(info.get("config_path", "")), PROJECT_ROOT)
    except Exception as exc:  # 引导面板失败不应影响运行列表本身
        logger.debug("next-steps summary failed for %s: %s", run_id, exc)
        return
    with st.expander("🧭 下一步"):
        if arts.has_adapter and arts.output_dir is not None:
            st.success(f"Adapter 就绪：`{_shown_path(arts.output_dir)}`")
            if _shown_path(arts.output_dir) != str(arts.output_dir):
                with st.popover("📂 完整路径"):
                    st.code(str(arts.output_dir))
            st.markdown("想先直观感受效果？直接带着这个模型去对话：")
            if st.button("💬 去模型试用", key=f"chat_{run_id}", disabled=DISPLAY_ONLY):
                st.session_state["chat_request"] = str(arts.output_dir)
                st.switch_page("views/06_Chat.py")
            # 页内评测（R120 通用评测闭环）：Data Wizard 备好 test 集时，用
            # 用户自己领域的数据评（scripts/eval_entity_match.py → 落盘
            # domains/entity_matching/data/results/ → 点亮 02/03 两页）；
            # 无 test 集时回退内置实体匹配案例评测（R113 路径，保持不变）
            from src.tracking.runner import TrainingRunner

            _eval_runner = TrainingRunner(project_root=str(PROJECT_ROOT))
            _wizard_test = arts.eval_sets.get("test")
            if _wizard_test:
                _eval_rid = f"enteval-{run_id}"
                _eval_status = _eval_runner.get_status(_eval_rid)
                if _eval_status == "running":
                    st.info(
                        "⏳ 评测运行中（后台，用你自己的 test 集）——本页每 30 秒"
                        "自动刷新；完成后到「评测证据」「模型对照」页查看"
                        "（域=实体匹配（通用））。"
                    )
                    _eval_logs = _eval_runner.read_recent_logs(_eval_rid, tail=15)
                    if _eval_logs:
                        with st.expander("评测日志（最近 15 行）"):
                            st.code(_eval_logs, language="log")
                elif _eval_status == "finished":
                    st.success(
                        "✅ 评测完成——到「评测证据」「模型对照」页查看"
                        "（域=实体匹配（通用），两页自动取最新结果，无需导入）。"
                    )
                else:
                    if _eval_status == "failed":
                        st.error(
                            "评测失败（退出码非 0）——日志见「训练动态」里的 "
                            "enteval 行（最近 15 行，完整文件在 outputs/logs/）。"
                        )
                    else:
                        st.markdown("**页内评测**（用你自己导出的 test 集）")
                        st.caption(
                            "后台加载 adapter，在你的 test.json 上逐条生成并判分"
                            "（与训练同款输入格式，任意领域通用）；完成后"
                            "「评测证据」「模型对照」两页自动可看。"
                            "Apple Silicon 约需数分钟。"
                        )
                    if action_button(
                        "⚡ 用我的 test 集评测", key=f"eval_btn_{run_id}", type="primary"
                    ):
                        try:
                            _rid = _eval_runner.launch_entity_eval(
                                run_id, str(arts.output_dir), str(_wizard_test)
                            )
                            st.toast(f"评测已启动：{_rid}")
                            st.rerun()
                        except Exception as exc:
                            st.error(f"评测启动失败：{exc or exc!r}")
                st.code(
                    f"python scripts/eval_entity_match.py "
                    f"--model-path {arts.output_dir} --test-file {_wizard_test}",
                    language="bash",
                )
            else:
                # 页内评测（R113）：后台跑领域评测，产物含 baseline + 微调两模型，
                # 直接点亮「评测结果 / 模型对比」两页（load_eval_data 每 rerun
                # glob 取最新，无需导入）
                _eval_rid = f"eval-{run_id}"
                _eval_status = _eval_runner.get_status(_eval_rid)
                if _eval_status == "running":
                    st.info(
                        "⏳ 评测运行中（后台）——本页每 30 秒自动刷新；"
                        "完成后到「评测证据」「模型对照」页查看。"
                    )
                    _eval_logs = _eval_runner.read_recent_logs(_eval_rid, tail=15)
                    if _eval_logs:
                        with st.expander("评测日志（最近 15 行）"):
                            st.code(_eval_logs, language="log")
                elif _eval_status == "finished":
                    st.success(
                        "✅ 评测完成——到「评测证据」「模型对照」页查看"
                        "（两页自动取最新结果，无需导入）。"
                    )
                else:
                    if _eval_status == "failed":
                        st.error(
                            "评测失败（退出码非 0）——日志见「训练动态」里的 eval 行"
                            "（最近 15 行，完整文件在 outputs/logs/）；"
                            "若「评测证据」页已有新结果，以页面为准"
                            "（结果先落盘、收尾后置）。"
                        )
                    else:
                        st.markdown("**页内评测**（内置实体匹配案例）")
                        st.caption(
                            "后台用内置**实体匹配案例**（药品名归一化）的自带测试集评测 adapter："
                            "基线全量 3,136 条 + 你的模型采样 500 条"
                            "（**与你本次训练使用的数据无关**）；"
                            "完成后「评测证据」「模型对照」两页自动可看。"
                            "Apple Silicon 约需数分钟到数十分钟。"
                        )
                    if action_button("⚡ 生成评测文件", key=f"eval_btn_{run_id}", type="primary"):
                        try:
                            _rid = _eval_runner.launch_eval(run_id, str(arts.output_dir))
                            st.toast(f"评测已启动：{_rid}")
                            st.rerun()
                        except Exception as exc:
                            st.error(f"评测启动失败：{exc or exc!r}")
            if arts.registered_name:
                st.info(
                    f"已配置自动注册为 `{arts.registered_name}`（Staging）——"
                    f"到「模型与版本」页查看版本、设置 champion/challenger 别名。"
                )
            else:
                merged_dir = f"outputs/merged/{run_id}"
                merged_path = PROJECT_ROOT / merged_dir
                st.markdown("**合并导出 / 注册**")
                from src.inference.discovery import load_merge_source, looks_merged
                from src.tracking.registry import load_registry_note

                if looks_merged(merged_path):
                    st.success(
                        f"已合并：`{merged_dir}` —— 到「模型试用」页选 📦 `{run_id}` 直接对话，"
                        f"或用下方命令注册进 Registry。"
                    )
                    source = load_merge_source(merged_path)
                    if source:
                        st.caption(
                            f"合并来源：adapter `{source.get('adapter_dir', '未知')}`、"
                            f"底座 `{source.get('base_model', '未知')}`。"
                        )
                    else:
                        st.caption("这个合并模型没有来源记录（较早合并的目录不写来源）。")
                    registered = load_registry_note(merged_path)
                    if registered:
                        st.caption(
                            f"登记过：{registered['name']} v{registered['version']}"
                            f"（{registered.get('registered_at', '时间未知')}）。"
                            "再登记会新增一个版本。"
                        )
                    if st.button(
                        "💬 去模型试用", key=f"chat_{run_id}_merged", disabled=DISPLAY_ONLY
                    ):
                        st.session_state["chat_request"] = str(merged_path.resolve())
                        st.switch_page("views/06_Chat.py")
                else:
                    base_override = st.text_input(
                        "底座路径覆盖（可选；adapter_config 记录的底座不在本机时填本地目录或 HF 名）",
                        key=f"merge_base_{run_id}",
                        disabled=DISPLAY_ONLY,
                    )
                    if action_button("📦 合并导出", key=f"merge_btn_{run_id}", type="primary"):
                        from src.models.merger import merge_adapter_to_dir

                        try:
                            with st.spinner(
                                "合并中：加载底座 → 合并 LoRA → 写盘（1.7B 约 1–3 分钟）…"
                            ):
                                merge_adapter_to_dir(
                                    str(arts.output_dir),
                                    str(merged_path),
                                    base_model_name=base_override.strip() or None,
                                )
                            st.toast("合并完成", icon="📦")
                            st.rerun()  # 重渲染为「已合并 ✅」状态
                        except Exception as exc:
                            st.error(f"合并失败：{exc or exc!r}")
                model_tag = arts.model_name.split("/")[-1] if arts.model_name else "MyModel"
                st.code(
                    f"python scripts/registry_cli.py register --model-dir {merged_dir} "
                    f"--name {model_tag}-QLoRA",
                    language="bash",
                )
        else:
            st.warning(
                f"输出目录中未找到 adapter：`{arts.output_dir}`。"
                f"先看下方日志确认保存路径或失败原因，再决定重训或手动定位。"
            )


platform = get_platform()
if platform.is_cuda:
    default_platform = "NVIDIA (CUDA)"
elif platform.is_mps:
    default_platform = "Apple Silicon (MPS)"
else:
    default_platform = "CPU"

# ── Header + Presets ────────────────────────────────────────────

st.caption("训练与证据 / 自定义训练")
st.title("🏋️ 训练实验室")
if DISPLAY_ONLY:
    st.caption("可浏览 SFT、DPO、GRPO 配置；此环境不执行训练。历史验证记录在「实验记录」中查看。")
else:
    st.caption("为已准备好的训练集选择底座、训练方式与资源配置。")

# Preset defaults
preset = st.session_state.get("preset", None)
if preset == "quick":
    p_model, p_samples, p_epochs, p_r, p_lr, p_grad_accum = (
        "Qwen/Qwen2.5-0.5B-Instruct",
        100,
        1,
        8,
        "2e-4",
        4,
    )
elif preset == "standard":
    p_model, p_samples, p_epochs, p_r, p_lr, p_grad_accum = (
        "Qwen/Qwen2.5-1.5B-Instruct",
        1000,
        3,
        16,
        "2e-4",
        8,
    )
elif preset == "full":
    p_model, p_samples, p_epochs, p_r, p_lr, p_grad_accum = (
        "Qwen/Qwen2.5-1.5B-Instruct",
        10000,
        5,
        32,
        "1e-4",
        8,
    )
else:
    p_model, p_samples, p_epochs, p_r, p_lr, p_grad_accum = (
        "Qwen/Qwen2.5-1.5B-Instruct",
        1000,
        3,
        16,
        "2e-4",
        8,
    )

# ── Tabs ────────────────────────────────────────────────────────

tab_configure, tab_activity = st.tabs(
    [CONFIGURE_TAB, ACTIVITY_TAB], default=default_lab_tab(st.query_params)
)

# ── Configure Tab ───────────────────────────────────────────────

with tab_configure:
    with st.expander("选择训练预设"):
        pcols = st.columns(3)
        with pcols[0]:
            if st.button("⚡ 快速测试", width="stretch", help="小模型，100 条样本，1 轮"):
                st.session_state["preset"] = "quick"
                st.rerun()
        with pcols[1]:
            if st.button("🔥 标准", width="stretch", help="完整模型，1,000 条样本，3 轮"):
                st.session_state["preset"] = "standard"
                st.rerun()
        with pcols[2]:
            if st.button("🚀 完整运行", width="stretch", help="完整模型，10,000 条样本，5 轮"):
                st.session_state["preset"] = "full"
                st.rerun()

    # 向导交接横幅：Data Wizard 点「送去训练」跳转而来时，dataset 字段已预填
    handoff = st.session_state.pop("wizard_handoff", None)
    if handoff:
        st.success(
            f"数据集已从 **数据向导** 预填：`{handoff['path']}`"
            f"（train {handoff['samples']} 条，已通过 7 项数据体检）。"
            f"确认下方参数后点「开始训练」即可。"
        )

    # 对话页交接：试用里改对的题补成了一份训练数据，带过来预填数据集字段
    corrections_handoff_state = st.session_state.pop("corrections_handoff", None)
    if corrections_handoff_state:
        from ui.components.training_handoff import corrections_handoff_note

        st.success(
            f"数据集已从 **对话页的补充数据** 预填：`{corrections_handoff_state['path']}`"
            f"（{corrections_handoff_state['rows']} 行，都是你在试用里改对的题）。"
            "确认下方参数后点「开始训练」即可；数据集和参数都可以改。"
            + corrections_handoff_note(int(corrections_handoff_state.get("rows", 0)))
        )

    # 预检 → 表单继承（R185）：数据入口里通过预检的任务，其数据与长度带进表单。
    # 被动预填：读不到任务存储时静默走默认值，不拦训练台。
    preflight_handoff = resolve_preflight_handoff(
        st.session_state.get("intake_id"),
        PROJECT_ROOT / "outputs" / "workbench" / "intake",
        **({"read_only": True} if DISPLAY_ONLY else {}),
    )
    dataset_applied = False
    if preflight_handoff is not None:
        if "dataset_input" not in st.session_state:
            st.session_state["dataset_input"] = preflight_handoff.dataset_path
            dataset_applied = True
        apply_handoff_length(preflight_handoff, st.session_state, writable=not DISPLAY_ONLY)
        st.caption(
            f"已带入「目标与数据」页里通过预检的结论：最大长度 **{preflight_handoff.max_length} tokens**"
            + (f"，数据集 `{preflight_handoff.dataset_path}`。" if dataset_applied else "。")
            + "两项都可以在表单里修改（长度在「高级参数」中）。"
        )

    col_form, col_preview = st.columns([7, 4], gap="large")

    with col_form:
        platform_choice = (
            st.segmented_control(
                "运行平台",
                ["Apple Silicon (MPS)", "NVIDIA (CUDA)", "CPU"],
                default=default_platform,
                help="选择硬件。4-bit 量化仅在 NVIDIA CUDA 可用。",
            )
            or default_platform
        )
        is_cuda = "CUDA" in platform_choice

        # Radio lives OUTSIDE the form so switching technique re-renders the
        # form (technique-specific sections) immediately, without a submit.
        st.subheader("技术")
        technique_column, advanced_column = st.columns([3, 2], vertical_alignment="bottom")
        with technique_column:
            technique_label = st.radio(
                "训练后技术",
                ["SFT", "DPO", "GRPO"],
                index=0,
                horizontal=True,
                label_visibility="collapsed",
                help="DPO 需要偏好数据集（prompt/chosen/rejected）；GRPO 需要 prompt+答案数据。",
            )
        technique = technique_label.lower()

        # Registry 开关的兜底初值：GRPO 技术不渲染该区块（grpo_trainer 未实现自动注册），
        # 预览/提交逻辑仍可安全引用这些变量
        register_model = False
        registry_name = ""
        merge_before_register = True

        # 高级参数 toggle 置表单外（与技术单选同理：表单内 toggle 须提交才
        # 生效，无法即时展开专家区块）
        with advanced_column:
            advanced = st.toggle(
                "高级参数",
                value=False,
                help="默认隐藏专家参数（学习率/批大小/LoRA 等），预设值即可开跑；需要精调时展开。",
                key=ADVANCED_TOGGLE_KEY,
            )

        # 高级隐藏时的预设兜底（上面临近的 GRPO 机制同一范式）：config_dict
        # 无条件读这些变量，隐藏的专家参数以预设值流入契约，而不是凭空消失
        validation_split = 0.1
        max_length = 512
        if preflight_handoff is not None:
            max_length = preflight_handoff.max_length
        batch_size = 1
        grad_accum = p_grad_accum
        lora_r = p_r
        lora_alpha = p_r * 2
        lora_dropout = 0.05
        lr_value = float(p_lr)  # 预设值是代码常量，解析不可能失败
        quant_bits = 4 if is_cuda else None  # 平台默认：CUDA 上 4-bit QLoRA

        # 双数据门路牌（R133）：dataset 输入在表单内、且预填演示数据集——手上有
        # 原始表格的用户从这页看不到两扇数据门的存在（00/05 对 07 零提及，审计证
        # 实）。表单内禁普通按钮，路牌置于表单开始前。
        with st.container(horizontal=True, vertical_alignment="center", gap="small"):
            st.caption("数据还没准备好？原始表格用数据向导；业务目标从「目标与数据」页开始。")
            if st.button("🚪 去目标与数据", type="tertiary"):
                st.switch_page("views/07_Data_Intake.py")
        # 底座下拉同样放在表单外（与技术单选、高级开关同理）：表单内的控件要到提交
        # 才生效，「体检」读到的是上一次的底座，换了模型也检查不到新模型。
        c1, c2 = st.columns([3, 1], vertical_alignment="bottom")
        with c1:
            model_options_list = list(MODEL_OPTIONS.keys())
            # 预检用的 tokenizer 是下拉里的可选底座时选中它；本机目录等
            # 选不到的标识不改底座（预检只证明该 tokenizer 本地可载）。
            # 对话页交接带来的底座(被纠正的模型用的那个):下拉里选得到就预先选它
            _corrections_base = (corrections_handoff_state or {}).get("base_model") or ""
            if _corrections_base in model_options_list:
                st.caption(f"底座预先选成 `{_corrections_base}`：和被纠正的那个模型是同一个底座。")
            preflight_base = (
                preflight_handoff.model_name
                if preflight_handoff is not None and preflight_handoff.model_name in MODEL_OPTIONS
                else _corrections_base
                if _corrections_base in model_options_list
                else (p_model if p_model in model_options_list else model_options_list[0])
            )
            model_name = st.selectbox(
                "底座模型",
                model_options_list,
                index=model_options_list.index(preflight_base),
                format_func=lambda x: f"{x} ({MODEL_OPTIONS[x]})",
            )
        with c2:
            if not is_cuda:
                st.badge("全精度", color="blue")
            else:
                st.badge("4-bit QLoRA", color="green")

        with st.form("training_config"):
            st.subheader("模型与数据")
            # key 模式：Data Wizard 交接时可从 session_state 预填（见 05_Data_Wizard 收尾）
            dataset = st.text_input(
                "数据集（在线名称或本地路径）",
                value="yahma/alpaca-cleaned",
                key="dataset_input",
                disabled=DISPLAY_ONLY,
            )
            st.subheader("训练参数")
            sample_col, epoch_col = st.columns(2)
            with sample_col:
                max_samples = st.number_input("最大样本数", 10, 100000, p_samples, 100)
            with epoch_col:
                epochs = st.number_input("轮数", 1, 50, p_epochs)

            if advanced:
                with st.expander("数据与优化参数", expanded=True):
                    data_cols = st.columns(2)
                    with data_cols[0]:
                        validation_split = st.slider("验证集比例", 0.05, 0.3, 0.1, 0.05)
                    with data_cols[1]:
                        max_length = st.number_input(
                            "最大长度",
                            128,
                            8192,
                            max_length,
                            64,
                            key=LENGTH_INPUT_KEY,
                            help="序列长度预算（token）",
                        )
                    optimizer_cols = st.columns(3)
                    with optimizer_cols[0]:
                        lr_tiers = [1e-5, 2e-5, 5e-5, 1e-4, 2e-4, 5e-4, 1e-3]
                        lr_value = st.select_slider(
                            "学习率",
                            options=lr_tiers,
                            value=float(p_lr) if float(p_lr) in lr_tiers else 2e-4,
                            format_func=lambda v: f"{v:.0e}".replace("e-0", "e-"),
                            help="预设与教程常用挡位；不确定就保持默认",
                        )
                    with optimizer_cols[1]:
                        batch_size = st.number_input("批大小", 1, 8, 1)
                    with optimizer_cols[2]:
                        grad_accum = st.number_input("梯度累积", 1, 32, p_grad_accum)
                    st.caption(f"实际批大小：**{batch_size * grad_accum}**")

            if advanced:
                st.subheader("LoRA")
                l1, l2, l3 = st.columns(3)
                with l1:
                    lora_r = st.slider("LoRA 秩（r）", 4, 64, p_r, 4)
                with l2:
                    lora_alpha = st.number_input("LoRA Alpha", value=lora_r * 2)
                with l3:
                    lora_dropout = st.slider("Dropout 比例", 0.0, 0.3, 0.05, 0.01)

            run_name = st.text_input(
                "运行名",
                # 模型名里的 "." 换成 "-"：默认值必须能通过 _validate_run_name
                # （字母数字下划线连字符），否则用户不改任何参数首跑就报错。
                value=f"{model_name.split('/')[-1].lower().replace('.', '-')}-{epochs}ep",
            )

            if advanced and technique != "grpo":
                st.subheader("模型注册表")
                reg1, reg2 = st.columns([1, 2])
                with reg1:
                    register_model = st.checkbox(
                        "训练后自动注册",
                        value=False,
                        help="训练完成 → 合并 LoRA → 注册为 Registry 新版本（Staging）；"
                        "注册失败不影响训练产物",
                    )
                with reg2:
                    registry_name = st.text_input(
                        "Registry 模型名",
                        value=f"{model_name.split('/')[-1]}-QLoRA",
                        help="同名注册追加新版本，之后可在「模型与版本」页用 champion/challenger 别名管理",
                    )
                    merge_before_register = st.checkbox(
                        "注册前合并进底座",
                        value=True,
                        help="注册合并后的完整模型（推荐，可直接部署）；关闭则只注册 adapter",
                    )

            if technique == "dpo":
                st.subheader("DPO")
                d1, d2 = st.columns(2)
                with d1:
                    dpo_beta = st.slider(
                        "Beta（β）",
                        0.01,
                        0.5,
                        0.1,
                        0.01,
                        help="偏好强度——越低越贴近参考模型",
                    )
                with d2:
                    ref_model = st.selectbox(
                        "参考模型",
                        model_options_list,
                        # 默认跟随底座模型：DPO 的参考模型就是训练起点（R306）
                        index=model_options_list.index(preflight_base),
                        format_func=lambda x: f"{x} ({MODEL_OPTIONS[x]})",
                        help="训练期间冻结、用来衡量偏好偏移的模型，应与底座模型相同；"
                        "换成更小的模型并不能降低显存占用，还可能因词表不一致训练失败。",
                    )
            elif technique == "grpo":
                st.subheader("GRPO")
                g1, g2, g3 = st.columns(3)
                with g1:
                    grpo_beta = st.slider(
                        "Beta（β）",
                        0.0,
                        0.2,
                        0.04,
                        0.01,
                        help="KL 惩罚强度（0 = 关闭惩罚）",
                    )
                with g2:
                    num_generations = st.number_input("每提示词生成数", 2, 16, 4)
                    _grpo_batch = batch_size * grad_accum
                    st.caption(
                        f"每个提示词一次生成几份回答来互相比分。"
                        f"实际批大小（批大小 × 梯度累积 = {_grpo_batch}）要能被它整除。"
                    )
                with g3:
                    reward_funcs = st.multiselect(
                        "奖励函数",
                        ["format", "accuracy", "length", "cosine", "llm_judge"],
                        default=["format", "accuracy"],
                        format_func=reward_label,
                        placeholder="至少选一个",
                        help="评判模型答得好不好的标准，可多选；括号里是配置文件中的名字。"
                        "「答案匹配」要数据带 answer 字段，「与参考答案相近」要带 reference 字段；"
                        "缺了的话这一项恒为 0，等于没选。",
                    )
                    judge_model = ""
                    if "llm_judge" in reward_funcs:
                        judge_model = st.text_input(
                            "评判模型（「大模型打分」用）",
                            value="",
                            placeholder="在线名称或本地路径，例如 Qwen/Qwen2.5-0.5B-Instruct",
                            help="「大模型打分」会再加载一个小模型给每次回答打分，"
                            "要额外占一份显存；选小一点的模型即可。不填无法开始训练。",
                        )

            if advanced and is_cuda:
                st.subheader("量化")
                quant_choice = st.radio(
                    "模式",
                    ["全精度（LoRA）", "4-bit QLoRA"],
                    index=1,
                    horizontal=True,
                )
                quant_bits = 4 if quant_choice == "4-bit QLoRA" else None
            elif not is_cuda:
                st.info("全精度 LoRA——4-bit 量化仅在 NVIDIA CUDA 可用", icon="💡")

            submitted = action_submit("🚀 开始训练", type="primary", width="stretch")

    with col_preview:
        st.subheader("配置预览")
        # Technique-specific sections consumed by each script's --config loader.
        # Built conditionally: the other techniques' widgets don't exist.
        if technique == "dpo":
            technique_sections: dict = {
                "dpo": {"beta": dpo_beta, "max_length": max_length},
                "reference": {"name": ref_model},
            }
        elif technique == "grpo":
            technique_sections = {
                "grpo": {"beta": grpo_beta, "num_generations": num_generations},
                "reward": {
                    "reward_funcs": reward_funcs,
                    **({"judge_model": judge_model} if judge_model else {}),
                },
            }
        else:
            technique_sections = {}

        config_dict = {
            "model": {
                "name": model_name,
                "quantization_bits": quant_bits,
                "max_length": max_length,
            },
            "training": {
                "num_epochs": epochs,
                "batch_size": batch_size,
                "gradient_accumulation_steps": grad_accum,
                "learning_rate": lr_value,
                "output_dir": f"./outputs/{run_name}",
            },
            "lora": {"r": lora_r, "lora_alpha": lora_alpha, "lora_dropout": lora_dropout},
            "data": {
                "dataset_name": dataset,
                "max_samples": max_samples,
                "validation_split": validation_split,
            },
            "logging": (
                {
                    "use_mlflow": True,
                    "use_tensorboard": False,
                    "register_model": True,
                    "registry_model_name": registry_name.strip(),
                    "merge_before_register": merge_before_register,
                }
                if register_model
                else {"use_mlflow": True, "use_tensorboard": False}
            ),
            **technique_sections,
        }
        with st.container(border=True):
            st.caption("底座模型")
            st.write(model_name)
            st.caption("训练方式与资源")
            st.write(
                f"{technique.upper()} · {'4-bit QLoRA' if quant_bits == 4 else 'LoRA'} · {platform_choice}"
            )
            st.caption("数据与训练预算")
            from src.data.preflight import small_sample_note

            dry_run = small_sample_note(None, limit=max_samples) is not None
            st.write(
                f"最多 {max_samples:,} 条 · {epochs} 轮 · 长度 {max_length} tokens"
                + (" · 样本较少，只够试跑流程" if dry_run else "")
            )
            applied = st.session_state.pop("_length_applied", None)
            if applied:
                st.success(
                    f"已把最大长度调到 {applied} tokens（在「高级参数」里可以再改），提交时生效。"
                )
            st.caption("优化参数")
            st.write(
                f"学习率 {lr_value:.0e} · LoRA r={lora_r} · 实际批大小 {batch_size * grad_accum}"
            )
        with st.expander("完整配置（YAML）"):
            st.code(yaml.dump(config_dict, default_flow_style=False), language="yaml")
        if not advanced:
            st.caption("高级参数未展开：使用预设默认值（展开「高级参数」可调整）。")

        # VRAM estimate — table-driven from MODEL_OPTIONS (whose values are
        # 4-bit estimates); full-precision scales weights by ~1/0.35 (bf16 vs NF4).
        vram_match = re.search(r"([\d.]+)\s*GB", MODEL_OPTIONS.get(model_name, ""))
        vram_gb = float(vram_match.group(1)) if vram_match else 2.3
        if quant_bits != 4:
            vram_gb /= 0.35
        st.caption(f"显存估算：**~{vram_gb:.1f} GB**")

    # ── 数据集体检与预览（LLaMA-Board「Preview dataset」式，提交前可主动查看）────
    with st.expander("🔍 数据集体检与预览", expanded=False):
        st.caption(
            "不用先提交：填路径点「体检」，看格式识别、样本条数与前 3 条样本。"
            "提交时仍会强制预检（坏路径/坏格式照样拦下）。"
        )
        pv1, pv2 = st.columns([3, 1])
        with pv1:
            pv_dataset = st.text_input(
                "数据集路径（本地 .json/.jsonl）",
                value=st.session_state.get("dataset_input", ""),
                key="preflight_dataset_input",
                placeholder="outputs/wizard/demo_drugs/train.json",
                disabled=DISPLAY_ONLY,
            )
        with pv2:
            st.markdown("<div style='padding-top:1.55rem'></div>", unsafe_allow_html=True)
            pv_check = action_button("🔍 体检", width="stretch")
        if pv_check:
            from src.data.preflight import (
                DatasetInspection,
                check_dataset_for_sft,
                check_dataset_for_technique,
                inspect_dataset_file,
                load_preview_records,
                looks_like_local_path,
            )

            def _reward_fields() -> tuple[str, ...]:
                return tuple(
                    f
                    for r, f in _GRPO_REWARD_FIELDS.items()
                    if technique == "grpo" and r in reward_funcs
                )

            def _check(path: str) -> tuple[list[str], DatasetInspection | None]:
                # 与提交时的强制预检同一套规则（SFT / DPO / GRPO 各看各的字段）
                if technique in ("dpo", "grpo"):
                    fields = _reward_fields()
                    if not looks_like_local_path(path):
                        return check_dataset_for_technique(
                            path, technique, extra_fields=fields
                        ), None
                    return check_dataset_for_technique(
                        path, technique, extra_fields=fields
                    ), inspect_dataset_file(Path(path))
                return check_dataset_for_sft(path)

            pv_path = pv_dataset.strip()
            if not pv_path:
                st.warning("先填一个数据集路径（或直接提交，提交时也会强制预检）。")
            else:
                with st.spinner("正在体检数据集格式与样本…"):
                    pv_errors, pv_insp = _check(pv_path)
                if pv_insp is None and Path(pv_path).expanduser().exists():
                    st.warning(
                        f"`{pv_path}` 是本地已有的文件或文件夹，但没有 .json/.jsonl 后缀，这里体检不了。"
                        f"训练时会照常尝试读取；想先在这里检查格式，请指向导出的 .json / .jsonl 文件。"
                    )
                elif pv_insp is None:
                    st.info(
                        f"`{pv_path}` 按在线数据集名处理（无 .json/.jsonl 后缀），"
                        f"本地不做检查，由训练时的加载器解析。"
                    )
                else:
                    for msg in pv_errors:
                        st.error(msg)
                    if not pv_errors:
                        if technique in ("dpo", "grpo"):
                            st.success(
                                f"体检通过：{pv_insp.n_records} 条样本"
                                f"（{technique.upper()} 所需字段齐全，可直接训练）。"
                            )
                        else:
                            st.success(
                                f"体检通过：**{pv_insp.fmt}** 格式，{pv_insp.n_records} 条样本"
                                f"（SFT 可直接训练）。"
                            )
                        _note_small_dataset(
                            pv_insp.n_records, limit=max_samples, already_noted=dry_run
                        )
                        if (technique == "sft" and pv_insp.fmt == "alpaca") or technique == "dpo":
                            _check_lengths(
                                pv_path, model_name, max_length, technique, allow_download=True
                            )
                        with st.spinner("正在读取样本预览…"):
                            pv_records, pv_err = load_preview_records(Path(pv_path), limit=3)
                        if pv_err:
                            st.error(f"预览读取失败：{pv_err}")
                        else:
                            for i, rec in enumerate(pv_records, 1):
                                with st.expander(f"样本 {i} / {min(3, pv_insp.n_records)}"):
                                    if "messages" in rec:
                                        _ROLE_ICON = {
                                            "system": "🧭 system",
                                            "user": "👤 user",
                                            "assistant": "🤖 assistant",
                                        }
                                        for msg in rec["messages"]:
                                            label = _ROLE_ICON.get(msg["role"], msg["role"])
                                            st.markdown(f"**{label}**")
                                            st.code(str(msg["content"]), language=None)
                                    else:
                                        st.markdown(
                                            f"**instruction**\n\n{rec.get('instruction', '')}"
                                        )
                                        st.markdown(
                                            f"**input**\n\n```\n{rec.get('input', '')}\n```"
                                        )
                                        st.markdown(
                                            f"**output**\n\n```\n{rec.get('output', '')}\n```"
                                        )
        # 上一次体检没查成长度、且可以下载分词器时，把「下载」按钮留在页面上
        offer = st.session_state.get("_length_offer")
        if offer and not pv_check and offer[0] == pv_dataset.strip():
            # 按表单现在的底座和最大长度查：体检之后换了底座，旧底座的「下载」按钮就不该留着
            _check_lengths(
                pv_dataset.strip(), model_name, max_length, offer[3], allow_download=True
            )

    if submitted:
        try:
            error = _validate_run_name(run_name)
            if not error and technique == "grpo" and not reward_funcs:
                error = "GRPO 至少需要一个奖励函数。"
            if not error and technique == "grpo" and (batch_size * grad_accum) % num_generations:
                error = (
                    f"「每提示词生成数」（{num_generations}）要能整除实际批大小"
                    f"（批大小 × 梯度累积 = {batch_size * grad_accum}）。"
                    f"把生成数改成 {batch_size * grad_accum} 的约数，或调整批大小 / 梯度累积。"
                )
            if not error and technique == "grpo" and "llm_judge" in reward_funcs:
                judge_model = judge_model.strip()
                if not judge_model:
                    error = (
                        "奖励里选了「大模型打分」，但没有填评判模型。"
                        "在奖励函数下方填一个在线名称或本地路径，或者取消勾选「大模型打分」。"
                    )
            if not error and register_model and not registry_name.strip():
                error = "Registry 模型名不能为空（或取消勾选自动注册）。"
            if not error and technique == "dpo" and ref_model != model_name:
                # R307：参考模型应与底座相同（R306）。表单内改了底座，参考模型不会跟着变，
                # 所以在启动前核对；确实要用不同参考模型的，勾选确认框后再点一次。
                confirmed = st.session_state.get("dpo_ref_confirmed")
                if confirmed != (model_name, ref_model):
                    st.session_state["dpo_ref_pending"] = (model_name, ref_model)
                    error = (
                        f"参考模型（{ref_model}）与底座模型（{model_name}）不同。"
                        "DPO 的参考模型应与底座相同，不同的话可能在加载时报错。"
                        "要改成相同：在「参考模型」里选回底座模型。"
                        "确实要用不同的参考模型：勾选下方的确认框，再点一次「开始训练」。"
                    )
            if error:
                st.error(error)
                st.caption(_RESUBMIT_HINT)
                raise _SubmitBlocked()

            # 数据集预检（SFT）：本地文件在启动前体检——坏路径/坏格式在这里拦下，
            # 而不是让训练子进程下完模型后死在数据加载。HF 数据集名不做本地检查。
            # DPO/GRPO 的数据契约不同（prompt/chosen/rejected 等），不做误导性校验。
            ds_insp: DatasetInspection | None = None  # 本地 SFT 文件才有；其余保持 None
            if technique in ("dpo", "grpo"):
                from src.data.preflight import check_dataset_for_technique

                reward_fields = tuple(
                    f
                    for r, f in _GRPO_REWARD_FIELDS.items()
                    if technique == "grpo" and r in reward_funcs
                )
                contract_errors = check_dataset_for_technique(
                    dataset, technique, extra_fields=reward_fields
                )
                for msg in contract_errors:
                    st.error(msg)
                if contract_errors:
                    st.caption(_RESUBMIT_HINT)
                    raise _SubmitBlocked()

            if technique == "sft":
                from src.data.preflight import check_dataset_for_sft

                with st.spinner("正在体检数据集格式与样本…"):
                    ds_errors, ds_insp = check_dataset_for_sft(dataset)
                if ds_errors:
                    for msg in ds_errors:
                        st.error(msg)
                    st.caption(_RESUBMIT_HINT)
                    raise _SubmitBlocked()
                if ds_insp is not None:
                    st.toast(f"数据集体检通过：{ds_insp.fmt} 格式，{ds_insp.n_records} 条样本")

            # 三种技术通用：这次实际用到多少条样本，很少的话说明一句（不拦）
            _note_small_dataset(
                ds_insp.n_records if ds_insp is not None else None,
                limit=max_samples,
                already_noted=dry_run,
            )
            # 没展开体检框就直接提交的人，也要看到「有样本会被截掉结尾」（不拦）
            from src.data.preflight import looks_like_local_path

            if (technique == "sft" and ds_insp is not None and ds_insp.fmt == "alpaca") or (
                technique == "dpo" and looks_like_local_path(dataset)
            ):
                _check_lengths(dataset, model_name, max_length, technique)

            CONFIGS_DIR.mkdir(parents=True, exist_ok=True)
            config_path = CONFIGS_DIR / f"{run_name}.yaml"
            with open(config_path, "w") as f:
                yaml.dump(config_dict, f, default_flow_style=False)

            from src.tracking.runner import TrainingRunner

            runner = TrainingRunner(project_root=str(PROJECT_ROOT))
            try:
                rid = runner.launch_training(
                    technique=technique,
                    config_dict=config_dict,
                    run_name=run_name,
                )
                st.success(f"训练已启动：`{rid}`")
                st.session_state.pop("dpo_ref_confirmed", None)
                st.session_state.pop("dpo_ref_pending", None)
                st.info("切换到**训练动态**标签页查看进度。")
            except Exception as e:
                st.error(f"启动失败：{e}")
                st.caption(_RESUBMIT_HINT)
        except _SubmitBlocked:
            # 只拦下这一次启动。不能用 st.stop()——那会把后面「训练动态」标签页
            # 的内容一并截掉,用户切过去看到的是一片空白(R273)。
            pass
    # 确认框只在这组「底座 / 参考模型」仍待确认时出现；改回相同或换到别的技术就消失。
    _ref_pending = st.session_state.get("dpo_ref_pending")
    if (
        _ref_pending is not None
        and technique == "dpo"
        and _ref_pending
        == (
            model_name,
            ref_model,
        )
    ):
        _pending_base, _pending_ref = _ref_pending
        if st.checkbox(
            "我确认使用与底座不同的参考模型",
            value=st.session_state.get("dpo_ref_confirmed") == _ref_pending,
            key="dpo_ref_confirm_box",
            on_change=_remember_reference_confirmation,
        ):
            st.caption(
                f"已确认：底座 {_pending_base}，参考模型 {_pending_ref}。再点一次「开始训练」。"
            )


# ── Activity Tab ────────────────────────────────────────────────


def _render_activity() -> None:
    """Activity 全量渲染体(R104 自动刷新的 fragment 边界):边界必须包含
    runner 构造与 run 列表读取——每 tick 重读 .run_meta.json,新启动/新删除
    的 run 在 fragment 节拍内也可见;页面容器(container/columns)在函数体内
    创建(fragment 体内建的容器才随节拍更新)。"""
    from src.tracking.runner import TrainingRunner

    runner = TrainingRunner(project_root=str(PROJECT_ROOT))
    all_runs = runner.list_all_runs()
    # 小字里的运行 ID 用够区分的短前缀(与任务总览页同一约定,R274);完整的在弹层里
    _short_ids = distinct_run_id_prefixes(set(all_runs), min_prefix=TRAINING_MIN_PREFIX)

    # Header with refresh
    h1, h2 = st.columns([4, 1])
    with h1:
        st.subheader("训练动态")
    with h2:
        if st.button("🔄 刷新", width="stretch"):
            st.rerun()

    # 运行状态枚举 → 中文显示(与 01 页 _STATUS_ZH 对齐;状态值本身不动;
    # unknown 也不裸显枚举——r106-reviewer nit-1:旧 .title() 显 "Unknown")
    _run_status_zh = {
        "running": "运行中",
        "finished": "已完成",
        "failed": "失败",
        "unknown": "未知",
    }

    if not all_runs:
        st.info("暂无训练运行记录。可在「配置」标签页发起第一次训练。")
    else:
        _unknown_explained = False  # 「未知」的完整说明只在第一张这样的卡片上说一次
        for run_id in reversed(all_runs[-10:]):
            info = runner.get_run_info(run_id)
            status = runner.get_status(run_id)

            with st.container(border=True):
                c1, c2, c3, c4 = st.columns([3, 1, 1, 1])
                with c1:
                    # 标题说「哪个底座、哪份数据」（MLflow 运行表 / W&B 显示名的做法）；
                    # run id 降为小字——下一步与 Chat 的指引仍按它指路。
                    heading = describe_run(info, PROJECT_ROOT) if info else None
                    st.markdown(f"**{heading.title if heading and heading.title else run_id}**")
                    if info:
                        _details = []
                        if heading and heading.caption:
                            _details.append(heading.caption)
                        if heading and heading.started:
                            _details.append(f"开始 {heading.started.strftime('%m-%d %H:%M')}")
                        if status == "running":  # 进程还在时 PID 才有用;结束后只是个失效的号
                            _details.append(f"PID：{info.get('pid', '?')}")
                        _details.append(f"运行 ID：{_short_ids.get(run_id, run_id)}")
                        st.caption(" | ".join(_details))
                        with st.popover("完整运行 ID"):
                            st.code(run_id)
                with c2:
                    status_color = {"running": "🟢", "finished": "✅", "failed": "🔴"}.get(
                        status, "⚪"
                    )
                    st.metric("状态", f"{status_color} {_run_status_zh.get(status, status)}")
                    if status == "unknown":
                        # 进程已不在、也没有结束记录（R272）：多半是中途被打断。
                        # 不替用户断定原因,只说明看到了什么、还剩什么。
                        if _unknown_explained:
                            st.caption("同样没有结束记录，多半也是被中断。日志可查。")
                        else:
                            st.caption(
                                "进程已不在，也没有留下结束记录——训练多半是被中断的"
                                "（关闭应用、重启电脑或手动结束）。日志仍可查看。"
                            )
                        _unknown_explained = True
                with c3:
                    # 停止只面向运行中的 run(r106-reviewer should-fix-1):
                    # stop_training 对已结束进程是静默 no-op,无条件渲染面板
                    # 会让 caption 对已完成/失败的 run 说谎。恢复 HEAD 原有门。
                    if status == "running":
                        with st.popover("⏹ 停止", key=f"stop_{run_id}", use_container_width=True):
                            # 停止=杀掉在途进程,高代价误触面——popover 二次确认;
                            # 文案按行类型分支(R114 obs-6):eval 行无 checkpoint
                            # (R120: entity_eval 通用评测行同属 eval 文案分支)
                            if info.get("technique") == "medical_eval" or (
                                info.get("technique") == "entity_eval"
                            ):
                                st.caption("将终止该运行的评测进程；已写入的日志保留。")
                            else:
                                st.caption(
                                    "将终止该运行的训练进程；已保存的 checkpoint 与日志保留。"
                                )
                            if action_button(
                                "确认停止", key=f"stop_confirm_{run_id}", type="primary"
                            ):
                                runner.stop_training(run_id)
                                st.rerun()
                with c4, st.popover("🗑 删除", key=f"del_{run_id}", use_container_width=True):
                    st.caption("移除本地运行记录；config、日志与 MLflow 数据保留。")
                    if action_button("确认删除", key=f"del_confirm_{run_id}", type="primary"):
                        with suppress(KeyError):
                            runner.delete_run(run_id)  # already gone → nothing left to do
                        st.rerun()

                # Live metric chart from MLflow (cached 30s — see ui/queries.py)
                try:
                    from ui.queries import (
                        fetch_metric_history_by_name,
                        fetch_metric_names_by_name,
                    )

                    metric_names = fetch_metric_names_by_name(MLFLOW_TRACKING_URI, run_id)
                    if metric_names:
                        default_idx = metric_names.index("loss") if "loss" in metric_names else 0
                        chosen = st.selectbox(
                            "metric",
                            metric_names,
                            index=default_idx,
                            key=f"metric_{run_id}",
                            label_visibility="collapsed",
                        )
                        history = fetch_metric_history_by_name(MLFLOW_TRACKING_URI, run_id, chosen)
                        if len(history) > 1:
                            fig = make_metric_timeseries({run_id: history}, chosen)
                            st.plotly_chart(fig, width="stretch", height=200)
                except Exception as exc:
                    # Chart fetch is best-effort — a stale run must not break
                    # the dashboard, but keep the failure visible at debug.
                    logger.debug("metric chart fetch failed for %s: %s", run_id, exc)

                logs = runner.read_recent_logs(run_id, tail=15)
                if logs:
                    with st.expander("最近日志"):
                        st.code(logs, language="log")

                # 失败 run 的非专家急救包（R124）：红徽章之后不能是死胡同。
                # 签名命中 → 就地给「疑似原因 → 对策」；未命中 → 通用三步
                # （看日志尾 → 对照清单 → 配置页重试）。评测行（R113/R120
                # 技术值）的失败重试点回下一步面板，不指配置页。
                if status == "failed":
                    hits = _diagnose_failure(logs)
                    with st.expander("🩹 失败诊断与重试"):
                        if hits:
                            st.markdown("**从最近日志匹配到可能原因：**")
                            for diag, fix in hits:
                                st.markdown(f"- 🔴 **{diag}** → {fix}")
                        else:
                            st.markdown(
                                "**未匹配到已知签名**——先展开「最近日志」看最后几行，"
                                "多数失败原因在最后一条 traceback 里。常见对照："
                            )
                            for _, diag, fix in _FAILURE_TRIAGE:
                                st.markdown(f"- **{diag}**：{fix}")
                        if info and info.get("technique") in ("medical_eval", "entity_eval"):
                            st.markdown(
                                "检查 --test-file 路径后，到已完成训练的「🧭 下一步」重新发起评测；"
                                "本条记录可 🗑 删除，日志保留可查。"
                            )
                        else:
                            st.markdown(
                                "改完参数回到「配置」标签页即可重新启动；本条运行记录可 🗑 删除，"
                                "config 与日志保留可查。"
                            )

                # 训练完成后的下一步引导（LlamaBoard Chat/Evaluate/Export 式收尾）。
                # medical_eval 行除外（R113）：评测行没有「训练下一步」可言，
                # 渲染面板会出现 eval-of-eval 嵌套按钮（R120：entity_eval 同门）
                if (
                    status == "finished"
                    and info
                    and info.get("technique") != "medical_eval"
                    and info.get("technique") != "entity_eval"
                ):
                    _render_next_steps(run_id, info)


with tab_activity:
    # 条件应用(R104):仅当存在活跃训练时挂 30s 节拍(与 ui/queries.py 的
    # 30s TTL 缓存对齐,更短只会放大 TTL 过期时的整段重查卡顿);run_every
    # 无数据驱动的停止条件,活跃与否只能在全量重跑时探测。Stop/Delete/刷新
    # 保持全应用 st.rerun() 不变(scope="fragment" 会让它们只重跑局部)。
    if DISPLAY_ONLY:
        display_navigation(
            "此环境不运行训练进程。可查看样例任务的数据核验，或浏览已收录的历史实验与曲线。"
        )
    else:
        from src.tracking.runner import TrainingRunner

        _probe = TrainingRunner(project_root=str(PROJECT_ROOT))
        if _probe.list_active():
            st.fragment(run_every="30s")(_render_activity)()
        else:
            _render_activity()
