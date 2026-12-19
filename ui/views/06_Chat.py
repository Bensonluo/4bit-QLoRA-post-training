"""Chat — 与训练产物对话（LlamaBoard Chat 式收尾）。"""

from __future__ import annotations

import sys
import time
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))

import streamlit as st

from src.data.sft_protocol import ANSWER_PROTOCOL, LEGACY_PROTOCOL, render_alpaca_instruction_prompt
from src.inference.chat_engine import stream_reply
from src.inference.discovery import ChatModelOption, discover_chat_models
from src.inference.prompt_suggestions import Suggestion
from ui.components.shell import display_navigation
from ui.config import PROJECT_ROOT
from ui.runtime import DISPLAY_ONLY, action_button, action_chat_input

st.set_page_config(page_title="模型试用", page_icon="💬", layout="wide")

st.title("模型试用")
if DISPLAY_ONLY:
    st.caption("本地工作台支持选择 LoRA 或合并模型，配置提示词与采样参数，流式查看模型回答。")
    display_navigation(
        "此展示环境未加载模型权重。可浏览示例任务的输入与监督答案，或查看历史实验记录。"
    )
    st.stop()
st.caption(
    "选一个训练产物（adapter / 已合并模型）或任意底座，加载后直接对话——"
    "训练完的模型不该只躺在 outputs/ 里。"
)

CUSTOM = "⌨️ 自定义（HF 名 / 本地底座路径）"


@st.cache_data(ttl=300, show_spinner=False)
def _protocol_cached(model_path: Path, project_root: Path) -> str | None:
    from src.inference.prompt_suggestions import training_protocol_for

    return training_protocol_for(model_path, project_root)


@st.cache_data(ttl=300, show_spinner=False)
def _expected_cached(model_path: Path, project_root: Path) -> tuple[list[str], str, str]:
    from src.inference.prompt_suggestions import expected_rows

    return expected_rows(model_path, project_root)


def _trials_cached(project_root: Path) -> tuple:
    """以前跑过的批次。只有最多 10 个小 CSV,不缓存——存/删之后列表必须立刻跟上。"""
    from src.inference.chat_engine import list_saved_trials

    return tuple(list_saved_trials(project_root, limit=10))


@st.cache_data(ttl=300, show_spinner=False)
def _suggest_cached(model_path: Path, project_root: Path) -> tuple[list[Suggestion], str]:
    from src.inference.prompt_suggestions import suggest_prompts

    return suggest_prompts(model_path, project_root)


@st.cache_resource(show_spinner="加载模型中（首次可能要下轈权重）…")
def _cached_load(base: str, adapter: str | None) -> tuple[Any, Any]:
    from src.inference.chat_engine import load_chat_model

    return load_chat_model(base, adapter)


# ── 侧栏：选模型 + 生成参数 ────────────────────────────────────

options = discover_chat_models(PROJECT_ROOT)
labels = [o.label for o in options] + [CUSTOM]

# 训练页「下一步」按钮带来的路径:按路径预选;对不上(产物已删/不在前 30 项)静默回落默认
_request = st.session_state.pop("chat_request", None)
_wanted = next((i for i, o in enumerate(options) if _request and str(o.path) == _request), None)

with st.sidebar:
    choice = st.selectbox(
        "模型",
        labels,
        index=_wanted if _wanted is not None else (0 if options else len(labels) - 1),
        help="列表来自本机 outputs/ 扫描：🔧 = LoRA adapter（自动读底座名），📦 = 已合并模型",
    )
    opt: ChatModelOption | None = (
        options[labels.index(choice)] if choice != CUSTOM and choice in labels[:-1] else None
    )

    base_model = ""
    adapter_path: str | None = None
    if opt is None:
        base_model = st.text_input(
            "底座模型（HF 名或本地路径）", value="Qwen/Qwen2.5-0.5B-Instruct", disabled=DISPLAY_ONLY
        )
        adapter_path = (
            st.text_input("LoRA adapter 路径（可选）", value="", disabled=DISPLAY_ONLY).strip()
            or None
        )
    else:
        st.caption(f"路径：`{opt.path}`")
        if opt.kind == "adapter":
            override = st.text_input(
                "底座覆盖（可选）",
                value="",
                help="默认从 adapter_config.json 读取；底座在本地其他位置时填这里",
                disabled=DISPLAY_ONLY,
            )
            base_model = override.strip() or (opt.base_model or "")
            adapter_path = str(opt.path)
        else:  # merged：自带全部权重
            base_model = str(opt.path)

    system_prompt = st.text_area(
        "任务说明（System prompt）",
        value="",
        help="写给模型的前置要求，每次对话都会带上；留空 = 不加。"
        "例：名称归一化任务（如供应商名归一化）把「只输出标准名」这类要求写在这里",
    )
    p1, p2 = st.columns(2)
    with p1:
        max_new_tokens = st.slider("最大生成 token 数", 16, 1024, 256, 16)
    with p2:
        temperature = st.slider("采样温度", 0.0, 1.5, 0.7, 0.05)
    # 加载后才知道模型按哪种格式训练;占位避免首屏报错
    _single_turn = st.session_state.get("chat_single_turn", False)
    thinking = st.checkbox(
        "思考模式（Qwen3）",
        value=False,
        help="开启后允许模型先推理再作答"
        if not _single_turn
        else "这个模型按单轮指令格式训练，没有思考模式。",
        disabled=_single_turn,
    )

    # 从训练页「去模型试用」进来的:模型已预选,直接加载,不用再点一次按钮
    # 交接进来且已加载的就是它 → 不重置正在进行的对话;换了别的模型 → 加载后告知换过
    _previous = (st.session_state.get("chat_base"), st.session_state.get("chat_adapter"))
    _target = (base_model.strip(), adapter_path)
    _clicked = action_button("⚡ 加载模型", type="primary", use_container_width=True)
    _wants_load = _clicked or (
        _wanted is not None and bool(base_model.strip()) and _previous != _target
    )
    if _wants_load:
        if not base_model.strip():
            st.error(
                "底座模型为空：adapter 的 adapter_config.json 里没有底座名，请在「底座覆盖」里补一个。"
            )
        else:
            try:
                _cached_load(*_target)
                st.session_state["chat_base"] = _target[0]
                st.session_state["chat_adapter"] = _target[1]
                st.session_state["chat_messages"] = []
                st.session_state.pop("chat_batch_results", None)
                st.session_state.pop("chat_batch_meta", None)
                st.session_state.pop("chat_batch_saved", None)
                st.session_state["chat_switched_from"] = (
                    " + ".join(str(x) for x in _previous if x) or None
                )
                st.rerun()
            except Exception as exc:
                st.error(f"加载失败：{exc or exc!r}")  # 空消息异常也要给出类型


def _graded_rows(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """给每行加「期望答案」「对得上吗」两列;只有比对得上的行参与判定。"""
    return [
        {
            **row,
            "期望答案": row["_expected"],
            "对得上吗": (
                "（没写期望）"
                if row["_expected"] is None
                else "✅ 一致"
                if row["模型输出"].strip() == row["_expected"]
                else "⚠️ 包含期望答案，但不完全一致"
                if row["_expected"] in row["模型输出"]
                else "❌ 不一致"
            ),
        }
        for row in rows
    ]


def _grade_summary(rows: list[dict[str, Any]]) -> str:
    """「与期望答案完全一致：a / b」;一行期望都没写时为空。"""
    graded = [row for row in rows if row["_expected"] is not None]
    if not graded:
        return ""
    same = sum(1 for row in graded if row["对得上吗"] == "✅ 一致")
    partial = sum(1 for row in graded if row["对得上吗"].startswith("⚠️"))
    note = f"；另有 {partial} 条的输出里带着期望答案，但不完全一致" if partial else ""
    return f"；与期望答案完全一致：{same} / {len(graded)}" + note


def _trial_label(stamp: str) -> str:
    """``20261219-014000`` → ``2026-12-19 01:40``;认不出时原样返回。"""
    if len(stamp) == 15 and stamp[8] == "-" and stamp[:8].isdigit() and stamp[9:].isdigit():
        return f"{stamp[:4]}-{stamp[4:6]}-{stamp[6:8]} {stamp[9:11]}:{stamp[11:13]}"
    return stamp


def _trial_conditions(meta: dict[str, str]) -> str:
    """一份批次的生成条件,写成一句话;空的不提。"""
    parts = [
        f"{label} `{value}`" for label, value in meta.items() if value and label != "共用任务说明"
    ]
    return "，".join(parts) if parts else "没有记录生成条件"


def _table_rows(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    return [{k: v for k, v in row.items() if not k.startswith("_")} for row in rows]


# ── 主区：会话 ─────────────────────────────────────────────────

loaded_base = st.session_state.get("chat_base")
loaded_adapter = st.session_state.get("chat_adapter")

title_col, clear_col = st.columns([4, 1])
with clear_col:
    if st.button(
        "🧹 清空对话", width="stretch", disabled=not st.session_state.get("chat_messages")
    ):
        st.session_state["chat_messages"] = []
        st.session_state.pop("chat_batch_results", None)
        st.session_state.pop("chat_batch_meta", None)
        st.session_state.pop("chat_batch_saved", None)
        st.rerun()

if not loaded_base:
    # options 由页首 discover_chat_models(PROJECT_ROOT) 算出：空态时选择器只有「自定义」，不能再说
    # 「在左侧选择模型」——指向没有模型的列表。改指 00 页训练，并如实
    # 披露自定义底座逃生门（专家路径不封死，侧栏控件本就先于 st.stop 渲染）
    if not options:
        st.info(
            "本机还没有可对话的训练产物（🔧 LoRA adapter 或 📦 已合并模型）——"
            "先训练一个模型，回来这里就能和它对话。急着体验的话，"
            "也可以在左侧「⌨️ 自定义」填底座名（如 Qwen/Qwen2.5-0.5B-Instruct）直接聊。"
        )
        if st.button("🏋️ 去训练一个模型", type="primary"):
            st.switch_page("views/00_Training_Lab.py")
    else:
        st.info("在左侧选择模型并点 **⚡ 加载模型**，然后开始对话。")
    st.stop()

where = f"`{loaded_base}`" + (f" + adapter `{loaded_adapter}`" if loaded_adapter else "")
unload_col, _ = st.columns([1, 3])
with unload_col:
    if action_button("⬅️ 换模型 / 卸载"):
        st.session_state.pop("chat_base", None)
        st.session_state.pop("chat_adapter", None)
        st.session_state["chat_messages"] = []
        st.session_state.pop("chat_batch_results", None)
        st.session_state.pop("chat_batch_meta", None)
        st.session_state.pop("chat_batch_saved", None)
        st.cache_resource.clear()
        st.rerun()
st.caption(f"已加载：{where}")
_protocol = _protocol_cached(Path(loaded_adapter or loaded_base), PROJECT_ROOT)
_single_turn = _protocol in (LEGACY_PROTOCOL, ANSWER_PROTOCOL)
st.session_state["chat_single_turn"] = _single_turn
if _single_turn:
    st.caption(
        "这个模型按「指令 → 答案」的单轮格式训练，这里发的格式与训练时逐字一致："
        "每条消息独立作答，不带前文。"
    )
_switched_from = st.session_state.pop("chat_switched_from", None)
if _switched_from:
    st.info(f"已换过模型：从 `{_switched_from}` 换到现在这个，之前的对话已清空。")

model, tokenizer = _cached_load(loaded_base, loaded_adapter)

if "chat_messages" not in st.session_state:
    st.session_state["chat_messages"] = []
    st.session_state.pop("chat_batch_results", None)
    st.session_state.pop("chat_batch_meta", None)
    st.session_state.pop("chat_batch_saved", None)

for msg in st.session_state["chat_messages"]:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])
        if msg.get("elapsed"):
            st.caption(f"{msg['elapsed']:.1f}s")

if _single_turn:
    # 批量试用:单轮模型每条独立作答,适合一次试多条、并排看结果
    from src.inference.chat_engine import BATCH_TRIAL_CAP, parse_batch_lines, split_expected

    with st.expander("📋 批量试用（一次试多条）"):
        st.caption(
            f"每行写一条输入，最多 {BATCH_TRIAL_CAP} 条，点按钮一次跑完。"
            "知道正确答案的，在输入后面加一个竖线再写上（`输入 | 期望答案`），"
            "会自动判对错并给出合计。"
            "训练集里的题目答得好是应该的；想看真实水平，写几条训练集里没有的。"
        )
        _prefill, _prefill_source, _prefill_shared = _expected_cached(
            Path(loaded_adapter or loaded_base), PROJECT_ROOT
        )
        _prefill_n = len(_prefill)
        if _prefill:
            st.caption(
                f"不想自己写？点下面把训练集 `{_prefill_source}` 里的 {_prefill_n} 道题连答案一起填进来。"
                "这些题模型训练时见过，答对是应该的，主要用来看格式对不对。"
            )
            _fill, _clear = st.columns(2)
            if _fill.button(f"📥 填入 {_prefill_n} 道题（带答案）", width="stretch"):
                st.session_state["chat_batch_text"] = "\n".join(_prefill)
                st.rerun()
            if _clear.button("🧽 清空输入框", width="stretch"):
                st.session_state["chat_batch_text"] = ""
                st.rerun()
        _batch_shared = st.text_input(
            "共用任务说明（每条题目前面都带的那段，可改可清空）",
            key="chat_batch_shared",
            value=_prefill_shared,
            help="填了它，每行就只写小输入，发送时自动拼成训练时的「说明 + 空行 + 输入」；"
            "留空则每行就是完整题目。",
        )
        _batch_text = st.text_area("要试的输入（每行一条）", height=110, key="chat_batch_text")
        if st.button("▶️ 批量试一遍", width="stretch"):
            _lines = parse_batch_lines(_batch_text)
            if not _lines:
                st.warning("先写至少一条输入。")
            else:
                _rows = []
                _progress = st.progress(0.0, text="正在逐条生成…")
                for _i, _line in enumerate(_lines, 1):
                    _progress.progress(
                        (_i - 1) / len(_lines), text=f"正在生成第 {_i} / {len(_lines)} 条…"
                    )
                    _ask, _expected = split_expected(_line)
                    _row = (
                        {"instruction": _batch_shared.strip(), "input": _ask}
                        if _batch_shared.strip()
                        else {"instruction": _ask}
                    )
                    _rendered = render_alpaca_instruction_prompt({**_row, "output": ""})
                    if system_prompt.strip():
                        _rendered = f"{system_prompt.strip()}\n\n{_rendered}"
                    try:
                        _output = "".join(
                            stream_reply(
                                model,
                                tokenizer,
                                [],
                                max_new_tokens=max_new_tokens,
                                temperature=temperature,
                                enable_thinking=False,
                                prompt_text=_rendered,
                            )
                        )
                    except Exception as exc:
                        _output = f"（失败：{exc or exc!r}）"
                    _rows.append({"输入": _ask, "模型输出": _output, "_expected": _expected})
                _rows = _graded_rows(_rows)
                st.session_state["chat_batch_results"] = _rows
                st.session_state["chat_batch_meta"] = {
                    "模型": loaded_adapter or loaded_base,
                    "共用任务说明": _batch_shared.strip(),
                    "任务说明（System prompt）": system_prompt.strip(),
                    "生成长度": max_new_tokens,
                    "温度": temperature,
                }
                # 自动存一份到 outputs/trials/:刷新页面后表会消失,文件还在
                from src.inference.chat_engine import rows_to_csv, save_batch_csv

                try:
                    st.session_state["chat_batch_saved"] = str(
                        save_batch_csv(
                            PROJECT_ROOT,
                            rows_to_csv(_rows, st.session_state["chat_batch_meta"]),
                        )
                    )
                except OSError as exc:
                    st.session_state["chat_batch_saved"] = None
                    st.warning(f"这批结果没能存到 outputs/trials/：{exc}。请用下面的下载按钮留档。")
                _progress.progress(1.0, text="完成")
        _batch_results = st.session_state.get("chat_batch_results")
        if _batch_results:
            st.caption(
                f"最近一次批量试用的结果（{len(_batch_results)} 条）"
                + _grade_summary(_batch_results)
            )
            st.table(_table_rows(_batch_results))
            _saved = st.session_state.get("chat_batch_saved")
            if _saved:
                st.caption(f"已存到 `{_saved}`（刷新页面后可去那里找）。")
            _save, _wipe = st.columns(2)
            from src.inference.chat_engine import rows_to_csv

            _save.download_button(
                "⬇️ 下载这批结果（CSV）",
                rows_to_csv(_batch_results, st.session_state.get("chat_batch_meta")).encode(
                    "utf-8-sig"
                ),
                file_name="批量试用结果.csv",
                width="stretch",
                help="可用 Excel 打开。这批结果也已自动存到 outputs/trials/。",
            )
            if _wipe.button("🧹 清掉这批结果"):
                st.session_state.pop("chat_batch_results", None)
                st.session_state.pop("chat_batch_meta", None)
                st.session_state.pop("chat_batch_saved", None)
                st.rerun()

        # 以前跑过的批次:新的在前,最多 10 份,点一份重新看表
        from src.inference.chat_engine import load_saved_trial

        _trials = _trials_cached(PROJECT_ROOT)
        if _trials:
            # 同一秒存了两份时名字会撞,给后一份加「第 N 份」
            _seen: dict[str, int] = {}
            _trial_names = []
            for _trial in _trials:
                _seen[_trial.stamp] = _seen.get(_trial.stamp, 0) + 1
                _nth = _seen[_trial.stamp]
                _trial_names.append(
                    _trial_label(_trial.stamp) + (f"（第 {_nth} 份）" if _nth > 1 else "")
                )
            st.caption("以前跑过的批量试用（新的在前，最多 10 份），点一份重新看表：")
            for _i, _trial in enumerate(_trials):
                _name = _trial_names[_i]
                _grade = f"一致 {_trial.same} / {_trial.graded}" if _trial.graded else "没写期望"
                _open, _del = st.columns([5, 1])
                if _open.button(
                    f"📅 {_name} · {_trial.n_rows} 条 · {_grade} · {_trial.model or '未记录模型'}",
                    key=f"chat_trial_{_trial.path.name}",
                    width="stretch",
                ):
                    _rows, _meta = load_saved_trial(_trial.path)
                    st.session_state["chat_batch_results"] = _rows
                    st.session_state["chat_batch_meta"] = _meta
                    st.session_state["chat_batch_saved"] = str(_trial.path)
                    st.rerun()
                with _del.popover("🗑 删除这份", key=f"chat_trial_del_{_trial.path.name}"):
                    st.caption("删除 outputs/trials/ 里的这份结果文件，删了找不回。")
                    if st.button("确认删除这份结果", key=f"chat_trial_delok_{_trial.path.name}"):
                        from src.inference.chat_engine import delete_saved_trial

                        if delete_saved_trial(_trial.path, PROJECT_ROOT):
                            st.rerun()
                        st.error("没删掉：文件不在 outputs/trials/ 里，或已经不存在。")

        if len(_trials) >= 2:
            # 两份并排:按输入逐题对齐,换参数/换模型前后一眼看出差别
            from src.inference.chat_engine import compare_trials

            _picks = st.multiselect(
                "选两份对比（先选的是甲）",
                [_trial_names[_i] + f" · {t.n_rows} 条" for _i, t in enumerate(_trials)],
                key="chat_trial_compare",
            )
            if len(_picks) < 2:
                st.caption("选满两份后，这里按输入逐题并排。")
            elif len(_picks) > 2:
                st.caption("一次只比较两份：下面比的是你选的前两份。")
            else:
                _by_label = {
                    label: _trials[_i]
                    for _i, label in enumerate(
                        _name + f" · {t.n_rows} 条"
                        for _name, t in zip(_trial_names, _trials, strict=True)
                    )
                }
                _rows_a, _meta_a = load_saved_trial(_by_label[_picks[0]].path)
                _rows_b, _meta_b = load_saved_trial(_by_label[_picks[1]].path)
                _table, _summary = compare_trials(rows_a=_rows_a, rows_b=_rows_b)
                st.caption(f"甲：{_trial_conditions(_meta_a)}")
                st.caption(f"乙：{_trial_conditions(_meta_b)}")
                if _meta_a.get("共用任务说明") != _meta_b.get("共用任务说明"):
                    st.caption("注意：两份的共用任务说明不一样，同一道题发给模型的题面并不相同。")
                st.caption(_summary)
                st.table(_table)


if not st.session_state["chat_messages"]:
    # 起步问题(R204):这个模型训练时见过的输入,点一条直接发送。
    suggestions, source = _suggest_cached(Path(loaded_adapter or loaded_base), PROJECT_ROOT)
    if suggestions:
        st.caption(
            f"不知道问什么？下面是这个模型训练时见过的输入（来自它的训练集 `{source}`），"
            "点一条直接发送。注意：原题答得好是应该的，真实水平以「评测证据」页为准。"
        )
        for i, text in enumerate(suggestions):
            if st.button(text.label, key=f"chat_suggest_{i}", width="stretch"):
                st.session_state["chat_prompt"] = text.text
                st.session_state["chat_prompt_row"] = {
                    "instruction": text.instruction or text.text,
                    "input": text.input,
                }
                st.rerun()

prompt = action_chat_input("输入消息，Enter 发送…") or st.session_state.pop("chat_prompt", None)
if prompt:
    st.session_state["chat_messages"].append({"role": "user", "content": prompt})

    history = [
        {"role": m["role"], "content": m["content"]} for m in st.session_state["chat_messages"]
    ]
    if system_prompt.strip():
        history = [{"role": "system", "content": system_prompt.strip()}] + history

    # 按单轮指令格式训练的模型:发训练时的原格式,不套对话模板、不带前文
    _extra: dict[str, Any] = {}
    if _single_turn:
        row = st.session_state.pop("chat_prompt_row", None) or {"instruction": prompt}
        rendered = render_alpaca_instruction_prompt({**row, "output": ""})
        if system_prompt.strip():
            rendered = f"{system_prompt.strip()}\n\n{rendered}"
        _extra["prompt_text"] = rendered
    else:
        st.session_state.pop("chat_prompt_row", None)

    # 流式渲染：st.write_stream 逐块打字机输出，返回值 = 完整回复文本
    # （Streamlit 官方 chat 接法；后台线程 + TextIteratorStreamer 见 chat_engine）
    # 流式渲染：st.write_stream 逐块打字机输出，返回值 = 完整回复文本
    # （Streamlit 官方 chat 接法；后台线程 + TextIteratorStreamer 见 chat_engine）
    t0 = time.perf_counter()
    with st.chat_message("user"):
        st.markdown(prompt)
    try:
        with st.chat_message("assistant"):
            reply = st.write_stream(
                stream_reply(
                    model,
                    tokenizer,
                    history,
                    max_new_tokens=max_new_tokens,
                    temperature=temperature,
                    enable_thinking=thinking,
                    **_extra,
                )
            )
    except Exception as exc:
        st.error(f"生成失败：{exc or exc!r}")  # 空消息异常（如 AttributeError）也要给出类型
        st.stop()
    elapsed = time.perf_counter() - t0
    st.session_state["chat_messages"].append(
        {"role": "assistant", "content": reply, "elapsed": elapsed}
    )
    st.rerun()
