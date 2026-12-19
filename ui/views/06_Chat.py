"""Chat — 与训练产物对话（LlamaBoard Chat 式收尾）。"""

from __future__ import annotations

import sys
import time
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))

import streamlit as st

from src.data.sft_protocol import ANSWER_PROTOCOL, LEGACY_PROTOCOL, render_alpaca_instruction_prompt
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
                st.session_state["chat_switched_from"] = (
                    " + ".join(str(x) for x in _previous if x) or None
                )
                st.rerun()
            except Exception as exc:
                st.error(f"加载失败：{exc or exc!r}")  # 空消息异常也要给出类型

# ── 主区：会话 ─────────────────────────────────────────────────

loaded_base = st.session_state.get("chat_base")
loaded_adapter = st.session_state.get("chat_adapter")

title_col, clear_col = st.columns([4, 1])
with clear_col:
    if st.button(
        "🧹 清空对话", width="stretch", disabled=not st.session_state.get("chat_messages")
    ):
        st.session_state["chat_messages"] = []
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

for msg in st.session_state["chat_messages"]:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])
        if msg.get("elapsed"):
            st.caption(f"{msg['elapsed']:.1f}s")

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

    from src.inference.chat_engine import stream_reply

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
