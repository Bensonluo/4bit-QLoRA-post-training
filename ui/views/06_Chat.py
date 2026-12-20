"""Chat — 与训练产物对话（LlamaBoard Chat 式收尾）。"""

from __future__ import annotations

import json
import sys
import time
import zlib
from datetime import datetime
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))

import streamlit as st

from src.data.sft_protocol import ANSWER_PROTOCOL, LEGACY_PROTOCOL, render_alpaca_instruction_prompt
from src.inference.chat_engine import (
    _safe_stem,
    append_correction,
    conflicting_answer,
    corrections_path,
    has_correction,
    load_corrections,
    remove_correction,
    replace_correction,
    stream_reply,
    update_correction,
)
from src.inference.discovery import (
    ChatModelOption,
    discover_chat_models,
    has_more_chat_models,
    unique_labels,
)
from src.inference.prompt_suggestions import Suggestion
from ui.components.correction_proposals import render_task_correction_section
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

# 清单上限(R261):下拉框自带打字搜索(filter_mode 默认 fuzzy),所以敢从 30 放到 100;
# 上限只为防止病态目录拖慢渲染,不是产品上的硬限制。
_LIST_LIMIT = 100

options = discover_chat_models(PROJECT_ROOT, limit=_LIST_LIMIT)
_request = st.session_state.pop("chat_request", None)
_task_base = st.session_state.pop("chat_task_base", None)
# A task handoff must retain the selected adapter even outside the discovery limit.
if _request and _task_base:
    st.session_state["chat_task_model"] = ChatModelOption(
        kind="adapter", path=Path(_request), base_model=_task_base
    )
_task_model = st.session_state.get("chat_task_model")
if _task_model and not any(o.path == _task_model.path for o in options):
    options.append(_task_model)
labels = unique_labels(options) + [CUSTOM]  # 同名产物带目录名,每条都能选中间(R269)
_wanted = next((i for i, o in enumerate(options) if _request and str(o.path) == _request), None)
if _wanted is not None:
    st.session_state["chat_model_selection"] = labels[_wanted]

with st.sidebar:
    choice = st.selectbox(
        "模型",
        labels,
        key="chat_model_selection",
        help=(
            "列表来自本机 outputs/ 扫描：🔧 = LoRA adapter（自动读底座名），"
            "📦 = 已合并模型。展开后可以直接打字搜索。"
        ),
    )
    opt: ChatModelOption | None = (
        options[labels.index(choice)] if choice != CUSTOM and choice in labels[:-1] else None
    )
    if has_more_chat_models(PROJECT_ROOT, limit=_LIST_LIMIT):
        st.caption(
            f"本地的模型超过 {_LIST_LIMIT} 个，这里只列出最新的 {_LIST_LIMIT} 个。"
            "没找到的那个：直接在下拉框里打字搜索；仍没有就选「自定义」，填它的路径加载。"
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
    """给每行加「期望答案」「对得上吗」两列;只有写了期望的行参与判定。"""
    from src.inference.chat_engine import grade_row

    return [
        {
            **row,
            "期望答案": row["_expected"],
            "对得上吗": grade_row(row["模型输出"], row["_expected"]),
        }
        for row in rows
    ]


_GRADE_RULE_NOTE = "（判「一致」时忽略首尾空格、句末标点和大小写）"


def _grade_summary(rows: list[dict[str, Any]]) -> str:
    """「与期望答案完全一致：a / b」;一行期望都没写时为空。"""
    graded = [row for row in rows if row["_expected"] is not None]
    if not graded:
        return ""
    same = sum(1 for row in graded if row["对得上吗"] == "✅ 一致")
    partial = sum(1 for row in graded if row["对得上吗"].startswith("⚠️"))
    note = f"；另有 {partial} 条的输出里带着期望答案，但不完全一致" if partial else ""
    return f"；与期望答案完全一致：{same} / {len(graded)}" + note + _GRADE_RULE_NOTE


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
# 合并产物自带全部权重,看不出它是哪次训练来的:合并时留的来源记录在这里写明
if not loaded_adapter:
    from src.inference.discovery import load_merge_source

    _source = load_merge_source(Path(str(loaded_base)))
    if _source:
        _from = [f"adapter `{Path(_source['adapter_dir']).name}`"]
        if _source.get("base_model"):
            _from.append(f"底座 `{_source['base_model']}`")
        st.caption("这个合并模型由 " + "、".join(_from) + " 合并而来。")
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


def _next_note_key() -> int:
    """每条消息一个不会重用的编号(换模型后对话清空,编号继续往上走)。"""
    st.session_state["chat_note_seq"] = st.session_state.get("chat_note_seq", 0) + 1
    return int(st.session_state["chat_note_seq"])


def _add_correction(model: str, row: dict[str, str]) -> tuple[Path, bool]:
    """补一行训练数据。返回 (文件, 是否新加);已有一模一样的一行时不重复存。"""
    path = PROJECT_ROOT / "outputs" / "corrections" / f"{_safe_stem(model)}.json"
    if has_correction(path, row):
        return path, False
    return append_correction(PROJECT_ROOT, model, row), True


def _correction_toast(path: Path, added: bool) -> None:
    if added:
        st.toast(f"已补进 `{path}`，到「训练」页拿这个文件去训练")
    else:
        st.toast(f"这道题已经在 `{path}` 里了，没有重复存")


def _drop_note(index: int, note: dict[str, Any]) -> None:
    """把第 index 条记下的答错拿掉,并把对应回复上的「已记下」变回去。"""
    notes = st.session_state.get("chat_wrong_notes", [])
    _set_wrong_notes([r for _j, r in enumerate(notes, start=1) if _j != index])
    st.session_state["chat_messages"] = _with_note_flag(
        st.session_state["chat_messages"], note.get("_note_key"), False
    )
    # 行号会往前挪:把每条题旁边控件的值都清掉,免得串行 / 留下没人画的控件
    for _k in [
        f"{stem}{n}"
        for n in range(1, len(st.session_state.get("chat_wrong_notes", [])) + 2)
        for stem in (
            "chat_note_fix_",
            "chat_note_add_",
            "chat_note_undo_",
            "chat_force_chat_note_done_",
        )
    ]:
        st.session_state.pop(_k, None)


def _forget_widget(prefix: str) -> None:
    """控件不再画出来之前,清掉它留在会话里的值(否则 Streamlit 下次运行会报「没有这个键」,或旧值串到新行)。"""
    for key in [k for k in st.session_state if k.startswith(prefix)]:
        st.session_state.pop(key, None)


def _mark_corrected(row: dict[str, Any], index: int) -> None:
    """批量结果里的第 index 行标成「已补进训练数据」,不再列在待改的题里。"""
    st.session_state["chat_batch_results"] = [
        r if r is not row else {**r, "_corrected": True}
        for r in st.session_state.get("chat_batch_results", [])
    ]


def _correction_row_for(note: dict[str, Any], answer: str) -> dict[str, str]:
    """一条答错题 + 填好的正确答案 → 训练时用的「指令 / 输入 / 输出」。"""
    row = {
        "instruction": str(note.get("_指令", "")),
        "input": str(note.get("_输入", "")),
        "output": answer,
    }
    if not row["instruction"]:
        # 没记下题面结构的(手输的题 / 旧记录 / 历史批次):整句话当指令
        row = {"instruction": str(note["输入"]), "input": "", "output": answer}
    return row


def _store_correction(model: str, row: dict[str, str]) -> None:
    try:
        _correction_toast(*_add_correction(model, row))
    except (OSError, ValueError) as exc:
        st.error(f"没能补进训练数据：{exc}")


def _conflict_or_store(model: str, row: dict[str, str], done_key: str) -> bool:
    """存一行补充训练数据。返回 True = 已存(或本就有),调用方把这条从清单拿掉。

    同一道题之前存过不一样的答案时不直接存:记为「待确认」并重画,由 _pending_confirm 画出提示和确认键。
    """
    old = conflicting_answer(
        PROJECT_ROOT / "outputs" / "corrections" / f"{_safe_stem(model)}.json", row
    )
    if old:
        st.session_state[f"chat_pending_{done_key}"] = (model, row, old)
        st.rerun()
    _store_correction(model, row)
    return True


def _pending_confirm(done_key: str) -> None:
    """有待确认的答案冲突时,画出提示和「确认用新答案再存一行」。"""
    pending = st.session_state.get(f"chat_pending_{done_key}")
    if not pending:
        return
    model, row, old = pending
    st.warning(
        f"这道题之前补过答案「{old}」，和现在填的「{row['output']}」不一样。"
        "两个答案只能有一个是对的。"
    )
    if st.button("确认用新答案再存一行", key=f"chat_force_{done_key}"):
        st.session_state.pop(f"chat_pending_{done_key}", None)
        _store_correction(model, row)
        st.session_state[done_key] = True
        st.rerun()
    if st.button("用新答案替换之前那行", key=f"chat_replace_{done_key}"):
        st.session_state.pop(f"chat_pending_{done_key}", None)
        try:
            _, dropped = replace_correction(PROJECT_ROOT, model, row)
        except (OSError, ValueError) as exc:
            st.error(f"没能替换：{exc}")
        else:
            st.toast(f"已用新答案「{row['output']}」替换这道题之前存的 {dropped} 行")
            st.session_state[done_key] = True
            st.rerun()


def _set_wrong_notes(notes: list[dict[str, Any]]) -> None:
    """记下的答错题:页面里记一份,同时落到 outputs/trials/;没存上盘要让人知道。"""
    from src.inference.chat_engine import save_noted_wrong

    st.session_state["chat_wrong_notes"] = list(notes)
    try:
        save_noted_wrong(PROJECT_ROOT, notes)
    except OSError as exc:
        st.warning(f"记下的答错没能存到 outputs/trials/（{exc}），关掉页面后会丢失，请先下载。")


def _with_note_flag(
    messages: list[dict[str, Any]], key: object, noted: bool
) -> list[dict[str, Any]]:
    """把某条消息的「已记下」标记改成 noted,其余原样返回(不改原列表)。"""
    return [{**m, "noted": noted} if m.get("note_key") == key else m for m in messages]


for _msg_index, msg in enumerate(st.session_state["chat_messages"]):
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])
        if msg.get("elapsed"):
            st.caption(f"{msg['elapsed']:.1f}s")
        if msg["role"] == "assistant":
            _noted = bool(msg.get("noted"))
            if st.button(
                "✅ 已记下（再点取消）" if _noted else "👎 答错了？记下这条",
                key=f"chat_note_{msg['note_key']}",
                width="stretch",
            ):
                _prompt = next(
                    (
                        m["content"]
                        for m in reversed(st.session_state["chat_messages"][:_msg_index])
                        if m["role"] == "user"
                    ),
                    "",
                )
                _notes = [
                    r
                    for r in st.session_state.get("chat_wrong_notes", [])
                    if r.get("_note_key") != msg["note_key"]
                ]
                if not _noted:
                    _notes.append(
                        {
                            "输入": _prompt,
                            "模型现在的输出": msg["content"],
                            "_expected": None,
                            "对得上吗": "❌ 不一致",
                            "_note_key": msg["note_key"],
                            "_noted_at": datetime.now().strftime("%Y%m%d-%H%M%S"),
                            "_模型": str(loaded_adapter or loaded_base),
                            "_指令": str(msg.get("row", {}).get("instruction", "")),
                            "_输入": str(msg.get("row", {}).get("input", "")),
                        }
                    )
                _set_wrong_notes(_notes)
                st.session_state["chat_messages"] = _with_note_flag(
                    st.session_state["chat_messages"], msg["note_key"], not _noted
                )
                st.rerun()


# 对话里点「记下这条」的答错题:只记在本次打开的页面里,可一起导出核对清单(R222 的清单)
if "chat_wrong_notes" not in st.session_state:
    from src.inference.chat_engine import load_noted_wrong

    st.session_state["chat_wrong_notes"] = load_noted_wrong(PROJECT_ROOT)
_wrong_notes = list(st.session_state.get("chat_wrong_notes", []))
if _wrong_notes:
    from src.inference.chat_engine import append_correction, wrong_rows_sheet

    with st.expander(f"📝 记下的答错（{len(_wrong_notes)} 条）"):
        st.caption(
            "在对话里点了「答错了？记下这条」的回复都在这里。下载后交给了解业务的人填上"
            "「正确答案」；也可以直接在下面每条旁边填上正确答案，点「补进训练集」。记下的题会存到 `outputs/trials/noted-wrong.json`，下次打开还在。"
            "注意：这里补进的是旧的独立补充数据，未验证任务归属，只能用于另起一次独立新训练。"
        )
        for _i, _note in enumerate(_wrong_notes, start=1):
            if st.session_state.pop(f"chat_note_done_{_i}", False):
                _drop_note(_i, _note)
                st.rerun()
            _pending_confirm(f"chat_note_done_{_i}")
            _c1, _c2, _c3 = st.columns([2, 3, 1])
            _c1.markdown(str(_note["输入"]))
            _c2.markdown(str(_note["模型现在的输出"]))
            _c2.caption(
                f"模型 {Path(str(_note.get('_模型', ''))).name}"
                + (
                    f" · 记于 {_trial_label(str(_note['_noted_at']))}"
                    if str(_note.get("_noted_at", ""))
                    else ""
                )
            )
            _fix = _c3.text_input(
                "正确答案",
                key=f"chat_note_fix_{_i}",
                label_visibility="collapsed",
                placeholder="正确答案",
            )
            if _c3.button(
                "➕ 补进训练集",
                key=f"chat_note_add_{_i}",
                width="stretch",
                help="把这道题按「指令 / 输入 / 正确答案」补进一个训练数据文件（outputs/corrections/），然后从清单里拿掉",
            ):
                _fixed = _fix.strip()
                if _fixed and _conflict_or_store(
                    str(_note.get("_模型", "")),
                    _correction_row_for(_note, _fixed),
                    f"chat_note_done_{_i}",
                ):
                    _drop_note(_i, _note)
                    st.rerun()
                else:
                    st.warning("先填上正确答案，再点「补进训练集」")
            if _c3.button(f"↩️ 撤回第 {_i} 条", key=f"chat_note_undo_{_i}"):
                _drop_note(_i, _note)
                st.rerun()
        st.download_button(
            "⬇️ 下载答错的题（核对清单）",
            wrong_rows_sheet(
                [
                    r
                    | {
                        "模型": Path(str(r.get("_模型", ""))).name,
                        "记下时间": _trial_label(str(r.get("_noted_at", ""))),
                    }
                    for r in _wrong_notes
                ]
            ).encode("utf-8-sig"),
            file_name="答错的题-核对清单.csv",
            key="chat_notes_sheet",
            width="stretch",
            help="可用 Excel 打开。",
        )
        with st.popover("🧹 清掉记下的题"):
            st.write("清掉后无法恢复，请先确认已经下载。")
            if st.button("确认清掉", key="chat_notes_wipe"):
                _set_wrong_notes([])
                st.session_state["chat_messages"] = [
                    {**m, "noted": False} if m.get("noted") else m
                    for m in st.session_state["chat_messages"]
                ]
                st.rerun()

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
                    _rows.append(
                        {
                            "输入": _ask,
                            "模型输出": _output,
                            "_expected": _expected,
                            "_指令": str(_row.get("instruction", "")),
                            "_输入": str(_row.get("input", "")),
                        }
                    )
                _rows = _graded_rows(_rows)
                # 新的一批:上一批里没确认的「答案冲突」作废(行号对不上了)
                # 新一批的行号和上一批对不上:没确认的「答案冲突」及其确认键作废
                _forget_widget("chat_pending_chat_batch_")
                _forget_widget("chat_force_chat_batch_")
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
            _wrong_left = [
                r
                for r in _batch_results
                if str(r.get("对得上吗", "")).startswith(("❌", "⚠️")) and not r.get("_corrected")
            ]
            if _wrong_left:
                with st.expander(f"✏️ 改对答错的题（{len(_wrong_left)} 条）"):
                    st.caption(
                        "改对后直接补进训练数据（outputs/corrections/）。写了期望答案的题已经帮你填好。"
                    )
                    for _i, _r in enumerate(_batch_results):
                        if _r not in _wrong_left:
                            continue
                        if st.session_state.pop(f"chat_batch_done_{_i}", False):
                            _mark_corrected(_r, _i)
                            st.rerun()
                        _pending_confirm(f"chat_batch_done_{_i}")
                        _expected = _r.get("_expected")
                        _f1, _f2 = st.columns([3, 2])
                        _fix = _f1.text_input(
                            f"正确答案 · {_r['输入']}",
                            value="" if _expected is None else str(_expected),
                            key=f"chat_batch_fix_{_i}",
                        )
                        if _f2.button(
                            f"➕ 补进 {_r['输入']}",
                            key=f"chat_batch_add_{_i}",
                            width="stretch",
                            help="把这道题按「指令 / 输入 / 正确答案」补进一个训练数据文件",
                        ):
                            _fixed = _fix.strip()
                            if not _fixed:
                                st.warning("先填上正确答案。")
                            elif _conflict_or_store(
                                str(st.session_state.get("chat_batch_meta", {}).get("模型", "")),
                                _correction_row_for(_r, _fixed),
                                f"chat_batch_done_{_i}",
                            ):
                                _mark_corrected(_r, _i)
                                st.rerun()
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
            from src.inference.chat_engine import append_correction, wrong_rows_sheet

            if any(str(_r.get("对得上吗", "")).startswith(("❌", "⚠️")) for _r in _batch_results):
                st.caption(
                    "答错的题可以交给了解业务的人核对：下载清单，他们填上「正确答案」后，"
                    "拿到「数据」页补进训练数据。"
                )
                st.download_button(
                    "⬇️ 下载答错的题（核对清单）",
                    wrong_rows_sheet(_batch_results).encode("utf-8-sig"),
                    file_name="答错的题-核对清单.csv",
                    key="chat_batch_wrong_sheet",
                    width="stretch",
                    help="只有答错或答得不完全的题；可用 Excel 打开。",
                )

        # 以前跑过的批次:新的在前,最多 10 份,点一份重新看表
        from src.inference.chat_engine import load_saved_trial

        _trials = _trials_cached(PROJECT_ROOT)
        if _trials:
            # 同一秒存了两份时名字会撞,给后一份加「第 N 份」
            _seen: dict[str, int] = {}
            _trial_names = []
            # 「第 N 份」按显示出来的名字数:名字只到分钟,同一分钟里的几份名字相同,
            # 不区分的话对比框会把两份认成同一份(拿一份和自己比)
            for _trial in _trials:
                _label = _trial_label(_trial.stamp)
                _seen[_label] = _seen.get(_label, 0) + 1
                _nth = _seen[_label]
                _trial_names.append(_label + (f"（第 {_nth} 份）" if _nth > 1 else ""))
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

            # 这个 Streamlit 版本的多选框没有数量上限:选多了在创建控件前先裁到前两份
            _chosen = st.session_state.get("chat_trial_compare") or []
            if len(_chosen) > 2:
                st.session_state["chat_trial_compare"] = _chosen[:2]
            _picks = st.multiselect(
                "选两份对比（先选的是甲，最多两份）",
                [_trial_names[_i] + f" · {t.n_rows} 条" for _i, t in enumerate(_trials)],
                key="chat_trial_compare",
                placeholder="还没选，选第一份",
            )
            if len(_picks) < 2:
                st.caption("选满两份后，这里按输入逐题并排。")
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
                _n_diff = sum(1 for _row in _table if _row["两边一样吗"] == "不一样")
                if _n_diff:
                    st.caption(
                        f"{_n_diff} / {len(_table)} 条输入两边的输出不一样，看表里「两边一样吗」是「不一样」的行。"
                    )
                st.table(_table)
                from src.inference.chat_engine import table_to_csv

                st.download_button(
                    "⬇️ 下载对比表（CSV）",
                    table_to_csv(
                        _table, {"甲": _trial_conditions(_meta_a), "乙": _trial_conditions(_meta_b)}
                    ).encode("utf-8-sig"),
                    file_name="批量试用对比.csv",
                    key="chat_trial_compare_download",
                    help="可用 Excel 打开。",
                )


# 这个模型已经补进去的训练数据:看得到、能删(不然补错了没法收拾)
_corr_path = corrections_path(PROJECT_ROOT, str(loaded_adapter or loaded_base))
_corr_rows = load_corrections(_corr_path)
if _corr_rows:
    _CORR_SHOWN = 20
    with st.expander(f"📚 已补的训练数据（{len(_corr_rows)} 行）"):
        st.caption(
            f"在试用里改对后补进来的题都存在 `{_corr_path}`。这些是旧的独立补充数据，"
            "未验证任务归属，只能另起一次独立新训练（从底座重新开始，不是在当前这个模型上接着练）。"
            + (f" 只列出前 {_CORR_SHOWN} 行。" if len(_corr_rows) > _CORR_SHOWN else "")
        )
        _corr_shown = _corr_rows[:_CORR_SHOWN]
        st.table(
            [
                {
                    "指令": r.get("instruction", ""),
                    "输入": r.get("input", ""),
                    "正确答案": r.get("output", ""),
                    # 同一道题存了两个答案:训练时两边都会被学到,要在列表里让人看见
                    "备注": (
                        f"⚠️ 同题还有另一个答案「{_clash}」，请留一个"
                        if (
                            _clash := conflicting_answer(
                                _corr_path, {k: str(v) for k, v in r.items()}, skip=_n - 1
                            )
                        )
                        else ""
                    ),
                }
                for _n, r in enumerate(_corr_shown, start=1)
            ]
        )
        if action_button("🏋️ 拿这些补充数据去训练", key="chat_corr_train"):
            # 页内交接(同 Data Wizard → 训练表单的先例):预填数据集字段后跳转
            from ui.components.training_handoff import corrections_base, corrections_handoff

            st.session_state["dataset_input"] = str(_corr_path)
            st.session_state["corrections_handoff"] = corrections_handoff(
                _corr_path,
                len(_corr_rows),
                str(loaded_adapter or loaded_base),
                base_model=corrections_base(loaded_adapter, loaded_base),
            )
            st.switch_page("views/00_Training_Lab.py")
        for _i, _r in enumerate(_corr_shown, start=1):
            with st.popover(f"🗑 删掉第 {_i} 行"):
                st.write("删掉后这题不再用于训练；文件里无法恢复。")
                if st.button(f"确认删掉第 {_i} 行", key=f"chat_corr_del_{_i}"):
                    try:
                        remove_correction(_corr_path, _i - 1)
                    except OSError as exc:
                        st.error(f"没能删掉：{exc}")
                    else:
                        st.toast("已删掉这一行")
                        st.rerun()
            # 补错了直接改答案,不用删了重补。控件键带上这一行的内容:行被改过或前面删过行后,
            # 输入框重新按文件里的答案预填,不会留着上一行的旧输入。
            _edit_key = f"chat_corr_edit_{_i}_{zlib.crc32(json.dumps(_r, sort_keys=True).encode())}"
            with st.popover(f"✏️ 改第 {_i} 行答案", key=f"chat_corr_editpop_{_edit_key}"):
                _new_answer = st.text_input(
                    "改这一行的正确答案", value=str(_r.get("output", "")), key=_edit_key
                )
                # 冲突提示和「替换」键要画在「保存」键的分支之外:重画后「保存」不再处于按下状态,
                # 画在分支里的内容不会再出现(R234 踩过)。
                _pending_key = f"chat_corr_pending_{_edit_key}"
                _pending = st.session_state.get(_pending_key)
                if _pending and _pending[0] != _new_answer.strip():
                    # 输入框里的答案已经改了,旧答案的冲突提示不再适用
                    st.session_state.pop(_pending_key, None)
                    _pending = None
                if _pending:
                    st.error(
                        f"同一道题已经存过另一个答案「{_pending[1]}」，和要存的「{_pending[0]}」不一样。"
                        "可以删掉不对的那一行，或者用这里的答案替换它。"
                    )
                    if st.button("保存，并替换另一行", key=f"chat_corr_repl_{_edit_key}"):
                        st.session_state.pop(_pending_key, None)
                        try:
                            replace_correction(
                                PROJECT_ROOT,
                                str(loaded_adapter or loaded_base),
                                {**_r, "output": _pending[0]},
                            )
                        except (OSError, ValueError) as exc:
                            st.error(f"没能替换：{exc}")
                        else:
                            st.toast("已用这个答案替换这道题的答案")
                            st.rerun()
                if st.button("保存改好的答案", key=f"chat_corr_save_{_edit_key}"):
                    if not _new_answer.strip():
                        st.error("答案不能为空。要拿掉这一行，请用「删掉第 N 行」。")
                    else:
                        try:
                            _other = conflicting_answer(
                                _corr_path, {**_r, "output": _new_answer}, skip=_i - 1
                            )
                            if _other:
                                # 记为「待处理」再重画,由上面的 _pending 画提示和「替换」键
                                st.session_state[_pending_key] = (_new_answer.strip(), _other)
                                st.rerun()
                            st.session_state.pop(_pending_key, None)
                            update_correction(_corr_path, _i - 1, _new_answer)
                        except (OSError, ValueError) as exc:
                            st.error(f"没能改：{exc}")
                        else:
                            st.toast("已改好这一行")
                            st.rerun()

render_task_correction_section(
    project_root=PROJECT_ROOT,
    loaded_adapter=loaded_adapter,
    loaded_base=loaded_base,
    model_output=next(
        (
            message["content"]
            for message in reversed(st.session_state["chat_messages"])
            if message.get("role") == "assistant"
        ),
        "",
    ),
)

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
    st.session_state["chat_messages"].append(
        {"role": "user", "content": prompt, "note_key": _next_note_key()}
    )

    history = [
        {"role": m["role"], "content": m["content"]} for m in st.session_state["chat_messages"]
    ]
    if system_prompt.strip():
        history = [{"role": "system", "content": system_prompt.strip()}] + history

    # 按单轮指令格式训练的模型:发训练时的原格式,不套对话模板、不带前文
    _extra: dict[str, Any] = {}
    if _single_turn:
        row = st.session_state.pop("chat_prompt_row", None) or {"instruction": prompt}
        st.session_state["chat_prompt_row_kept"] = {
            "instruction": str(row.get("instruction", "")),
            "input": str(row.get("input", "")),
        }
        rendered = render_alpaca_instruction_prompt({**row, "output": ""})
        if system_prompt.strip():
            rendered = f"{system_prompt.strip()}\n\n{rendered}"
        _extra["prompt_text"] = rendered
    else:
        st.session_state.pop("chat_prompt_row", None)
        st.session_state.pop("chat_prompt_row_kept", None)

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
        {
            "role": "assistant",
            "note_key": _next_note_key(),
            "content": reply,
            "row": st.session_state.get("chat_prompt_row_kept") or {},
            "elapsed": elapsed,
        }
    )
    st.rerun()
