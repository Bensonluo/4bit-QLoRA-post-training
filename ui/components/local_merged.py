"""Registry 页的「本地已合并的模型」清单（R249）。

合并好的模型只在 outputs/merged/ 里；没登记进 MLflow 之前，Registry 页对它们一无所知。
这里只陈述文件系统事实（哪些目录是合并产物、来源是什么），并给出登记命令，
不替用户登记，也不声称「未登记」——那需要和注册表逐条比对。
"""

from __future__ import annotations

from pathlib import Path
from zlib import crc32

import streamlit as st

from src.inference.discovery import discover_merged_models, load_merge_source
from src.tracking.registry import load_registry_note
from ui.config import PROJECT_ROOT
from ui.runtime import DISPLAY_ONLY, action_button

MAX_SHOWN = 5
MAX_MORE = 30
_SHOW_MORE_KEY = "local-merged-show-more"
_EXPANDER_KEY = "local-merged-expander"


def _register_command(rel: str) -> str:
    return (
        f"python scripts/registry_cli.py register --model-dir {rel} --name <名字> --stage Staging"
    )


_NOTICE = "local-merged-register-notice"


def _register(path: Path, name: str) -> None:
    """就地登记一个合并产物；失败如实显示，不打崩整页。"""
    from src.tracking.registry import register_merged_model

    if not name:
        st.error("登记名不能为空。")
        return
    try:
        with st.spinner("正在登记（要拷贝模型文件，可能要一会儿）…"):
            info = register_merged_model(
                model_dir=str(path), name=name, registered_via="registry_page"
            )
    except Exception as exc:  # MLflow 的失败类型不止一种;这是页面边界
        st.session_state[_NOTICE] = ("error", f"登记失败：{exc}", str(path))
    else:
        st.session_state[_NOTICE] = (
            "success",
            f"已登记 {info['name']} v{info['version']}。",
            str(path),
        )
    st.rerun()


def _shown_path(path: Path, root: Path) -> str:
    try:
        return path.relative_to(root).as_posix()
    except ValueError:
        return str(path)


def _show_notice(path: Path) -> None:
    """只保留最近一次登记结果，且只显示在对应的那一行下面。"""
    notice = st.session_state.get(_NOTICE)
    if isinstance(notice, tuple) and len(notice) == 3 and notice[2] == str(path):
        getattr(st, notice[0])(notice[1])


def empty_registry_message(n_local_merged: int, list_open: bool = False) -> str:
    """注册表为空时的说明:本机有合并好的模型,就指给用户;没有才讲训练那条路。

    清单已经展开时(list_open)不再叫用户去展开。
    """
    if n_local_merged > 0:
        lead = f"注册表里还没有模型。本机已有 {n_local_merged} 个合并好的模型："
        if list_open:
            return lead + "上面展开的「本地已合并的模型」里就能直接登记。"
        return lead + "展开上面的「本地已合并的模型」就能直接登记。"
    return (
        "暂无已注册的模型。最省事的路：去「训练实验室」页，在配置页展开「高级参数」→"
        "「模型注册表」区勾选「训练后自动注册」，训练完成后模型会自动登记到这里。"
        "已训练好的模型也可用命令手动登记：`python scripts/registry_cli.py register`。"
    )


def render_local_merged(project_root: Path | None = None) -> int:
    """本地合并产物清单（目录修改时间新→旧）；先显示 MAX_SHOWN 条，可展开到 MAX_MORE 条。

    返回本机合并产物的总数（含没列出的）;没有合并产物、什么都不画时返回 0。
    """
    root = project_root or PROJECT_ROOT
    expanded = bool(st.session_state.get(_SHOW_MORE_KEY))
    shown = MAX_MORE if expanded else MAX_SHOWN
    merged = discover_merged_models(root, limit=shown + 1)  # 多取 1 个,用来知道还有没有
    if not merged:
        return 0
    hidden = max(0, len(merged) - shown)
    # on_change="rerun" 让折叠状态进 session_state（只有 key 不够）,空态按钮才能替用户展开
    with st.expander("📦 本地已合并的模型（新的在前）", key=_EXPANDER_KEY, on_change="rerun"):
        st.caption("这些是本机已经合并好的模型。可以用命令登记，也可以在这一页直接登记。")
        for option in merged[:shown]:
            name = option.path.name
            rel = _shown_path(option.path, root)
            st.markdown(f"**{name}** —— `{rel}`")
            source = load_merge_source(option.path)
            if source:
                st.caption(
                    f"合并来源：adapter `{source.get('adapter_dir', '未知')}`、"
                    f"底座 `{source.get('base_model', '未知')}`。"
                )
            else:
                st.caption("没有来源记录（较早合并的目录不写来源）。")
            _key = crc32(str(option.path).encode())
            left, right = st.columns([3, 2])
            with left:
                st.code(_register_command(rel))
            with right, st.popover("🏷 直接登记进注册表"):
                reg_name = st.text_input("登记名", value=name, key=f"local_reg_name_{_key}")
                st.caption("名字相同会新增一个版本，不会覆盖已有的版本。")
                if action_button("确认登记", key=f"local_reg_btn_{_key}", disabled=DISPLAY_ONLY):
                    _register(option.path, reg_name.strip())
            registered = load_registry_note(option.path)
            if registered:
                st.caption(
                    f"登记过：{registered['name']} v{registered['version']}"
                    f"（{registered.get('registered_at', '时间未知')}）。"
                    "再登记会新增一个版本。"
                )
            _show_notice(option.path)
        if hidden or expanded:
            left, right = st.columns([3, 1])
            with left:
                if hidden:
                    limit_word = "最多" if expanded else "先"
                    st.caption(f"还有 {hidden} 个没列出（{limit_word}显示最新的 {shown} 个）。")
            with right:
                if action_button("收起" if expanded else "显示更多", key=_SHOW_MORE_KEY + "btn"):
                    st.session_state[_SHOW_MORE_KEY] = not expanded
                    st.rerun()
    return shown + hidden


def open_local_merged() -> None:
    """空态主按钮的回调：打开上面的清单（清单画在空态之前，所以只能改状态再重跑）。"""
    st.session_state[_EXPANDER_KEY] = True


def local_merged_is_open() -> bool:
    """清单现在是不是展开的（只有本机有合并模型、清单画出来时才有意义）。"""
    return bool(st.session_state.get(_EXPANDER_KEY))
