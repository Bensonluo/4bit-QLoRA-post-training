"""Registry 页的「本地已合并的模型」清单（R249）。

合并好的模型只在 outputs/merged/ 里；没登记进 MLflow 之前，Registry 页对它们一无所知。
这里只陈述文件系统事实（哪些目录是合并产物、来源是什么），并给出登记命令，
不替用户登记，也不声称「未登记」——那需要和注册表逐条比对。
"""

from __future__ import annotations

from pathlib import Path
from zlib import crc32

import streamlit as st

from src.inference.discovery import (
    base_label,
    discover_merged_models,
    load_merge_source,
)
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


def _source_caption(source: dict, root: Path) -> str:
    """合并来源一行：项目内的路径写成相对路径，底座的本地路径只留最后两级。"""
    adapter = source.get("adapter_dir")
    base = source.get("base_model")
    if not isinstance(adapter, str) or not isinstance(base, str) or not adapter or not base:
        return f"合并来源：adapter `{adapter or '未知'}`、底座 `{base or '未知'}`。"
    shown_adapter = _shown_path(Path(adapter).expanduser(), root)
    return f"合并来源：adapter `{shown_adapter}`、底座 `{base_label(base)}`。"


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
        # 清单最多取 MAX_MORE + 1 个：报到这个数就说明还有更多，只能说「至少」
        count = f"至少 {n_local_merged}" if n_local_merged > MAX_MORE else str(n_local_merged)
        gap = "" if n_local_merged > MAX_MORE else " "  # 「至少」前不留空格
        lead = f"注册表里还没有模型。本机已有{gap}{count} 个合并好的模型："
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

    返回找到的合并产物个数（含没列出的，清单有上限时最多报到 MAX_MORE + 1）;"
    没有合并产物、什么都不画时返回 0。
    """
    root = project_root or PROJECT_ROOT
    expanded = bool(st.session_state.get(_SHOW_MORE_KEY))
    shown = MAX_MORE if expanded else MAX_SHOWN
    # 一次取到上限之外（最多 MAX_MORE + 1 个）：既知道还有没有，也让回报的个数算上没列出的
    merged = discover_merged_models(root, limit=MAX_MORE + 1)
    if not merged:
        return 0
    hidden = max(0, len(merged) - shown)
    # on_change="rerun" 让折叠状态进 session_state（只有 key 不够）,空态按钮才能替用户展开
    with st.expander("📦 本地已合并的模型（新的在前）", key=_EXPANDER_KEY, on_change="rerun"):
        listed = merged[:shown]
        # 「没有登记记录」只说明这个目录没写过登记便签，不代表注册表里一定没有它
        without = sum(1 for option in listed if not load_registry_note(option.path))
        if without:
            st.caption(
                f"列出的 {len(listed)} 个里有 {without} 个没有登记记录，"
                "可以用命令登记，也可以在这一页直接登记。"
            )
        else:
            st.caption(f"列出的 {len(listed)} 个都已登记过。再登记会新增一个版本。")
        for option in listed:
            name = option.path.name
            rel = _shown_path(option.path, root)
            registered = load_registry_note(option.path)
            state = "已登记" if registered else "没有登记记录"
            st.markdown(f"**{name}** · {state} —— `{rel}`")
            source = load_merge_source(option.path)
            if source:
                st.caption(_source_caption(source, root))
            else:
                st.caption("没有来源记录（较早合并的目录不写来源）。")
            from ui.components.delivery_handoff import render_merged_handoff

            render_merged_handoff(option.path, project_root=root)
            _key = crc32(str(option.path).encode())
            left, right = st.columns([3, 2])
            with left:
                st.code(_register_command(rel))
            with right, st.popover("🏷 直接登记进注册表"):
                reg_name = st.text_input("登记名", value=name, key=f"local_reg_name_{_key}")
                st.caption("名字相同会新增一个版本，不会覆盖已有的版本。")
                if action_button("确认登记", key=f"local_reg_btn_{_key}", disabled=DISPLAY_ONLY):
                    _register(option.path, reg_name.strip())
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
    return len(merged)  # 多取的那 1 个也算在内；不足一屏时不能报成一屏的条数


def open_local_merged() -> None:
    """空态主按钮的回调：打开上面的清单（清单画在空态之前，所以只能改状态再重跑）。"""
    st.session_state[_EXPANDER_KEY] = True


def local_merged_is_open() -> bool:
    """清单现在是不是展开的（只有本机有合并模型、清单画出来时才有意义）。"""
    return bool(st.session_state.get(_EXPANDER_KEY))
