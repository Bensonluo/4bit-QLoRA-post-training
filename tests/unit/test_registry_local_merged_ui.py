"""Registry 页列出本地已合并的模型(R249)。

合并好的模型只在 outputs/merged/ 里,没登记进 MLflow 的话,Registry 页完全看不到它们。
这里钉:列出来、写明合并来源、给出登记命令;没有来源记录的如实说。
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

pytest.importorskip("streamlit")

SCRIPT = """
import streamlit as st
from ui.components.local_merged import render_local_merged

render_local_merged()
"""


def _run(tmp_path: Path, *, with_note: bool, with_merged: bool = True, confirm: bool = False):
    from streamlit.testing.v1 import AppTest

    import ui.components.local_merged as mod

    if with_merged:
        merged = tmp_path / "outputs" / "merged" / "run-x"
        merged.mkdir(parents=True)
        (merged / "config.json").write_text("{}", encoding="utf-8")
        (merged / "model.safetensors").write_bytes(b"x")
        if with_note:
            (merged / "merge_source.json").write_text(
                json.dumps({"adapter_dir": "/tmp/out/run-x", "base_model": "Qwen/Qwen3-1.7B"}),
                encoding="utf-8",
            )
    old, mod.PROJECT_ROOT = mod.PROJECT_ROOT, tmp_path
    try:
        page = AppTest.from_string(SCRIPT, default_timeout=30)
        page.run()
        if confirm:
            next(b for b in page.button if b.label == "确认登记").click().run()
    finally:
        mod.PROJECT_ROOT = old
    return page


def test_lists_a_merged_model_with_its_source_and_register_command(tmp_path: Path) -> None:
    page = _run(tmp_path, with_note=True)
    assert not page.exception, [e.message for e in page.exception]
    assert any("📦 本地已合并的模型" in e.label for e in page.expander)
    assert any("**run-x**" in m.value for m in page.markdown), [m.value for m in page.markdown]
    note = next(c.value for c in page.caption if "合并来源" in c.value)
    assert "run-x" in note and "Qwen/Qwen3-1.7B" in note
    code = next(c.value for c in page.code if "registry_cli.py register" in c.value)
    assert "outputs/merged/run-x" in code


def test_merged_model_without_a_note_says_so(tmp_path: Path) -> None:
    page = _run(tmp_path, with_note=False)
    assert not page.exception, [e.message for e in page.exception]
    assert any("没有来源记录" in c.value for c in page.caption)


def test_nothing_is_shown_when_nothing_is_merged(tmp_path: Path) -> None:
    page = _run(tmp_path, with_note=False, with_merged=False)
    assert not page.exception
    assert not page.expander and not page.caption


def _merged_with_note(tmp_path: Path) -> Path:
    merged = tmp_path / "outputs" / "merged" / "run-x"
    merged.mkdir(parents=True)
    (merged / "config.json").write_text("{}", encoding="utf-8")
    (merged / "model.safetensors").write_bytes(b"x")
    return merged


def test_register_button_registers_the_merged_model_under_the_given_name(
    tmp_path: Path, monkeypatch
) -> None:
    import src.tracking.registry as registry

    merged = _merged_with_note(tmp_path)
    calls: list[dict] = []

    def fake_register(**kwargs):
        calls.append(kwargs)
        return {"name": kwargs["name"], "version": 3, "current_stage": "Staging"}

    monkeypatch.setattr(registry, "register_merged_model", fake_register)
    page = _run(tmp_path, with_note=False, with_merged=False, confirm=True)
    name_box = next(t for t in page.text_input if t.label == "登记名")
    assert name_box.value == "run-x"  # 默认用目录名,不用非专家自己想
    assert not page.exception, [e.message for e in page.exception]
    assert calls == [{"model_dir": str(merged), "name": "run-x", "registered_via": "registry_page"}]
    assert any("v3" in m.value for m in page.success), [m.value for m in page.success]


def test_register_failure_is_shown_and_not_swallowed(tmp_path: Path, monkeypatch) -> None:
    import src.tracking.registry as registry

    _merged_with_note(tmp_path)

    def fake_register(**kwargs):
        raise RuntimeError("MLflow is not available (not installed?) — cannot register.")

    monkeypatch.setattr(registry, "register_merged_model", fake_register)
    page = _run(tmp_path, with_note=False, with_merged=False, confirm=True)
    assert not page.exception
    assert any("MLflow is not available" in e.value for e in page.error), [
        e.value for e in page.error
    ]


def test_a_model_registered_before_says_which_version(tmp_path: Path) -> None:
    merged = _merged_with_note(tmp_path)
    (merged / "registry_note.json").write_text(
        json.dumps({"name": "MyModel", "version": 7, "registered_at": "2026-12-19 18:00"}),
        encoding="utf-8",
    )
    page = _run(tmp_path, with_note=False, with_merged=False)
    assert not page.exception, [e.message for e in page.exception]
    note = next(c.value for c in page.caption if "登记过：" in c.value)
    assert "MyModel" in note and "v7" in note and "2026-12-19 18:00" in note


def _six_merged(tmp_path: Path) -> None:
    for i in range(6):
        merged = tmp_path / "outputs" / "merged" / f"m-{i}"
        merged.mkdir(parents=True)
        (merged / "config.json").write_text("{}", encoding="utf-8")
        (merged / "model.safetensors").write_bytes(b"x")


def _count_listed(page) -> int:
    return len([m for m in page.markdown if m.value.startswith("**m-")])


def test_says_how_many_merged_models_are_not_listed(tmp_path: Path) -> None:
    _six_merged(tmp_path)
    page = _run(tmp_path, with_note=False, with_merged=False)
    assert not page.exception, [e.message for e in page.exception]
    assert _count_listed(page) == 5
    note = next(c.value for c in page.caption if "没列出" in c.value)
    assert "1 个" in note


def test_show_more_lists_the_rest_and_can_be_collapsed(tmp_path: Path, monkeypatch) -> None:
    import ui.components.local_merged as mod

    _six_merged(tmp_path)
    old, mod.PROJECT_ROOT = mod.PROJECT_ROOT, tmp_path
    try:
        from streamlit.testing.v1 import AppTest

        page = AppTest.from_string(SCRIPT, default_timeout=30)
        page.run()
        next(b for b in page.button if b.label == "显示更多").click().run()
        assert not page.exception, [e.message for e in page.exception]
        assert _count_listed(page) == 6
        assert not any("没列出" in c.value for c in page.caption)
        next(b for b in page.button if b.label == "收起").click().run()
        assert _count_listed(page) == 5
    finally:
        mod.PROJECT_ROOT = old


def test_more_than_thirty_still_says_how_many_are_missing(tmp_path: Path, monkeypatch) -> None:
    """展开也有上限:超过 30 个时说明还差几个,并且不再给「显示更多」。"""
    import ui.components.local_merged as mod

    for i in range(31):
        merged = tmp_path / "outputs" / "merged" / f"m-{i:02d}"
        merged.mkdir(parents=True)
        (merged / "config.json").write_text("{}", encoding="utf-8")
        (merged / "model.safetensors").write_bytes(b"x")
    old, mod.PROJECT_ROOT = mod.PROJECT_ROOT, tmp_path
    try:
        from streamlit.testing.v1 import AppTest

        page = AppTest.from_string(SCRIPT, default_timeout=30)
        page.run()
        next(b for b in page.button if b.label == "显示更多").click().run()
        assert not page.exception, [e.message for e in page.exception]
        assert _count_listed(page) == 30
        note = next(c.value for c in page.caption if "没列出" in c.value)
        assert "1 个" in note and "最多" in note
        labels = [b.label for b in page.button]
        assert "显示更多" not in labels and "收起" in labels
    finally:
        mod.PROJECT_ROOT = old


def test_empty_registry_message_points_at_local_models_when_there_are_some():
    """注册表为空但本机有合并好的模型时,空态要说这件事(真实浏览器里看到的矛盾)。"""
    from ui.components.local_merged import empty_registry_message

    message = empty_registry_message(2)
    assert "2 个" in message and "本地已合并的模型" in message and "直接登记" in message


def test_empty_registry_message_without_local_models_keeps_the_training_route():
    from ui.components.local_merged import empty_registry_message

    message = empty_registry_message(0)
    assert "本地已合并的模型" not in message and "训练实验室" in message


def _titles(page) -> list[str]:
    return [m.value for m in page.markdown if " —— `" in m.value]


def test_title_line_says_whether_a_model_has_a_registration_record(tmp_path: Path) -> None:
    """R277：清单里登记过的和没登记的混在一起，名字后面直接标出来，不用逐条读说明。"""
    registered = _merged_with_note(tmp_path)
    (registered / "registry_note.json").write_text(
        json.dumps({"name": "MyModel", "version": 7, "registered_at": "2026-12-19 18:00"}),
        encoding="utf-8",
    )
    fresh = tmp_path / "outputs" / "merged" / "run-y"
    fresh.mkdir(parents=True)
    (fresh / "config.json").write_text("{}", encoding="utf-8")
    (fresh / "model.safetensors").write_bytes(b"x")
    page = _run(tmp_path, with_note=False, with_merged=False)
    assert not page.exception, [e.message for e in page.exception]
    titles = {m.value.split("**")[1]: m.value for m in page.markdown if " —— `" in m.value}
    assert "已登记" in titles["run-x"] and "outputs/merged/run-x" in titles["run-x"]
    assert "没有登记记录" in titles["run-y"]
    summary = next(c.value for c in page.caption if "列出" in c.value)
    assert "2 个" in summary and "1 个" in summary and "没有登记记录" in summary


def test_summary_says_so_when_every_listed_model_is_registered(tmp_path: Path) -> None:
    registered = _merged_with_note(tmp_path)
    (registered / "registry_note.json").write_text(
        json.dumps({"name": "MyModel", "version": 7, "registered_at": "2026-12-19 18:00"}),
        encoding="utf-8",
    )
    page = _run(tmp_path, with_note=False, with_merged=False)
    assert not page.exception, [e.message for e in page.exception]
    summary = next(c.value for c in page.caption if "列出" in c.value)
    assert "都已登记过" in summary and "没有登记记录" not in summary


def test_source_paths_inside_the_project_are_shown_relative(tmp_path: Path) -> None:
    """R278：合并来源里的绝对路径整段显示会把一行的后半截挤出去；项目内的改成相对路径。"""
    merged = _merged_with_note(tmp_path)
    (merged / "merge_source.json").write_text(
        json.dumps(
            {
                "adapter_dir": str(tmp_path / "outputs" / "sft" / "run-x"),
                "base_model": str(tmp_path / "hub" / "org" / "m-1"),
            }
        ),
        encoding="utf-8",
    )
    page = _run(tmp_path, with_note=False, with_merged=False)
    assert not page.exception, [e.message for e in page.exception]
    note = next(c.value for c in page.caption if "合并来源" in c.value)
    assert "`outputs/sft/run-x`" in note and str(tmp_path) not in note
    assert "…/org/m-1" in note


def test_source_paths_outside_the_project_are_shown_in_full(tmp_path: Path) -> None:
    merged = _merged_with_note(tmp_path)
    (merged / "merge_source.json").write_text(
        json.dumps({"adapter_dir": "/elsewhere/run-x", "base_model": "Qwen/Qwen3-1.7B"}),
        encoding="utf-8",
    )
    page = _run(tmp_path, with_note=False, with_merged=False)
    assert not page.exception, [e.message for e in page.exception]
    note = next(c.value for c in page.caption if "合并来源" in c.value)
    assert "`/elsewhere/run-x`" in note and "`Qwen/Qwen3-1.7B`" in note


COUNT_SCRIPT = SCRIPT.replace(
    "render_local_merged()", "st.markdown('COUNT=' + str(render_local_merged()))"
)


def _listed_count(tmp_path: Path) -> int:
    """组件回报的「本机合并产物总数」。"""
    from streamlit.testing.v1 import AppTest

    import ui.components.local_merged as mod

    old, mod.PROJECT_ROOT = mod.PROJECT_ROOT, tmp_path
    try:
        page = AppTest.from_string(COUNT_SCRIPT, default_timeout=30)
        page.run()
    finally:
        mod.PROJECT_ROOT = old
    return int(next(m.value for m in page.markdown if m.value.startswith("COUNT="))[6:])


def test_reported_count_is_the_real_number_of_merged_models(tmp_path: Path) -> None:
    """R279：真实浏览器里看到「本机已有 5 个合并好的模型」，清单里只有 1 个。
    回报的数必须是真实个数，不能是「一屏的条数」。"""
    _merged_with_note(tmp_path)
    assert _listed_count(tmp_path) == 1
    _six_merged(tmp_path)  # 同一目录再建 6 个,加上面的 run-x 一共 7 个
    assert _listed_count(tmp_path) == 7


def test_count_covers_models_beyond_the_list_limit(tmp_path: Path) -> None:
    """R280：清单最多列 30 个，回报的个数要包括没列出的（31 个就是 31）。"""
    for i in range(31):
        merged = tmp_path / "outputs" / "merged" / f"m-{i:02d}"
        merged.mkdir(parents=True)
        (merged / "config.json").write_text("{}", encoding="utf-8")
        (merged / "model.safetensors").write_bytes(b"x")
    assert _listed_count(tmp_path) == 31


def test_empty_state_says_at_least_when_the_list_limit_is_reached():
    """R286：清单最多取 31 个，超过时报的 31 只是下限，文案要说「至少」。"""
    from ui.components.local_merged import MAX_MORE, empty_registry_message

    exact = empty_registry_message(MAX_MORE)
    capped = empty_registry_message(MAX_MORE + 1)
    assert "至少" not in exact and f"本机已有 {MAX_MORE} 个" in exact, exact
    assert f"本机已有至少 {MAX_MORE + 1} 个" in capped, capped
    assert f"本机已有 {MAX_MORE} 个" in exact, exact
