"""训练实验室 GRPO「奖励函数」选项的中文名（R305）。

选项值仍是奖励引擎里的内部名（配置里的 `reward_funcs` 存的是它），
只把显示出来的文字换成中文。
"""

from pathlib import Path

import pytest

pytest.importorskip("streamlit")

ROOT = Path(__file__).resolve().parents[2]


def test_each_built_in_reward_has_a_readable_name():
    from ui.components.reward_labels import reward_label

    for name in ("format", "accuracy", "length", "cosine", "llm_judge"):
        label = reward_label(name)
        assert label != name and any("\u4e00" <= ch <= "\u9fff" for ch in label), name


def test_unknown_reward_keeps_its_name():
    from ui.components.reward_labels import reward_label

    assert reward_label("custom_reward") == "custom_reward"


def test_grpo_picker_shows_names_but_stores_internal_names(tmp_path, monkeypatch):
    from streamlit.testing.v1 import AppTest

    import ui.config

    monkeypatch.setattr(ui.config, "PROJECT_ROOT", tmp_path)
    page = AppTest.from_file(str(ROOT / "ui/views/00_Training_Lab.py"), default_timeout=30).run()
    next(r for r in page.radio if r.label == "训练后技术").set_value("GRPO").run()
    assert not page.exception, [e.message for e in page.exception]
    picker = next(m for m in page.multiselect if m.label == "奖励函数")
    assert picker.value == ["format", "accuracy"], "配置里存的仍是内部名"
    source = (ROOT / "ui/views/00_Training_Lab.py").read_text()
    call = source[source.index('"奖励函数",') :]
    call = call[: call.index(")\n")]
    assert "format_func=reward_label" in call
