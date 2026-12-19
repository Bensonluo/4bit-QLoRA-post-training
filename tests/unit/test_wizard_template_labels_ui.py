"""数据向导的模板下拉框给人看的名字（R298）。"""

import pytest

pytest.importorskip("streamlit")


def test_each_built_in_template_has_a_readable_label():
    """走查：下拉框里直接显示内部名 `entity_matching`，非专家看不懂。
    产品自带的三个模板都要有「中文名（一句说明）」。"""
    from src.data.wizard.templates import get_template
    from ui.components.wizard_labels import template_label

    for name, opening in (
        ("entity_matching", "实体匹配"),
        ("medical_entity", "医疗实体"),
        ("master_data", "主数据"),
    ):
        get_template(name)  # 模板确实存在，不是给一个不存在的名字配了标签
        label = template_label(name)
        assert label.startswith(opening), (name, label)
        assert label != name


def test_an_unregistered_template_still_shows_its_name():
    from ui.components.wizard_labels import template_label

    assert template_label("something_new") == "something_new"


def test_template_picker_label_avoids_internal_jargon():
    """「垂类模板」是行话（R1xx 已把同类说法从模型试用页清掉）。下拉框的标签写成「训练模板」。"""
    from pathlib import Path

    source = (
        Path(__file__).resolve().parents[2] / "ui" / "views" / "05_Data_Wizard.py"
    ).read_text()
    assert "垂类" not in source, "数据向导页不该出现「垂类」"
    assert '"训练模板",' in source


def test_template_picker_help_explains_templates_in_plain_words():
    """R301：下拉框的提示语写着「Alpaca 选择题」——不懂 ML 的工程师看不懂这个格式名。
    提示语直接说每个模板是什么。"""
    from pathlib import Path

    source = (
        Path(__file__).resolve().parents[2] / "ui" / "views" / "05_Data_Wizard.py"
    ).read_text()
    lines = source.splitlines()
    label_at = lines.index('        "训练模板",')
    help_line = next(line for line in lines[label_at:] if line.strip().startswith("help="))
    assert "Alpaca" not in help_line
