"""双数据门互指路牌（R133）：00_Training_Lab / 05_Data_Wizard → 07_Data_Intake。

R130 轮审计证实：07 是首页推荐的旅程首步（hero 按钮 + 旅程格），但 00 与 05
两页对 07 **零提及**——习惯直回这两页的用户永远看不到引导式路径的存在。
本轮在两页加 caption 路牌 + 「🚪 去数据入口」接线按钮。落点约束：
00 的 dataset 输入在 st.form 内（表单禁普通按钮），路牌置于表单开始前；
05 置于顶部 caption 后、依赖导入守卫前（无依赖时也可见）。
"""

import re
from pathlib import Path

import pytest

pytest.importorskip("streamlit")

UI = Path(__file__).resolve().parents[2] / "ui"
INTAKE_TITLE = "先说业务目标，再看数据"  # 07 页 st.title 原文（07_Data_Intake.py:40）
DOOR_BUTTON = "🚪 去目标与数据"


def _nav_and_run(page_path: str):
    """从 app.py 入口导航到目标页并运行：保证页面在多页应用真实上下文中渲染。"""
    from streamlit.testing.v1 import AppTest

    page = AppTest.from_file(str(UI / "app.py"), default_timeout=60)
    page.run()
    assert not page.exception, [e.message for e in page.exception]
    page.switch_page(page_path).run()
    assert not page.exception, [e.message for e in page.exception]
    return page


def test_training_lab_signposts_guided_intake():
    """00 路牌钉：配置表单前 caption 点名两扇数据门 + 按钮真实切到 07。"""
    page = _nav_and_run("views/00_Training_Lab.py")
    captions = " ".join(c.value for c in page.caption)
    assert "数据还没准备好" in captions, "路牌必须回应「表单里数据集从哪来」的即时困惑"
    assert "目标与数据" in captions and "数据向导" in captions
    button = next(b for b in page.button if b.label == DOOR_BUTTON)
    assert not button.disabled
    button.click().run()
    assert not page.exception, [e.message for e in page.exception]
    assert any(t.value == INTAKE_TITLE for t in page.title), "点击必须真实切到 07 数据入口"


def test_wizard_signposts_guided_intake():
    """05 路牌钉：顶部 caption 区分两扇门定位 + 按钮真实切到 07。"""
    page = _nav_and_run("views/05_Data_Wizard.py")
    captions = " ".join(c.value for c in page.caption)
    assert "你找对了" in captions, "路牌必须先确认用户没走错门（有表直转就是本页）"
    assert "目标与数据" in captions
    button = next(b for b in page.button if b.label == DOOR_BUTTON)
    assert not button.disabled
    button.click().run()
    assert not page.exception, [e.message for e in page.exception]
    assert any(t.value == INTAKE_TITLE for t in page.title), "点击必须真实切到 07 数据入口"


def test_every_page_sets_a_chinese_tab_title_matching_its_sidebar_name():
    """R297：数据向导的页签写的是英文「Data Wizard」，侧边栏写的是「数据向导」。
    每一页都在自己的脚本里设置页签标题（全站约定），标题要和导航里的页名一致。"""
    nav = (UI / "app.py").read_text()
    for path in sorted((UI / "views").glob("*.py")):
        source = path.read_text()
        if (
            "st.navigation" in nav
            and "st.Page(" not in source
            and "st.set_page_config" not in source
        ):
            continue  # 不是独立页面（组件或辅助模块）
        titles = re.findall(r'page_title="([^"]+)"', source)
        assert titles, f"{path.name} 没有设置页签标题"
        for title in titles:
            assert title == "TuneSmith — 业务模型工作台" or re.search(r"[\u4e00-\u9fff]", title), (
                f"{path.name} 的页签标题不是中文：{title}"
            )


def test_pages_call_the_data_wizard_by_its_sidebar_name():
    """R303：侧边栏叫「数据向导」，页内却写「数据向导（Data Wizard）」「数据向导 · Data Wizard」。
    同一个页面在全站只用一个名字。"""
    views = Path(__file__).resolve().parents[2] / "ui" / "views"
    offenders = {
        f"{path.name}": mark
        for path in sorted(views.glob("*.py"))
        for mark in ("数据向导（Data Wizard）", "数据向导 · Data Wizard")
        if mark in path.read_text()
    }
    assert not offenders
