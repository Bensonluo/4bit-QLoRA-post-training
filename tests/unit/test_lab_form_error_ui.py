"""训练表单提交失败的提示(R253)。

运行名是本页最常撞上的第一道错:中文、空格、空值都会被拦。非专家看到的却是
英文一句「Run name may only contain …」。另外表单内的改动要点提交才生效,
红框在用户改字段时不会消失——这要提前说清,否则像是「改了也没用」。
"""

from __future__ import annotations

import pytest

pytest.importorskip("streamlit")

from tests.unit.test_lab_progressive_disclosure_ui import _boot_lab_page  # noqa: E402


def _submit_with_run_name(tmp_path, monkeypatch, run_name: str):
    page = _boot_lab_page(tmp_path, monkeypatch)
    box = next(t for t in page.text_input if "运行名" in t.label)
    box.input(run_name)
    next(b for b in page.button if b.label == "🚀 开始训练").click().run()
    return page


@pytest.mark.parametrize(
    "bad_name, expected",
    [
        ("第一次训练", "只能用英文字母、数字、下划线和短横线"),
        ("", "运行名不能为空"),
    ],
)
def test_bad_run_name_is_explained_in_chinese(tmp_path, monkeypatch, bad_name, expected):
    page = _submit_with_run_name(tmp_path, monkeypatch, bad_name)
    assert not page.exception, [e.message for e in page.exception]
    message = next(e.value for e in page.error if "运行名" in e.value)
    assert expected in message, message
    assert "Run name" not in message


def test_an_error_says_that_changes_need_another_submit(tmp_path, monkeypatch):
    page = _submit_with_run_name(tmp_path, monkeypatch, "第一次训练")
    hint = next(c.value for c in page.caption if "再点一次" in c.value)
    assert "开始训练" in hint


def test_activity_tab_still_renders_after_a_blocked_submit(tmp_path, monkeypatch):
    """R273：提交被拦下后切到「训练动态」是一片空白——拦截用了 st.stop()，
    把后面整个标签页的内容也截掉了。拦下的只是这一次启动，不是整页。"""
    page = _submit_with_run_name(tmp_path, monkeypatch, "第一次训练")
    assert page.error, "前提：这次提交被拦下"
    assert any("训练动态" in h.value for h in page.subheader), "训练动态的标题必须还在"
    assert any("暂无训练运行记录" in i.value for i in page.info), "空清单提示必须还在"
