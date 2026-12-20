"""B5 task-page section: save and reopen a pre-training decision."""

import pytest

pytest.importorskip("streamlit")

from src.workbench.baseline_scoring import BaselineScoringService
from tests.unit import test_intake_display_readonly_ui as readonly
from tests.unit import test_process_baseline_ui as baseline_ui

data_page = baseline_ui.data_page
frozen_page = baseline_ui.frozen_page
_open, _button, _texts = baseline_ui._open, baseline_ui._button, baseline_ui._texts
INSUFFICIENT = "insufficient_evidence"
TRIAL = "run_small_trial"


def _workbench(tmp_path):
    return tmp_path / "outputs" / "workbench"


def _entries(page_root):
    root = _workbench(page_root) / "pretraining-decisions"
    return sorted(path.name for path in root.glob("*.json")) if root.exists() else []


def _fill(page, label, value):
    area = next(item for item in page.text_input if item.label.startswith(label))
    area.input(value).run()


def _choose(page, label, option):
    box = next(item for item in page.selectbox if item.label == label)
    box.select(option).run()


def _save(page):
    _button(page, "记下这份决定").click().run()


def test_a_first_decision_is_saved_reopened_and_never_duplicated(frozen_page, tmp_path):
    service, session, page = frozen_page
    _open(page, session)
    assert any("还没有记录" in text for text in _texts(page))
    _choose(page, "决定", INSUFFICIENT)
    page.text_area(key=f"pd_reason_{session.session_id}").input("还没有现有流程的作答。").run()
    _fill(page, "缺什么证据", "现有流程在这道开发题上的答案")
    _fill(page, "下一步核查", "导出开发题交给现有流程作答后导入")
    _save(page)
    assert not page.exception
    assert any("已记录决定" in item.value for item in page.success)
    assert any("证据不足，暂不决定" in text for text in _texts(page))
    assert len(_entries(tmp_path)) == 1
    # Reopening, and pressing save again with the same content, add nothing.
    for _ in range(2):
        page.run()
    _save(page)
    assert len(_entries(tmp_path)) == 1
    # No worker or training record was started: the training store is untouched.
    assert not list((_workbench(tmp_path) / "training").rglob("*")) or all(
        path.is_dir() for path in (_workbench(tmp_path) / "training").rglob("*")
    )


def test_an_incomplete_decision_is_refused_with_the_missing_part(frozen_page, tmp_path):
    service, session, page = frozen_page
    _open(page, session)
    _choose(page, "决定", TRIAL)
    page.text_area(key=f"pd_reason_{session.session_id}").input("现有规则没有答上来。").run()
    _fill(page, "想验证什么", "小规模训练")
    _fill(page, "成功标准的目标", "3/4")
    _save(page)
    assert any("先取得一份现有流程评分" in item.value for item in page.error)
    assert not _entries(tmp_path)


def test_a_trial_decision_points_to_the_existing_training_preparation(frozen_page, tmp_path):
    service, session, page = frozen_page
    # A rule with no match leaves everything unanswered: a visible gap.
    _open(page, session)
    area = next(item for item in page.text_input if item.label == "规则")
    area.input("zzz-nothing").run()
    _button(page, "用规则作答开发题").click().run()
    assert not page.exception
    scores = BaselineScoringService(_workbench(tmp_path) / "baseline-scores").list_scores()
    assert len(scores) == 1
    option = scores[0]["score_id"]
    _choose(page, "依据的现有流程评分", option)
    assert any("成功标准草稿" in text and "0/1" in text for text in _texts(page))
    _choose(page, "决定", TRIAL)
    page.text_area(key=f"pd_reason_{session.session_id}").input("规则完全答不上来。").run()
    _fill(page, "想验证什么", "用已标注数据做小规模训练")
    _fill(page, "成功标准的目标", "开发题答对不低于 1/1")
    _save(page)
    assert not page.exception
    assert any("继续训练前检查" in text for text in _texts(page))
    assert any("不能接受的退步：未写明" in text for text in _texts(page))
    # The training form below is still the way in; nothing started by itself.
    training = _workbench(tmp_path) / "training"
    assert not [path for path in training.rglob("*") if path.is_file()]


def test_display_only_mode_shows_decisions_and_offers_no_form(tmp_path, monkeypatch):
    root = tmp_path / "workspace"
    service = readonly.IntakeService(root / readonly.INTAKE)
    session = baseline_ui._ready(service)
    readonly.configure(monkeypatch, root)
    page = readonly.direct()
    readonly.clean(page)
    _open(page, session)
    readonly.unchanged(root, readonly.snapshot(root))
    assert any("展示模式只浏览已有决定" in text for text in _texts(page))
    assert not [item for item in page.button if item.label == "记下这份决定"]
    assert not (root / "outputs/workbench/pretraining-decisions").exists()
