"""Returning users resume their latest task from the first screen of the workspace."""

import sqlite3

import pytest

pytest.importorskip("streamlit")

from src.workbench.intake_service import IntakeService
from tests.unit.test_home_journey_progress_ui import boot
from ui.components.task_state import resume_task

ROWS = "描述,答案\n杯子破损,质量\n何时发货,物流\n"
LONG_GOAL = "根据客户第一次咨询的内容判断售后问题属于哪一个业务类别并转交对应团队"


def service_at(tmp_path):
    return IntakeService(tmp_path / "outputs/workbench/intake")


def new_task(service, goal, name):
    return service.create(goal, name, ROWS.encode())


def resume_button(page):
    return next((item for item in page.button if item.key == "ts-resume-task"), None)


def snapshot_digest(service, session_id):
    with sqlite3.connect(service.database) as db:
        return db.execute(
            "SELECT revision, snapshot FROM sessions WHERE id=?", (session_id,)
        ).fetchone()


def test_first_screen_resumes_the_most_recently_updated_task(monkeypatch, tmp_path):
    service = service_at(tmp_path)
    first = new_task(service, "判断咨询类别", "first.csv")
    second = new_task(service, "识别退换货原因", "second.csv")
    # The older task is worked on last, so it — not the newest creation — is resumed.
    service.answer(first.session_id, "补充说明：答案以客服复核为准")
    before = snapshot_digest(service, first.session_id)
    page = boot(monkeypatch, tmp_path)
    assert not page.exception
    button = resume_button(page)
    assert button is not None and not button.disabled
    assert "判断咨询类别" in button.label
    assert not any(
        "识别退换货原因" in item.label
        for item in page.button
        if item.key != f"open-{second.session_id}"
    )
    button.click().run()
    assert not page.exception
    assert page.session_state["intake_id"] == first.session_id
    assert any(item.value == "判断咨询类别" for item in page.title)
    assert snapshot_digest(service, first.session_id) == before
    assert service.load(second.session_id).revision == second.revision


def test_create_task_stays_available_next_to_resume(monkeypatch, tmp_path):
    service = service_at(tmp_path)
    session = new_task(service, "判断咨询类别", "tickets.csv")
    page = boot(monkeypatch, tmp_path)
    assert resume_button(page) is not None
    next(b for b in page.button if b.label == "创建业务任务").click().run()
    assert not page.exception
    assert "intake_id" not in page.session_state
    assert service.load(session.session_id).revision == session.revision


def test_new_user_keeps_the_sample_first_first_screen(monkeypatch, tmp_path):
    page = boot(monkeypatch, tmp_path)
    assert resume_button(page) is None
    create = next(b for b in page.button if b.label == "创建业务任务")
    assert create and not create.disabled
    assert any("先说业务目标" in item.value for item in page.markdown)


def test_many_tasks_keep_search_paging_and_per_task_actions(monkeypatch, tmp_path):
    service = service_at(tmp_path)
    for index in range(6):
        new_task(service, f"任务目标 {index}", f"tickets-{index}.csv")
    page = boot(monkeypatch, tmp_path)
    assert not page.exception
    assert "任务目标 5" in resume_button(page).label
    assert any(item.label == "筛选业务任务" for item in page.text_input)
    assert any(item.label == "任务页码" for item in page.selectbox)
    assert sum(1 for item in page.button if item.key.startswith("open-")) == 4
    assert len({item.key for item in page.button}) == len(page.button)


def test_corrupt_item_does_not_change_which_readable_task_is_resumed(monkeypatch, tmp_path):
    service = service_at(tmp_path)
    session = new_task(service, "判断咨询类别", "tickets.csv")
    with sqlite3.connect(service.database) as db:
        db.execute("INSERT INTO sessions VALUES (?, ?, ?)", ("broken", 0, "not-json"))
    page = boot(monkeypatch, tmp_path)
    assert not page.exception
    assert any("1 个任务快照" in item.value for item in page.warning)
    assert "判断咨询类别" in resume_button(page).label
    resume_button(page).click().run()
    assert page.session_state["intake_id"] == session.session_id


def test_identical_titles_remain_distinct_tasks(monkeypatch, tmp_path):
    service = service_at(tmp_path)
    first = new_task(service, "判断咨询类别", "a.csv")
    second = new_task(service, "判断咨询类别", "b.csv")
    page = boot(monkeypatch, tmp_path)
    assert not page.exception
    keys = [item.key for item in page.button]
    assert f"open-{first.session_id}" in keys and f"open-{second.session_id}" in keys
    assert len(keys) == len(set(keys))
    resume_button(page).click().run()
    assert page.session_state["intake_id"] == second.session_id


def test_long_goal_is_kept_to_one_short_label(monkeypatch, tmp_path):
    service = service_at(tmp_path)
    new_task(service, LONG_GOAL, "tickets.csv")
    page = boot(monkeypatch, tmp_path)
    label = resume_button(page).label
    assert label.startswith("继续「") and label.endswith("…」") and len(label) <= 34
    assert any(LONG_GOAL in item.value for item in page.caption)


def test_display_only_visit_offers_no_resume_action(monkeypatch, tmp_path):
    service = service_at(tmp_path)
    session = new_task(service, "判断咨询类别", "tickets.csv")
    before = snapshot_digest(service, session.session_id)
    page = boot(monkeypatch, tmp_path, display=True)
    assert not page.exception
    assert resume_button(page) is None
    assert any(item.label == "浏览最近创建的任务" for item in page.button)
    assert snapshot_digest(service, session.session_id) == before


def test_only_readable_candidates_are_considered():
    from types import SimpleNamespace

    assert resume_task([]) is None
    broken = SimpleNamespace(goal="not a task")
    assert resume_task([broken]) is None


def test_resume_choice_is_deterministic_on_ties_and_orders_unknown_times_last(tmp_path):
    service = service_at(tmp_path)
    first = new_task(service, "较早更新", "a.csv")
    second = new_task(service, "最近更新", "b.csv")
    same_time = "2026-12-20T00:00:00+00:00"
    tied_first = first.model_copy(update={"updated_at": same_time})
    tied_second = second.model_copy(update={"updated_at": same_time})
    older = first.model_copy(update={"updated_at": "2026-12-19T00:00:00+00:00"})
    unknown = second.model_copy(update={"updated_at": ""})
    assert resume_task([older, second]) is second
    assert resume_task([tied_first, tied_second]) is tied_first
    assert resume_task([tied_second, tied_first]) is tied_second
    assert resume_task([unknown, older]) is older
    assert resume_task([unknown]) is unknown
