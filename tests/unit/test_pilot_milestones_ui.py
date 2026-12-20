"""The pilot milestone record is optional, local and never in the way of a task."""

import json

import pytest

pytest.importorskip("streamlit")

from src.workbench.intake_service import IntakeService
from src.workbench.pilot_milestones import ENV_FLAG, FILE_NAME
from tests.unit.test_intake_display_readonly_ui import (
    CSV,
    INTAKE,
    clean,
    configure,
    direct,
    snapshot,
    unchanged,
)

PILOT = "outputs/workbench/pilot"
# Synthetic private-looking values and columns; none may reach the record.
SENSITIVE = "客户手机号,客户姓名,合同编号,描述,类别\n138****TEST,测试客户甲,TEST-CONTRACT-9001,杯子破损,质量\n".encode()


def store(root):
    return IntakeService(root / INTAKE)


def milestones(root):
    path = root / PILOT / FILE_NAME
    return json.loads(path.read_text(encoding="utf-8"))["events"] if path.exists() else None


def open_task(monkeypatch, root, session, *, display=False):
    configure(monkeypatch, root, display=display)
    monkeypatch.setenv(ENV_FLAG, "1")
    page = direct()
    clean(page)
    page.selectbox(key="intake_select").select(session.session_id).run()
    return page


def test_off_by_default_the_task_page_shows_nothing_and_writes_nothing(monkeypatch, tmp_path):
    root = tmp_path / "workspace"
    session = store(root).create("分类", "a.csv", CSV)
    configure(monkeypatch, root, display=False)
    monkeypatch.delenv(ENV_FLAG, raising=False)
    page = direct()
    clean(page)
    page.selectbox(key="intake_select").select(session.session_id).run()
    clean(page)
    assert not any("试点里程碑" in item.label for item in page.expander)
    # Local mode may create its own task stores; the pilot record is not among them.
    assert not (root / PILOT).exists()


def test_refresh_records_a_stage_once_and_export_holds_only_allowed_fields(monkeypatch, tmp_path):
    root = tmp_path / "workspace"
    session = store(root).create("按客户手机号分类", "客户合同明细.csv", SENSITIVE)
    page = open_task(monkeypatch, root, session)
    first = milestones(root)
    assert [event["stage"] for event in first] == ["installation", "first_upload"]
    for _ in range(3):
        page.run()
        clean(page)
    assert milestones(root) == first
    from src.workbench.pilot_milestones import EXPORT_FIELDS, PilotMilestones

    stored = milestones(root)
    assert all(list(event) == list(EXPORT_FIELDS) for event in stored)
    blob = json.dumps(stored, ensure_ascii=False) + PilotMilestones(root / PILOT).export_csv()
    for secret in (
        "138****TEST",
        "测试客户甲",
        "TEST-CONTRACT-9001",
        "客户手机号",
        "客户姓名",
        "合同编号",
        "客户合同明细.csv",
        session.session_id,
    ):
        assert secret not in blob
        assert (
            secret
            not in (root / PILOT / FILE_NAME).read_text(encoding="utf-8").split('"scopes"')[0]
        )


def test_help_and_exit_are_explicit_observer_actions(monkeypatch, tmp_path):
    root = tmp_path / "workspace"
    session = store(root).create("分类", "a.csv", CSV)
    page = open_task(monkeypatch, root, session)
    next(b for b in page.button if b.key == "pilot-help").click().run()
    clean(page)
    events = milestones(root)
    assert [(event["event"], event["assistance"]) for event in events[-1:]] == [
        ("help", "assisted")
    ]
    next(b for b in page.button if b.key == "pilot-exit").click().run()
    clean(page)
    # Rerendering is not a return; the observer explicitly resumes.
    assert milestones(root)[-1]["event"] == "exit"
    page.run()
    assert milestones(root)[-1]["event"] == "exit"
    next(b for b in page.button if b.key == "pilot-resume").click().run()
    assert [event["event"] for event in milestones(root)][-2:] == ["exit", "reached"]
    last = milestones(root)[-1]
    assert last["event"] == "reached" and last["pass"] == 1


def test_display_mode_browses_the_record_without_writing(monkeypatch, tmp_path):
    root = tmp_path / "workspace"
    session = store(root).create("分类", "a.csv", CSV)
    open_task(monkeypatch, root, session)  # a pilot record made earlier, locally
    before = snapshot(root)
    page = open_task(monkeypatch, root, session, display=True)
    clean(page)
    assert any("展示环境只浏览" in item.value for item in page.caption)
    assert not any(b.key in {"pilot-help", "pilot-exit"} for b in page.button)
    unchanged(root, before)


def test_failed_write_keeps_the_task_page_working(monkeypatch, tmp_path):
    root = tmp_path / "workspace"
    session = store(root).create("分类", "a.csv", CSV)
    (root / PILOT).mkdir(parents=True)
    (root / PILOT / FILE_NAME).mkdir()  # unwritable: a directory sits where the file goes
    page = open_task(monkeypatch, root, session)
    clean(page)
    assert any("任务功能不受影响" in item.value for item in page.warning)
    assert any(item.value == session.goal for item in page.title)
    assert (root / PILOT / FILE_NAME).is_dir()


def test_corrupt_record_is_reported_and_left_alone(monkeypatch, tmp_path):
    root = tmp_path / "workspace"
    session = store(root).create("分类", "a.csv", CSV)
    (root / PILOT).mkdir(parents=True)
    (root / PILOT / FILE_NAME).write_text("{not json", encoding="utf-8")
    page = open_task(monkeypatch, root, session)
    clean(page)
    assert any("无法读取" in item.value for item in page.warning)
    assert (root / PILOT / FILE_NAME).read_text(encoding="utf-8") == "{not json"
    assert not any(b.key in {"pilot-help", "pilot-exit"} for b in page.button)


def test_a_revision_that_keeps_the_stage_adds_no_milestone(monkeypatch, tmp_path):
    root = tmp_path / "workspace"
    service = store(root)
    session = service.create("分类", "a.csv", CSV)
    open_task(monkeypatch, root, session)
    assert milestones(root)[-1]["stage"] == "first_upload"
    session = service.answer(session.session_id, "补充：答案以复核为准")
    page = direct()
    page.selectbox(key="intake_select").select(session.session_id).run()
    clean(page)
    stages = [event["stage"] for event in milestones(root)]
    assert stages.count("first_upload") == 1
    assert len(milestones(root)) == 2
