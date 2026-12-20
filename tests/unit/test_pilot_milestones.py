"""Pilot milestones: optional, local, allowlisted and never in the way of a task."""

import csv
import io
import json
from pathlib import Path

import pytest

from src.workbench import pilot_milestones
from src.workbench.pilot_milestones import EXPORT_FIELDS, MAX_EVENTS, PilotMilestones


class Clock:
    def __init__(self, start=1_000.0):
        self.now = start

    def __call__(self):
        return self.now


@pytest.fixture
def store(tmp_path):
    clock = Clock()
    service = PilotMilestones(tmp_path / "pilot", enabled=True, clock=clock)
    return service, clock


def test_recording_is_off_unless_the_environment_asks_for_it(monkeypatch, tmp_path):
    monkeypatch.delenv(pilot_milestones.ENV_FLAG, raising=False)
    assert not pilot_milestones.recording_enabled()
    off = PilotMilestones(tmp_path / "pilot")
    assert off.record("task-1", "first_upload", "reached")["status"] == "disabled"
    assert not (tmp_path / "pilot").exists()
    monkeypatch.setenv(pilot_milestones.ENV_FLAG, "1")
    assert pilot_milestones.recording_enabled()


def test_first_record_starts_the_clock_and_later_records_carry_elapsed_time(store):
    service, clock = store
    assert service.record("pilot", "installation", "reached")["status"] == "recorded"
    clock.now += 125
    outcome = service.record("task-1", "first_upload", "reached")
    assert outcome["milestone"]["elapsed_seconds"] == 125
    assert outcome["milestone"]["assistance"] == "independent"
    assert set(outcome["milestone"]) == set(EXPORT_FIELDS)


def test_repeated_refresh_does_not_duplicate_a_milestone(store):
    service, _ = store
    # A page rerun reports the same saved stage again; nothing is appended.
    assert service.record("task-1", "field_choice", "reached")["status"] == "recorded"
    for _ in range(4):
        assert service.record("task-1", "field_choice", "reached")["status"] == "duplicate"
    assert [row["stage"] for row in service.export_rows()] == ["field_choice"]


def test_deliberate_revision_revisits_an_earlier_stage_as_a_new_pass(store):
    service, _ = store
    service.record("task-1", "data_verification", "reached")
    service.record("task-1", "field_choice", "reached")
    rows = service.export_rows()
    assert [(row["pass"], row["stage"]) for row in rows] == [
        (0, "data_verification"),
        (1, "field_choice"),
    ]
    assert service.record("task-1", "data_verification", "reached")["milestone"]["pass"] == 1


def test_only_the_first_request_for_help_is_recorded_and_later_stages_are_assisted(store):
    service, _ = store
    service.record("task-1", "first_upload", "reached")
    assert service.record("task-1", "field_choice", "help")["milestone"]["assistance"] == "assisted"
    assert service.record("task-1", "field_choice", "help")["status"] == "duplicate"
    later = service.record("task-1", "data_verification", "reached")["milestone"]
    assert later["assistance"] == "assisted"
    # A decision reached on one's own before help stays independent.
    earlier = service.export_rows()[0]
    assert earlier["assistance"] == "independent"


def test_exit_is_recorded_once_and_returning_is_a_new_independent_pass(store):
    service, _ = store
    service.record("task-1", "data_verification", "reached")
    service.record("task-1", "data_verification", "help")
    left = service.record("task-1", "data_verification", "exit")["milestone"]
    assert left["event"] == "exit" and left["assistance"] == "abandoned"
    back = service.record("task-1", "data_verification", "reached")["milestone"]
    assert back["pass"] == 1 and back["assistance"] == "independent"


def test_two_tasks_keep_separate_progress(store):
    service, _ = store
    service.record("task-a", "handoff", "reached")
    other = service.record("task-b", "first_upload", "reached")["milestone"]
    assert other["pass"] == 0


@pytest.mark.parametrize(
    "call",
    [
        lambda service: service.record("task-1", "unknown_stage", "reached"),
        lambda service: service.record("task-1", "first_upload", "clicked"),
        lambda service: service.record("task-1", "first_upload", "help", assistance="unknown"),
    ],
)
def test_unknown_stage_event_or_category_is_rejected_before_writing(store, call):
    service, _ = store
    with pytest.raises(ValueError):
        call(service)
    assert service.export_rows() == []


def test_no_free_text_field_can_be_attached(store):
    service, _ = store
    with pytest.raises(TypeError):
        service.record("task-1", "first_upload", "reached", note="客户姓名测试客户甲")


def test_export_contains_only_the_allowlist_and_no_task_identity(store):
    service, _ = store
    service.record("session-secret-identifier-123", "first_upload", "reached")
    service.record("session-secret-identifier-123", "field_choice", "help")
    rows = service.export_rows()
    assert all(list(row) == list(EXPORT_FIELDS) for row in rows)
    text = service.export_csv()
    assert "session-secret-identifier-123" not in text
    reader = csv.reader(io.StringIO(text.lstrip("﻿")))
    assert next(reader) == list(EXPORT_FIELDS)
    assert len(list(reader)) == 2


@pytest.mark.parametrize("version", ["-1.0", "=cmd", "a b", "x" * 41, ""])
def test_workflow_version_cannot_carry_text_a_spreadsheet_would_evaluate(tmp_path, version):
    with pytest.raises(ValueError):
        PilotMilestones(tmp_path / "pilot", workflow_version=version)


def test_exported_cells_are_never_formula_like(store):
    service, _ = store
    service.record("task-1", "first_upload", "reached")
    for row in service.export_rows():
        for value in row.values():
            assert isinstance(value, int) or str(value)[:1] not in "=+-@"


def test_store_survives_reopening_with_the_same_pilot_id(tmp_path):
    first = PilotMilestones(tmp_path / "pilot", enabled=True, token=lambda n: "ab" * n)
    first.record("task-1", "first_upload", "reached")
    again = PilotMilestones(tmp_path / "pilot", enabled=True)
    assert again.record("task-1", "first_upload", "reached")["status"] == "duplicate"
    assert again.export_rows()[0]["pilot_id"] == "ab" * 8


def test_read_only_mode_records_nothing_and_writes_no_file(tmp_path):
    root = tmp_path / "pilot"
    PilotMilestones(root, enabled=True).record("task-1", "first_upload", "reached")
    before = (root / pilot_milestones.FILE_NAME).read_bytes()
    reader = PilotMilestones(root, enabled=True, read_only=True)
    assert reader.record("task-1", "field_choice", "reached")["status"] == "read_only"
    assert reader.status()["state"] == "read_only"
    assert len(reader.export_rows()) == 1
    assert (root / pilot_milestones.FILE_NAME).read_bytes() == before


def test_failed_write_is_reported_and_never_reaches_the_task(tmp_path):
    root = tmp_path / "pilot"
    root.mkdir()
    # A directory in place of the file: every write fails, and nothing may be lost.
    (root / pilot_milestones.FILE_NAME).mkdir()
    service = PilotMilestones(root, enabled=True)
    outcome = service.record("task-1", "first_upload", "reached")
    assert outcome["status"] == "failed"
    assert service.status()["state"] == "unreadable"
    assert service.export_rows() == []
    assert (root / pilot_milestones.FILE_NAME).is_dir()


def test_corrupt_file_is_not_overwritten_and_recording_stops(tmp_path):
    root = tmp_path / "pilot"
    root.mkdir()
    path = root / pilot_milestones.FILE_NAME
    path.write_text('{"version": 99, "events": [{"pilot_id": "keep-me"}]}', encoding="utf-8")
    service = PilotMilestones(root, enabled=True)
    assert service.record("task-1", "first_upload", "reached")["status"] == "failed"
    assert "keep-me" in path.read_text(encoding="utf-8")


def test_failed_write_keeps_the_previous_milestones(tmp_path, monkeypatch):
    service = PilotMilestones(tmp_path / "pilot", enabled=True)
    service.record("task-1", "first_upload", "reached")

    def refuse(*args):
        raise OSError("disk full")

    monkeypatch.setattr(Path, "replace", refuse)
    outcome = service.record("task-1", "field_choice", "reached")
    assert outcome["status"] == "failed" and "disk" not in str(outcome)
    assert [row["stage"] for row in service.export_rows()] == ["first_upload"]
    monkeypatch.undo()
    # The lost record can be offered again; it was not consumed.
    assert service.record("task-1", "field_choice", "reached")["status"] == "recorded"


def test_store_is_bounded(store):
    service, _ = store
    service.record("task-0", "installation", "reached")
    for index in range(MAX_EVENTS - 1):
        assert (
            service.record(
                f"task-{1 + index % 2}",
                "first_upload",
                "reached" if (index // 2) % 2 == 0 else "exit",
            )["status"]
            == "recorded"
        )
    assert service.record("task-1", "first_upload", "exit")["status"] == "full"
    assert len(service.export_rows()) == MAX_EVENTS


def test_every_task_stop_has_one_data_stage_and_no_later_stage_is_inferred():
    import src.workbench.pilot_milestones as module

    mapping = module._SESSION_STAGES
    assert set(mapping) == {
        "awaiting_analysis",
        "needs_business_answers",
        "needs_capability",
        "needs_recipe",
        "needs_data_revision",
        "needs_labels",
        "review_preview",
        "awaiting_full_data",
        "awaiting_full_validation",
        "needs_full_data_revision",
        "review_full_data",
        "awaiting_dataset_split",
        "ready_for_training_preflight",
        "preflight_passed",
    }
    # A prepared task has not made a decision, compared or accepted anything.
    assert set(mapping.values()) == {"first_upload", "field_choice", "data_verification"}
    assert mapping["preflight_passed"] == "data_verification"


def test_session_stage_follows_the_saved_task(tmp_path):
    from src.workbench.baseline_analysis import propose_baseline_analysis
    from src.workbench.intake_service import IntakeService
    from tests.unit.keyless_confirmation import confirm_inputs

    service = IntakeService(tmp_path / "intake")
    session = service.create("分类", "a.csv", "描述,答案\n杯子,质量\n".encode())
    assert pilot_milestones.stage_for_session(session) == "first_upload"
    analysis = propose_baseline_analysis(session, target_column="答案")
    session = confirm_inputs(service, session, analysis)
    assert pilot_milestones.stage_for_session(session) == "first_upload"
    session = service.apply_analysis(session, analysis, model="baseline-deterministic")
    assert pilot_milestones.stage_for_session(session) == "field_choice"
    session = service.confirm(session.session_id, session.revision)
    assert pilot_milestones.stage_for_session(session) == "data_verification"


def _run_cli(monkeypatch, tmp_path, *args):
    import sys

    from scripts import data_intake

    workbench = tmp_path / "workbench"
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "data_intake.py",
            "--store",
            str(workbench / "intake"),
            "--scoring-root",
            str(workbench / "scoring"),
            "--acceptance-root",
            str(workbench / "acceptance"),
            "--evaluation-root",
            str(workbench / "evaluations"),
            "--iteration-root",
            str(workbench / "iterations"),
            "--training-root",
            str(workbench / "training"),
            *map(str, args),
        ],
    )
    return data_intake.main()


def test_cli_records_and_exports_only_the_allowlist(monkeypatch, tmp_path, capsys):
    monkeypatch.setenv(pilot_milestones.ENV_FLAG, "1")
    for stage in ("first_upload", "field_choice"):
        assert (
            _run_cli(
                monkeypatch,
                tmp_path,
                "pilot-record",
                "--scope",
                "task-1",
                "--stage",
                stage,
                "--event",
                "reached",
            )
            == 0
        )
    assert (
        _run_cli(
            monkeypatch,
            tmp_path,
            "pilot-record",
            "--scope",
            "task-1",
            "--stage",
            "field_choice",
            "--event",
            "reached",
        )
        == 0
    )
    capsys.readouterr()
    assert _run_cli(monkeypatch, tmp_path, "pilot-export") == 0
    text = capsys.readouterr().out
    lines = text.lstrip("﻿").strip().splitlines()
    assert lines[0] == ",".join(EXPORT_FIELDS)
    assert len(lines) == 3 and "task-1" not in text
    capsys.readouterr()
    assert _run_cli(monkeypatch, tmp_path, "pilot-status") == 0
    status = json.loads(capsys.readouterr().out)
    assert status["events"] == 2 and status["state"] == "recording"


def test_cli_does_not_record_when_the_flag_is_off_and_never_writes_on_status(
    monkeypatch, tmp_path, capsys
):
    monkeypatch.delenv(pilot_milestones.ENV_FLAG, raising=False)
    assert (
        _run_cli(
            monkeypatch,
            tmp_path,
            "pilot-record",
            "--scope",
            "task-1",
            "--stage",
            "first_upload",
            "--event",
            "reached",
        )
        == 2
    )
    capsys.readouterr()
    assert _run_cli(monkeypatch, tmp_path, "pilot-status") == 0
    assert json.loads(capsys.readouterr().out)["state"] == "disabled"
    assert not (tmp_path / "workbench" / "pilot").exists()


def test_stale_page_and_concurrent_store_do_not_invent_or_lose_events(tmp_path):
    root = tmp_path / "pilot"
    first = PilotMilestones(root, enabled=True)
    second = PilotMilestones(root, enabled=True)
    first.record("task", "data_verification", "reached", revision=3)
    second.record("task", "initial_decision", "reached", revision=3)
    assert first.record("task", "data_verification", "reached", revision=3)["status"] == "duplicate"
    assert [row["stage"] for row in first.export_rows()] == [
        "data_verification",
        "initial_decision",
    ]
    assert first.record("task", "field_choice", "reached", revision=4)["milestone"]["pass"] == 1
    left = first.record("task", "field_choice", "exit", revision=4)["milestone"]
    assert left["pass"] == 1
    assert second.record("task", "field_choice", "reached", revision=4)["status"] == "duplicate"
    assert (
        second.record("task", "field_choice", "reached", revision=4, resume=True)["milestone"][
            "pass"
        ]
        == 2
    )


def test_invalid_event_values_are_not_exported(tmp_path):
    service = PilotMilestones(tmp_path / "pilot", enabled=True)
    service.record("task", "first_upload", "reached")
    state = json.loads(service.path.read_text())
    state["events"][0]["stage"] = "synthetic confidential example"
    service.path.write_text(json.dumps(state))
    reader = PilotMilestones(service.root, enabled=True)
    assert reader.status()["state"] == "unreadable"
    assert reader.export_rows() == []
