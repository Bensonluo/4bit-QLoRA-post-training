"""The workspace identifies each recent run and shows its recorded evidence."""

from datetime import datetime, timezone
from pathlib import Path

import pandas as pd
import pytest
from streamlit.testing.v1 import AppTest

ROOT = Path(__file__).resolve().parents[2]


def test_recent_runs_disambiguate_same_names_and_fall_back_to_available_loss(monkeypatch):
    from ui import queries
    from ui.components import workspace

    runs = pd.DataFrame(
        [
            {
                "run_id": "12345678aa000000",
                "tags.mlflow.runName": "same",
                "status": "FINISHED",
                "start_time": datetime(2026, 10, 22, 1, 2, tzinfo=timezone.utc),
                "metrics.train_loss": 0.0,
                "metrics.loss": 0.9,
            },
            {
                "run_id": "12345678bb000000",
                "tags.mlflow.runName": "same",
                "status": "FINISHED",
                "start_time": datetime(2026, 10, 22, 2, 3, tzinfo=timezone.utc),
                "metrics.train_loss": float("nan"),
                "metrics.loss": 0.125,
            },
            {
                "run_id": None,
                "tags.mlflow.runName": None,
                "status": "FAILED",
                "start_time": None,
                "metrics.train_loss": float("inf"),
                "metrics.loss": float("nan"),
            },
            # Prefix collisions outside the three visible rows still matter on the experiments page.
            {"run_id": "12345678ac000000", "tags.mlflow.runName": "other"},
        ]
    )
    monkeypatch.setattr(queries, "fetch_runs", lambda *_: runs)
    monkeypatch.setattr(workspace, "load_tasks", lambda: ([], 0))
    page = AppTest.from_file(str(ROOT / "ui/app.py"), default_timeout=30).run()
    assert not page.exception
    table = next(item.value for item in page.dataframe if "运行 ID" in item.value.columns)
    assert table["记录"].tolist() == ["same", "same", "未命名运行"]
    assert table["运行 ID"].tolist() == ["12345678aa", "12345678b", "未记录"]
    assert table["训练损失"].tolist() == ["0", "0.125", "—"]
    assert table["开始时间"].tolist() == [
        "2026-10-22 01:02:00（UTC）",
        "2026-10-22 02:03:00（UTC）",
        "未记录",
    ]
    assert any(item.label == "查看全部实验记录" for item in page.get("page_link"))


def test_start_time_does_not_invent_a_timezone():
    from ui.components.workspace import _start_time

    assert _start_time(datetime(2026, 10, 22, 1, 2)) == "2026-10-22 01:02:00（时区未记录）"
    assert _start_time("not a timestamp") == "未记录"


def test_short_ids_remain_distinct_when_one_id_is_prefix_of_another():
    from ui.components.workspace import _short_run_ids

    ids = ["abcdefgh", "abcdefghx12", "abcde"]
    assert _short_run_ids(pd.DataFrame({"run_id": ids})) == {
        "abcdefgh": "abcdefgh",
        "abcdefghx12": "abcdefghx",
        "abcde": "abcde",
    }


@pytest.mark.parametrize(
    ("source", "expected"),
    [(None, "本地实验"), ("", "本地实验"), ("  ", "本地实验"), ("evidence.json", "公开历史验证")],
)
def test_home_source_matches_experiment_detail_for_missing_and_nonempty_tags(
    monkeypatch, source, expected
):
    from ui import queries
    from ui.components import workspace

    runs = pd.DataFrame(
        [{"run_id": "12345678abcdef", "tags.evidence.source": source, "status": "FINISHED"}]
    )
    monkeypatch.setattr(queries, "fetch_runs", lambda *_: runs)
    monkeypatch.setattr(workspace, "load_tasks", lambda: ([], 0))
    page = AppTest.from_file(str(ROOT / "ui/app.py"), default_timeout=30).run()
    assert not page.exception
    table = next(item.value for item in page.dataframe if "运行 ID" in item.value.columns)
    assert table.loc[0, "来源"] == expected


def test_workspace_keeps_its_eight_character_floor_after_sharing_the_helper():
    """R275：任务总览改用共享的短前缀函数，原有下限（8）不能跟着训练页的 12 变。"""
    from ui.components.run_ids import TRAINING_MIN_PREFIX, distinct_run_id_prefixes

    ids = {"12345678aa0000000000000000000001", "12345678b00000000000000000000002"}
    assert distinct_run_id_prefixes(ids)["12345678aa0000000000000000000001"] == "12345678a"
    assert distinct_run_id_prefixes(ids, TRAINING_MIN_PREFIX)[
        "12345678aa0000000000000000000001"
    ] == ("12345678aa00")


def test_workspace_reads_task_records_once_and_renders_derived_next_action(tmp_path, monkeypatch):
    from streamlit.testing.v1 import AppTest

    from src.workbench.intake_service import IntakeService
    from src.workbench.task_next_action import TaskRecords
    from tests.unit.test_data_materialize import _full
    from ui import config, queries, runtime
    from ui.components import workspace

    service = IntakeService(tmp_path / "outputs/workbench/intake")
    session = _full(service)
    session = service.materialize_dataset(session.session_id, session.revision)
    session = session.model_copy(update={"training_preflight": {"status": "passed"}})
    sessions = [session]
    calls = []

    def fake_load_task_records(root, *, sessions, read_only):
        calls.append((str(root), len(sessions), read_only))
        return TaskRecords(store_errors=("training",))

    monkeypatch.setattr(config, "PROJECT_ROOT", tmp_path)
    monkeypatch.setattr(runtime, "DISPLAY_ONLY", True)
    monkeypatch.setattr(queries, "fetch_runs", lambda *_: pd.DataFrame())
    monkeypatch.setattr(workspace, "load_tasks", lambda: (sessions, 0))
    monkeypatch.setattr(workspace, "load_task_records", fake_load_task_records)
    page = AppTest.from_file(str(ROOT / "ui/app.py"), default_timeout=30).run()
    assert not page.exception
    assert calls == [(str(tmp_path), 1, True)]
    rendered = " ".join(
        str(getattr(getattr(item, "proto", None), "body", "")) for item in page.main
    )
    assert "核对变化并处理当前分支" in rendered


def test_home_calls_a_run_without_an_end_unfinished_not_running(monkeypatch):
    """R283 只改了实验页，首页的最近记录仍把 RUNNING 写成「运行中」。未结束的记录只要排进
    最近 3 条就会显示错。两页共用同一套叫法（R296）。"""
    from ui import queries
    from ui.components import workspace

    runs = pd.DataFrame(
        [
            {"run_id": "12345678aa000000", "status": "RUNNING", "tags.mlflow.runName": "stale"},
            {"run_id": "12345678bb000000", "status": "KILLED", "tags.mlflow.runName": "stopped"},
            {"run_id": "12345678cc000000", "status": "FINISHED", "tags.mlflow.runName": "ok"},
        ]
    )
    monkeypatch.setattr(queries, "fetch_runs", lambda *_: runs)
    monkeypatch.setattr(workspace, "load_tasks", lambda: ([], 0))
    page = AppTest.from_file(str(ROOT / "ui/app.py"), default_timeout=30).run()
    assert not page.exception
    table = next(item.value for item in page.dataframe if "运行 ID" in item.value.columns)
    assert table["状态"].tolist() == ["未结束", "已中断", "已完成"]
