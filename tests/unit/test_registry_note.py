"""登记后在合并产物旁留一张登记便签(R252)。

Registry 页列本地合并模型时,要能说出「这个目录上次登记成了什么」,
否则同一个目录会被反复登记成多个版本。CLI 和页面都走 register_merged_model,
所以便签写在这一个入口上。
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest

pytest.importorskip("mlflow")


class _FakeTracker:
    active = True

    def __init__(self) -> None:
        self.calls: list[tuple[str, tuple[Any, ...]]] = []

    def start_run(self, **_: Any) -> None:
        self.calls.append(("start_run", ()))

    def log_params(self, params: Any) -> None:
        self.calls.append(("log_params", (params,)))

    def log_model(self, **kwargs: Any) -> str:
        self.calls.append(("log_model", (kwargs,)))
        return "runs:/abc/artifacts/model"

    def register_model(self, model_uri: str, name: str) -> dict[str, Any]:
        self.calls.append(("register_model", (model_uri, name)))
        return {"name": name, "version": 7, "current_stage": "No_Ne"}

    def transition_model_stage(self, **kwargs: Any) -> None:
        self.calls.append(("transition_model_stage", (kwargs,)))

    def end_run(self) -> None:
        self.calls.append(("end_run", ()))


@pytest.fixture
def fake_tracker(monkeypatch: pytest.MonkeyPatch) -> _FakeTracker:
    import src.tracking.mlflow_tracker as mt

    fake = _FakeTracker()
    monkeypatch.setattr(mt, "get_tracker", lambda _cfg: fake)
    return fake


def test_registering_leaves_a_note_next_to_the_model(
    tmp_path: Path, fake_tracker: _FakeTracker
) -> None:
    from src.tracking.registry import load_registry_note, register_merged_model

    merged = tmp_path / "merged" / "run-x"
    merged.mkdir(parents=True)
    (merged / "config.json").write_text("{}", encoding="utf-8")
    register_merged_model(model_dir=str(merged), name="MyModel", stage="Staging")

    note = load_registry_note(merged)
    assert note is not None
    assert note["name"] == "MyModel" and note["version"] == 7
    assert note["stage"] == "Staging" and note["registered_at"]


def test_no_note_means_never_registered_from_here(tmp_path: Path) -> None:
    from src.tracking.registry import load_registry_note

    assert load_registry_note(tmp_path) is None
    (tmp_path / "registry_note.json").write_text("{broken", encoding="utf-8")
    assert load_registry_note(tmp_path) is None


def test_a_note_that_cannot_be_written_does_not_fail_registration(
    tmp_path: Path, fake_tracker: _FakeTracker, monkeypatch: pytest.MonkeyPatch
) -> None:
    from src.tracking.registry import register_merged_model

    merged = tmp_path / "run-x"
    merged.mkdir()
    (merged / "config.json").write_text("{}", encoding="utf-8")

    def boom(self: Path, *_: object, **__: object) -> int:
        raise OSError("read-only filesystem")

    monkeypatch.setattr(Path, "write_text", boom)
    info = register_merged_model(model_dir=str(merged), name="MyModel", stage="None")
    assert info["version"] == 7


def test_failed_registration_leaves_no_note(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import src.tracking.mlflow_tracker as mt
    from src.tracking.registry import load_registry_note, register_merged_model

    broken = _FakeTracker()
    broken.log_model = lambda **_: None  # type: ignore[method-assign]
    monkeypatch.setattr(mt, "get_tracker", lambda _cfg: broken)
    merged = tmp_path / "run-x"
    merged.mkdir()
    (merged / "config.json").write_text("{}", encoding="utf-8")
    with pytest.raises(RuntimeError):
        register_merged_model(model_dir=str(merged), name="MyModel", stage="None")
    assert load_registry_note(merged) is None


def test_training_time_auto_registration_also_leaves_a_note(
    tmp_path: Path, fake_tracker: _FakeTracker, monkeypatch: pytest.MonkeyPatch
) -> None:
    from config.base import LoggingConfig
    from src.tracking import registry as reg
    from src.tracking.registry import load_registry_note, register_trained_model

    adapter = tmp_path / "run-x"
    adapter.mkdir()
    merged = tmp_path / "merged_run-x_Auto"  # 目录名带 run 名和登记名(R257)

    def fake_merge(*, adapter_dir: str, output_dir: str, **_: object) -> str:
        Path(output_dir).mkdir()
        (Path(output_dir) / "config.json").write_text("{}", encoding="utf-8")
        return output_dir

    monkeypatch.setattr(reg, "merge_adapter_to_dir", fake_merge)
    info = register_trained_model(
        adapter_dir=str(adapter),
        logging_config=LoggingConfig(
            use_mlflow=True,
            register_model=True,
            registry_model_name="Auto",
            merge_before_register=True,
            registry_stage="None",
        ),
        tracker=fake_tracker,
    )
    assert info["version"] == 7
    note = load_registry_note(merged)
    assert note is not None and note["name"] == "Auto" and note["version"] == 7
