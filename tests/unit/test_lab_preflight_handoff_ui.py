"""预检 → 训练表单继承（R185）：数据入口的预检通过后，训练表单带入它的结论。

此前训练表单的最大长度恒为 512，而预检默认按 2048 检查——同一份数据，用户在
数据入口确认过「2048 不截断」，到训练台却静默换了一个长度。本钉锁住：

- 停点为 preflight_passed 的任务：数据集路径、预检长度、可识别的底座进入表单；
- 非通过态（未预检 / blocked / warnings）不带入，表单默认值原样；
- tokenizer 不是表单可选的底座（本机目录、陌生名称）时不改底座；
- 预检长度变化时长度控件换一次新值，用户手改的值在预检不变时保留。
"""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import pytest

pytest.importorskip("streamlit")

from ui.components.preflight_handoff import (  # noqa: E402
    PreflightHandoff,
    resolve_preflight_handoff,
)


def _session(status, *, max_length=2048, tokenizer="Qwen/Qwen3-1.7B", version="v3"):
    return SimpleNamespace(
        session_id="s1",
        goal="匹配药品",
        dataset=SimpleNamespace(
            name="drugs",
            version=version,
            paths={"train": "/data/drugs-v3-train.jsonl"},
        ),
        training_preflight={
            "status": status,
            "max_length": max_length,
            "tokenizer": {"name_or_path": tokenizer},
        },
    )


class _FakeService:
    def __init__(self, sessions):
        self.sessions = sessions

    def load(self, session_id):
        if session_id not in self.sessions:
            raise KeyError(session_id)
        return self.sessions[session_id]


def _resolve(session, **kwargs):
    return resolve_preflight_handoff(
        "s1", "/unused", service_factory=lambda *_a, **_k: _FakeService({"s1": session}), **kwargs
    )


def test_passed_preflight_hands_over_length_dataset_and_base():
    handoff = _resolve(_session("passed"))
    assert handoff == PreflightHandoff(
        dataset_path="/data/drugs-v3-train.jsonl",
        max_length=2048,
        model_name="Qwen/Qwen3-1.7B",
        token="s1|v3|2048",
    )


@pytest.mark.parametrize("status", [None, "blocked", "warnings"])
def test_non_passed_states_hand_over_nothing(status):
    session = _session("passed")
    if status is None:
        session.training_preflight = None
    else:
        session.training_preflight = {**session.training_preflight, "status": status}
    assert _resolve(session) is None


def test_unreadable_or_missing_preflight_fields_hand_over_nothing():
    session = _session("passed")
    session.dataset = None
    assert _resolve(session) is None
    assert _resolve(_session("passed", max_length=0)) is None
    assert _resolve(_session("passed", max_length="2048")) is None


def test_store_failures_hand_over_nothing():
    def broken(*_a, **_k):
        raise OSError("task store unreadable")

    assert resolve_preflight_handoff("s1", "/unused", service_factory=broken) is None
    assert resolve_preflight_handoff(None, "/unused", service_factory=broken) is None


def _lab(monkeypatch, session):
    from streamlit.testing.v1 import AppTest

    import ui.components.preflight_handoff as module

    if session is not None:
        monkeypatch.setattr(
            module,
            "IntakeService",
            lambda *_a, **_k: _FakeService({"s1": session}),
        )
    app = AppTest.from_file(
        str(Path(__file__).resolve().parents[2] / "ui" / "app.py"), default_timeout=60
    )
    app.run()
    app.session_state["intake_id"] = "s1"
    app.switch_page("views/00_Training_Lab.py").run()
    assert not app.exception, [e.message for e in app.exception]
    return app


def _open_advanced(app):
    toggle = next(t for t in app.toggle if t.label == "高级参数")
    toggle.set_value(True).run()
    assert not app.exception, [e.message for e in app.exception]


def _length_box(app):
    return next(n for n in app.number_input if n.label == "最大长度")


def test_form_inherits_preflight_values(monkeypatch):
    app = _lab(monkeypatch, _session("passed"))
    dataset = next(t for t in app.text_input if t.label.startswith("数据集"))
    assert dataset.value == "/data/drugs-v3-train.jsonl"
    base = next(s for s in app.selectbox if s.label == "底座模型")
    assert base.value == "Qwen/Qwen3-1.7B"
    assert any("已带入「目标与数据」页" in c.value and "2048" in c.value for c in app.caption)
    _open_advanced(app)
    assert _length_box(app).value == 2048


def test_form_keeps_defaults_without_a_passed_preflight(monkeypatch):
    app = _lab(monkeypatch, _session("warnings"))
    from ui.config import MODEL_OPTIONS

    base = next(s for s in app.selectbox if s.label == "底座模型")
    assert base.value in MODEL_OPTIONS
    assert not any("已带入「目标与数据」页" in c.value for c in app.caption)
    _open_advanced(app)
    assert _length_box(app).value == 512


def test_local_directory_tokenizer_leaves_the_base_alone(monkeypatch):
    app = _lab(monkeypatch, _session("passed", tokenizer="/models/qwen3"))
    base = next(s for s in app.selectbox if s.label == "底座模型")
    from ui.config import MODEL_OPTIONS

    assert base.value in MODEL_OPTIONS


def test_edited_length_stays_until_the_preflight_changes(monkeypatch):
    app = _lab(monkeypatch, _session("passed"))
    _open_advanced(app)
    _length_box(app).set_value(1024).run()
    assert _length_box(app).value == 1024, "同一份预检不得覆盖用户手改的长度"
    app.switch_page("views/00_Training_Lab.py").run()
    _open_advanced(app)
    assert _length_box(app).value == 1024

    app.session_state["intake_id"] = "s1"
    import ui.components.preflight_handoff as module

    monkeypatch.setattr(
        module,
        "IntakeService",
        lambda *_a, **_k: _FakeService({"s1": _session("passed", max_length=4096)}),
    )
    app.switch_page("views/00_Training_Lab.py").run()
    assert not app.exception, [e.message for e in app.exception]
    _open_advanced(app)
    assert _length_box(app).value == 4096, "新的预检长度应替换旧值"
