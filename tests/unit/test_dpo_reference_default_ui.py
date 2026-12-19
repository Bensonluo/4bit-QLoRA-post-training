"""DPO 参考模型的默认值（R306）。

DPO 的参考模型应该是正在训练的那个模型的起点（TRL 不传 ref_model 时就是复制策略模型）。
表单里默认选最小的那个模型（与底座不同），加上「选小的省显存」的提示，会把人引向一个
跑不通或语义不对的配置。
"""

from pathlib import Path

import pytest

pytest.importorskip("streamlit")

ROOT = Path(__file__).resolve().parents[2]

PREF_DATASET = "trl-lib/ultrafeedback_binarized"


def _dpo_page(tmp_path, monkeypatch):
    from streamlit.testing.v1 import AppTest

    import ui.config

    monkeypatch.setattr(ui.config, "PROJECT_ROOT", tmp_path)
    page = AppTest.from_file(str(ROOT / "ui/views/00_Training_Lab.py"), default_timeout=30).run()
    next(r for r in page.radio if r.label == "训练后技术").set_value("DPO").run()
    assert not page.exception, [e.message for e in page.exception]
    return page


def test_reference_model_defaults_to_the_base_model(tmp_path, monkeypatch):
    page = _dpo_page(tmp_path, monkeypatch)
    base = next(s for s in page.selectbox if s.label == "底座模型").value
    ref = next(s for s in page.selectbox if s.label == "参考模型")
    assert ref.value == base
    assert "省显存" not in (ref.help or ""), "参考模型不是用来省显存的"


def test_reference_help_states_the_rule(tmp_path, monkeypatch):
    page = _dpo_page(tmp_path, monkeypatch)
    ref = next(s for s in page.selectbox if s.label == "参考模型")
    assert "底座模型" in (ref.help or "")


class _RecordingRunner:
    """替身训练器：记录启动调用，报告没有进行中的训练。"""

    def __init__(self, launches, **_):
        self.launches = launches

    def list_active(self):
        return []

    def list_all_runs(self):
        return []

    def launch_training(self, **kwargs):
        self.launches.append(kwargs)
        return "run-1"


def _stub_runner(monkeypatch, launches):
    from src.tracking import runner as runner_mod

    monkeypatch.setattr(runner_mod, "TrainingRunner", lambda **kw: _RecordingRunner(launches, **kw))


def _click_start(page):
    next(b for b in page.button if b.label == "🚀 开始训练").click().run()


def test_a_reference_that_differs_from_the_base_needs_confirmation(tmp_path, monkeypatch):
    page = _dpo_page(tmp_path, monkeypatch)
    launches = []
    _stub_runner(monkeypatch, launches)
    next(t for t in page.text_input if "运行名" in t.label).input("dpo_ref_check")
    # R310：DPO 默认数据集会被契约体检挡下，换成偏好格式的数据集名
    next(t for t in page.text_input if "数据集" in t.label).input(PREF_DATASET)
    base = next(s for s in page.selectbox if s.label == "底座模型").value
    ref = next(s for s in page.selectbox if s.label == "参考模型")
    # options 是显示名「内部名 (体积)」，set_value 要传内部名
    ref.set_value(next(o.split(" (")[0] for o in ref.options if not o.startswith(base + " ")))
    _click_start(page)
    assert not page.exception, [e.message for e in page.exception]
    assert launches == [], "参考模型与底座不同、还没确认时不应启动"
    message = next(e.value for e in page.error if "参考模型" in e.value)
    assert "确认" in message
    box = next(c for c in page.checkbox if "参考模型" in c.label)
    box.check().run()
    _click_start(page)
    assert not page.exception, [e.message for e in page.exception]
    assert len(launches) == 1, "确认后放行"


def test_matching_reference_launches_without_confirmation(tmp_path, monkeypatch):
    page = _dpo_page(tmp_path, monkeypatch)
    launches = []
    _stub_runner(monkeypatch, launches)
    next(t for t in page.text_input if "运行名" in t.label).input("dpo_same_ref")
    next(t for t in page.text_input if "数据集" in t.label).input(PREF_DATASET)
    _click_start(page)
    assert not page.exception, [e.message for e in page.exception]
    assert len(launches) == 1
    assert not any("参考模型" in c.label for c in page.checkbox), "相同时不需要确认框"


def test_switching_the_reference_back_removes_the_confirmation(tmp_path, monkeypatch):
    page = _dpo_page(tmp_path, monkeypatch)
    launches = []
    _stub_runner(monkeypatch, launches)
    next(t for t in page.text_input if "运行名" in t.label).input("dpo_ref_fixed")
    next(t for t in page.text_input if "数据集" in t.label).input(PREF_DATASET)
    base = next(s for s in page.selectbox if s.label == "底座模型").value
    ref = next(s for s in page.selectbox if s.label == "参考模型")
    ref.set_value(next(o.split(" (")[0] for o in ref.options if not o.startswith(base + " ")))
    _click_start(page)
    assert any("参考模型" in c.label for c in page.checkbox)
    # 改回底座后提交（表单内的改动要点提交才生效）
    ref.set_value(base)
    _click_start(page)
    ref.set_value(base).run()
    assert not page.exception, [e.message for e in page.exception]
    assert len(launches) == 1, "改回相同后不需要确认，直接启动"
    assert not any("参考模型" in c.label for c in page.checkbox), "启动后确认框消失"
    assert not any("参考模型" in c.label for c in page.checkbox), "改回相同后确认框消失"
