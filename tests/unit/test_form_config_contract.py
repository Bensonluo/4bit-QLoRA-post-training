"""R313：训练表单写出的配置，必须能被对应训练脚本的加载器原样读回。

界面和脚本各自演进，字段名对不上时只有真实启动才会暴露（TypeError 发生在子进程里）。
这里把表单产出的 config_dict 直接喂给脚本的 `_load_config_from_yaml`，不启动训练。
"""

from __future__ import annotations

import importlib.util
from pathlib import Path

import pytest
import yaml

pytest.importorskip("streamlit")

ROOT = Path(__file__).resolve().parents[2]


def _load_script(name: str):
    spec = importlib.util.spec_from_file_location(f"contract_{name}", ROOT / "scripts" / name)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _launch_config(tmp_path, monkeypatch, technique: str) -> dict:
    from streamlit.testing.v1 import AppTest

    import ui.config

    monkeypatch.setattr(ui.config, "PROJECT_ROOT", tmp_path)
    page = AppTest.from_file(str(ROOT / "ui/views/00_Training_Lab.py"), default_timeout=30).run()
    next(r for r in page.radio if r.label == "训练后技术").set_value(technique).run()
    assert not page.exception, [e.message for e in page.exception]

    class _Runner:
        def list_active(self):
            return []

        def list_all_runs(self):
            return []

        def launch_training(self, **kwargs):
            self.kwargs = kwargs
            return "run-1"

    runner = _Runner()
    from src.tracking import runner as runner_mod

    monkeypatch.setattr(runner_mod, "TrainingRunner", lambda **kw: runner)
    next(t for t in page.text_input if "运行名" in t.label).input(f"contract_{technique}")
    if technique != "SFT":
        next(t for t in page.text_input if "数据集" in t.label).input("org/prompts")
    next(b for b in page.button if b.label == "🚀 开始训练").click().run()
    assert not page.exception, [e.message for e in page.exception]
    assert not page.error, [e.value for e in page.error]
    return runner.kwargs["config_dict"]


@pytest.mark.parametrize(
    "technique,script",
    [
        ("SFT", "FINANCE_SFT_CONFIG.from_yaml"),
        ("DPO", "train_dpo.py"),
        ("GRPO", "train_grpo.py"),
    ],
)
def test_form_config_loads_in_the_training_script(tmp_path, monkeypatch, technique, script):
    config = _launch_config(tmp_path, monkeypatch, technique)
    path = tmp_path / "config.yaml"
    path.write_text(yaml.dump(config, allow_unicode=True), encoding="utf-8")
    if script.endswith(".from_yaml"):  # SFT：config.sft.SFTConfig.from_yaml
        from config.sft import FINANCE_SFT_CONFIG

        loaded = FINANCE_SFT_CONFIG.from_yaml(str(path))
    else:
        loaded = _load_script(script)._load_config_from_yaml(str(path))
    model = getattr(loaded, "model_config", None) or loaded.model
    data = getattr(loaded, "data_config", None) or loaded.data
    assert model.name == config["model"]["name"]
    assert data.dataset_name == config["data"]["dataset_name"]


def _launch_config_advanced(tmp_path, monkeypatch, technique: str) -> dict:
    """高级参数展开 + 打开所有可选开关（注册 / 评判模型），配置项最多时的契约。"""
    from streamlit.testing.v1 import AppTest

    import ui.config

    monkeypatch.setattr(ui.config, "PROJECT_ROOT", tmp_path)
    page = AppTest.from_file(str(ROOT / "ui/views/00_Training_Lab.py"), default_timeout=30).run()
    next(r for r in page.radio if r.label == "训练后技术").set_value(technique).run()
    next(t for t in page.toggle).set_value(True).run()
    assert not page.exception, [e.message for e in page.exception]

    class _Runner:
        def list_active(self):
            return []

        def list_all_runs(self):
            return []

        def launch_training(self, **kwargs):
            self.kwargs = kwargs
            return "run-1"

    runner = _Runner()
    from src.tracking import runner as runner_mod

    monkeypatch.setattr(runner_mod, "TrainingRunner", lambda **kw: runner)
    next(t for t in page.text_input if "运行名" in t.label).input(f"adv_{technique}")
    if technique != "SFT":
        next(t for t in page.text_input if "数据集" in t.label).input("org/prompts")
    if technique == "GRPO":
        next(m for m in page.multiselect if "奖励" in m.label).set_value(
            ["format", "llm_judge"]
        ).run()
        next(t for t in page.text_input if "评判模型" in t.label).input(
            "Qwen/Qwen2.5-0.5B-Instruct"
        )
    else:
        next(c for c in page.checkbox if c.label == "训练后自动注册").check()
        next(c for c in page.checkbox if c.label == "注册前合并进底座").uncheck()
    next(b for b in page.button if b.label == "🚀 开始训练").click().run()
    assert not page.exception, [e.message for e in page.exception]
    assert not page.error, [e.value for e in page.error]
    return runner.kwargs["config_dict"]


@pytest.mark.parametrize("technique", ["SFT", "DPO", "GRPO"])
def test_advanced_form_config_round_trips(tmp_path, monkeypatch, technique):
    config = _launch_config_advanced(tmp_path, monkeypatch, technique)
    path = tmp_path / "advanced.yaml"
    path.write_text(yaml.dump(config, allow_unicode=True), encoding="utf-8")
    if technique == "SFT":
        from config.sft import FINANCE_SFT_CONFIG

        loaded = FINANCE_SFT_CONFIG.from_yaml(str(path))
        logging = loaded.logging
    else:
        script = "train_dpo.py" if technique == "DPO" else "train_grpo.py"
        loaded = _load_script(script)._load_config_from_yaml(str(path))
        logging = loaded.logging_config
    if technique == "GRPO":
        assert loaded.reward_config.judge_model == "Qwen/Qwen2.5-0.5B-Instruct"
        assert "llm_judge" in loaded.reward_config.reward_funcs
    else:
        assert logging.register_model is True
        assert logging.merge_before_register is False
        assert logging.registry_model_name == config["logging"]["registry_model_name"]


def _launch_config_cuda(tmp_path, monkeypatch, technique: str) -> dict:
    """表单里把运行平台选成 NVIDIA（4-bit QLoRA 分支）——本机不是 CUDA 也能从界面走到。"""
    from streamlit.testing.v1 import AppTest

    import ui.config

    monkeypatch.setattr(ui.config, "PROJECT_ROOT", tmp_path)
    page = AppTest.from_file(str(ROOT / "ui/views/00_Training_Lab.py"), default_timeout=30).run()
    page.segmented_control[0].set_value("NVIDIA (CUDA)").run()  # 运行平台
    next(r for r in page.radio if r.label == "训练后技术").set_value(technique).run()
    next(t for t in page.toggle).set_value(True).run()
    assert not page.exception, [e.message for e in page.exception]
    quant = next(r for r in page.radio if r.label == "模式")
    assert quant.value == "4-bit QLoRA", "CUDA + 高级：默认 4-bit QLoRA"

    class _Runner:
        def list_active(self):
            return []

        def list_all_runs(self):
            return []

        def launch_training(self, **kwargs):
            self.kwargs = kwargs
            return "run-1"

    runner = _Runner()
    from src.tracking import runner as runner_mod

    monkeypatch.setattr(runner_mod, "TrainingRunner", lambda **kw: runner)
    next(t for t in page.text_input if "运行名" in t.label).input(f"cuda_{technique}")
    if technique != "SFT":
        next(t for t in page.text_input if "数据集" in t.label).input("org/prompts")
    next(b for b in page.button if b.label == "🚀 开始训练").click().run()
    assert not page.exception, [e.message for e in page.exception]
    assert not page.error, [e.value for e in page.error]
    return runner.kwargs["config_dict"]


@pytest.mark.parametrize("technique", ["SFT", "DPO", "GRPO"])
def test_cuda_4bit_config_is_written_and_loads(tmp_path, monkeypatch, technique):
    config = _launch_config_cuda(tmp_path, monkeypatch, technique)
    assert config["model"]["quantization_bits"] == 4
    path = tmp_path / "cuda.yaml"
    path.write_text(yaml.dump(config, allow_unicode=True), encoding="utf-8")
    if technique == "SFT":
        from config.sft import FINANCE_SFT_CONFIG

        FINANCE_SFT_CONFIG.from_yaml(str(path))  # 不抛异常即可（本机非 CUDA 会自行关掉量化）
    else:
        _load_script(
            "train_dpo.py" if technique == "DPO" else "train_grpo.py"
        )._load_config_from_yaml(str(path))
