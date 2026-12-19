"""R310：DPO/GRPO 用 SFT 默认数据集时，提交前挡下并说明各自需要的字段。"""

from pathlib import Path

import pytest

pytest.importorskip("streamlit")

ROOT = Path(__file__).resolve().parents[2]


def _technique_page(tmp_path, monkeypatch, name):
    from streamlit.testing.v1 import AppTest

    import ui.config

    monkeypatch.setattr(ui.config, "PROJECT_ROOT", tmp_path)
    page = AppTest.from_file(str(ROOT / "ui/views/00_Training_Lab.py"), default_timeout=30).run()
    next(r for r in page.radio if r.label == "训练后技术").set_value(name).run()
    assert not page.exception, [e.message for e in page.exception]
    return page


def _stub_runner(monkeypatch, launches):
    class _Runner:
        def list_active(self):
            return []

        def list_all_runs(self):
            return []

        def launch_training(self, **kwargs):
            launches.append(kwargs)
            return "run-1"

    from src.tracking import runner as runner_mod

    monkeypatch.setattr(runner_mod, "TrainingRunner", lambda **kw: _Runner())


@pytest.mark.parametrize("technique,field", [("DPO", "chosen"), ("GRPO", "prompt")])
def test_default_dataset_is_blocked_before_launch(tmp_path, monkeypatch, technique, field):
    page = _technique_page(tmp_path, monkeypatch, technique)
    launches = []
    _stub_runner(monkeypatch, launches)
    next(t for t in page.text_input if "运行名" in t.label).input(f"ds_gate_{technique}")
    next(b for b in page.button if b.label == "🚀 开始训练").click().run()
    assert not page.exception, [e.message for e in page.exception]
    assert launches == []
    assert page.error and any(field in e.value for e in page.error)


def test_sft_default_is_untouched(tmp_path, monkeypatch):
    page = _technique_page(tmp_path, monkeypatch, "SFT")
    box = next(t for t in page.text_input if "数据集" in t.label)
    assert box.value == "yahma/alpaca-cleaned"
    assert "HF" not in box.label


def test_reward_picker_names_the_fields_it_needs(tmp_path, monkeypatch):
    page = _technique_page(tmp_path, monkeypatch, "GRPO")
    picker = next(m for m in page.multiselect if "奖励" in m.label)
    assert "answer" in picker.help and "reference" in picker.help


def test_grpo_file_without_answer_is_blocked_when_accuracy_is_selected(tmp_path, monkeypatch):
    import json

    path = tmp_path / "g.json"
    path.write_text(json.dumps([{"prompt": "Q"}] * 2), encoding="utf-8")
    page = _technique_page(tmp_path, monkeypatch, "GRPO")
    launches = []
    _stub_runner(monkeypatch, launches)
    next(t for t in page.text_input if "运行名" in t.label).input("grpo_no_answer")
    next(t for t in page.text_input if "数据集" in t.label).input(str(path))
    picker = next(m for m in page.multiselect if "奖励" in m.label)
    picker.set_value(["accuracy"]).run()

    next(b for b in page.button if b.label == "🚀 开始训练").click().run()
    assert not page.exception, [e.message for e in page.exception]
    assert launches == []
    assert page.error and any("answer" in e.value for e in page.error)


def _grpo_page_ready_to_launch(tmp_path, monkeypatch, name):
    page = _technique_page(tmp_path, monkeypatch, "GRPO")
    launches = []
    _stub_runner(monkeypatch, launches)
    next(t for t in page.text_input if "运行名" in t.label).input(name)
    next(t for t in page.text_input if "数据集" in t.label).input("org/prompts")
    picker = next(m for m in page.multiselect if "奖励" in m.label)
    picker.set_value(["format", "llm_judge"]).run()
    assert not page.exception, [e.message for e in page.exception]
    return page, launches


def test_llm_judge_without_a_judge_model_is_blocked(tmp_path, monkeypatch):
    page, launches = _grpo_page_ready_to_launch(tmp_path, monkeypatch, "grpo_no_judge")
    assert any("评判模型" in t.label for t in page.text_input)
    next(b for b in page.button if b.label == "🚀 开始训练").click().run()
    assert not page.exception, [e.message for e in page.exception]
    assert launches == []
    assert page.error and any("评判模型" in e.value for e in page.error)


def test_llm_judge_with_a_judge_model_launches_and_passes_it(tmp_path, monkeypatch):
    page, launches = _grpo_page_ready_to_launch(tmp_path, monkeypatch, "grpo_with_judge")
    next(t for t in page.text_input if "评判模型" in t.label).input("Qwen/Qwen2.5-0.5B-Instruct")
    next(b for b in page.button if b.label == "🚀 开始训练").click().run()
    assert not page.exception, [e.message for e in page.exception]
    assert len(launches) == 1
    assert launches[0]["config_dict"]["reward"]["judge_model"] == "Qwen/Qwen2.5-0.5B-Instruct"


def test_judge_model_field_is_absent_without_llm_judge(tmp_path, monkeypatch):
    page = _technique_page(tmp_path, monkeypatch, "GRPO")
    assert not any("评判模型" in t.label for t in page.text_input)


def _write(path, records):
    import json

    path.write_text(json.dumps(records, ensure_ascii=False), encoding="utf-8")


def _check_button(page):
    next(b for b in page.button if "体检" in b.label).click().run()
    assert not page.exception, [e.message for e in page.exception]


def test_on_demand_check_explains_dpo_for_an_alpaca_file(tmp_path, monkeypatch):
    path = tmp_path / "sft.json"
    _write(path, [{"instruction": "问", "output": "答"}] * 2)
    page = _technique_page(tmp_path, monkeypatch, "DPO")
    box = next(t for t in page.text_input if "数据集路径" in t.label)
    box.input(str(path)).run()
    _check_button(page)
    assert not page.success
    assert any("chosen" in e.value for e in page.error)


def test_on_demand_check_passes_a_preference_file_for_dpo(tmp_path, monkeypatch):
    path = tmp_path / "pairs.json"
    _write(path, [{"prompt": "问", "chosen": "好", "rejected": "差"}] * 2)
    page = _technique_page(tmp_path, monkeypatch, "DPO")
    next(t for t in page.text_input if "数据集路径" in t.label).input(str(path)).run()
    _check_button(page)
    assert not page.error
    assert page.success and "DPO" in page.success[0].value


def test_online_name_note_avoids_the_hf_abbreviation(tmp_path, monkeypatch):
    page = _technique_page(tmp_path, monkeypatch, "SFT")
    next(t for t in page.text_input if "数据集路径" in t.label).input("org/prompts").run()
    _check_button(page)
    note = next(i.value for i in page.info if "数据集名" in i.value)
    assert "HF" not in note and "在线" in note


def _grpo_advanced_page(tmp_path, monkeypatch):
    page = _technique_page(tmp_path, monkeypatch, "GRPO")
    next(t for t in page.toggle).set_value(True).run()
    assert not page.exception, [e.message for e in page.exception]
    return page


def test_grpo_generations_must_divide_the_effective_batch(tmp_path, monkeypatch):
    page = _grpo_advanced_page(tmp_path, monkeypatch)
    launches = []
    _stub_runner(monkeypatch, launches)
    next(t for t in page.text_input if "运行名" in t.label).input("grpo_indivisible")
    next(t for t in page.text_input if "数据集" in t.label).input("org/prompts")
    next(n for n in page.number_input if n.label == "梯度累积").set_value(3)
    next(n for n in page.number_input if n.label == "每提示词生成数").set_value(4)
    next(b for b in page.button if b.label == "🚀 开始训练").click().run()
    assert not page.exception, [e.message for e in page.exception]
    assert launches == []
    assert page.error and any("整除" in e.value for e in page.error)


def test_grpo_divisible_settings_launch(tmp_path, monkeypatch):
    page = _grpo_advanced_page(tmp_path, monkeypatch)
    launches = []
    _stub_runner(monkeypatch, launches)
    next(t for t in page.text_input if "运行名" in t.label).input("grpo_divisible")
    next(t for t in page.text_input if "数据集" in t.label).input("org/prompts")
    next(n for n in page.number_input if n.label == "梯度累积").set_value(4)
    next(n for n in page.number_input if n.label == "每提示词生成数").set_value(2)
    next(b for b in page.button if b.label == "🚀 开始训练").click().run()
    assert not page.exception, [e.message for e in page.exception]
    assert len(launches) == 1


def test_grpo_shows_the_batch_rule_next_to_the_picker(tmp_path, monkeypatch):
    page = _grpo_advanced_page(tmp_path, monkeypatch)
    assert any("实际批大小" in c.value and "整除" in c.value for c in page.caption)


def test_existing_local_path_without_suffix_is_not_called_online(tmp_path, monkeypatch):
    page = _technique_page(tmp_path, monkeypatch, "SFT")
    folder = tmp_path / "saved_dataset"
    folder.mkdir()
    monkeypatch.chdir(tmp_path)  # 相对路径、无后缀：不会被判成「/ 开头的本地路径」
    next(t for t in page.text_input if "数据集路径" in t.label).input(folder.name).run()
    _check_button(page)
    assert not any("在线" in i.value for i in page.info)
    assert page.warning and "本地" in page.warning[0].value and ".json" in page.warning[0].value


def test_folder_given_by_absolute_path_gets_guidance(tmp_path, monkeypatch):
    page = _technique_page(tmp_path, monkeypatch, "SFT")
    folder = tmp_path / "saved_dataset"
    folder.mkdir()
    next(t for t in page.text_input if "数据集路径" in t.label).input(str(folder)).run()
    _check_button(page)
    assert page.error and "文件夹" in page.error[0].value and ".json" in page.error[0].value


def test_unknown_online_name_keeps_the_online_note(tmp_path, monkeypatch):
    page = _technique_page(tmp_path, monkeypatch, "SFT")
    next(t for t in page.text_input if "数据集路径" in t.label).input("org/prompts").run()
    _check_button(page)
    assert any("在线" in i.value for i in page.info)


def test_check_button_notes_when_the_file_is_only_big_enough_for_a_dry_run(tmp_path, monkeypatch):
    path = tmp_path / "tiny.json"
    _write(path, [{"instruction": "问", "output": "答"}] * 3)
    page = _technique_page(tmp_path, monkeypatch, "SFT")
    next(t for t in page.text_input if "数据集路径" in t.label).input(str(path)).run()
    _check_button(page)
    assert not page.error and page.success
    assert any("3 条" in c.value and "试跑" in c.value for c in page.caption)


def test_check_button_is_quiet_for_a_full_size_file(tmp_path, monkeypatch):
    path = tmp_path / "full.json"
    _write(path, [{"instruction": "问", "output": "答"}] * 101)
    page = _technique_page(tmp_path, monkeypatch, "SFT")
    next(t for t in page.text_input if "数据集路径" in t.label).input(str(path)).run()
    _check_button(page)
    assert not page.error and page.success
    assert not any("试跑" in c.value for c in page.caption)


def test_submit_notes_a_small_run_for_an_online_dataset(tmp_path, monkeypatch):
    """在线数据集本地不知道条数：按「最大样本数」提示（各技术通用）。"""
    page = _technique_page(tmp_path, monkeypatch, "GRPO")
    launches: list = []
    _stub_runner(monkeypatch, launches)
    next(t for t in page.text_input if "运行名" in t.label).input("grpo_small")
    next(t for t in page.text_input if "数据集" in t.label).input("trl-lib/ultrafeedback_binarized")
    box = next(n for n in page.number_input if "最大样本数" in n.label)
    box.set_value(12).run()
    next(b for b in page.button if b.label == "🚀 开始训练").click().run()
    assert not page.exception and not page.error, [e.value for e in page.error]
    assert any("12 条" in c.value and "试跑" in c.value for c in page.caption)


def test_config_summary_warns_about_a_dry_run_size_before_submitting(tmp_path, monkeypatch):
    """提交前就能看到：最大样本数很小时，摘要行直接说「只够试跑流程」。"""
    page = _technique_page(tmp_path, monkeypatch, "SFT")  # 默认是「标准」预设：1000 条
    line = next(m.value for m in page.markdown if "最多" in m.value and "条" in m.value)
    assert "1,000 条" in line and "试跑" not in line
    next(b for b in page.button if b.label == "🚀 开始训练")  # 页面可渲染
    page.session_state["preset"] = "quick"  # 「快速」预设：100 条、1 轮
    page.run()
    line = next(m.value for m in page.markdown if "最多" in m.value and "条" in m.value)
    assert "100 条" in line and "试跑" in line


def test_config_summary_has_no_dry_run_words_for_a_full_run(tmp_path, monkeypatch):
    page = _technique_page(tmp_path, monkeypatch, "SFT")
    box = next(n for n in page.number_input if "最大样本数" in n.label)
    box.set_value(101).run()
    line = next(m.value for m in page.markdown if "最多" in m.value and "条" in m.value)
    assert "试跑" not in line
