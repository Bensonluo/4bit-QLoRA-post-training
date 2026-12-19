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
    line = next(m.value for m in page.markdown if "最多" in m.value and "条" in m.value)
    assert "12 条" in line and "试跑" in line
    # 摘要行已经说了「只够试跑」，下面不再重复一句
    assert not any("试跑" in c.value for c in page.caption)


def test_submit_gives_the_real_count_when_the_summary_said_nothing(tmp_path, monkeypatch):
    """上限 1000 时摘要行没有提示；文件只有 3 条的话，提交后补一句实际用到的条数。"""
    path = tmp_path / "tiny.json"
    _write(path, [{"instruction": "问", "output": "答"}] * 3)
    page = _technique_page(tmp_path, monkeypatch, "SFT")
    launches: list = []
    _stub_runner(monkeypatch, launches)
    next(t for t in page.text_input if "运行名" in t.label).input("sft_tiny")
    next(t for t in page.text_input if "数据集" in t.label).input(str(path)).run()
    next(b for b in page.button if b.label == "🚀 开始训练").click().run()
    assert not page.exception and not page.error, [e.value for e in page.error]
    assert any("3 条" in c.value and "试跑" in c.value for c in page.caption)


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


class _CharTokenizer:
    eos_token_id = 9
    pad_token_id = 9

    def __call__(self, text, **kwargs):
        return {"input_ids": [1] * len(text), "attention_mask": [1] * len(text)}


def _stub_tokenizer(monkeypatch, available: bool = True, tokenizer=None) -> None:
    import src.workbench.training_preflight as module

    def load(path, **kwargs):
        if not available:
            raise OSError("not found locally")
        return tokenizer if tokenizer is not None else _CharTokenizer()

    monkeypatch.setattr(module, "load_local_tokenizer", load)


def _open_check_and_run(page, path: str):
    box = next(t for t in page.text_input if "数据集路径" in t.label)
    box.input(path).run()
    _check_button(page)


def test_length_check_warns_when_answers_would_be_cut_off(tmp_path, monkeypatch):
    path = tmp_path / "long.json"
    _write(
        path, [{"instruction": "问", "output": "答" * 600}, {"instruction": "问", "output": "短"}]
    )
    page = _technique_page(tmp_path, monkeypatch, "SFT")
    _stub_tokenizer(monkeypatch)
    _open_check_and_run(page, str(path))
    assert not page.exception, [e.message for e in page.exception]
    assert page.success and page.warning
    warning = page.warning[0].value
    assert "1 条超过" in warning and "最大长度 512" in warning and "高级参数" in warning


def test_length_results_name_the_tokenizer_they_used(tmp_path, monkeypatch):
    """底座换了，长度结论就要跟着换；结论里写明用的是哪个底座的分词器。"""
    short, long_ = tmp_path / "short.json", tmp_path / "long.json"
    _write(short, [{"instruction": "问", "output": "答"}] * 2)
    _write(
        long_, [{"instruction": "问", "output": "答" * 600}, {"instruction": "问", "output": "短"}]
    )
    page = _technique_page(tmp_path, monkeypatch, "SFT")
    _stub_tokenizer(monkeypatch)
    _open_check_and_run(page, str(short))
    assert "Qwen/Qwen2.5-1.5B-Instruct" in next(
        c.value for c in page.caption if "长度检查" in c.value
    )
    _open_check_and_run(page, str(long_))
    assert "Qwen/Qwen2.5-1.5B-Instruct" in page.warning[0].value


def test_length_check_is_a_quiet_caption_when_everything_fits(tmp_path, monkeypatch):
    path = tmp_path / "short.json"
    _write(path, [{"instruction": "问", "output": "答"}] * 2)
    page = _technique_page(tmp_path, monkeypatch, "SFT")
    _stub_tokenizer(monkeypatch)
    _open_check_and_run(page, str(path))
    assert not page.exception and page.success
    assert not page.warning
    assert any("长度检查" in c.value and "512" in c.value for c in page.caption)


def test_length_check_says_so_when_the_tokenizer_is_not_on_this_machine(tmp_path, monkeypatch):
    path = tmp_path / "short.json"
    _write(path, [{"instruction": "问", "output": "答"}] * 2)
    page = _technique_page(tmp_path, monkeypatch, "SFT")
    _stub_tokenizer(monkeypatch, available=False)
    _open_check_and_run(page, str(path))
    assert not page.exception and page.success and not page.warning
    assert any("没有做长度检查" in c.value for c in page.caption)


def test_submit_shows_the_length_warning_even_if_the_check_box_was_never_opened(
    tmp_path, monkeypatch
):
    """不展开体检框直接点「开始训练」：超长样本的警告也要出现（不拦，照常启动）。"""
    path = tmp_path / "long.json"
    _write(
        path, [{"instruction": "问", "output": "答" * 600}, {"instruction": "问", "output": "短"}]
    )
    page = _technique_page(tmp_path, monkeypatch, "SFT")
    launches: list = []
    _stub_runner(monkeypatch, launches)
    _stub_tokenizer(monkeypatch)
    next(t for t in page.text_input if "运行名" in t.label).input("sft_long")
    next(t for t in page.text_input if "数据集" in t.label).input(str(path)).run()
    next(b for b in page.button if b.label == "🚀 开始训练").click().run()
    assert not page.exception and not page.error, [e.value for e in page.error]
    assert launches, "有超长样本也照常启动"
    assert page.warning and "1 条超过最大长度 512" in page.warning[0].value


def _dpo_pair(prompt_n: int, answer_n: int) -> dict:
    return {"prompt": "问" * prompt_n, "chosen": "好" * answer_n, "rejected": "差" * answer_n}


def _length_button(page, value):
    return next((b for b in page.button if b.label == f"把最大长度调到 {value}"), None)


def test_length_warning_offers_the_smallest_length_that_fits_in_one_click(tmp_path, monkeypatch):
    """警告里给出「调到多少能放下」，一键写进高级参数的长度控件（步长 64 的整数倍）。"""
    import re

    path = tmp_path / "long.json"
    _write(
        path, [{"instruction": "问", "output": "答" * 600}, {"instruction": "问", "output": "短"}]
    )
    page = _technique_page(tmp_path, monkeypatch, "SFT")
    _stub_tokenizer(monkeypatch)
    _open_check_and_run(page, str(path))
    worst = int(re.search(r"最长的一条 (\d+) tokens", page.warning[0].value).group(1))
    fit = -(-worst // 64) * 64  # 向上取到步长 64
    assert f"调到 {fit} tokens 就能放下" in page.warning[0].value
    _length_button(page, fit).click().run()
    assert not page.exception, [e.message for e in page.exception]
    # 高级参数原本是收起的：点击后必须自动展开——否则脚本仍用预设的 512，
    # 提示说「调到了」而实际没变（真实浏览器里出现过）
    assert next(t for t in page.toggle if t.label == "高级参数").value is True
    assert next(n for n in page.number_input if n.label == "最大长度").value == fit
    assert any(f"长度 {fit} tokens" in m.value for m in page.markdown), [
        m.value for m in page.markdown if "tokens" in m.value
    ]
    applied = [m.value for m in page.success if "已把最大长度" in m.value]  # 只显示一次
    assert applied and str(fit) in applied[0]


def test_no_one_click_fix_when_the_longest_sample_does_not_fit_at_all(tmp_path, monkeypatch):
    path = tmp_path / "huge.json"
    _write(
        path, [{"instruction": "问", "output": "答" * 9000}, {"instruction": "问", "output": "短"}]
    )
    page = _technique_page(tmp_path, monkeypatch, "SFT")
    _stub_tokenizer(monkeypatch)
    _open_check_and_run(page, str(path))
    assert page.warning and "精简" in page.warning[0].value
    assert not any("把最大长度调到" in b.label for b in page.button)


def test_dpo_warning_accounts_for_the_one_third_rule_in_its_suggestion(tmp_path, monkeypatch):
    path = tmp_path / "pairs.json"
    _write(path, [_dpo_pair(400, 20), _dpo_pair(10, 20)])  # 问题最长 400 → 最大长度要 ≥ 1200
    page = _technique_page(tmp_path, monkeypatch, "DPO")
    _stub_tokenizer(monkeypatch, tokenizer=_ListTokenizer())
    _open_check_and_run(page, str(path))
    assert _length_button(page, 1216), [b.label for b in page.button]


def test_dpo_check_warns_when_the_question_itself_would_be_cut(tmp_path, monkeypatch):
    path = tmp_path / "pairs.json"
    _write(path, [_dpo_pair(400, 20), _dpo_pair(10, 20)])  # 问题上限是 512 的三分之一 = 170
    page = _technique_page(tmp_path, monkeypatch, "DPO")
    _stub_tokenizer(monkeypatch, tokenizer=_ListTokenizer())
    _open_check_and_run(page, str(path))
    assert not page.exception, [e.message for e in page.exception]
    assert page.success and page.warning
    assert (
        "1 条的问题超过 170 tokens" in page.warning[0].value and "半截问题" in page.warning[0].value
    )


def test_dpo_submit_shows_the_same_warning(tmp_path, monkeypatch):
    path = tmp_path / "pairs.json"
    _write(path, [_dpo_pair(10, 900), _dpo_pair(10, 20)])  # 回答上限 512
    page = _technique_page(tmp_path, monkeypatch, "DPO")
    launches: list = []
    _stub_runner(monkeypatch, launches)
    _stub_tokenizer(monkeypatch, tokenizer=_ListTokenizer())
    next(t for t in page.text_input if "运行名" in t.label).input("dpo_long")
    next(t for t in page.text_input if "数据集" in t.label).input(str(path)).run()
    next(b for b in page.button if b.label == "🚀 开始训练").click().run()
    assert not page.exception and not page.error, [e.value for e in page.exception]
    assert launches and page.warning
    assert "2 个回答超过 512 tokens" in page.warning[0].value  # 好答、差答各一个


class _ListTokenizer(_CharTokenizer):
    def __call__(self, text, **kwargs):
        if isinstance(text, list):
            return {"input_ids": [[1] * len(t) for t in text]}
        return {"input_ids": [1] * len(text), "attention_mask": [1] * len(text)}


def test_grpo_has_no_length_check(tmp_path, monkeypatch):
    """GRPO 的数据加载不做截断（max_length 只是为签名对齐），所以不查、也不说没查。"""
    path = tmp_path / "prompts.json"
    _write(path, [{"prompt": "问" * 900, "answer": "答"}] * 2)  # 默认奖励要 answer 字段
    page = _technique_page(tmp_path, monkeypatch, "GRPO")
    _open_check_and_run(page, str(path))
    assert not page.exception and page.success
    assert not page.warning and not any("长度检查" in c.value for c in page.caption)


def _tokenizer_missing_until_downloaded(monkeypatch) -> dict:
    """本机没有分词器；点「下载」之后才「有」。"""
    import src.data.length_check as module
    import src.workbench.training_preflight as preflight
    from src.data.length_check import DEFAULT_HF_ENDPOINT

    state = {"downloaded": False, "endpoint": None}

    def load(path, **kwargs):
        if not state["downloaded"]:
            raise OSError("not found locally")
        return _CharTokenizer()

    def download(repo_id, **kwargs):
        state["downloaded"] = True
        state["repo_id"] = repo_id
        if state["endpoint"]:
            return state["endpoint"]
        return DEFAULT_HF_ENDPOINT

    monkeypatch.setattr(preflight, "load_local_tokenizer", load)
    monkeypatch.setattr(module, "download_tokenizer", download)
    return state


def _download_button(page):
    return next(b for b in page.button if "下载分词器" in b.label)


def test_missing_tokenizer_offers_a_download_for_an_online_model(tmp_path, monkeypatch):
    path = tmp_path / "long.json"
    _write(
        path, [{"instruction": "问", "output": "答" * 600}, {"instruction": "问", "output": "短"}]
    )
    page = _technique_page(tmp_path, monkeypatch, "SFT")
    state = _tokenizer_missing_until_downloaded(monkeypatch)
    _open_check_and_run(page, str(path))
    assert not page.exception, [e.message for e in page.exception]
    assert page.success and not page.warning
    assert any("没有做长度检查" in c.value for c in page.caption)
    button = _download_button(page)
    assert "不下载模型" in button.help and not state["downloaded"]  # 只提供，不自动下


def test_downloading_the_tokenizer_then_runs_the_length_check(tmp_path, monkeypatch):
    path = tmp_path / "long.json"
    _write(
        path, [{"instruction": "问", "output": "答" * 600}, {"instruction": "问", "output": "短"}]
    )
    page = _technique_page(tmp_path, monkeypatch, "SFT")
    state = _tokenizer_missing_until_downloaded(monkeypatch)
    _open_check_and_run(page, str(path))
    _download_button(page).click().run()
    assert not page.exception, [e.message for e in page.exception]
    assert state["downloaded"] and state["repo_id"] == "Qwen/Qwen2.5-1.5B-Instruct"
    assert page.warning and "1 条超过最大长度 512" in page.warning[0].value


def test_mirror_failure_warns_that_training_downloads_may_fail_too(tmp_path, monkeypatch):
    path = tmp_path / "long.json"
    _write(
        path, [{"instruction": "问", "output": "答" * 600}, {"instruction": "问", "output": "短"}]
    )
    page = _technique_page(tmp_path, monkeypatch, "SFT")
    state = _tokenizer_missing_until_downloaded(monkeypatch)
    state["endpoint"] = "https://huggingface.co"
    _open_check_and_run(page, str(path))
    _download_button(page).click().run()
    assert not page.exception, [e.message for e in page.exception]
    notes = [m.value for m in page.info if "连不上" in m.value]
    assert len(notes) == 1 and "huggingface.co" in notes[0]
    assert "export HF_ENDPOINT=https://huggingface.co" in notes[0]
    assert page.warning and "1 条超过最大长度 512" in page.warning[0].value


def test_failed_download_says_so_and_keeps_the_check_result(tmp_path, monkeypatch):
    import src.data.length_check as module

    path = tmp_path / "long.json"
    _write(
        path, [{"instruction": "问", "output": "答" * 600}, {"instruction": "问", "output": "短"}]
    )
    page = _technique_page(tmp_path, monkeypatch, "SFT")
    _tokenizer_missing_until_downloaded(monkeypatch)
    monkeypatch.setattr(
        module,
        "download_tokenizer",
        lambda *a, **k: (_ for _ in ()).throw(RuntimeError("CONNECTION_ERROR")),
    )
    _open_check_and_run(page, str(path))
    _download_button(page).click().run()
    assert not page.exception, [e.message for e in page.exception]
    assert page.error and "分词器下载失败" in page.error[0].value
    assert "。。" not in page.error[0].value  # 库的报错自带句号时不要叠成两个


def test_a_library_error_that_ends_with_a_period_is_not_doubled(tmp_path, monkeypatch):
    import src.data.length_check as module

    path = tmp_path / "long.json"
    _write(
        path, [{"instruction": "问", "output": "答" * 600}, {"instruction": "问", "output": "短"}]
    )
    page = _technique_page(tmp_path, monkeypatch, "SFT")
    _tokenizer_missing_until_downloaded(monkeypatch)
    monkeypatch.setattr(
        module,
        "download_tokenizer",
        lambda *a, **k: (_ for _ in ()).throw(RuntimeError("Can't connect.")),
    )
    _open_check_and_run(page, str(path))
    _download_button(page).click().run()
    text = page.error[0].value
    assert "Can't connect." in text and "。。" not in text and ".。" not in text
    assert any("没有做长度检查" in c.value for c in page.caption)
    # 失败后仍可再试一次
    assert _download_button(page)


def test_the_download_button_leaves_when_the_dataset_path_changes(tmp_path, monkeypatch):
    """按钮记着上一次体检的数据集；换了路径还没重新体检时，不再显示旧的那个。"""
    first, second = tmp_path / "a.json", tmp_path / "b.json"
    for path in (first, second):
        _write(
            path,
            [{"instruction": "问", "output": "答" * 600}, {"instruction": "问", "output": "短"}],
        )
    page = _technique_page(tmp_path, monkeypatch, "SFT")
    _tokenizer_missing_until_downloaded(monkeypatch)
    _open_check_and_run(page, str(first))
    assert _download_button(page)
    next(t for t in page.text_input if "数据集路径" in t.label).input(str(second)).run()
    assert not any("下载分词器" in b.label for b in page.button)
    _check_button(page)
    assert _download_button(page)  # 对新路径体检后，按钮回来


def test_the_download_button_follows_a_changed_base_model(tmp_path, monkeypatch):
    """按钮记着体检时的底座；换了底座还没重新体检时，下载的要是表单里现在这个。"""
    path = tmp_path / "long.json"
    _write(
        path, [{"instruction": "问", "output": "答" * 600}, {"instruction": "问", "output": "短"}]
    )
    page = _technique_page(tmp_path, monkeypatch, "SFT")
    state = _tokenizer_missing_until_downloaded(monkeypatch)
    # 标准预设的底座是 1.5B；切到「快速」预设，表单里的底座变成 0.5B
    _open_check_and_run(page, str(path))
    assert _download_button(page)
    page.session_state["preset"] = "quick"
    page.run()
    _download_button(page).click().run()
    assert not page.exception, [e.message for e in page.exception]
    assert state["repo_id"] == "Qwen/Qwen2.5-0.5B-Instruct"


def test_no_tokenizer_shows_nothing_but_the_note_and_the_button(tmp_path, monkeypatch):
    """没有分词器时到此为止：不能再冒出一句「分词器用不了」（真实浏览器里出现过）。"""
    path = tmp_path / "long.json"
    _write(
        path, [{"instruction": "问", "output": "答" * 600}, {"instruction": "问", "output": "短"}]
    )
    page = _technique_page(tmp_path, monkeypatch, "SFT")
    _tokenizer_missing_until_downloaded(monkeypatch)
    _open_check_and_run(page, str(path))
    texts = [c.value for c in page.caption] + [e.value for e in page.error]
    assert not any("用不了" in t for t in texts)
    assert sum("下载分词器" in b.label for b in page.button) == 1
