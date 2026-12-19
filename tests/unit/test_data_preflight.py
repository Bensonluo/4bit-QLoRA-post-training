"""数据集预检（src/data/preflight.py）的单元测试。

覆盖：路径识别、JSON/JSONL 解析、格式判定（alpaca/messages/unknown）、
SFT 消费方解释（messages → 域训练脚本修法、unknown → 字段提示、缺字段阻断）。
"""

from __future__ import annotations

import json

import pytest

from src.data.preflight import (
    check_dataset_for_sft,
    inspect_dataset_file,
    load_preview_records,
    looks_like_local_path,
)


def _write_json(path, records) -> None:
    path.write_text(json.dumps(records, ensure_ascii=False), encoding="utf-8")


ALPACA = [
    {"instruction": "从候选中选出标准名", "input": "阿莫西林", "output": "阿莫西林胶囊"},
    {"instruction": "从候选中选出标准名", "input": "芬必得", "output": "布洛芬片"},
]

MESSAGES = [
    {
        "messages": [
            {"role": "system", "content": "你是主数据匹配助手"},
            {"role": "user", "content": "匹配：仁和"},
            {"role": "assistant", "content": "仁和药房(朝阳区望京店)"},
        ]
    }
]


class TestLooksLikeLocalPath:
    def test_hf_name_is_not_local(self) -> None:
        assert looks_like_local_path("yahma/alpaca-cleaned") is False

    def test_relative_path_is_local(self) -> None:
        assert looks_like_local_path("outputs/wizard/demo/train.json") is True

    def test_absolute_path_is_local(self) -> None:
        assert looks_like_local_path("/tmp/anything") is True

    def test_dot_relative_path_is_local(self) -> None:
        assert looks_like_local_path("./mydata") is True

    def test_hf_name_with_slash_is_not_local(self) -> None:
        # HF 名是 org/name 形态，本身含 / —— 不能拿斜杠当判据
        assert looks_like_local_path("yahma/alpaca-cleaned") is False

    def test_bare_json_filename_is_local(self) -> None:
        assert looks_like_local_path("data.json") is True

    def test_bare_jsonl_filename_is_local(self) -> None:
        assert looks_like_local_path("data.jsonl") is True


class TestInspectDatasetFile:
    def test_alpaca_file_ok(self, tmp_path) -> None:
        f = tmp_path / "train.json"
        _write_json(f, ALPACA)
        insp = inspect_dataset_file(f)
        assert insp.ok
        assert insp.fmt == "alpaca"
        assert insp.n_records == 2
        assert insp.warnings == ()

    def test_jsonl_supported(self, tmp_path) -> None:
        f = tmp_path / "train.jsonl"
        f.write_text(
            "\n".join(json.dumps(r, ensure_ascii=False) for r in ALPACA) + "\n",
            encoding="utf-8",
        )
        insp = inspect_dataset_file(f)
        assert insp.ok
        assert insp.fmt == "alpaca"
        assert insp.n_records == 2

    def test_jsonl_blank_lines_skipped(self, tmp_path) -> None:
        f = tmp_path / "train.jsonl"
        f.write_text("\n\n" + json.dumps(ALPACA[0]) + "\n\n", encoding="utf-8")
        insp = inspect_dataset_file(f)
        assert not insp.ok and "1 条" in insp.errors[0]  # 2 个空行被跳过，只剩 1 条
        assert insp.n_records == 1

    def test_jsonl_bad_line_is_error(self, tmp_path) -> None:
        f = tmp_path / "train.jsonl"
        f.write_text('{"instruction": "a", "output": "b"}\nnot json\n', encoding="utf-8")
        insp = inspect_dataset_file(f)
        assert not insp.ok
        assert "第 2 行不是合法 JSON" in insp.errors[0]

    def test_messages_format_detected_without_error(self, tmp_path) -> None:
        f = tmp_path / "train.json"
        _write_json(f, MESSAGES * 2)  # 2 条：单条样本会被「划不出验证集」拦下
        insp = inspect_dataset_file(f)
        assert insp.ok  # 通用体检只陈述事实；是否可用由消费方决定
        assert insp.fmt == "messages"
        assert insp.n_records == 2

    def test_missing_file_is_error_with_fix_hint(self, tmp_path) -> None:
        insp = inspect_dataset_file(tmp_path / "nope.json")
        assert not insp.ok
        assert "不存在" in insp.errors[0]
        assert "outputs/wizard" in insp.errors[0]

    def test_malformed_json_is_error(self, tmp_path) -> None:
        f = tmp_path / "train.json"
        f.write_text("{broken", encoding="utf-8")
        insp = inspect_dataset_file(f)
        assert not insp.ok
        assert "JSON 解析失败" in insp.errors[0]

    def test_non_list_top_level_is_error(self, tmp_path) -> None:
        f = tmp_path / "train.json"
        f.write_text('{"instruction": "a"}', encoding="utf-8")
        insp = inspect_dataset_file(f)
        assert not insp.ok
        assert "顶层不是 JSON 数组" in insp.errors[0]

    def test_empty_records_is_error(self, tmp_path) -> None:
        f = tmp_path / "train.json"
        _write_json(f, [])
        insp = inspect_dataset_file(f)
        assert not insp.ok
        assert "数据集为空" in insp.errors[0]

    def test_non_dict_record_is_error(self, tmp_path) -> None:
        f = tmp_path / "train.json"
        f.write_text('["just a string"]', encoding="utf-8")
        insp = inspect_dataset_file(f)
        assert not insp.ok
        assert "第 1 条记录不是 JSON 对象" in insp.errors[0]

    def test_alpaca_records_missing_keys_warn(self, tmp_path) -> None:
        f = tmp_path / "train.json"
        _write_json(f, [ALPACA[0], {"instruction": "只有指令没有输出"}])
        insp = inspect_dataset_file(f)
        assert insp.fmt == "alpaca"
        assert insp.warnings != ()
        assert "第 2 条" in insp.warnings[0]
        assert "instruction/output" in insp.warnings[0]


class TestCheckDatasetForSft:
    def test_hf_name_skips_preflight(self) -> None:
        errors, insp = check_dataset_for_sft("yahma/alpaca-cleaned")
        assert errors == []
        assert insp is None

    def test_alpaca_local_file_passes(self, tmp_path) -> None:
        f = tmp_path / "train.json"
        _write_json(f, ALPACA)
        errors, insp = check_dataset_for_sft(str(f))
        assert errors == []
        assert insp is not None and insp.fmt == "alpaca"

    def test_messages_file_blocked_with_domain_script_hint(self, tmp_path) -> None:
        f = tmp_path / "train.json"
        _write_json(f, MESSAGES * 2)  # 2 条：单条样本会被「划不出验证集」拦下
        errors, _ = check_dataset_for_sft(str(f))
        assert len(errors) == 1
        assert "messages" in errors[0]
        assert "domains/master_data/scripts/train.py" in errors[0]

    def test_unknown_format_blocked_with_keys_shown(self, tmp_path) -> None:
        f = tmp_path / "train.json"
        _write_json(f, [{"prompt": "p", "response": "r"}] * 2)
        errors, _ = check_dataset_for_sft(str(f))
        assert len(errors) == 1
        assert "未识别" in errors[0]
        assert "prompt" in errors[0] and "response" in errors[0]
        assert "instruction/output" in errors[0]

    def test_missing_file_blocked(self, tmp_path) -> None:
        errors, insp = check_dataset_for_sft(str(tmp_path / "nope.json"))
        assert len(errors) == 1
        assert "不存在" in errors[0]
        assert insp is not None and not insp.ok

    def test_partial_missing_keys_promoted_to_error(self, tmp_path) -> None:
        # 体检里是 warning（通用陈述）；SFT 消费方读取缺字段必然 KeyError → 阻断
        f = tmp_path / "train.json"
        _write_json(f, [ALPACA[0], {"instruction": "只有指令没有输出"}])
        errors, _ = check_dataset_for_sft(str(f))
        assert len(errors) == 1
        assert "第 2 条" in errors[0]


class TestLoadPreviewRecords:
    def test_alpaca_preview_limited(self, tmp_path) -> None:
        f = tmp_path / "train.json"
        _write_json(f, ALPACA * 3)  # 6 条 → 预览只取 3
        records, err = load_preview_records(f, limit=3)
        assert err is None
        assert len(records) == 3
        assert records[0]["instruction"] == ALPACA[0]["instruction"]

    def test_messages_preview(self, tmp_path) -> None:
        f = tmp_path / "train.json"
        _write_json(f, MESSAGES * 2)  # 2 条：单条样本会被「划不出验证集」拦下
        records, err = load_preview_records(f)
        assert err is None
        assert records[0]["messages"][0]["role"] == "system"

    def test_missing_file_returns_error(self, tmp_path) -> None:
        records, err = load_preview_records(tmp_path / "nope.json")
        assert records == []
        assert err is not None and "不存在" in err

    def test_malformed_file_returns_first_error(self, tmp_path) -> None:
        f = tmp_path / "train.jsonl"
        f.write_text("{bad\n{also bad\n", encoding="utf-8")
        records, err = load_preview_records(f)
        assert records == []
        assert err is not None and "第 1 行" in err


@pytest.mark.unit
def test_preflight_module_has_no_heavy_imports() -> None:
    """预检在 UI 提交路径上同步执行——必须保持纯标准库、不拉 torch。"""
    import sys

    before = set(sys.modules)
    import src.data.preflight  # noqa: F401  (already imported above; assert no side effects)

    heavy = {"torch", "transformers", "peft", "datasets"}
    new = set(sys.modules) - before
    assert not (new & heavy), f"preflight 引入了重依赖: {new & heavy}"


class TestCheckDatasetForTechnique:
    """R310：DPO/GRPO 的数据契约与 SFT 不同，提交前按技术体检。"""

    def test_default_dataset_is_blocked_for_dpo(self) -> None:
        from src.data.preflight import check_dataset_for_technique

        errors = check_dataset_for_technique("yahma/alpaca-cleaned", "dpo")
        assert len(errors) == 1
        assert "chosen" in errors[0] and "rejected" in errors[0]

    def test_default_dataset_is_blocked_for_grpo(self) -> None:
        from src.data.preflight import check_dataset_for_technique

        errors = check_dataset_for_technique("yahma/alpaca-cleaned", "grpo")
        assert len(errors) == 1
        assert "prompt" in errors[0]

    def test_default_dataset_stays_valid_for_sft(self) -> None:
        from src.data.preflight import check_dataset_for_technique

        assert check_dataset_for_technique("yahma/alpaca-cleaned", "sft") == []

    def test_other_online_names_are_not_checked(self) -> None:
        from src.data.preflight import check_dataset_for_technique

        assert check_dataset_for_technique("trl-lib/ultrafeedback_binarized", "dpo") == []

    def test_local_alpaca_file_is_blocked_for_dpo(self, tmp_path) -> None:
        from src.data.preflight import check_dataset_for_technique

        path = tmp_path / "pairs.json"
        _write_json(path, ALPACA)
        errors = check_dataset_for_technique(str(path), "dpo")
        assert any("prompt" in e and "chosen" in e for e in errors)

    def test_local_preference_file_passes_for_dpo(self, tmp_path) -> None:
        from src.data.preflight import check_dataset_for_technique

        path = tmp_path / "pairs.json"
        _write_json(
            path,
            [{"prompt": "Q", "chosen": "good", "rejected": "bad"} for _ in range(3)],
        )
        assert check_dataset_for_technique(str(path), "dpo") == []

    def test_records_missing_a_field_are_blocked_for_grpo(self, tmp_path) -> None:
        from src.data.preflight import check_dataset_for_technique

        path = tmp_path / "g.json"
        _write_json(path, [{"prompt": "Q", "answer": "A"}, {"question": "Q2"}])
        errors = check_dataset_for_technique(str(path), "grpo")
        assert len(errors) == 1 and "第 2 条" in errors[0]

    def test_missing_file_reports_the_sft_message(self, tmp_path) -> None:
        from src.data.preflight import check_dataset_for_technique

        errors = check_dataset_for_technique(str(tmp_path / "nope.json"), "grpo")
        assert len(errors) == 1 and "不存在" in errors[0]

    def test_grpo_accuracy_reward_needs_the_answer_field(self, tmp_path) -> None:
        from src.data.preflight import check_dataset_for_technique

        path = tmp_path / "g.json"
        _write_json(path, [{"prompt": "Q"} for _ in range(2)])
        assert check_dataset_for_technique(str(path), "grpo", extra_fields=("answer",)) != []
        assert check_dataset_for_technique(str(path), "grpo") == []

    def test_grpo_cosine_reward_needs_the_reference_field(self, tmp_path) -> None:
        from src.data.preflight import check_dataset_for_technique

        path = tmp_path / "g.json"
        _write_json(path, [{"prompt": "Q", "reference": "R"}] * 2)
        assert check_dataset_for_technique(str(path), "grpo", extra_fields=("reference",)) == []


class TestLocalPathRuleR317:
    """含两个及以上斜杠的名字不可能是数据集在线名（在线名只能是 `名` 或 `组织/名`），按本地路径处理。"""

    @pytest.mark.parametrize(
        "name",
        [
            "outputs/wizard/demo/train",
            "outputs\\wizard\\demo\\train",
            "data\\raw\\drugs",
        ],
    )
    def test_multi_segment_names_are_local(self, name: str) -> None:
        assert looks_like_local_path(name) is True

    @pytest.mark.parametrize(
        "name", ["wikipedia", "yahma/alpaca-cleaned", "trl-lib/ultrafeedback_binarized"]
    )
    def test_online_names_stay_online(self, name: str) -> None:
        assert looks_like_local_path(name) is False

    def test_misspelled_nested_path_reports_missing_file(self, tmp_path) -> None:
        from src.data.preflight import check_dataset_for_sft

        (tmp_path / "outputs").mkdir()
        errors, insp = check_dataset_for_sft("outputs/wizard/demo/therain")
        assert insp is not None and "不存在" in errors[0]

    def test_default_dataset_message_ignores_reward_fields(self) -> None:
        """R319：默认数据集本来就整个用不了，不必再连带说奖励字段，避免读起来绕。"""

        from src.data.preflight import check_dataset_for_technique

        (msg,) = check_dataset_for_technique(
            "yahma/alpaca-cleaned", "grpo", extra_fields=("answer",)
        )
        assert "prompt" in msg and "answer" not in msg


class TestSingleRecordDataset:
    """R323：只有 1 条记录时切不出训练集和验证集（datasets 在 n=1 时直接报错），提前说明。"""

    def test_one_record_file_is_an_error(self, tmp_path) -> None:
        path = tmp_path / "one.json"
        _write_json(path, [ALPACA[0]])
        insp = inspect_dataset_file(path)
        assert not insp.ok and "1 条" in insp.errors[0] and "2 条" in insp.errors[0]

    def test_two_record_file_is_still_accepted(self, tmp_path) -> None:
        path = tmp_path / "two.json"
        _write_json(path, ALPACA)
        assert inspect_dataset_file(path).ok

    def test_sft_check_surfaces_it_for_every_technique(self, tmp_path) -> None:
        from src.data.preflight import check_dataset_for_sft, check_dataset_for_technique

        path = tmp_path / "one.json"
        _write_json(path, [{"prompt": "问", "chosen": "好", "rejected": "差"}])
        assert check_dataset_for_sft(str(path))[0]
        assert check_dataset_for_technique(str(path), "dpo")[0]
        assert check_dataset_for_technique(str(path), "grpo")[0]


class TestSmallSampleNote:
    """R324：样本很少时不拦，但说明「只够试跑流程」（阈值对齐 train_quick_test 的 100 条）。"""

    def test_under_threshold_gets_a_note(self) -> None:
        from src.data.preflight import small_sample_note

        note = small_sample_note(5)
        assert note and "5 条" in note and "试跑" in note

    def test_threshold_and_above_are_silent(self) -> None:
        from src.data.preflight import small_sample_note

        assert "100 条" in small_sample_note(100)  # 「快速」预设的量级，算试跑
        assert small_sample_note(101) is None
        assert small_sample_note(100000) is None

    def test_zero_and_one_are_left_to_the_blocking_errors(self) -> None:
        from src.data.preflight import small_sample_note

        assert small_sample_note(0) is None
        assert small_sample_note(1) is None

    def test_the_sample_cap_decides_how_many_are_actually_used(self) -> None:
        """最大样本数会截断数据：实际用到的条数 = min(文件条数, 上限)。"""
        from src.data.preflight import small_sample_note

        note = small_sample_note(5000, limit=20)
        assert note and "20 条" in note
        assert small_sample_note(50, limit=500) and "50 条" in small_sample_note(50, limit=500)
        assert small_sample_note(5000, limit=None) is None

    def test_online_dataset_is_judged_by_the_cap_alone(self) -> None:
        """在线数据集本地不知道有多少条，只能按上限来说。"""
        from src.data.preflight import small_sample_note

        assert "8 条" in small_sample_note(None, limit=8)
        assert small_sample_note(None, limit=None) is None
