"""R329：训练前的样本长度检查（用训练时同一个编码函数数 token）。"""

from src.data.length_check import report_dpo_lengths, report_lengths
from src.data.sft_protocol import render_alpaca_instruction_prompt


class CharTokenizer:
    """一个字符一个 token 的假分词器，长度可以直接手算。"""

    eos_token_id = 9
    pad_token_id = 9

    def __call__(self, text, **kwargs):
        return {"input_ids": [1] * len(text), "attention_mask": [1] * len(text)}


def _row(n: int) -> dict:
    return {"instruction": "问", "output": "答" * n}


def _full_length(row: dict) -> int:
    return len(render_alpaca_instruction_prompt(row)) + len(row["output"]) + 1  # + 结束标记


def test_counts_the_records_longer_than_the_limit() -> None:
    rows = [_row(10), _row(400), _row(5), _row(600)]
    report = report_lengths(rows, CharTokenizer(), max_length=100)
    assert report.n_checked == 4
    assert [index for index, _ in report.over] == [4, 2]  # 最长在前
    assert report.over[0][1] == _full_length(rows[3])
    assert report.worst == _full_length(rows[3])


def test_equal_to_the_limit_is_not_over() -> None:
    row = _row(10)
    report = report_lengths([row], CharTokenizer(), max_length=_full_length(row))
    assert report.over == () and report.worst == 0


def test_only_the_first_limit_records_are_checked() -> None:
    rows = [_row(5)] * 7
    report = report_lengths(rows, CharTokenizer(), max_length=100, limit=3)
    assert report.n_checked == 3


def test_matches_training_time_truncation() -> None:
    """超过上限的样本，训练时的序列确实被截到 max_length；没超的保持完整。"""
    from src.data.sft_protocol import tokenize_sft_record

    tokenizer, max_length = CharTokenizer(), 100
    long_row, short_row = _row(600), _row(5)
    report = report_lengths([long_row, short_row], tokenizer, max_length)
    assert [index for index, _ in report.over] == [1]
    # 训练时短样本会补齐到 max_length，所以比的是真实 token 数（attention_mask 之和）
    kept_long = tokenize_sft_record(long_row, tokenizer, max_length)["attention_mask"]
    kept_short = tokenize_sft_record(short_row, tokenizer, max_length)["attention_mask"]
    assert sum(kept_long) == max_length < _full_length(long_row)  # 结尾被截掉
    assert sum(kept_short) == _full_length(short_row)  # 完整保留


class ListTokenizer(CharTokenizer):
    """支持一次传一组文本的假分词器（DPO 检查按批编码）。"""

    def __call__(self, text, **kwargs):
        if isinstance(text, list):
            return {"input_ids": [[1] * len(t) for t in text]}
        return {"input_ids": [1] * len(text), "attention_mask": [1] * len(text)}


def _pair(prompt_n: int, answer_n: int) -> dict:
    return {"prompt": "问" * prompt_n, "chosen": "好" * answer_n, "rejected": "差" * answer_n}


def test_dpo_prompt_limit_is_a_third_of_the_max_length() -> None:
    report = report_dpo_lengths([_pair(100, 20)], ListTokenizer(), max_length=300)
    assert report.prompt_limit == 100 and report.prompts_over == 0  # 等于上限不算超
    report = report_dpo_lengths([_pair(101, 20)], ListTokenizer(), max_length=300)
    assert report.prompts_over == 1 and report.worst_prompt == 101


def test_dpo_counts_prompt_and_answers_separately() -> None:
    rows = [_pair(50, 400), _pair(500, 10), _pair(20, 20)]
    report = report_dpo_lengths(rows, ListTokenizer(), max_length=300)
    assert report.n_checked == 3
    assert report.prompts_over == 1 and report.worst_prompt == 500
    assert report.completions_over == 2  # 第 1 条的好/差两个回答
    assert report.worst_completion == 400


def test_dpo_matches_the_training_time_rules() -> None:
    """训练时问题截到三分之一、回答截到最大长度——与这里数的是同一组上限。"""
    import inspect

    from src.data import loaders

    source = inspect.getsource(loaders.PreferenceDataset.format_for_training)
    assert 'example["prompt"]' in source and "max_length // 3" in source
    assert source.count("max_length=max_length,") >= 2  # chosen 与 rejected
