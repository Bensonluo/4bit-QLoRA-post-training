"""R329：训练前的样本长度检查（用训练时同一个编码函数数 token）。"""

import sys

import pytest

from src.data import length_check
from src.data.length_check import (
    download_tokenizer,
    looks_like_repo_id,
    report_dpo_lengths,
    report_lengths,
)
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


# ── 分词器下载（R332）─────────────────────────────────────────────────────────


@pytest.mark.parametrize(
    ("name", "expected"),
    [
        ("Qwen/Qwen2.5-0.5B-Instruct", True),
        ("org/name", True),
        ("Qwen/Qwen2.5-0.5B-Instruct/sub", False),  # 多级：更像写错的本地路径
        ("/Users/x/models/qwen", False),
        ("models/qwen.json", True),  # 形状上就是「组织/模型」；下载不到会明确报错
        ("", False),
        ("a/", False),
        ("/a", False),
        ("has space/name", False),
    ],
)
def test_repo_id_detection(name: str, expected: bool) -> None:
    assert looks_like_repo_id(name) is expected


class _Proc:
    def __init__(self, returncode: int = 0, stderr: str = "") -> None:
        self.returncode, self.stderr, self.stdout = returncode, stderr, ""


def test_download_runs_in_a_subprocess_with_the_same_mirror_rule_as_training(
    monkeypatch, capsys
) -> None:
    calls: list = []

    def fake_run(cmd, **kwargs):
        calls.append((cmd, kwargs))
        return _Proc()

    monkeypatch.setattr(length_check, "subprocess_run", fake_run)
    monkeypatch.delenv("HF_ENDPOINT", raising=False)
    used = download_tokenizer("Qwen/Qwen2.5-0.5B-Instruct")
    monkeypatch.setenv("HF_ENDPOINT", "https://example.test")
    download_tokenizer("Qwen/Qwen2.5-0.5B-Instruct")

    # 镜像成功就不试第二个地址（与训练启动器一致）
    [(cmd1, kw1)] = calls[:1]
    assert cmd1[-1] == "Qwen/Qwen2.5-0.5B-Instruct" and "shell" not in kw1  # 参数传入，不走 shell
    assert "AutoTokenizer.from_pretrained" in cmd1[2]
    assert kw1["env"]["HF_ENDPOINT"] == "https://hf-mirror.com"
    assert used == "https://hf-mirror.com"
    # 用户设了就先试它；成功就不试官方地址
    calls.clear()
    monkeypatch.setenv("HF_ENDPOINT", "https://example.test")
    assert download_tokenizer("Qwen/Qwen2.5-0.5B-Instruct") == "https://example.test"
    assert [kw["env"]["HF_ENDPOINT"] for _, kw in calls] == ["https://example.test"]
    assert sys.executable == cmd1[0]
    out = capsys.readouterr()  # 确认没有真的去下载、也没有向终端打印
    assert "transformers" not in out.out


def test_mirror_failure_falls_back_to_the_official_endpoint_and_reports_it(monkeypatch) -> None:
    tried: list = []

    def fake_run(cmd, **kwargs):
        tried.append(kwargs["env"]["HF_ENDPOINT"])
        return _Proc(1, "SomeError: mirror down") if len(tried) == 1 else _Proc()

    monkeypatch.setattr(length_check, "subprocess_run", fake_run)
    monkeypatch.delenv("HF_ENDPOINT", raising=False)
    assert download_tokenizer("org/name") == "https://huggingface.co"
    assert tried == ["https://hf-mirror.com", "https://huggingface.co"]


def test_a_failing_user_endpoint_also_falls_back_to_the_official_one(monkeypatch) -> None:
    """很多国内用户的 shell 里常驻 `export HF_ENDPOINT=<镜像>`；镜像整站跳转时不能把人卡死。"""
    tried: list = []

    def fake_run(cmd, **kwargs):
        tried.append(kwargs["env"]["HF_ENDPOINT"])
        return _Proc(1, "SomeError: mirror down") if len(tried) == 1 else _Proc()

    monkeypatch.setattr(length_check, "subprocess_run", fake_run)
    monkeypatch.setenv("HF_ENDPOINT", "https://example.test")
    assert download_tokenizer("org/name") == "https://huggingface.co"
    assert tried == ["https://example.test", "https://huggingface.co"]


def test_the_first_address_gets_a_short_timeout_when_there_is_a_second_one(
    monkeypatch,
) -> None:
    """分词器只有几 MB：第一个地址 60 秒还没下完就换下一个，第二个地址才给足时间。"""
    timeouts: list = []

    def fake_run(cmd, **kwargs):
        timeouts.append(kwargs["timeout"])
        down = kwargs["env"]["HF_ENDPOINT"] == "https://hf-mirror.com"
        return _Proc(1, "SomeError: mirror down") if down else _Proc()

    monkeypatch.setattr(length_check, "subprocess_run", fake_run)
    monkeypatch.delenv("HF_ENDPOINT", raising=False)
    download_tokenizer("org/name", timeout=300)
    assert timeouts == [60, 300]
    timeouts.clear()
    monkeypatch.setenv("HF_ENDPOINT", "https://huggingface.co")  # 只有一个地址：不缩短
    download_tokenizer("org/name", timeout=300)
    assert timeouts == [300]


def test_a_timed_out_first_address_moves_on_instead_of_failing(monkeypatch) -> None:
    import subprocess

    def fake_run(cmd, **kwargs):
        if kwargs["timeout"] == 60:
            raise subprocess.TimeoutExpired(cmd, 60)
        return _Proc()

    monkeypatch.setattr(length_check, "subprocess_run", fake_run)
    monkeypatch.delenv("HF_ENDPOINT", raising=False)
    assert download_tokenizer("org/name", timeout=300) == "https://huggingface.co"


def test_when_both_endpoints_fail_the_last_error_is_raised(monkeypatch) -> None:
    tried: list = []

    def fake_run(cmd, **kwargs):
        tried.append(kwargs["env"]["HF_ENDPOINT"])
        return _Proc(1, "SomeError: down")

    monkeypatch.setattr(length_check, "subprocess_run", fake_run)
    monkeypatch.delenv("HF_ENDPOINT", raising=False)
    with pytest.raises(RuntimeError, match="SomeError: down"):
        download_tokenizer("org/name")
    assert len(tried) == 2


def test_download_failure_raises_with_the_tail_of_the_log(monkeypatch) -> None:
    # 日志是一长段调用栈，原因在最后一行；给用户看的是这一行，不是栈的中段
    log = "Traceback\n" + "  File xxx, line 1\n" * 40 + "SomeError: CONNECTION_ERROR"
    monkeypatch.setattr(length_check, "subprocess_run", lambda cmd, **kw: _Proc(1, log))
    with pytest.raises(RuntimeError, match="^SomeError: CONNECTION_ERROR$"):
        download_tokenizer("org/name")


def test_download_refuses_anything_that_is_not_a_repo_id(monkeypatch) -> None:
    def boom(cmd, **kw):
        raise AssertionError("must not run")

    monkeypatch.setattr(length_check, "subprocess_run", boom)
    for bad in ("a/b/c", "/local/path", "models/q.json; rm", "has space/name", ""):
        with pytest.raises(ValueError):
            download_tokenizer(bad)
