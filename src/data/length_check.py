"""训练前的样本长度检查：有多少条会超过最大长度、被截掉结尾。

与训练时用的是同一个编码函数（``tokenize_sft_record``，不传 max_length 即得到完整长度，
含结束标记），所以这里数出来的 token 数就是训练时实际看到的。
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

from src.data.sft_protocol import LEGACY_PROTOCOL, tokenize_sft_record

# 最多检查多少条：分词是逐条做的，上万条的数据集等不起，前面的样本足够代表。
MAX_RECORDS_CHECKED = 500


@dataclass(frozen=True)
class LengthReport:
    """n_checked 实际检查的条数；over 是超长样本的 (记录序号, 完整 token 数)，最长在前。"""

    n_checked: int
    max_length: int
    over: tuple[tuple[int, int], ...]

    @property
    def worst(self) -> int:
        return self.over[0][1] if self.over else 0


def report_lengths(
    records: Sequence[dict[str, Any]],
    tokenizer: Any,
    max_length: int,
    limit: int = MAX_RECORDS_CHECKED,
    protocol: str = LEGACY_PROTOCOL,
) -> LengthReport:
    """数出前 limit 条样本里，完整编码后超过 max_length 的有哪些。"""
    over: list[tuple[int, int]] = []
    for index, row in enumerate(records[:limit], 1):
        n_tokens = len(tokenize_sft_record(row, tokenizer, protocol=protocol)["input_ids"])
        if n_tokens > max_length:
            over.append((index, n_tokens))
    over.sort(key=lambda item: item[1], reverse=True)
    return LengthReport(n_checked=min(len(records), limit), max_length=max_length, over=tuple(over))


@dataclass(frozen=True)
class DPOLengthReport:
    """DPO：问题部分和两个回答各有上限，分别数超长的条数，并记下最长的一条。"""

    n_checked: int
    max_length: int
    prompt_limit: int
    prompts_over: int
    completions_over: int
    worst_prompt: int
    worst_completion: int


def report_dpo_lengths(
    records: Sequence[dict[str, Any]],
    tokenizer: Any,
    max_length: int,
    limit: int = MAX_RECORDS_CHECKED,
) -> DPOLengthReport:
    """按训练时的同一套规则数：问题截到最大长度的三分之一，两个回答各截到最大长度。

    规则来自 ``PreferenceDataset.format_for_training``。问题被截比回答被截更要紧：
    模型看到的是半截问题。
    """
    rows = records[:limit]
    prompt_limit = max_length // 3

    def lengths(texts: list[str]) -> list[int]:
        return [len(ids) for ids in tokenizer(texts, padding=False, truncation=False)["input_ids"]]

    prompts = lengths([row["prompt"] for row in rows])
    completions = lengths([row[key] for row in rows for key in ("chosen", "rejected")])
    return DPOLengthReport(
        n_checked=len(rows),
        max_length=max_length,
        prompt_limit=prompt_limit,
        prompts_over=sum(1 for n in prompts if n > prompt_limit),
        completions_over=sum(1 for n in completions if n > max_length),
        worst_prompt=max(prompts, default=0),
        worst_completion=max(completions, default=0),
    )
