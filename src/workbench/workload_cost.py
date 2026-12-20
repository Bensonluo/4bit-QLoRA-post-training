"""Cost of one workload under the current process and under a candidate.

All options are costed over the same user-selected workload and period, in the
same units (minutes, yuan). Every part is either given by the user or reported
as missing; a total appears only when nothing is missing, and no saving is
stated from an incomplete account.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any

PERIODS = ("天", "周", "月", "年")
PARTS = ("measured", "consumption", "review", "rework", "setup")
PART_LABELS = {
    "measured": "实测处理时间",
    "consumption": "估算用量费用",
    "review": "人工复核时间",
    "rework": "返工时间",
    "setup": "一次性准备",
}
RUNNING_PARTS = ("measured", "review", "rework")
DIFFERENCE_LABELS = {
    "measured_minutes": "实测处理时间",
    "consumption_yuan": "估算用量费用",
    "review_minutes": "人工复核时间",
    "rework_minutes": "返工时间",
    "setup_minutes": "一次性准备",
    "total_minutes": "合计时间",
}
MAX_ITEMS = 1_000_000_000


@dataclass(frozen=True)
class CostOption:
    """One way of doing the work. `None` means the input was not given."""

    key: str
    label: str
    seconds_per_item: float | None = None
    tokens_per_item: float | None = None
    price_per_million_tokens: float | None = None
    review_rate: float | None = None
    seconds_per_review: float | None = None
    rework_rate: float | None = None
    seconds_per_rework: float | None = None
    setup_minutes: float | None = None

    def validate(self) -> None:
        amounts = {
            "seconds_per_item": "处理时间",
            "tokens_per_item": "每次 token 数",
            "price_per_million_tokens": "单价",
            "seconds_per_review": "复核用时",
            "seconds_per_rework": "返工用时",
            "setup_minutes": "准备时间",
        }
        for name, title in amounts.items():
            value = getattr(self, name)
            if value is not None and (type(value) not in (float, int) or not 0 <= value <= 1e12):
                raise ValueError(f"{self.label}：{title}不能为负数或超出范围。")
        for name in ("review_rate", "rework_rate"):
            value = getattr(self, name)
            if value is not None and (type(value) not in (float, int) or not 0 <= value <= 1):
                raise ValueError(f"{self.label}：复核与返工比例应在 0 到 1 之间。")
        for first, second, title in (
            ("tokens_per_item", "price_per_million_tokens", "用量费用"),
            ("review_rate", "seconds_per_review", "复核时间"),
            ("rework_rate", "seconds_per_rework", "返工时间"),
        ):
            if (getattr(self, first) is None) != (getattr(self, second) is None):
                raise ValueError(f"{self.label}：{title}的两项输入需要同时填写或同时留空。")


def _minutes(items: int, *factors: float | None) -> float | None:
    """`items` times the product of the factors, in minutes; `None` if any is missing."""
    if len(factors) != 2 or any(factor is None for factor in factors):
        return None
    first, second = factors
    assert isinstance(first, (int, float)) and isinstance(second, (int, float))
    return round(items * first * second / 60, 2)


def _total(values: list[float | None]) -> float | None:
    """Sum when nothing is missing; otherwise no total at all."""
    if any(value is None for value in values):
        return None
    known = [value for value in values if value is not None]
    return round(sum(known), 2)


def _cost_row(option: CostOption, items: int) -> dict[str, Any]:
    parts: dict[str, Any] = {
        "measured": _minutes(items, option.seconds_per_item, 1),
        "consumption": (
            None
            if option.tokens_per_item is None or option.price_per_million_tokens is None
            else round(items * option.tokens_per_item / 1e6 * option.price_per_million_tokens, 2)
        ),
        "review": _minutes(items, option.review_rate, option.seconds_per_review),
        "rework": _minutes(items, option.rework_rate, option.seconds_per_rework),
        "setup": option.setup_minutes,
    }
    missing = [PART_LABELS[part] for part in PARTS if parts[part] is None]
    values = [parts[part] for part in (*RUNNING_PARTS, "setup")]
    running = [parts[part] for part in RUNNING_PARTS]
    return {
        "key": option.key,
        "label": option.label,
        "parts": parts,
        "state": "complete" if not missing else "incomplete",
        "missing": missing,
        "running_minutes": _total(running),
        "total_minutes": _total(values),
    }


def compare_workload_cost(
    items: int, period: str, options: list[CostOption], *, current: str, candidate: str
) -> dict[str, Any]:
    """Cost each option over `items` in `period`; state a difference only when sound."""
    if type(items) is not int or not 1 <= items <= MAX_ITEMS:
        raise ValueError("请填写这一周期内要处理的条数（正整数）。")
    if period not in PERIODS:
        raise ValueError("周期请选择天、周、月或年。")
    if len({option.key for option in options}) != len(options):
        raise ValueError("成本选项的名称重复。")
    for option in options:
        option.validate()
    keys = {option.key for option in options}
    if current not in keys or candidate not in keys:
        raise ValueError("需要同时给出当前做法和候选做法的成本输入。")
    rows = [_cost_row(option, items) for option in options]
    first = next(row for row in rows if row["key"] == current)
    second = next(row for row in rows if row["key"] == candidate)
    missing = sorted(set(first["missing"]) | set(second["missing"]))
    difference: dict[str, Any] = {
        "state": "complete" if not missing else "incomplete",
        "missing": missing,
        "candidate_minus_current": None,
    }
    if not missing:
        now: dict[str, Any] = {**first["parts"], "total_minutes": first["total_minutes"]}
        later: dict[str, Any] = {**second["parts"], "total_minutes": second["total_minutes"]}
        difference["candidate_minus_current"] = {
            name: round(later[source] - now[source], 2)
            for name, source in (
                ("measured_minutes", "measured"),
                ("consumption_yuan", "consumption"),
                ("review_minutes", "review"),
                ("rework_minutes", "rework"),
                ("setup_minutes", "setup"),
                ("total_minutes", "total_minutes"),
            )
        }
    return {
        "kind": "workload_cost",
        "items": items,
        "period": period,
        "units": {"time": "分钟", "money": "元"},
        "options": rows,
        "inputs": [asdict(option) for option in options],
        "difference": difference,
        "note": (
            "各项均按同一工作量与周期折算；缺失的输入标为「未提供」，不按 0 计。"
            "当前做法与候选做法有任何一项缺失时，不出合计差，也不给回报结论。"
        ),
    }


def _show(value: float | None, unit: str) -> str:
    return "未提供" if value is None else f"{value} {unit}"


def cost_lines(account: dict[str, Any]) -> list[str]:
    """Plain-language cost table: one line per option, missing inputs stay visible."""
    lines = [f"每{account['period']} {account['items']:,} 条，各做法按同一工作量折算："]
    for row in account["options"]:
        parts = row["parts"]
        lines.append(
            f"· {row['label']}：处理 {_show(parts['measured'], '分钟')}，"
            f"用量费用 {_show(parts['consumption'], '元')}，"
            f"复核 {_show(parts['review'], '分钟')}，返工 {_show(parts['rework'], '分钟')}，"
            f"一次性准备 {_show(parts['setup'], '分钟')}；合计 {_show(row['total_minutes'], '分钟')}"
        )
    difference = account["difference"]
    if difference["candidate_minus_current"] is None:
        lines.append(
            "成本输入不完整（缺："
            + "、".join(difference["missing"])
            + "），算不出两种做法的合计差，也不给回报结论。"
        )
    else:
        change = difference["candidate_minus_current"]
        lines.append(
            "候选相对当前做法："
            + "，".join(f"{DIFFERENCE_LABELS[name]} {value:+}" for name, value in change.items())
            + "（分钟 / 元，按上面的单位）。这是折算出的差值，不是回本或收益测算。"
        )
    return lines
