"""B4: one workload, one period, comparable units, missing inputs stay visible."""

import pytest

from src.workbench.workload_cost import (
    CostOption,
    compare_workload_cost,
    cost_lines,
)

CURRENT = CostOption(
    "current",
    "现有流程",
    seconds_per_item=30,
    # The current process uses no paid tokens: stated as zero, not left blank.
    tokens_per_item=0,
    price_per_million_tokens=0,
    review_rate=0.2,
    seconds_per_review=120,
    rework_rate=0.05,
    seconds_per_rework=300,
    setup_minutes=0,
)
CANDIDATE = CostOption(
    "candidate",
    "候选模型",
    seconds_per_item=3,
    tokens_per_item=400,
    price_per_million_tokens=2,
    review_rate=0.1,
    seconds_per_review=120,
    rework_rate=0.02,
    seconds_per_rework=300,
    setup_minutes=240,
)


def _account(current=CURRENT, candidate=CANDIDATE, **options):
    return (
        compare_workload_cost(
            options.pop("items", 600), options.pop("period", "月"), [current, candidate], **options
        )
        if options
        else compare_workload_cost(
            600, "月", [current, candidate], current="current", candidate="candidate"
        )
    )


def test_complete_inputs_give_comparable_units_and_a_stated_difference():
    account = _account()
    assert account["units"] == {"time": "分钟", "money": "元"}
    now, later = account["options"]
    assert now["state"] == later["state"] == "complete" and now["missing"] == []
    assert now["parts"]["measured"] == 300 and now["parts"]["review"] == 240
    assert now["total_minutes"] == 300 + 240 + 150 and now["parts"]["consumption"] == 0
    assert later["parts"]["consumption"] == pytest.approx(600 * 400 / 1e6 * 2, abs=0.01)
    difference = account["difference"]
    assert difference["state"] == "complete" and difference["missing"] == []
    change = difference["candidate_minus_current"]
    assert change["total_minutes"] == pytest.approx(
        later["total_minutes"] - now["total_minutes"], abs=0.02
    )
    assert change["measured_minutes"] == pytest.approx(30 - 300, abs=0.02)
    assert any("不是回本或收益测算" in line for line in cost_lines(account))


def test_a_missing_input_is_not_counted_as_zero_and_blocks_a_difference():
    unknown = CostOption("candidate", "候选模型", seconds_per_item=3)
    account = _account(candidate=unknown)
    later = account["options"][1]
    assert later["state"] == "incomplete" and later["total_minutes"] is None
    assert "估算用量费用" in later["missing"] and "人工复核时间" in later["missing"]
    assert later["running_minutes"] is None and later["parts"]["consumption"] is None
    assert account["difference"] == {
        "state": "incomplete",
        "missing": sorted(["一次性准备", "估算用量费用", "人工复核时间", "返工时间"]),
        "candidate_minus_current": None,
    }
    lines = cost_lines(account)
    assert any("未提供" in line and "合计 未提供" in line for line in lines)
    assert any("成本输入不完整" in line for line in lines)
    assert not any("回本" in line and "不是回本" not in line for line in lines)


def test_a_missing_input_on_the_current_side_blocks_the_difference_too():
    account = _account(current=CostOption("current", "现有流程"))
    assert account["difference"]["state"] == "incomplete"
    assert "实测处理时间" in account["difference"]["missing"]


@pytest.mark.parametrize(
    "option",
    [
        CostOption("x", "甲", seconds_per_item=-1),
        CostOption("x", "甲", tokens_per_item=100),  # price left blank
        CostOption("x", "甲", seconds_per_review=60),  # rate left blank
        CostOption("x", "甲", review_rate=0.5),
        CostOption("x", "甲", rework_rate=1.5, seconds_per_rework=10),
    ],
)
def test_half_given_or_out_of_range_inputs_are_refused(option):
    with pytest.raises(ValueError):
        _account(candidate=option)


def test_workload_and_period_are_checked():
    with pytest.raises(ValueError):
        compare_workload_cost(
            0, "月", [CURRENT, CANDIDATE], current="current", candidate="candidate"
        )
    with pytest.raises(ValueError):
        compare_workload_cost(
            10, "旬", [CURRENT, CANDIDATE], current="current", candidate="candidate"
        )
    with pytest.raises(ValueError):
        compare_workload_cost(10, "月", [CURRENT], current="current", candidate="candidate")


def test_currency_does_not_enter_the_time_total():
    account = _account()
    candidate = account["options"][1]
    assert candidate["total_minutes"] == 30 + 120 + 60 + 240
    assert candidate["parts"]["consumption"] == 0.48
    assert account["difference"]["candidate_minus_current"]["total_minutes"] == -240
