"""A1 · Side-effect-free preview of excluding one suspect input from a draft mapping."""

import pytest

from src.workbench.baseline_analysis import propose_baseline_analysis
from src.workbench.input_review import (
    preview_input_exclusion,
    rank_input_risks,
    suggest_review_columns,
)
from src.workbench.intake_service import IntakeService

GOAL = "在客户首次联系时判断工单类别"
COLUMNS = ("ticket_id", "first_message", "closure_action", "category")


def late_field_rows(pairs: int = 12) -> bytes:
    rows = []
    for number in range(1, pairs + 1):
        message = f"Package issue {number}"
        rows.append((2 * number - 1, message, "replace", "quality"))
        rows.append((2 * number, message, "carrier claim", "shipping"))
    lines = [",".join(COLUMNS)] + [",".join(str(cell) for cell in row) for row in rows]
    return ("\n".join(lines) + "\n").encode("utf-8")


MAPPING = {"target": "category", "groups": ["ticket_id"], "excluded": []}


@pytest.fixture()
def late_field(tmp_path):
    service = IntakeService(tmp_path / "intake")
    session = service.create(GOAL, "tickets.csv", late_field_rows(4))
    return service, session


def test_suspect_input_changes_eight_rows_from_ready_to_conflict(late_field):
    _, session = late_field
    result = preview_input_exclusion(session, MAPPING, "closure_action")
    assert result["column"] == "closure_action"
    assert result["scope"] == "sample" and result["scope_note"]
    assert result["sample_rows"] == 8
    assert result["with_input"]["inputs"] == ["first_message", "closure_action"]
    assert result["with_input"]["counts"]["conflict"] == 0
    assert result["with_input"]["counts"]["ready"] == 8
    assert result["without_input"]["inputs"] == ["first_message"]
    assert result["without_input"]["counts"]["conflict"] == 8
    assert result["affected_rows"] == 8
    assert sorted(result["affected_row_ids"]) == sorted(row.row_id for row in session.source.rows)
    assert 1 <= len(result["example_pairs"]) <= 3
    first = result["example_pairs"][0]
    assert [item["target"] for item in first] == ["quality", "shipping"]
    assert all(item["input"].endswith("Package issue 1") for item in first)
    # Pairs follow source order.
    messages = [pair[0]["input"] for pair in result["example_pairs"]]
    assert messages == sorted(messages, key=lambda text: int(text.rsplit(" ", 1)[1]))
    assert result["direction"] == "introduces_conflicts"
    assert result["name_suggests_review"] is True


def test_neutral_column_leaves_results_unchanged(tmp_path):
    rows = ["ticket_id,first_message,channel,category"]
    for number in range(1, 5):
        rows.append(f"{2 * number - 1},Damaged parcel {number},web,quality")
        rows.append(f"{2 * number},Late delivery {number},web,shipping")
    service = IntakeService(tmp_path / "intake")
    session = service.create(GOAL, "tickets.csv", ("\n".join(rows) + "\n").encode())
    mapping = {"target": "category", "groups": ["ticket_id"], "excluded": []}
    result = preview_input_exclusion(session, mapping, "channel")
    assert result["affected_rows"] == 0
    assert result["affected_row_ids"] == []
    assert result["example_pairs"] == []
    assert result["direction"] == "unchanged"
    assert result["with_input"]["counts"] == result["without_input"]["counts"]
    assert result["name_suggests_review"] is False


def test_neutral_name_with_late_data_is_still_inspectable(late_field):
    headers = ",".join(("ticket_id", "first_message", "note", "category"))
    body = late_field_rows(4).decode().splitlines()[1:]
    renamed = (headers + "\n" + "\n".join(body) + "\n").encode()
    service, _ = late_field
    session = service.create(GOAL, "tickets.csv", renamed)
    result = preview_input_exclusion(
        session, {"target": "category", "groups": ["ticket_id"], "excluded": []}, "note"
    )
    assert result["affected_rows"] == 8
    assert result["without_input"]["counts"]["conflict"] == 8
    assert result["name_suggests_review"] is False
    assert suggest_review_columns(session, MAPPING)[0]["column"] == "note"


def test_preview_leaves_session_recipe_and_revision_unchanged(late_field):
    service, session = late_field
    session = service.confirm_inputs(
        session.session_id,
        session.revision,
        prediction_moment="客户第一次留言时",
        available_columns=["first_message", "closure_action"],
        target_column="category",
        group_columns=["ticket_id"],
    )
    applied = service.apply_analysis(
        session,
        propose_baseline_analysis(
            session,
            target_column="category",
            group_columns=["ticket_id"],
        ),
        model="baseline-deterministic",
    )
    before = applied.model_dump()
    assert before["preview"]["counts"]["conflict"] == 0
    preview_input_exclusion(applied, MAPPING, "closure_action")
    reloaded = service.load(applied.session_id)
    assert applied.model_dump() == before
    assert reloaded.model_dump() == before
    assert reloaded.preview.recipe_digest == applied.preview.recipe_digest
    assert reloaded.revision == applied.revision


def test_last_input_is_reported_instead_of_excluded(tmp_path):
    rows = "ticket_id,first_message,category\n1,Package issue,quality\n2,Package issue,shipping\n"
    service = IntakeService(tmp_path / "intake")
    session = service.create(GOAL, "tickets.csv", rows.encode())
    mapping = {"target": "category", "groups": ["ticket_id"], "excluded": []}
    result = preview_input_exclusion(session, mapping, "first_message")
    assert result["without_input"] is None
    assert result["is_last_input"] is True
    assert "唯一的输入字段" in result["exclusion_note"]
    assert result["affected_rows"] == 0


@pytest.mark.parametrize(
    ("column", "mapping", "message"),
    [
        ("missing", MAPPING, "不是当前草案的输入"),
        ("category", MAPPING, "输入"),
        ("closure_action", MAPPING | {"excluded": ["closure_action"]}, "输入"),
        ("ticket_id", MAPPING, "输入"),
    ],
)
def test_rejects_columns_that_are_not_current_inputs(late_field, column, mapping, message):
    _, session = late_field
    with pytest.raises(ValueError, match=message):
        preview_input_exclusion(session, mapping, column)


def test_ranking_puts_the_field_that_changes_results_first(late_field):
    _, session = late_field
    ranked = rank_input_risks(session, MAPPING)
    assert [item["column"] for item in ranked] == ["closure_action", "first_message"]
    assert ranked[0]["affected_rows"] == 8
    assert ranked[1]["affected_rows"] == 0
