"""Side-effect-free preview of what one input column does to a draft mapping.

The product cannot know when a field becomes available in a business process.
It can show, on the same sample and with the same rendering and conflict rules
the real preview uses, what changes when one input is removed. Whether a field
is genuinely available at the prediction moment is the operator's decision.
"""

from __future__ import annotations

from typing import Literal, TypedDict

from src.workbench.baseline_analysis import ColumnMapping, propose_baseline_analysis
from src.workbench.intake_models import IntakeSession, PreviewResult, TemporalSplitPolicy
from src.workbench.recipes import preview_recipe

_EXAMPLE_PAIR_LIMIT = 3
_AFFECTED_ID_LIMIT = 50
# Column names that often describe something recorded after the event under study.
# A match only suggests review; it never changes a result or a gate.
_REVIEW_NAME_PARTS = (
    "closure",
    "closed",
    "resolution",
    "resolved",
    "outcome",
    "action",
    "handled",
    "treatment",
    "disposition",
    "result",
    "status",
    "ending",
    "final",
    "结案",
    "处理结果",
    "处置",
    "关闭",
    "结局",
)


class _Side(TypedDict):
    inputs: list[str]
    counts: dict[str, int]
    conflict_row_ids: list[str]
    recipe_digest: str


class ExampleItem(TypedDict):
    row_id: str
    input: str
    target: str | None


class InputExclusionPreview(TypedDict):
    column: str
    scope: str
    scope_note: str
    sample_rows: int
    with_input: _Side
    without_input: _Side | None
    is_last_input: bool
    exclusion_note: str
    direction: Literal["introduces_conflicts", "resolves_conflicts", "changes_rows", "unchanged"]
    affected_rows: int
    affected_row_ids: list[str]
    example_pairs: list[list[ExampleItem]]
    name_suggests_review: bool
    message: str


def name_suggests_review(column: str) -> bool:
    """A column name that often describes a post-event record; a hint for review only."""
    lowered = column.lower()
    return any(part in lowered for part in _REVIEW_NAME_PARTS)


def _side(preview: PreviewResult, inputs: list[str]) -> _Side:
    return {
        "inputs": inputs,
        "counts": dict(preview.counts),
        "conflict_row_ids": [row.row_id for row in preview.rows if row.status == "conflict"][
            :_AFFECTED_ID_LIMIT
        ],
        "recipe_digest": preview.recipe_digest,
    }


def _example_pairs(preview: PreviewResult) -> list[list[ExampleItem]]:
    """Up to three groups of rows that share an input and disagree on the answer, in source order."""
    groups: dict[str, list[ExampleItem]] = {}
    order: list[str] = []
    for row in preview.rows:
        if row.status != "conflict":
            continue
        if row.input not in groups:
            groups[row.input] = []
            order.append(row.input)
        pair = groups[row.input]
        if not pair or (len(pair) == 1 and row.target != pair[0]["target"]):
            pair.append({"row_id": row.row_id, "input": row.input, "target": row.target})
    return [groups[key] for key in order if len(groups[key]) == 2][:_EXAMPLE_PAIR_LIMIT]


def _build(
    session: IntakeSession,
    mapping: ColumnMapping,
    excluded: list[str],
    temporal_policy: TemporalSplitPolicy | dict | None,
) -> tuple[list[str], PreviewResult]:
    analysis = propose_baseline_analysis(
        session,
        target_column=mapping["target"],
        group_columns=mapping["groups"],
        excluded_columns=excluded,
        temporal_policy=temporal_policy,
    )
    recipe = analysis.recipe
    if recipe is None:  # pragma: no cover - propose_baseline_analysis always returns one
        raise ValueError("基础分析没有生成配方。")
    inputs = [field.column for field in recipe.inputs]
    return inputs, preview_recipe(session.source, recipe)


def preview_input_exclusion(
    session: IntakeSession,
    mapping: ColumnMapping,
    column: str,
    *,
    temporal_policy: TemporalSplitPolicy | dict | None = None,
) -> InputExclusionPreview:
    """Compare the draft mapping with and without `column` on the session's sample.

    Reads only: no revision, recipe, confirmation or saved check is written. Raises
    ValueError when `column` is not an input of the draft mapping.
    """
    excluded = list(mapping["excluded"])
    inputs, with_preview = _build(session, mapping, excluded, temporal_policy)
    if column not in inputs:
        raise ValueError(
            f"「{column}」不是当前草案的输入字段，无法预览排除效果（当前输入：{inputs}）。"
        )
    source = session.source
    suggests_review = name_suggests_review(column)
    suggests = "字段名提示它可能是事后记录；" if suggests_review else ""
    direction: Literal[
        "introduces_conflicts", "resolves_conflicts", "changes_rows", "unchanged"
    ] = "unchanged"
    without: _Side | None = None
    is_last_input = len(inputs) == 1
    affected: list[str] = []
    pairs: list[list[ExampleItem]] = []
    if is_last_input:
        exclusion_note = "这是草案里唯一的输入字段；排除后没有输入，需要先指定其他输入字段。"
        message = (
            f"「{column}」是唯一输入，无法单独预览排除效果。"
            + suggests
            + "如需排除，请先把至少一个预测时可获得的字段改为输入。"
        )
    else:
        without_inputs, without_preview = _build(
            session, mapping, excluded + [column], temporal_policy
        )
        without = _side(without_preview, without_inputs)
        exclusion_note = f"排除后保留的输入：{'、'.join(without_inputs)}。"
        before = {row.row_id: row.status for row in with_preview.rows}
        after = {row.row_id: row.status for row in without_preview.rows}
        order = {row.row_id: index for index, row in enumerate(source.rows)}
        affected = sorted(
            (row_id for row_id in before if before[row_id] != after.get(row_id)),
            key=order.__getitem__,
        )
        conflicts_before = with_preview.counts.get("conflict", 0)
        conflicts_after = without_preview.counts.get("conflict", 0)
        if conflicts_after > conflicts_before:
            direction = "introduces_conflicts"
            pairs = _example_pairs(without_preview)
            message = (
                f"排除「{column}」后，冲突增加 {conflicts_after - conflicts_before} 行："
                "剩下的输入相同、答案不同，说明这些答案依赖这个字段。"
                "如果它在预测时还拿不到，模型在实际使用时就没有这条信息。"
            )
        elif conflicts_after < conflicts_before:
            direction = "resolves_conflicts"
            pairs = _example_pairs(with_preview)
            message = (
                f"排除「{column}」后冲突减少 {conflicts_before - conflicts_after} 行，"
                "请检查剩余输入和预览状态是否符合真实业务。"
            )
        elif affected:
            direction = "changes_rows"
            message = f"排除「{column}」后 {len(affected)} 行的预览状态发生变化。"
        else:
            message = f"排除「{column}」后样例的预览状态和冲突计数没有变化，模型输入仍会变化。"
    return InputExclusionPreview(
        column=column,
        scope=source.scope,
        scope_note=with_preview.scope_note,
        sample_rows=len(source.rows),
        with_input=_side(with_preview, inputs),
        without_input=without,
        is_last_input=is_last_input,
        exclusion_note=exclusion_note,
        direction=direction,
        affected_rows=len(affected),
        affected_row_ids=affected[:_AFFECTED_ID_LIMIT],
        example_pairs=pairs,
        name_suggests_review=suggests_review,
        message=suggests + message,
    )


def rank_input_risks(
    session: IntakeSession,
    mapping: ColumnMapping,
    *,
    temporal_policy: TemporalSplitPolicy | dict | None = None,
) -> list[InputExclusionPreview]:
    """Every input of the draft, the one whose exclusion changes the most rows first.

    Ties keep the column order of the data. Last inputs rank after columns with a result.
    """
    draft = propose_baseline_analysis(
        session,
        target_column=mapping["target"],
        group_columns=mapping["groups"],
        excluded_columns=mapping["excluded"],
        temporal_policy=temporal_policy,
    )
    assert draft.recipe is not None  # propose_baseline_analysis always builds one
    results = [
        preview_input_exclusion(session, mapping, column, temporal_policy=temporal_policy)
        for column in (field.column for field in draft.recipe.inputs)
    ]
    return sorted(results, key=lambda item: (item["is_last_input"], -item["affected_rows"]))


def suggest_review_columns(
    session: IntakeSession,
    mapping: ColumnMapping,
    *,
    temporal_policy: TemporalSplitPolicy | dict | None = None,
) -> list[InputExclusionPreview]:
    """Inputs worth a look: excluding them changes results. Empty when nothing changes."""
    return [
        item
        for item in rank_input_risks(session, mapping, temporal_policy=temporal_policy)
        if item["affected_rows"] > 0
    ]
