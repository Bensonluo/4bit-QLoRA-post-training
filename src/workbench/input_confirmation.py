"""The operator's confirmation of the prediction moment and the inputs available then.

Availability of a field in a business process cannot be derived from data. The
keyless analysis of custom data therefore relies on an explicit statement, and
every place that stores or launches such an analysis checks the statement against
what it was bound to.
"""

from __future__ import annotations

from pathlib import Path

from src.workbench.demo_task import demo_baseline_fields
from src.workbench.intake_models import (
    DataRecipe,
    InputConfirmation,
    InputConfirmationBinding,
    IntakeAnalysis,
    IntakeSession,
)
from src.workbench.sources import source_view_digest

KEYLESS_MODEL = "baseline-deterministic"
_UNCONFIRMED = (
    "请先确认预测时刻，以及那一刻已经存在的输入字段；"
    "只有确认过的字段才能作为模型输入。产品不推断字段在业务上的可得时间。"
)
# Public name for callers that distinguish "not confirmed yet" from a confirmation gone stale.
UNCONFIRMED_INPUT_MESSAGE = _UNCONFIRMED


def default_project_root() -> Path:
    return Path(__file__).resolve().parents[2]


def source_digests(session: IntakeSession) -> dict[str, str]:
    sources = session.sources or {"main": session.source}
    return {alias: source.digest for alias, source in sorted(sources.items())}


def confirmation_binding(
    session: IntakeSession, *, target: str, groups: list[str], revision: int
) -> InputConfirmationBinding:
    """What a confirmation made now is bound to."""
    return InputConfirmationBinding(
        session_id=session.session_id,
        source_digests=source_digests(session),
        source_views={
            alias: source_view_digest(source)
            for alias, source in (session.sources or {"main": session.source}).items()
        },
        columns=list(session.source.columns),
        target=target,
        groups=list(groups),
        revision=revision,
    )


def known_demo_mapping(
    session: IntakeSession,
    target: str,
    groups: list[str],
    inputs: list[str],
    project_root: Path | None = None,
) -> bool:
    """Only the built-in mapping has product-supplied availability information."""
    fields = demo_baseline_fields(
        session.source.digest, session.source.columns, project_root or default_project_root()
    )
    return bool(
        fields
        and target == fields["target"]
        and set(groups) == set(fields["groups"])
        and set(inputs) == set(fields["inputs"])
        and set(session.sources or {"main": session.source}) == {"main"}
    )


def _analysis_recipe(session: IntakeSession, analysis: IntakeAnalysis | None) -> DataRecipe | None:
    held = analysis or session.analysis
    return held.recipe if held else None


def input_confirmation_problem(
    session: IntakeSession,
    analysis: IntakeAnalysis | None = None,
    *,
    project_root: Path | None = None,
) -> str | None:
    """Why the keyless analysis may not be stored or launched; None when it may.

    Applies to custom data analyzed without an agent. Built-in examples are known
    to the product and are exempt. A confirmation is usable only while its binding
    still describes this task, its answer column and the analysis's inputs.
    """
    recipe = _analysis_recipe(session, analysis)
    if recipe is None:
        return None
    held = analysis or session.analysis
    if (
        held is not None
        and held.composition is None
        and held.adapter is None
        and len(recipe.targets) == 1
        and known_demo_mapping(
            session,
            recipe.targets[0].column,
            list(recipe.group_columns),
            [field.column for field in recipe.inputs],
            project_root,
        )
    ):
        return None
    confirmation = session.input_confirmation
    if confirmation is None:
        return _UNCONFIRMED
    binding = confirmation.binding
    if binding.session_id != session.session_id:
        return "输入确认属于另一个任务，已失效；请针对当前任务重新确认。"
    if binding.source_digests != source_digests(session):
        return "数据来源已变化，此前的输入确认已失效；请重新确认预测时刻与可用输入。"
    if binding.columns != list(session.source.columns):
        return "数据字段已变化，此前的输入确认已失效；请重新确认预测时刻与可用输入。"
    if binding.source_views != {
        alias: source_view_digest(source)
        for alias, source in (session.sources or {"main": session.source}).items()
    }:
        return "解析后的数据视图已变化，此前的输入确认已失效；请重新确认预测时刻与可用输入。"
    if len(recipe.targets) != 1 or recipe.targets[0].column != binding.target:
        return f"输入确认针对的答案列是「{binding.target}」；答案列变了，请重新确认预测时刻与可用输入。"
    if set(recipe.group_columns) != set(binding.groups):
        return "业务分组字段已变化，请重新确认预测时刻与可用输入。"
    if not confirmation.prediction_moment.strip() or not 0 <= binding.revision <= session.revision:
        return _UNCONFIRMED
    available = set(confirmation.available_columns)
    missing = [field.column for field in recipe.inputs if field.column not in available]
    if missing:
        return (
            f"「{'」「'.join(missing)}」没有确认为预测时可用的输入。"
            "请把它排除，或先确认预测时确实能拿到它。"
        )
    return None


def require_input_confirmation(
    session: IntakeSession,
    analysis: IntakeAnalysis | None = None,
    *,
    project_root: Path | None = None,
) -> None:
    problem = input_confirmation_problem(session, analysis, project_root=project_root)
    if problem is not None:
        raise ValueError(problem)


def describe_confirmation(confirmation: InputConfirmation) -> str:
    """One sentence for people reading a task: when the prediction happens, with which inputs."""
    return (
        f"预测时刻：{confirmation.prediction_moment}；"
        f"可用输入：{'、'.join(confirmation.available_columns)}。"
    )


__all__ = [
    "KEYLESS_MODEL",
    "confirmation_binding",
    "default_project_root",
    "describe_confirmation",
    "input_confirmation_problem",
    "require_input_confirmation",
    "source_digests",
]
