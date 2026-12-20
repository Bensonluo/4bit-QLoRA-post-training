"""Task-bound correction proposals with lineage, recipe validation and overlap checks.

A proposal records a human-supplied correction against a verified task model. It
never edits datasets, never writes legacy corrections and never starts training.
Membership checks against development or final-test cases stay internal: only a
generic overlap flag and reason are stored or shown, never held-out content.
"""

from __future__ import annotations

import json
import os
import re
import tempfile
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from src.inference.discovery import load_merge_source, read_adapter_base
from src.workbench.intake_models import IntakeSession, SampleSource, SourceRow
from src.workbench.intake_service import IntakeService
from src.workbench.materialize import dataset_is_current
from src.workbench.readonly import require_writable
from src.workbench.recipes import preview_recipe
from src.workbench.sources import canonical, content_digest, is_missing
from src.workbench.training_runs import TrainingRunService

PROPOSAL_ID_PATTERN = re.compile(r"cp-[0-9a-f]{32}")
PROPOSAL_STATUSES = ("pending", "needs_review", "blocked")
_MODEL_OUTPUT_ONLY_NOTE = "模型原回答只作参考，不作为参考答案。"


@dataclass(frozen=True)
class SourceBinding:
    """Resolved model → parent run → task lineage; never guessed from titles."""

    status: str
    reasons: tuple[str, ...]
    loaded_path: str | None
    adapter_dir: str | None
    base_model: str | None
    loaded_base: str | None
    parent_run: dict[str, Any] | None
    task: dict[str, Any] | None
    session: IntakeSession | None

    def lineage(self) -> dict[str, Any]:
        return {
            "model": {
                "loaded_path": self.loaded_path,
                "adapter_dir": self.adapter_dir,
                "base_model": self.base_model,
                "verification": self.status,
            },
            "parent_run": dict(self.parent_run) if self.parent_run is not None else None,
            "task": dict(self.task) if self.task is not None else None,
        }


@dataclass(frozen=True)
class TaskContext:
    rows_by_split: dict[str, list[dict[str, Any]]]
    protected_cases: list[dict[str, Any]]
    issue: str | None


def _now() -> str:
    return datetime.now(timezone.utc).isoformat()


def load_task_context(session: IntakeSession) -> TaskContext:
    """Load verified task rows and protected cases without mutating the task."""
    if session.dataset is None or session.full_data is None or not dataset_is_current(session):
        return TaskContext({}, [], "当前任务数据不是最新版本，需要先确认全量数据与分区。")
    report: dict[str, Any] = {"issues": []}
    try:
        from src.workbench.training_preflight import _verified_partitions

        splits = _verified_partitions(session, report)
    except (OSError, ValueError, TypeError, KeyError):
        return TaskContext({}, [], "当前数据分区无法核验，暂不能登记任务纠正提案。")
    if report["issues"]:
        return TaskContext({}, [], "当前数据分区存在隔离或完整性问题，需先处理。")
    protected: list[dict[str, Any]] = []
    if session.dataset.evaluation_suite is not None:
        try:
            from src.workbench.evaluation_suites import verify_suite

            suite = verify_suite(session.dataset.evaluation_suite)
        except (OSError, ValueError, TypeError, KeyError):
            return TaskContext(splits, [], "固定评测套件无法核验，暂不能登记任务纠正提案。")
        for split in ("validation", "test"):
            protected.extend(suite["cases"][split])
    return TaskContext(
        rows_by_split={split: list(rows) for split, rows in splits.items()},
        protected_cases=protected,
        issue=None,
    )


def _object_fields(value: Any) -> dict[str, Any]:
    """Narrow a persisted optional object before reading its fields."""
    return value if isinstance(value, dict) else {}


def _lineage_problems(session: IntakeSession, lineage: Any) -> list[str]:
    if not isinstance(lineage, dict):
        return ["模型与任务绑定信息缺失，需要人工核对任务归属。"]
    model = _object_fields(lineage.get("model"))
    run = lineage.get("parent_run")
    task = _object_fields(lineage.get("task"))
    recipe = session.analysis.recipe if session.analysis else None
    problems: list[str] = []
    if model.get("verification") != "verified":
        problems.append("当前模型没有可核验的任务训练记录；需要人工核对任务归属。")
    if not isinstance(run, dict) or run.get("status") != "succeeded":
        problems.append("没有已核验成功的父训练运行，需要人工核对模型来源。")
    elif session.dataset is not None and run.get("dataset_version") != session.dataset.version:
        problems.append("父运行使用的数据版本与当前任务数据版本不一致，需要人工复核。")
    if recipe is None or session.dataset is None:
        problems.append("当前任务缺少已确认方案或数据分区，需要人工复核。")
        return list(dict.fromkeys(problems))
    if task.get("session_id") != session.session_id:
        problems.append("模型来源与当前任务不一致，需要人工核对任务归属。")
    if task.get("revision") != session.revision:
        problems.append("任务修订与登记时不一致，需要重新核对。")
    if task.get("recipe_digest") != content_digest(recipe.model_dump()):
        problems.append("当前任务方案与登记时不一致，需要重新核对。")
    if task.get("dataset_version") != session.dataset.version:
        problems.append("任务数据版本与当前分区不一致，需要复核。")
    return list(dict.fromkeys(problems))


def _parse_inputs(
    recipe: Any, input_values: Any, input_text: Any
) -> tuple[dict[str, Any], str | None, dict[str, Any], list[str]]:
    labels = [binding.label for binding in recipe.inputs]
    issues: list[str] = []
    values: dict[str, Any] = {}
    column_values: dict[str, Any] = {}
    if input_values is not None:
        if not isinstance(input_values, dict) or set(input_values) != set(labels):
            return {}, None, {}, ["输入字段与当前任务方案不一致，需要按当前方案填写。"]
        for binding in recipe.inputs:
            value = input_values[binding.label]
            if not isinstance(value, str):
                return {}, None, {}, ["输入值必须是文本，不能填写其他类型。"]
            if is_missing(value):
                return {}, None, {}, ["请填写完整的模型输入，不能留空。"]
            values[binding.label] = value
            column_values[binding.column] = value
        if recipe.input_render == "plain" and len(labels) == 1:
            rendered = values[labels[0]]
        else:
            rendered = "\n".join(f"{label}: {values[label]}" for label in labels)
        if input_text is not None and input_text != rendered:
            return {}, None, {}, ["输入内容与字段标注不一致，请按当前任务填写。"]
        return values, rendered, column_values, issues
    if input_text is not None:
        if not isinstance(input_text, str):
            return {}, None, {}, ["输入内容必须是文本。"]
        if recipe.input_render == "plain" and len(labels) == 1:
            if is_missing(input_text):
                return {}, None, {}, ["请填写完整的模型输入，不能留空。"]
            values = {labels[0]: input_text}
            rendered = input_text
            column_values = {recipe.inputs[0].column: input_text}
            return values, rendered, column_values, issues
        lines = input_text.split("\n")
        if len(lines) != len(labels):
            return {}, None, {}, ["输入内容与当前任务方案的字段标注不一致，需要按当前任务填写。"]
        for binding, line in zip(recipe.inputs, lines, strict=True):
            prefix = f"{binding.label}: "
            if not line.startswith(prefix):
                return (
                    {},
                    None,
                    {},
                    ["输入内容与当前任务方案的字段标注不一致，需要按当前任务填写。"],
                )
            value = line[len(prefix) :]
            if is_missing(value):
                return {}, None, {}, ["请填写完整的模型输入，不能留空。"]
            values[binding.label] = value
            column_values[binding.column] = value
        rendered = "\n".join(f"{label}: {values[label]}" for label in labels)
        return values, rendered, column_values, issues
    return {}, None, {}, ["请填写模型输入。"]


def _normalize_answer(recipe: Any, answer: Any) -> tuple[str | None, dict[str, Any], list[str]]:
    if not isinstance(answer, str) or not answer.strip():
        raise ValueError("必须由了解业务的人明确填写正确答案，不能把模型回答当作参考答案。")
    text = answer.strip()
    if recipe.output_format == "json":
        try:
            parsed = json.loads(text)
        except json.JSONDecodeError:
            return None, {}, ["答案必须是合法的 JSON 对象，字段与当前任务方案的答案字段一致。"]
        labels = [binding.label for binding in recipe.targets]
        if not isinstance(parsed, dict) or set(parsed) != set(labels):
            return None, {}, ["答案字段与当前任务方案的答案字段不一致。"]
        if any(is_missing(parsed[label]) for label in labels):
            return None, {}, ["答案字段不能为空。"]
        normalized = canonical({label: parsed[label] for label in labels})
        return normalized, {binding.label: parsed[binding.label] for binding in recipe.targets}, []
    if not recipe.targets:
        return None, {}, ["当前任务方案没有答案字段，无法登记纠正。"]
    # Single text target; preview_recipe forbids multiple targets in text mode.
    return text, {recipe.targets[0].label: text}, []


def _group_values(
    recipe: Any,
    input_columns: dict[str, Any],
    raw_group_values: Any,
) -> tuple[dict[str, Any] | None, dict[str, Any] | None, list[str], str | None]:
    """Resolve business-group provenance; missing grouping always needs review."""
    columns = list(recipe.group_columns)
    if not columns:
        return None, None, ["当前任务方案没有业务分组字段，需要人工核对分组归属。"], "missing"
    if raw_group_values is not None and not isinstance(raw_group_values, dict):
        return None, None, ["业务分组信息格式不正确，需要人工核对分组归属。"], "missing"
    supplied = raw_group_values or {}
    issues: list[str] = []
    extra = set(supplied) - set(columns)
    if extra:
        issues.append("业务分组字段与当前任务方案不一致，需要人工核对分组归属。")
    values: dict[str, Any] = {}
    explicit_used = False
    missing = False
    for column in columns:
        if column in supplied:
            value = supplied[column]
            explicit_used = True
            if column in input_columns and canonical(input_columns[column]) != canonical(value):
                issues.append("业务分组字段与输入字段的值不一致，需要人工核对。")
            if is_missing(value):
                missing = True
            values[column] = value
        elif column in input_columns:
            value = input_columns[column]
            if is_missing(value):
                missing = True
            values[column] = value
        else:
            missing = True
    if issues:
        return None, None, list(dict.fromkeys(issues)), "missing"
    if missing or len(values) != len(columns):
        return None, None, ["缺少业务分组信息，需要人工核对分组归属后再进入训练。"], "missing"
    provenance = {
        "columns": columns,
        "values": values,
        "source": "explicit" if explicit_used else "input",
    }
    return values, provenance, [], None


def _raw_support(session: IntakeSession, recipe: Any) -> tuple[bool, str | None]:
    report = session.full_data
    if report is None or report.source is None:
        return False, "缺少已确认的全量来源，需补充原始来源资料。"
    if report.source.format not in {"csv", "jsonl"}:
        return (
            False,
            "当前原始来源格式无法安全追加单条记录；请补充原始来源资料。",
        )
    composition = getattr(session.analysis, "composition", None) if session.analysis else None
    adapter = getattr(session.analysis, "adapter", None) if session.analysis else None
    if report.composition_report or report.adapter_report or composition or adapter:
        return (
            False,
            "当前方案使用多来源组合或适配步骤，无法安全还原原始记录；请补充原始来源资料。",
        )
    if recipe.temporal_split is not None:
        return (
            False,
            "当前任务使用时间窗口字段，无法仅凭输入与答案还原原始记录；请补充原始来源资料。",
        )
    # The operator supplies the proposed model-visible text rather than an
    # inferred inverse. Permit only text whitespace normalization here, and
    # require the complete reconstructed row to render exactly the same input,
    # answer and business group in build_proposal. Never guess a source value
    # behind a category mapping, JSON conversion or other content transform.
    if any(
        not (
            step.operation == "strip"
            or (
                step.operation == "replace"
                and step.old.isspace()
                and (not step.new or step.new.isspace())
            )
        )
        for binding in recipe.inputs + recipe.targets
        for step in binding.transforms
    ):
        return (
            False,
            "当前方案包含无法安全还原的字段转换步骤；请补充原始来源资料。",
        )
    if recipe.output_format == "text" and len(recipe.targets) != 1:
        return False, "当前答案方案无法仅凭一条文本答案还原；请补充原始来源资料。"
    covered = (
        {binding.column for binding in recipe.inputs}
        | {binding.column for binding in recipe.targets}
        | set(recipe.group_columns)
    )
    unused = [column for column in report.source.columns if column not in covered]
    if unused:
        return (
            False,
            "全量来源还包含当前方案未使用的字段，无法安全还原完整原始记录；请补充原始来源资料。",
        )
    return True, None


def _check_existing(
    recipe: Any,
    rendered_input: str | None,
    answer_norm: str | None,
    group_values: dict[str, Any] | None,
    rows_by_split: dict[str, list[dict[str, Any]]],
    protected_cases: list[dict[str, Any]],
    existing_proposals: list[dict[str, Any]],
) -> dict[str, bool]:
    checks = {
        "duplicate": False,
        "conflict": False,
        "repeated_rendered_input": False,
        "shared_group": False,
        "protected_overlap": False,
    }
    rows_info: list[tuple[str, dict[str, Any]]] = []
    for split in ("train", "validation", "test"):
        for row in rows_by_split.get(split, []):
            rows_info.append((split, row))
    for case in protected_cases:
        rows_info.append(("protected", case))
    usable_groups = (
        group_values if isinstance(group_values, dict) and recipe.group_columns else None
    )
    for split, row in rows_info:
        if not isinstance(row, dict):
            continue
        input_text = row.get("input")
        if (
            rendered_input is not None
            and isinstance(input_text, str)
            and input_text == rendered_input
        ):
            checks["repeated_rendered_input"] = True
            if split == "train":
                if answer_norm is not None and row.get("output") == answer_norm:
                    checks["duplicate"] = True
                else:
                    checks["conflict"] = True
            else:
                checks["protected_overlap"] = True
        if usable_groups is not None:
            metadata = row.get("metadata")
            existing_group = metadata.get("group") if isinstance(metadata, dict) else None
            if isinstance(existing_group, dict):
                shared = any(
                    column in existing_group
                    and column in usable_groups
                    and canonical(existing_group[column]) == canonical(usable_groups[column])
                    for column in recipe.group_columns
                )
                if shared:
                    checks["shared_group"] = True
                    if split != "train":
                        checks["protected_overlap"] = True
    for existing in existing_proposals:
        if not isinstance(existing, dict):
            continue
        proposal = existing.get("proposal")
        if not isinstance(proposal, dict):
            continue
        if rendered_input is not None and proposal.get("input") == rendered_input:
            checks["repeated_rendered_input"] = True
            if answer_norm is not None and proposal.get("answer") == answer_norm:
                checks["duplicate"] = True
            else:
                checks["conflict"] = True
    return checks


def build_proposal(
    session: IntakeSession,
    lineage: dict[str, Any],
    *,
    input_values: dict[str, str] | None = None,
    input_text: str | None = None,
    answer: str | None,
    group_values: dict[str, str] | None = None,
    model_output: str = "",
    existing_proposals: list[dict[str, Any]] | tuple[dict[str, Any], ...] = (),
    task_context: TaskContext | None = None,
    created_at: str | None = None,
    verified_origin: IntakeSession | None = None,
) -> dict[str, Any]:
    """Build an immutable, reviewable proposal without writing or training anything."""
    recipe = session.analysis.recipe if session.analysis else None
    if recipe is None:
        raise ValueError("当前任务还没有已确认的转换方案，不能登记任务纠正。")
    context = task_context if task_context is not None else load_task_context(session)
    # Apply-time re-review may retain an independently verified historical
    # correction origin while judging the proposed row against current data.
    binding_issues = _lineage_problems(verified_origin or session, lineage)
    if verified_origin is not None and (
        verified_origin.session_id != session.session_id
        or verified_origin.analysis is None
        or verified_origin.analysis.recipe != recipe
    ):
        binding_issues.append("历史纠正来源与当前任务或方案不一致。")
    parsed_inputs, rendered_input, input_columns, input_issues = _parse_inputs(
        recipe, input_values, input_text
    )
    answer_norm, target_values, answer_issues = _normalize_answer(recipe, answer)
    resolved_groups, group_provenance, group_issues, group_state = _group_values(
        recipe, input_columns, group_values
    )

    raw_supported, raw_issue = _raw_support(session, recipe)
    validation_issues = list(input_issues) + list(answer_issues)
    raw_values: dict[str, Any] | None = None
    full_data = session.full_data
    if (
        raw_supported
        and full_data is not None
        and not validation_issues
        and rendered_input is not None
        and answer_norm is not None
    ):
        full_columns = list(full_data.source.columns)
        raw_row: dict[str, Any] = dict.fromkeys(full_columns)
        for binding in recipe.inputs:
            raw_row[binding.column] = parsed_inputs[binding.label]
        if recipe.output_format == "json":
            for binding in recipe.targets:
                raw_row[binding.column] = target_values[binding.label]
        else:
            raw_row[recipe.targets[0].column] = answer_norm
        if resolved_groups:
            for column, value in resolved_groups.items():
                if (
                    column in raw_row
                    and raw_row[column] is not None
                    and column not in {binding.column for binding in recipe.inputs}
                ):
                    if canonical(raw_row[column]) != canonical(value):
                        validation_issues.append("业务分组字段与答案字段的值不一致，需要人工核对。")
                else:
                    raw_row[column] = value
        if not validation_issues:
            try:
                synthetic = SampleSource(
                    name="proposal",
                    digest=full_data.source.digest,
                    format=full_data.source.format,
                    columns=full_columns,
                    rows=[SourceRow(row_id="proposal", line=1, values=raw_row)],
                )
                preview_row = preview_recipe(synthetic, recipe).rows[0]
            except (ValueError, TypeError) as exc:
                validation_issues.append(f"当前方案无法按原规则转换该条纠正：{exc}")
            else:
                if preview_row.status != "ready":
                    validation_issues.append("该条纠正未通过当前方案的转换检查，需要人工复核。")
                if preview_row.input != rendered_input:
                    validation_issues.append(
                        "输入内容与当前任务方案的渲染结果不一致，需要人工复核。"
                    )
                if preview_row.target != answer_norm:
                    validation_issues.append("答案与当前任务方案的转换结果不一致，需要人工复核。")
                if resolved_groups is not None and preview_row.group != resolved_groups:
                    validation_issues.append("还原的业务分组与提案不一致，需要人工复核。")
                if not validation_issues:
                    raw_values = raw_row
    if raw_supported and raw_values is None and not validation_issues:
        # Raw reconstruction needs complete grouping even if preview could run.
        raw_issue = "缺少业务分组信息，无法还原完整原始记录；请补充原始来源资料。"

    overlap_checks = _check_existing(
        recipe,
        rendered_input,
        answer_norm,
        resolved_groups,
        context.rows_by_split,
        context.protected_cases,
        [
            item
            for item in existing_proposals
            if isinstance(item, dict)
            and isinstance(item.get("lineage"), dict)
            and isinstance(item["lineage"].get("task"), dict)
            and item["lineage"]["task"].get("session_id") == session.session_id
            and item["lineage"]["task"].get("revision")
            in {session.revision, (verified_origin or session).revision}
            and isinstance(item.get("checks"), dict)
            # Ineligible input/group attempts must be repairable. Retain valid
            # contradictory proposals for a live recheck, while actual duplicate
            # inputs already in the dataset are checked above.
            and all(
                item["checks"].get(key) is True
                for key in (
                    "task_binding_verified",
                    "recipe_valid",
                    "group_complete",
                    "raw_source_supported",
                )
            )
            and not item["checks"].get("protected_overlap")
            and (item.get("eligible") is True or item["checks"].get("conflict") is True)
        ],
    )
    checks: dict[str, Any] = dict(overlap_checks)
    checks.update(
        {
            "task_binding_verified": not binding_issues,
            "recipe_valid": not validation_issues,
            "issues": list(dict.fromkeys(validation_issues)),
            "group_complete": group_state != "missing",
            "raw_source_supported": raw_supported and raw_values is not None,
            "raw_source_issue": raw_issue,
        }
    )
    if checks["raw_source_supported"]:
        checks["raw_source_issue"] = None

    blocked_reasons: list[str] = []
    review_reasons: list[str] = []
    pending_notes: list[str] = []
    if checks["protected_overlap"]:
        blocked_reasons.append("与受保护的开发或最终测试题重叠，不能进入训练。")
    if checks["duplicate"]:
        review_reasons.append("已存在相同的输入与答案，不能重复加入训练数据。")
    if checks["conflict"]:
        review_reasons.append(
            "相同模型输入已存在不同答案，需要人工核对冲突，才能决定是否加入训练。"
        )
    review_reasons.extend(binding_issues)
    if context.issue:
        review_reasons.append(context.issue)
    review_reasons.extend(validation_issues)
    review_reasons.extend(group_issues)
    raw_note = None
    if not raw_supported and raw_issue or raw_supported and raw_values is None and raw_issue:
        raw_note = raw_issue
    if raw_note:
        if checks["protected_overlap"] or review_reasons:
            pending_notes.append(raw_note)
        else:
            pending_notes.append(raw_note)

    if blocked_reasons:
        status = "blocked"
    elif review_reasons:
        status = "needs_review"
    else:
        status = "pending"
    reasons = list(dict.fromkeys(blocked_reasons + review_reasons + pending_notes))
    eligible = bool(
        status == "pending"
        and checks["raw_source_supported"]
        and checks["group_complete"]
        and checks["recipe_valid"]
        and checks["task_binding_verified"]
        and not checks["duplicate"]
        and not checks["conflict"]
        and not checks["protected_overlap"]
    )
    context_record = {
        "answer_origin": "explicit_human",
        "model_output_note": _MODEL_OUTPUT_ONLY_NOTE if model_output else "",
    }
    if model_output:
        context_record["model_output"] = str(model_output)

    proposal_core: dict[str, Any] = {
        "kind": "task_correction",
        "lineage": lineage,
        "proposal": {
            "instruction": recipe.instruction,
            "input": rendered_input,
            "answer": answer_norm,
            "input_values": parsed_inputs,
            "group": resolved_groups,
        },
        "group_provenance": group_provenance,
        "raw_source": {
            "supported": bool(checks["raw_source_supported"]),
            "issue": checks["raw_source_issue"],
            "values": raw_values,
        },
        "context": context_record,
        "checks": checks,
        "status": status,
        "eligible": eligible,
        "reasons": reasons,
    }
    proposal_id = "cp-" + content_digest(proposal_core)[:32]
    timestamp = created_at or _now()
    record = {
        **proposal_core,
        "proposal_id": proposal_id,
        "created_at": timestamp,
    }
    record["proposal_digest"] = content_digest(record)
    return record


def verify_loaded_model_for_run(run: dict[str, Any], adapter_dir: Path, loaded_path: str) -> None:
    """Verify the actual selected adapter/export, not merely its declared parent path."""
    artifacts = run.get("artifacts") or {}
    manifest = artifacts.get("manifest")
    output = run.get("output_dir")
    if (
        run.get("status") != "succeeded"
        or not isinstance(manifest, str)
        or not isinstance(output, str)
    ):
        raise ValueError("来源模型没有已核验的父训练产物。")
    if Path(manifest).resolve().parent != adapter_dir or Path(output).resolve() != adapter_dir:
        raise ValueError("来源模型目录与已核验的父训练产物不一致。")
    selected = Path(loaded_path).expanduser().resolve()
    if selected == adapter_dir:
        return
    # A legacy merge_source.json is a navigation hint, not proof of the actual weights.
    from src.workbench.model_export import plan_model_export

    try:
        evidence = json.loads((selected / "export_evidence.json").read_text(encoding="utf-8"))
        trial = evidence.get("trial_export", False)
        if not isinstance(trial, bool):
            raise ValueError("交接证据的试用状态无效。")
        plan = plan_model_export(
            run, selected, export_format="hf", trial_export=trial, _verify_content=True
        )
    except (OSError, ValueError, AttributeError, TypeError) as exc:
        raise ValueError("合并模型缺少可核验的导出文件证据，不能绑定任务。") from exc
    if plan.get("status") != "already_exported":
        raise ValueError("合并模型的实际文件或训练来源未通过导出证据核验，不能绑定任务。")


def resolve_source_binding(
    project_root: str | Path,
    *,
    loaded_adapter: str | None = None,
    loaded_base: str | None = None,
    training_service: TrainingRunService | None = None,
    intake_service: IntakeService | None = None,
) -> SourceBinding:
    """Resolve a loaded chat model to its verified workbench run and task."""
    root = Path(project_root).resolve()
    loaded_path: str | None = None
    adapter_dir: Path | None = None
    base_model: str | None = None
    if loaded_adapter:
        adapter_dir = Path(loaded_adapter).expanduser().resolve()
        loaded_path = str(adapter_dir)
        base_model = read_adapter_base(adapter_dir) or None
    elif loaded_base:
        merged = Path(loaded_base).expanduser().resolve()
        loaded_path = str(merged)
        # Modern workbench exports carry exact source and output identities.
        # Older configurations only contain a navigation hint; verify below.
        source: dict[str, Any] | None
        try:
            evidence = json.loads((merged / "export_evidence.json").read_text(encoding="utf-8"))
            source = {
                "adapter_dir": evidence.get("adapter_dir"),
                "base_model": evidence.get("base_model_path"),
            }
        except (OSError, ValueError, AttributeError):
            source = load_merge_source(merged)
        if source and isinstance(source.get("adapter_dir"), str):
            adapter_dir = Path(source["adapter_dir"]).expanduser().resolve()
            base_value = source.get("base_model")
            base_model = base_value if isinstance(base_value, str) and base_value else None
    if adapter_dir is None:
        reason = (
            "当前模型没有可核验的任务训练记录（可能是底座、独立训练或外部模型）；"
            "旧补充数据仅能用于另起独立新训练，未验证任务归属。"
        )
        return SourceBinding(
            status="unverified",
            reasons=(reason,),
            loaded_path=loaded_path,
            adapter_dir=None,
            base_model=base_model,
            loaded_base=str(Path(loaded_base).expanduser().resolve()) if loaded_base else None,
            parent_run=None,
            task=None,
            session=None,
        )
    training = training_service or TrainingRunService(
        root / "outputs" / "workbench" / "training",
        project_root=root,
        read_only=True,
    )
    try:
        runs, unreadable = training.list_runs_tolerant()
    except (OSError, ValueError) as exc:
        return SourceBinding(
            status="needs_review",
            reasons=(f"训练运行记录无法读取，不能确认任务归属：{exc}",),
            loaded_path=loaded_path,
            adapter_dir=str(adapter_dir),
            base_model=base_model,
            loaded_base=str(Path(loaded_base).expanduser().resolve()) if loaded_base else None,
            parent_run=None,
            task=None,
            session=None,
        )
    matches = [
        run
        for run in runs
        if isinstance(run.get("output_dir"), str)
        and Path(run["output_dir"]).expanduser().resolve() == adapter_dir
    ]
    if not matches:
        reason = (
            "部分训练运行记录无法读取，不能确认当前模型是否属于任务训练。"
            if unreadable
            else "当前模型没有可核验的任务训练记录；旧补充数据未验证任务归属。"
        )
        return SourceBinding(
            status="needs_review" if unreadable else "unverified",
            reasons=(reason,),
            loaded_path=loaded_path,
            adapter_dir=str(adapter_dir),
            base_model=base_model,
            loaded_base=str(Path(loaded_base).expanduser().resolve()) if loaded_base else None,
            parent_run=None,
            task=None,
            session=None,
        )
    if len(matches) > 1:
        return SourceBinding(
            status="needs_review",
            reasons=("找到多个训练运行记录对应这个模型，任务归属不明确。",),
            loaded_path=loaded_path,
            adapter_dir=str(adapter_dir),
            base_model=base_model,
            loaded_base=str(Path(loaded_base).expanduser().resolve()) if loaded_base else None,
            parent_run=None,
            task=None,
            session=None,
        )
    run = matches[0]
    record_base = run.get("model_path")
    if run.get("status") != "succeeded":
        return SourceBinding(
            status="needs_review",
            reasons=("训练运行没有成功完成或产物未通过核验，不能作为任务纠正来源。",),
            loaded_path=loaded_path,
            adapter_dir=str(adapter_dir),
            base_model=base_model,
            loaded_base=str(Path(loaded_base).expanduser().resolve()) if loaded_base else None,
            parent_run=None,
            task=None,
            session=None,
        )
    if not isinstance(record_base, str) or not base_model:
        return SourceBinding(
            status="needs_review",
            reasons=("无法核验模型底座与训练运行记录的对应关系，不能绑定任务。",),
            loaded_path=loaded_path,
            adapter_dir=str(adapter_dir),
            base_model=base_model,
            loaded_base=str(Path(loaded_base).expanduser().resolve()) if loaded_base else None,
            parent_run=None,
            task=None,
            session=None,
        )
    if Path(record_base).expanduser() != Path(base_model).expanduser():
        return SourceBinding(
            status="needs_review",
            reasons=("模型底座与训练运行记录不一致，不能绑定任务。",),
            loaded_path=loaded_path,
            adapter_dir=str(adapter_dir),
            base_model=base_model,
            loaded_base=str(Path(loaded_base).expanduser().resolve()) if loaded_base else None,
            parent_run=None,
            task=None,
            session=None,
        )
    try:
        verify_loaded_model_for_run(run, adapter_dir, loaded_path or str(adapter_dir))
    except (OSError, ValueError, TypeError, AttributeError) as exc:
        return SourceBinding(
            status="needs_review",
            reasons=(str(exc),),
            loaded_path=loaded_path,
            adapter_dir=str(adapter_dir),
            base_model=base_model,
            loaded_base=str(Path(loaded_base).expanduser().resolve()) if loaded_base else None,
            parent_run=None,
            task=None,
            session=None,
        )
    intake = intake_service or IntakeService(
        root / "outputs" / "workbench" / "intake", read_only=True
    )
    try:
        session = intake.load(str(run.get("session_id", "")))
    except (OSError, ValueError, TypeError):
        return SourceBinding(
            status="needs_review",
            reasons=("找不到训练运行对应的当前任务，需要复核任务归属。",),
            loaded_path=loaded_path,
            adapter_dir=str(adapter_dir),
            base_model=base_model,
            loaded_base=str(Path(loaded_base).expanduser().resolve()) if loaded_base else None,
            parent_run=None,
            task=None,
            session=None,
        )
    recipe = session.analysis.recipe if session.analysis else None
    if recipe is None or session.dataset is None or not dataset_is_current(session):
        return SourceBinding(
            status="needs_review",
            reasons=("当前任务的数据分区不是最新版本或尚未完成，需要复核任务数据版本。",),
            loaded_path=loaded_path,
            adapter_dir=str(adapter_dir),
            base_model=base_model,
            loaded_base=str(Path(loaded_base).expanduser().resolve()) if loaded_base else None,
            parent_run=None,
            task=None,
            session=None,
        )
    if run.get("dataset_version") != session.dataset.version:
        return SourceBinding(
            status="needs_review",
            reasons=("父运行使用的数据版本与当前任务数据版本不一致，需要复核。",),
            loaded_path=loaded_path,
            adapter_dir=str(adapter_dir),
            base_model=base_model,
            loaded_base=str(Path(loaded_base).expanduser().resolve()) if loaded_base else None,
            parent_run=None,
            task=None,
            session=None,
        )
    parent_run = {
        "run_id": run["run_id"],
        "status": run["status"],
        "dataset_version": run["dataset_version"],
        "session_revision": run.get("session_revision"),
        "base_model": record_base,
        "output_dir": run["output_dir"],
    }
    task = {
        "session_id": session.session_id,
        "revision": session.revision,
        "goal": session.goal,
        "dataset_version": session.dataset.version,
        "instruction": recipe.instruction,
        "recipe_digest": content_digest(recipe.model_dump()),
    }
    return SourceBinding(
        status="verified",
        reasons=(),
        loaded_path=loaded_path,
        adapter_dir=str(adapter_dir),
        base_model=base_model,
        loaded_base=str(Path(loaded_base).expanduser().resolve()) if loaded_base else None,
        parent_run=parent_run,
        task=task,
        session=session,
    )


class ProposalService:
    """Persistent, integrity-checked store for task-bound correction proposals."""

    def __init__(self, root: str | Path, *, read_only: bool = False):
        self.root = Path(root)
        self.read_only = read_only
        if not read_only:
            self.root.mkdir(parents=True, exist_ok=True)

    def _path(self, proposal_id: str) -> Path:
        if not isinstance(proposal_id, str) or not PROPOSAL_ID_PATTERN.fullmatch(proposal_id):
            raise ValueError("无效的纠正提案编号。")
        return self.root / f"{proposal_id}.json"

    @staticmethod
    def _verify(record: Any, path: Path) -> dict[str, Any]:
        if not isinstance(record, dict):
            raise ValueError("纠正提案记录格式不正确。")
        payload = {key: value for key, value in record.items() if key != "proposal_digest"}
        if record.get("proposal_digest") != content_digest(payload):
            raise ValueError("纠正提案记录哈希不匹配，不能信任。")
        if record.get("proposal_id") != path.stem:
            raise ValueError("纠正提案记录身份不匹配。")
        if record.get("status") not in PROPOSAL_STATUSES:
            raise ValueError("纠正提案状态无效。")
        if (
            any(
                not isinstance(record.get(key), dict)
                for key in ("lineage", "proposal", "checks", "raw_source", "context")
            )
            or record["context"].get("answer_origin") != "explicit_human"
        ):
            raise ValueError("纠正提案的业务输入、人工答案或核验记录格式不正确。")
        return record

    def _load_file(self, path: Path) -> dict[str, Any]:
        try:
            raw = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as exc:
            raise ValueError("纠正提案记录无法读取。") from exc
        return self._verify(raw, path)

    def get(self, proposal_id: str) -> dict[str, Any]:
        path = self._path(proposal_id)
        if not path.is_file():
            raise ValueError("找不到这份纠正提案。")
        return self._load_file(path)

    def list_proposals_tolerant(self) -> tuple[list[dict[str, Any]], int]:
        if not self.root.is_dir():
            return [], 0
        records: list[dict[str, Any]] = []
        unreadable = 0
        for path in sorted(self.root.glob("cp-*.json")):
            try:
                records.append(self._load_file(path))
            except ValueError:
                unreadable += 1
        records.sort(
            key=lambda item: (str(item.get("created_at", "")), item.get("proposal_id", ""))
        )
        records.reverse()
        return records, unreadable

    def list_proposals(self, *, session_id: str | None = None) -> list[dict[str, Any]]:
        records, _ = self.list_proposals_tolerant()
        if session_id is not None:
            records = [
                record
                for record in records
                if isinstance(record.get("lineage", {}).get("task"), dict)
                and record["lineage"]["task"].get("session_id") == session_id
            ]
        return records

    def create(
        self,
        session: IntakeSession,
        binding: SourceBinding | dict[str, Any],
        *,
        input_values: dict[str, str] | None = None,
        input_text: str | None = None,
        answer: str | None,
        group_values: dict[str, str] | None = None,
        model_output: str = "",
        task_context: TaskContext | None = None,
    ) -> dict[str, Any]:
        require_writable(self.read_only)
        existing, unreadable = self.list_proposals_tolerant()
        if unreadable:
            raise ValueError("已有纠正提案记录损坏，无法确认重复；未创建新提案。")
        lineage = binding.lineage() if isinstance(binding, SourceBinding) else binding
        proposal = build_proposal(
            session,
            lineage,
            input_values=input_values,
            input_text=input_text,
            answer=answer,
            group_values=group_values,
            model_output=model_output,
            existing_proposals=existing,
            task_context=task_context,
        )
        # A repeated click or stale duplicate submission returns the existing
        # record unchanged instead of piling up a second review item.
        for record in existing:
            if (
                record.get("lineage") == proposal.get("lineage")
                and record.get("proposal", {}).get("input_values")
                == proposal["proposal"]["input_values"]
                and record.get("proposal", {}).get("answer") == proposal["proposal"]["answer"]
                and record.get("proposal", {}).get("group") == proposal["proposal"]["group"]
                and record.get("context") == proposal.get("context")
                # An old ineligible draft must not hide a newly eligible
                # proposal after supported reconstruction or validation changes.
                and (record.get("eligible") is True or proposal.get("eligible") is not True)
            ):
                return record
        path = self._path(proposal["proposal_id"])
        if path.exists():
            return self._load_file(path)
        payload = json.dumps(proposal, ensure_ascii=False, indent=2, sort_keys=True)
        handle, temporary = tempfile.mkstemp(prefix=".pending-", dir=self.root)
        try:
            with os.fdopen(handle, "w", encoding="utf-8") as stream:
                stream.write(payload)
            try:
                os.link(temporary, path)
            except FileExistsError:
                return self._load_file(path)
        finally:
            Path(temporary).unlink(missing_ok=True)
        return proposal
