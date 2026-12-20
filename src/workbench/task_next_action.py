"""Read-only next-action resolution for an existing business task.

The preparation progress computed by ``intake_service.next_action`` stays the
same. Once data preparation has passed preflight, this module joins the latest
verified records of the selected task and its current dataset branch and
derives the next action. Nothing here writes records or launches workers: every
reader is opened read-only, and a missing, corrupt or ambiguous link is treated
as unknown rather than guessed from a title, filename or display ID.
"""

from __future__ import annotations

import re
import sqlite3
from collections.abc import Iterable, Mapping
from dataclasses import asdict, dataclass, field, replace
from pathlib import Path
from typing import Any

from src.workbench.acceptance import AcceptanceService
from src.workbench.business_evaluation import BusinessEvaluationService
from src.workbench.evaluation_suites import EvalSuiteService, assert_compatible
from src.workbench.input_confirmation import (
    UNCONFIRMED_INPUT_MESSAGE,
    input_confirmation_problem,
)
from src.workbench.intake_models import IntakeSession
from src.workbench.intake_service import next_action
from src.workbench.iteration_execution import (
    MANAGED as EXECUTION_MANAGED,
)
from src.workbench.iteration_execution import (
    TERMINAL as EXECUTION_TERMINAL,
)
from src.workbench.iteration_execution import IterationExecutionService
from src.workbench.iterations import IterationService
from src.workbench.materialize import dataset_is_current
from src.workbench.pretraining_decision import (
    OUTCOME_NAMES,
    PretrainingDecisionService,
)
from src.workbench.report_summary import ACCEPTANCE_DECISION_NAMES
from src.workbench.sources import content_digest
from src.workbench.task_evidence import report_owned_by_task, run_matches_model
from src.workbench.training_runs import TrainingRunService

PREPARATION_STEPS = ("目标与样例", "监督核验", "全量验证", "独立分区", "训练预检", "准备训练")
POST_PREPARATION_STEP = 5
# Preparation wording kept from the existing task progress; order matches PREPARATION_STEPS.
PREPARATION_STATES: dict[str, tuple[str, str, int | None, bool]] = {
    "awaiting_analysis": ("待分析目标与数据", "梳理业务输入、期望答案与样例数据。", 0, False),
    "needs_business_answers": ("待补充业务判断", "先回答影响方案确认的业务问题。", 0, True),
    "needs_capability": ("资料或能力待补齐", "核对当前缺口，补充资料或调整业务目标。", 0, True),
    "needs_recipe": ("转换方案待完善", "完善输入与答案的处理规则，再核对真实预览。", 0, True),
    "needs_data_revision": (
        "数据问题待处理",
        "检查转换异常与同输入答案冲突，再修订资料或规则。",
        1,
        True,
    ),
    "needs_labels": (
        "待补充监督答案",
        "补齐缺失的答案，确认这些标签正是业务希望模型学习的内容。",
        1,
        True,
    ),
    "review_preview": ("待核验监督语义", "核对真实转换预览，通过对比核验后确认方案。", 1, False),
    "awaiting_full_data": (
        "待提供全量数据",
        "样例方案已确认，继续核验全量数据的覆盖与质量。",
        2,
        False,
    ),
    "awaiting_full_validation": (
        "待验证全量数据",
        "检查全量覆盖、冲突、业务分组与训练消费要求。",
        2,
        False,
    ),
    "needs_full_data_revision": (
        "全量数据待修订",
        "处理报告中的阻断问题后，重新验证全量数据。",
        2,
        True,
    ),
    "review_full_data": (
        "待确认全量报告",
        "核对覆盖范围及问题处理结果，确认本次全量数据。",
        2,
        False,
    ),
    "awaiting_dataset_split": (
        "待生成独立分区",
        "准备版本化的训练、开发与最终测试分区。",
        3,
        False,
    ),
    "ready_for_training_preflight": (
        "待训练前检查",
        "用真实 tokenizer 检查答案保留、截断与训练协议。",
        4,
        False,
    ),
    "preflight_passed": (
        "数据预检已通过",
        "在任务中核对训练方案，并查看训练、对照与迭代记录。",
        POST_PREPARATION_STEP,
        False,
    ),
}
_UNKNOWN_PREPARATION = ("状态待核对", "打开任务记录核对当前状态与下一步。", None, True)

_DECISION_ACTIONS: dict[str, tuple[str, str, bool]] = {
    "adopt": (
        "已记录采用决定，准备最终验收或交接",
        "本轮对照的决定是采用；可在本轮模型上做最终验收、合并或导出，并保留开发证据。",
        False,
    ),
    "continue": (
        "按已记录决定继续下一轮改进",
        "本轮决定为继续改进；请基于当前对照提出并确认下一轮方案。",
        False,
    ),
    "stop": (
        "已记录停止决定，查看当前模型与证据",
        "本轮决定为停止；当前模型与证据保留，可在需要时重新决定或准备交付。",
        False,
    ),
    "insufficient_evidence": (
        "已记录证据不足，补查后再决定",
        "本轮证据不足以判断；请补齐对照或人工核对后再记录决定。",
        True,
    ),
}
_STORE_NAMES = {
    "training": "训练记录",
    "evaluation": "评测报告",
    "iterations": "改进轮次",
    "acceptance": "验收记录",
    "decisions": "训练前决定",
    "suites": "固定评测题集",
    "executions": "轮次执行记录",
}
_READ_ERRORS = (OSError, ValueError, TypeError, KeyError, AttributeError, sqlite3.Error)
_SUITE_ID_PATTERN = re.compile(r"^[0-9a-f]{64}$")


@dataclass(frozen=True)
class TaskAction:
    key: str
    label: str
    hint: str
    preparation: str
    step: int | None
    attention: bool = False
    anchor: str | None = None


@dataclass(frozen=True)
class SuiteEntry:
    reference: dict[str, Any]
    anchor: dict[str, Any]


@dataclass(frozen=True)
class TaskRecords:
    runs: tuple[dict[str, Any], ...] = ()
    unreadable_runs: int = 0
    reports: tuple[Any, ...] = ()
    report_errors: int = 0
    iterations: tuple[dict[str, Any], ...] = ()
    unreadable_iterations: int = 0
    development_decisions: tuple[dict[str, Any], ...] = ()
    unreadable_development_decisions: int = 0
    acceptances: tuple[dict[str, Any], ...] = ()
    unreadable_acceptances: int = 0
    decisions: tuple[dict[str, Any], ...] = ()
    unreadable_decisions: int = 0
    latest_decisions: Mapping[str, dict[str, Any]] = field(default_factory=dict)
    suites: Mapping[str, SuiteEntry] = field(default_factory=dict)
    suite_errors: int = 0
    executions: Mapping[str, dict[str, Any]] = field(default_factory=dict)
    execution_errors: int = 0
    store_errors: tuple[str, ...] = ()


def load_task_records(
    project_root: str | Path,
    *,
    sessions: Iterable[IntakeSession] = (),
    read_only: bool = True,
) -> TaskRecords:
    """Read every workbench store once, tolerating damaged entries."""
    root = Path(project_root).resolve()
    workbench = root / "outputs/workbench"
    errors: list[str] = []

    runs: list[dict[str, Any]] = []
    unreadable_runs = 0
    try:
        training = TrainingRunService(
            workbench / "training", project_root=root, read_only=read_only
        )
        runs, unreadable_runs = training.list_runs_tolerant()
    except _READ_ERRORS:
        errors.append("training")

    reports: list[Any] = []
    report_errors = 0
    try:
        evaluation = BusinessEvaluationService(workbench / "evaluations", read_only=read_only)
        reports = list(evaluation.list_reports(purpose=None))
        report_errors = len(evaluation.load_errors)
    except _READ_ERRORS:
        errors.append("evaluation")

    iterations: list[dict[str, Any]] = []
    unreadable_iterations = 0
    development_decisions: list[dict[str, Any]] = []
    unreadable_development_decisions = 0
    try:
        iteration_service = IterationService(
            workbench / "iterations",
            workbench / "training",
            workbench / "evaluations",
            read_only=read_only,
        )
        iterations, unreadable_iterations = iteration_service.list_iterations_tolerant()
        development_decisions, unreadable_development_decisions = (
            iteration_service.list_development_decisions_tolerant()
        )
    except _READ_ERRORS:
        errors.append("iterations")

    acceptances: list[dict[str, Any]] = []
    unreadable_acceptances = 0
    try:
        acceptance_service = AcceptanceService(
            workbench / "acceptance", workbench / "evaluations", read_only=read_only
        )
        acceptances, unreadable_acceptances = acceptance_service.list_acceptances_tolerant()
    except _READ_ERRORS:
        errors.append("acceptance")

    decisions: list[dict[str, Any]] = []
    unreadable_decisions = 0
    latest_decisions: dict[str, dict[str, Any]] = {}
    try:
        decision_service = PretrainingDecisionService(
            workbench / "pretraining-decisions",
            scoring_root=workbench / "business-scoring",
            scores_root=workbench / "baseline-scores",
            suites_root=workbench / "evaluation-suites",
            read_only=read_only,
        )
        decisions, unreadable_decisions = decision_service.records_tolerant()
        for session in sessions:
            owned = [item for item in decisions if item.get("session_id") == session.session_id]
            if not owned:
                continue
            try:
                latest_decisions[session.session_id] = decision_service.decorate(owned[0], session)
            except _READ_ERRORS:
                unreadable_decisions += 1
    except _READ_ERRORS:
        errors.append("decisions")

    suites: dict[str, SuiteEntry] = {}
    suite_errors = 0
    suites_root = workbench / "evaluation-suites"
    if suites_root.is_dir():
        try:
            suite_service = EvalSuiteService(suites_root, read_only=read_only)
            for path in sorted(suites_root.glob("*.json")):
                if not _SUITE_ID_PATTERN.fullmatch(path.stem):
                    continue
                try:
                    reference = suite_service.get(path.stem)
                    manifest = suite_service.verify(reference)
                    suites[path.stem] = SuiteEntry(
                        reference=dict(reference), anchor=dict(manifest["anchor_dataset"])
                    )
                except (OSError, ValueError, KeyError, TypeError):
                    suite_errors += 1
        except _READ_ERRORS:
            errors.append("suites")

    executions: dict[str, dict[str, Any]] = {}
    execution_errors = 0
    if iterations:
        try:
            execution_service = IterationExecutionService(
                workbench / "iterations/executions",
                workbench / "intake",
                workbench / "iterations",
                workbench / "training",
                workbench / "evaluations",
                project_root=root,
            )
            for item in iterations:
                iteration_id = item.get("iteration_id")
                if not isinstance(iteration_id, str):
                    continue
                try:
                    record = execution_service.get(iteration_id)
                except _READ_ERRORS:
                    execution_errors += 1
                    continue
                if record is None:
                    continue
                if isinstance(record, dict) and isinstance(record.get("status"), str):
                    executions[iteration_id] = record
                else:
                    execution_errors += 1
        except _READ_ERRORS:
            errors.append("executions")

    return TaskRecords(
        runs=tuple(runs),
        unreadable_runs=unreadable_runs,
        reports=tuple(reports),
        report_errors=report_errors,
        iterations=tuple(iterations),
        unreadable_iterations=unreadable_iterations,
        development_decisions=tuple(development_decisions),
        unreadable_development_decisions=unreadable_development_decisions,
        acceptances=tuple(acceptances),
        unreadable_acceptances=unreadable_acceptances,
        decisions=tuple(decisions),
        unreadable_decisions=unreadable_decisions,
        latest_decisions=latest_decisions,
        suites=suites,
        suite_errors=suite_errors,
        executions=executions,
        execution_errors=execution_errors,
        store_errors=tuple(errors),
    )


def task_action(
    session: IntakeSession,
    records: TaskRecords | None = None,
    *,
    project_root: str | Path | None = None,
) -> TaskAction:
    """Derive the single next action for a task within its verified branch."""
    root = Path(project_root).resolve() if project_root else Path(__file__).resolve().parents[2]
    if records is None:
        records = load_task_records(root, sessions=[session], read_only=True)
    preparation = next_action(session)

    if session.dataset is not None and not dataset_is_current(session):
        return _review_change(
            session,
            preparation,
            "数据来源、全量资料或转换方案在独立分区生成后发生了变化；请先核对变化，再决定修订资料或另起一个版本。",
        )
    if session.analysis is not None and session.analysis.recipe is not None:
        problem = input_confirmation_problem(session, project_root=root)
        if problem is not None and problem != UNCONFIRMED_INPUT_MESSAGE:
            return _review_change(session, preparation, problem)
    if preparation not in {"preflight_passed", "ready_for_training_preflight"}:
        return _preparation_action(preparation)

    action = _prepared_branch_action(session, records, preparation)
    if preparation != "preflight_passed":
        # Deciding to retain an incumbent does not require tokenizer or model
        # work. Still show the real preparation progress for a user who stops,
        # or whose already-running trial no longer needs another preflight.
        return replace(action, preparation=preparation, step=PREPARATION_STATES[preparation][2])
    return action


def _prepared_branch_action(
    session: IntakeSession, records: TaskRecords, preparation: str
) -> TaskAction:
    unreadable = _unreadable_parts(records)
    if unreadable:
        return _review_change(
            session,
            preparation,
            "有部分记录暂不可读（"
            + "、".join(unreadable)
            + "），无法确认当前分支；请先检查或修复这些记录。",
            anchor=session.dataset.version if session.dataset is not None else None,
        )

    dataset = session.dataset
    if dataset is None:  # pragma: no cover - preflight_passed implies a current dataset
        return _preparation_action(preparation)
    suite_id, suite_problem = _resolve_suite(session, records.suites)
    if suite_problem is not None:
        return _review_change(session, preparation, suite_problem, anchor=dataset.version)

    session_iterations = [
        item
        for item in records.iterations
        if isinstance(item, dict) and item.get("session_id") == session.session_id
    ]
    current_iterations: list[dict[str, Any]] = []
    drift = False
    current_digest = content_digest(dataset.model_dump())
    for item in session_iterations:
        item_suite = item.get("evaluation_suite")
        item_suite_id = item_suite.get("suite_id") if isinstance(item_suite, dict) else None
        status = item.get("status")
        if suite_id is not None and item_suite_id == suite_id:
            actual = item.get("actual_dataset")
            if status == "decided" and (
                (
                    isinstance(actual, dict)
                    and actual.get("version")
                    and actual["version"] != dataset.version
                )
                or (
                    not actual
                    and isinstance(item.get("proposal_dataset_digest"), str)
                    and item["proposal_dataset_digest"] != current_digest
                )
            ):
                # Keep old decisions as history. They must not override the
                # preparation step for a new correction/data version.
                continue
            if (
                isinstance(actual, dict)
                and actual.get("version")
                and actual["version"] != dataset.version
                and status != "decided"
            ):
                drift = True
            if status in {"proposed", "confirmed"}:
                recorded = item.get("proposal_dataset_digest")
                if isinstance(recorded, str) and recorded != current_digest:
                    drift = True
            current_iterations.append(item)
        elif status != "decided":
            drift = True
    if drift:
        return _review_change(
            session,
            preparation,
            "存在未完成的改进轮次绑定到旧的固定评测题集或旧数据版本；请核对变化并选择当前分支。",
            anchor=dataset.version,
        )

    current_runs = [
        item
        for item in records.runs
        if isinstance(item, dict)
        and item.get("session_id") == session.session_id
        and item.get("dataset_version") == dataset.version
    ]
    current_runs.sort(
        key=lambda item: (str(item.get("created_at") or ""), str(item.get("run_id") or "")),
        reverse=True,
    )
    latest_run = current_runs[0] if current_runs else None
    latest_iteration = current_iterations[0] if current_iterations else None

    # Active operations and required confirmations/recovery come before new evidence.
    for run in current_runs:
        status = run.get("status")
        if status == "running":
            return _action(
                "monitor_run",
                "训练运行中，等待完成",
                "训练完成后会在任务中给出开发集对照入口；关闭页面不会改变运行状态。",
                anchor=str(run.get("run_id") or ""),
            )
        if status == "stopping":
            return _action(
                "monitor_run",
                "正在停止训练，等待结束",
                "已请求停止；停止完成前请等待，不要重复启动。",
                anchor=str(run.get("run_id") or ""),
            )
    for run in current_runs:
        if run.get("status") == "unknown":
            return _action(
                "recover_run",
                "核对训练运行状态",
                "无法确认这次训练进程是否仍在运行；请打开运行记录核对进程与产物，再决定是否重试。",
                attention=True,
                anchor=str(run.get("run_id") or ""),
            )
    for item in current_iterations:
        if item.get("status") == "decided":
            continue
        execution = records.executions.get(str(item.get("iteration_id") or ""))
        execution_status = execution.get("status") if isinstance(execution, dict) else None
        if execution_status in EXECUTION_MANAGED and execution_status != "awaiting_warning_ack":
            return _action(
                "monitor_execution",
                "本轮改进正在后台执行",
                "后台会依次准备固定题集数据、训练并完成开发集对照；完成后由您审阅变化并记录决定。",
                anchor=str(item.get("iteration_id") or ""),
            )
    for item in current_iterations:
        if item.get("status") == "decided":
            continue
        execution = records.executions.get(str(item.get("iteration_id") or ""))
        if isinstance(execution, dict) and execution.get("status") == "awaiting_warning_ack":
            return _action(
                "confirm_warning",
                "核对预检提示后继续本轮执行",
                "本轮训练预检出现需要您确认的提示；查看提示并确认后才会继续执行。",
                attention=True,
                anchor=str(item.get("iteration_id") or ""),
            )
    for item in current_iterations:
        if item.get("status") == "decided":
            continue
        execution = records.executions.get(str(item.get("iteration_id") or ""))
        if isinstance(execution, dict) and execution.get("status") in EXECUTION_TERMINAL - {
            "completed"
        }:
            state = _iteration_state_action(item, records)
            if state.key == "recover_execution":
                return state
    if latest_run is not None and latest_run.get("status") == "prepared":
        return _action(
            "confirm_run",
            "启动训练或处理预检提示",
            "训练方案已准备好，尚未启动；请在任务中核对方案后启动训练。",
            anchor=str(latest_run.get("run_id") or ""),
        )
    if latest_iteration is not None and latest_iteration.get("status") == "proposed":
        return _action(
            "confirm_iteration",
            "改进提案待确认",
            "已提出一轮改进假设与预期变化；请核对后确认或放弃，确认范围前不会启动训练。",
            anchor=str(latest_iteration.get("iteration_id") or ""),
        )
    if latest_iteration is not None and latest_iteration.get("status") == "confirmed":
        return _action(
            "execute_iteration",
            "按确认方案执行本轮改进",
            "改进范围已确认；继续准备固定题集数据并执行训练与开发集对照。",
            anchor=str(latest_iteration.get("iteration_id") or ""),
        )
    if latest_run is not None and latest_run.get("status") == "blocked":
        return _action(
            "recover_run",
            "处理训练方案中的阻断问题",
            "训练准备被阻断；请查看问题说明，调整后重新准备训练。",
            attention=True,
            anchor=str(latest_run.get("run_id") or ""),
        )
    if latest_run is not None and latest_run.get("status") in {"failed", "stopped"}:
        stopped = latest_run.get("status") == "stopped"
        return _action(
            "recover_run",
            "训练已停止，核对后可重新开始" if stopped else "训练未成功，处理后可重试",
            "停止前已生成的产物与记录仍然保留；请核对原因后再决定是否重新准备训练。"
            if stopped
            else "请查看失败原因与保留的产物，处理后再准备训练；旧记录不会被当作成功结果。",
            attention=True,
            anchor=str(latest_run.get("run_id") or ""),
        )
    if latest_iteration is not None and latest_iteration.get("status") not in {
        "decided",
        "evaluated",
        "proposed",
        "confirmed",
    }:
        return _iteration_state_action(latest_iteration, records)

    if latest_run is not None and latest_run.get("status") == "succeeded":
        linked_acceptances = sorted(
            (
                item
                for item in records.acceptances
                if isinstance(item, dict)
                and item.get("session_id") == session.session_id
                and _links_to_run(item, latest_run)
            ),
            key=lambda item: (
                str(item.get("created_at") or ""),
                str(item.get("acceptance_id") or ""),
            ),
            reverse=True,
        )
        if linked_acceptances:
            acceptance = linked_acceptances[0]
            if suite_id is not None:
                acceptance_suite = acceptance.get("evaluation_suite")
                acceptance_suite_id = (
                    acceptance_suite.get("suite_id") if isinstance(acceptance_suite, dict) else None
                )
                if acceptance_suite_id != suite_id:
                    return _review_change(
                        session,
                        preparation,
                        "最终验收记录绑定的固定评测题集与当前数据集分支不一致；请核对变化后再继续。",
                        anchor=dataset.version,
                    )
            return _acceptance_action(acceptance)
        if latest_iteration is not None and latest_iteration.get("status") in {
            "evaluated",
            "decided",
        }:
            linked_run_id = latest_iteration.get("effective_run_id") or latest_iteration.get(
                "new_run_id"
            )
            if linked_run_id == latest_run.get("run_id"):
                report_id = latest_iteration.get("evaluation_id")
                report = (
                    _latest_dev_report(
                        session, latest_run, records, suite_id, evaluation_id=report_id
                    )
                    if isinstance(report_id, str) and report_id
                    else None
                )
                digest = latest_iteration.get("evaluation_report_digest")
                if report is None or (digest and content_digest(asdict(report)) != digest):
                    return _action(
                        "recover_iteration",
                        "核对本轮开发对照证据",
                        "轮次记录关联的开发报告缺失、无法核验或内容已变更；请重新核对依据。",
                        attention=True,
                        anchor=str(latest_iteration.get("iteration_id") or ""),
                    )
                if latest_iteration.get("status") == "evaluated":
                    return _iteration_decision_action(latest_iteration)
                return _decided_action(latest_iteration)
        report = _latest_dev_report(session, latest_run, records, suite_id)
        direct_choices = sorted(
            (
                item
                for item in records.development_decisions
                if item.get("kind") == "direct_development_decision"
                and item.get("status") == "decided"
                and item.get("session_id") == session.session_id
                and item.get("dataset_version") == dataset.version
                and item.get("run_id") == latest_run.get("run_id")
            ),
            key=lambda item: (
                str(item.get("created_at") or ""),
                str(item.get("decision_id") or ""),
            ),
            reverse=True,
        )
        if direct_choices:
            choice = direct_choices[0]
            saved_id = choice.get("evaluation_id")
            saved_report = (
                _latest_dev_report(
                    session,
                    latest_run,
                    records,
                    suite_id,
                    evaluation_id=saved_id,
                    allow_ineligible=choice.get("decision") == "insufficient_evidence",
                )
                if isinstance(saved_id, str) and saved_id
                else None
            )
            if (
                saved_report is not None
                and choice.get("comparison_key") == saved_report.comparison_key
                and choice.get("evaluation_report_digest") == content_digest(asdict(saved_report))
                and choice.get("decision") in _DECISION_ACTIONS
            ):
                action = _decided_action(choice)
                if report is not None and report.evaluation_id != saved_id:
                    return replace(
                        action,
                        hint=action.hint + " 另有较新的开发对照报告，可审阅后更新决定。",
                    )
                return action
            if report is not None:
                return _action(
                    "record_decision",
                    "重新核对本轮开发对照与决定",
                    "已有决定引用的报告缺失、内容或比较身份发生变化；请先核对当前完整证据，再记录决定。",
                    attention=True,
                    anchor=str(report.evaluation_id),
                )
            return _action(
                "compare_dev",
                "重新核对开发对照依据",
                "已记录决定的报告缺失或无法核验。请恢复或重新执行开发集对照，再记录决定。",
                attention=True,
                anchor=str(latest_run.get("run_id") or ""),
            )
        if report is not None:
            decided = _decided_iteration(current_iterations, report, latest_run)
            if decided is not None:
                return _decided_action(decided)
            return _action(
                "record_decision",
                "人工核对开发集输出后决定下一步"
                if report.status == "needs_business_review"
                else "审阅开发集对照并记录决定",
                "已有开发集模型输出等待人工业务评分；请逐题核对，并记录证据不足或下一步。"
                if report.status == "needs_business_review"
                else "已有可核验的开发集对照；请先查看变化样例，再决定采用、继续改进、停止或补证据。",
                anchor=str(report.evaluation_id),
            )
        return _action(
            "compare_dev",
            "在固定开发集上比较基座与本轮微调",
            "本轮训练已成功，但还没有可核验的开发集对照；先在同一开发题上比较，再决定下一步。",
            anchor=str(latest_run.get("run_id") or ""),
        )

    if latest_iteration is not None and latest_iteration.get("status") in {"evaluated", "decided"}:
        return _review_change(
            session,
            preparation,
            "当前轮次有已记录的评测或决定，但找不到相匹配的成功训练记录；请核对证据。",
            anchor=dataset.version,
        )

    decision = records.latest_decisions.get(session.session_id)
    if isinstance(decision, dict) and decision.get("state") == "current":
        outcome = str(decision.get("outcome") or "")
        name = OUTCOME_NAMES.get(outcome, outcome or "未记录")
        next_step = str(decision.get("next_step") or "")
        hint = f"已保存训练前决定：{name}。"
        if next_step:
            hint += next_step
        return _action(
            "first_decision",
            "查看已保存的训练前决定",
            hint,
            anchor=str(decision.get("decision_id") or ""),
        )
    return _preparation_action(preparation)


def _action(
    key: str,
    label: str,
    hint: str,
    *,
    attention: bool = False,
    anchor: str | None = None,
) -> TaskAction:
    return TaskAction(
        key=key,
        label=label,
        hint=hint,
        preparation="preflight_passed",
        step=POST_PREPARATION_STEP,
        attention=attention,
        anchor=anchor or None,
    )


def _preparation_action(state: str) -> TaskAction:
    label, hint, step, attention = PREPARATION_STATES.get(state, _UNKNOWN_PREPARATION)
    return TaskAction(
        key="preparation",
        label=label,
        hint=hint,
        preparation=state,
        step=step,
        attention=attention,
    )


def _review_change(
    session: IntakeSession,
    preparation: str,
    reason: str,
    *,
    anchor: str | None = None,
) -> TaskAction:
    step = PREPARATION_STATES.get(preparation, _UNKNOWN_PREPARATION)[2]
    return TaskAction(
        key="review_change",
        label="核对变化并处理当前分支",
        hint=reason,
        preparation=preparation,
        step=step,
        attention=True,
        anchor=anchor,
    )


def _unreadable_parts(records: TaskRecords) -> list[str]:
    parts: list[str] = []
    if records.unreadable_runs:
        parts.append(f"训练记录 {records.unreadable_runs} 条")
    if records.report_errors:
        parts.append(f"评测报告 {records.report_errors} 条")
    if records.unreadable_iterations:
        parts.append(f"改进轮次 {records.unreadable_iterations} 条")
    if records.unreadable_development_decisions:
        parts.append(f"开发对照决定 {records.unreadable_development_decisions} 条")
    if records.unreadable_acceptances:
        parts.append(f"验收记录 {records.unreadable_acceptances} 条")
    if records.unreadable_decisions:
        parts.append(f"训练前决定 {records.unreadable_decisions} 条")
    if records.suite_errors:
        parts.append(f"固定评测题集 {records.suite_errors} 套")
    if records.execution_errors:
        parts.append(f"轮次执行记录 {records.execution_errors} 条")
    for name in records.store_errors:
        label = _STORE_NAMES.get(name, name)
        if not any(label in part for part in parts):
            parts.append(f"{label}暂不可读")
    return parts


def _resolve_suite(
    session: IntakeSession, suites: Mapping[str, SuiteEntry]
) -> tuple[str | None, str | None]:
    dataset = session.dataset
    if dataset is None:  # pragma: no cover
        return None, None
    bound = dataset.evaluation_suite
    if bound:
        suite_id = bound.get("suite_id") if isinstance(bound, dict) else None
        entry = suites.get(suite_id) if isinstance(suite_id, str) else None
        if entry is None:
            return None, "任务绑定的固定评测题集缺失或无法核验；请先核对套件文件。"
        try:
            assert_compatible(session, entry.reference)
        except (OSError, ValueError) as exc:
            return None, f"当前数据与固定评测题集不一致，请核对分支：{exc}"
        return suite_id, None
    matches: list[str] = []
    for suite_id in sorted(suites):
        entry = suites[suite_id]
        if any(
            entry.anchor.get(key) != getattr(dataset, key)
            for key in ("name", "version", "source_digest", "recipe_digest")
        ):
            continue
        try:
            assert_compatible(session, entry.reference)
        except (OSError, ValueError):
            continue
        matches.append(suite_id)
    if len(matches) > 1:
        return None, "当前数据同时对应多套固定评测题集，无法确定沿用哪一套；请先选定分支。"
    return (matches[0] if matches else None), None


def _iteration_state_action(iteration: dict[str, Any], records: TaskRecords) -> TaskAction:
    iteration_id = str(iteration.get("iteration_id") or "")
    status = iteration.get("status")
    execution = records.executions.get(iteration_id)
    execution_status = execution.get("status") if isinstance(execution, dict) else None
    if execution_status in EXECUTION_TERMINAL - {"completed"}:
        stopped = execution_status == "stopped"
        return _action(
            "recover_execution",
            "本轮后台执行已停止，核对后可重新发起" if stopped else "本轮后台执行未成功，查看原因",
            "已完成阶段的产物与记录仍然保留；请核对执行记录后再决定是否提出新的改进轮次。",
            attention=True,
            anchor=iteration_id,
        )
    if execution_status == "completed" and status in {"preparing", "prepared", "running"}:
        return _action(
            "recover_iteration",
            "核对本轮执行结果",
            "后台执行已完成，但改进轮次记录没有同步完成；请核对已生成的训练与对照记录。",
            attention=True,
            anchor=iteration_id,
        )
    if status == "blocked":
        return _action(
            "recover_iteration",
            "处理本轮准备中的问题",
            "本轮改进的准备被阻断；请查看问题说明后再继续。",
            attention=True,
            anchor=iteration_id,
        )
    if status == "preparing":
        return _action(
            "monitor_iteration",
            "正在准备本轮改进",
            "正在核对固定题集数据与训练方案；完成后可启动训练。",
            anchor=iteration_id,
        )
    if status == "prepared":
        return _action(
            "confirm_run",
            "启动本轮训练",
            "本轮改进的训练方案已准备好，尚未启动；请在任务中核对后启动。",
            anchor=iteration_id,
        )
    if status == "running":
        return _action(
            "monitor_iteration",
            "等待本轮训练与同题评测",
            "本轮改进正在训练并随后执行固定开发集对照。",
            anchor=iteration_id,
        )
    return _action(
        "recover_iteration",
        "核对本轮改进状态",
        f"无法识别的改进轮次状态：{status}；请打开记录核对。",
        attention=True,
        anchor=iteration_id,
    )


def _iteration_decision_action(iteration: dict[str, Any]) -> TaskAction:
    iteration_id = str(iteration.get("iteration_id") or "")
    evaluation_id = iteration.get("evaluation_id")
    anchor = (
        str(evaluation_id) if isinstance(evaluation_id, str) and evaluation_id else iteration_id
    )
    return _action(
        "record_decision",
        "审阅本轮变化并记录决定",
        f"本轮改进 {iteration_id[:11]} 已完成固定开发集对照；请查看变化样例并记录采用、继续、停止或证据不足。",
        anchor=anchor,
    )


def _decided_action(iteration: dict[str, Any]) -> TaskAction:
    decision = iteration.get("decision")
    label, hint, attention = _DECISION_ACTIONS.get(
        str(decision),
        ("查看已记录的本轮决定", "本轮决定已记录；如需继续，请核对记录后再提出方案。", True),
    )
    return _action(
        "decided",
        label,
        hint,
        attention=attention,
        anchor=(
            str(iteration.get("evaluation_id") or "")
            if iteration.get("kind") == "direct_development_decision"
            else str(iteration.get("iteration_id") or "")
        )
        or None,
    )


def _acceptance_action(acceptance: dict[str, Any]) -> TaskAction:
    status = acceptance.get("status")
    result = acceptance.get("result") if isinstance(acceptance.get("result"), dict) else {}
    decision = result.get("decision") if isinstance(result, dict) else None
    name = ACCEPTANCE_DECISION_NAMES.get(str(decision), str(decision or "未记录"))
    acceptance_id = str(acceptance.get("acceptance_id") or "")
    if status == "prepared":
        return _action(
            "final_acceptance_pending",
            "执行最终验收",
            "业务标准与独立测试题已冻结，等待执行最终验收；执行会揭示留出题并保留全部结果。",
            anchor=acceptance_id,
        )
    if status == "running":
        return _action(
            "final_acceptance_pending",
            "最终验收进行中",
            "正在固定独立测试题上验收本轮模型；完成后查看结论与产物状态。",
            anchor=acceptance_id,
        )
    if status == "needs_business_review":
        return _action(
            "final_acceptance_review",
            "完成最终验收的人工复核",
            "最终验收有开放题等待逐题业务判断；完成复核后才会形成结论。",
            attention=True,
            anchor=acceptance_id,
        )
    if status == "completed":
        return _action(
            "final_acceptance_outcome",
            "查看最终验收结果与产物状态",
            f"最终验收结论：{name}；训练产物已核验，可在任务中查看证据与交接模型。",
            anchor=acceptance_id,
        )
    if status in {"blocked", "failed"}:
        reason = result.get("reason") if isinstance(result, dict) else None
        if not reason:
            reason = acceptance.get("exposure_note")
        suffix = f"（{reason}）" if isinstance(reason, str) and reason else ""
        return _action(
            "final_acceptance_outcome",
            "最终验收未完成，查看原因",
            f"最终验收未完成：{name}{suffix}；请核对原因后再决定是否重新验收。",
            attention=True,
            anchor=acceptance_id,
        )
    return _action(
        "final_acceptance_outcome",
        "核对最终验收记录",
        f"无法识别的验收状态：{status}；请打开记录核对。",
        attention=True,
        anchor=acceptance_id,
    )


def _links_to_run(acceptance: dict[str, Any], run: dict[str, Any]) -> bool:
    model = acceptance.get("model")
    identity = acceptance.get("model_identity")
    provenance = acceptance.get("training_provenance")
    if not isinstance(model, dict) or not isinstance(identity, dict):
        return False
    if isinstance(provenance, dict) and provenance.get("training_run_id") not in (
        None,
        run.get("run_id"),
    ):
        return False
    return run_matches_model(run, model, identity)


def _latest_dev_report(
    session: IntakeSession,
    run: dict[str, Any],
    records: TaskRecords,
    suite_id: str | None,
    *,
    evaluation_id: str | None = None,
    allow_ineligible: bool = False,
) -> Any | None:
    from src.workbench.comparison_evidence import assess_report_models

    if session.dataset is None:
        return None
    bound_suite = session.dataset.evaluation_suite
    candidates = []
    for report in records.reports:
        if evaluation_id is not None and report.evaluation_id != evaluation_id:
            continue
        dataset = report.dataset if isinstance(report.dataset, dict) else {}
        if dataset.get("purpose", "development_only") != "development_only":
            continue
        if report.status not in {"completed", "completed_with_failures", "needs_business_review"}:
            continue
        if dataset.get("version") != run.get("dataset_version"):
            continue
        report_suite = dataset.get("evaluation_suite")
        report_suite_id = report_suite.get("suite_id") if isinstance(report_suite, dict) else None
        if report_suite is not None and not isinstance(report_suite_id, str):
            continue
        if suite_id is not None and (bound_suite or report_suite_id is not None):
            if report_suite_id != suite_id or suite_id not in records.suites:
                continue
        elif report_suite_id is not None:
            continue
        if not report_owned_by_task(report, session, [run]):
            continue
        if not allow_ineligible and (
            report.status in {"completed", "completed_with_failures"}
            and not assess_report_models(report).allowed
        ):
            continue
        candidates.append(report)
    if not candidates:
        return None
    candidates.sort(
        key=lambda item: (str(item.created_at or ""), str(item.evaluation_id or "")),
        reverse=True,
    )
    return candidates[0]


def _decided_iteration(
    current_iterations: list[dict[str, Any]], report: Any, run: dict[str, Any]
) -> dict[str, Any] | None:
    for item in current_iterations:
        if item.get("status") != "decided" or not item.get("decision"):
            continue
        if (
            (item.get("effective_run_id") or item.get("new_run_id")) == run.get("run_id")
            and item.get("evaluation_id") == getattr(report, "evaluation_id", None)
            and (
                not item.get("evaluation_report_digest")
                or item["evaluation_report_digest"] == content_digest(asdict(report))
            )
        ):
            return item
    return None
