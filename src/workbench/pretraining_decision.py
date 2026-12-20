"""B5: the first pre-training decision, saved with its reasons and its basis.

A decision says what the user chose before any training: keep the current
process, improve the data, revise the prompt or rule, run a small trial, or
state that the evidence is not sufficient yet. It is one local record per
choice, kept apart from iteration adoption and from frozen acceptance terms:
saving one starts no worker, writes no training plan and freezes no criteria.

Every entry stores the basis it was made on (the frozen questions, the judging
rule, the field mapping) and the evidence it cites (a stored score of the
current process, or none). When that basis later changes, the entry becomes
history with the reason stated; it is never silently reused.

Unknown stays unknown. A part the user did not write is stored as unknown, and
no baseline figure or pass threshold is invented: the success draft carries the
measured current process and the target only when the user wrote one.
"""

from __future__ import annotations

import json
import re
from collections.abc import Callable
from datetime import datetime
from pathlib import Path
from typing import Any

from src.workbench.baseline_export import current_suite
from src.workbench.baseline_import import BaselineImportService
from src.workbench.baseline_scoring import BaselineScoringService, same_rule
from src.workbench.business_evaluation import (
    EvaluationProtocol,
    default_evaluation_protocol,
    protocol_settings,
)
from src.workbench.intake_models import IntakeSession
from src.workbench.readonly import require_writable
from src.workbench.sources import canonical, content_digest

FORMAT_VERSION = 1
KIND = "pretraining_decision"
OUTCOMES = (
    "keep_current_process",
    "improve_data",
    "revise_prompt_or_rule",
    "run_small_trial",
    "insufficient_evidence",
)
OUTCOME_NAMES = {
    "keep_current_process": "保留现有流程，不训练",
    "improve_data": "先改进数据",
    "revise_prompt_or_rule": "先修改提示词或规则",
    "run_small_trial": "做一次小规模训练试验",
    "insufficient_evidence": "证据不足，暂不决定",
}
# What each outcome leads to next, in the task page's own words.
NEXT_STEPS = {
    "keep_current_process": "不启动训练；这份决定作为记录保留，情况变化时重新决定。",
    "improve_data": "回到数据步骤修改，再导出开发题重新评分。",
    "revise_prompt_or_rule": "修改提示词或规则后重新作答、评分，再决定。",
    "run_small_trial": "继续训练前检查；试验按正常审批进行。",
    "insufficient_evidence": "按下一步核查补齐证据后再决定。",
}
MAX_TEXT = 2000
_FILE_PATTERN = re.compile(r"^\d{8}T\d{12}-[0-9a-f]{16}$")
_DECISION_ID_PATTERN = re.compile(r"^[0-9a-f]{64}$")


def _text(value: Any) -> bool:
    return isinstance(value, str) and bool(value.strip())


def _clean(value: Any) -> str:
    return str(value).strip()[:MAX_TEXT]


def _default_rule(session: IntakeSession) -> dict[str, Any] | None:
    """The built-in judging rule of a task, as the workbench applies it."""
    protocol = default_evaluation_protocol(session)
    if protocol is None:
        return None
    rule: dict[str, Any] = {"scorer": protocol.scorer}
    if protocol.fields:
        rule["fields"] = list(protocol.fields)
    return rule


def decision_metric(rule: dict[str, Any] | None) -> str:
    """Same names as iteration records use, so the two never disagree."""
    scorer = (rule or {}).get("scorer")
    if scorer == "custom_rules":
        return "pass_rate"
    if scorer == "open_review":
        return "manual_review"
    return "exact_match"


class PretrainingDecisionService:
    """Content-addressed decision entries under one local folder."""

    def __init__(
        self,
        root: str | Path,
        *,
        scoring_root: str | Path,
        scores_root: str | Path,
        suites_root: str | Path | None = None,
        imports_root: str | Path | None = None,
        exports_root: str | Path | None = None,
        read_only: bool = False,
        on_saved: Callable[[str], None] | None = None,
    ) -> None:
        self.root = Path(root)
        self.scoring_root = Path(scoring_root)
        self.scores = BaselineScoringService(scores_root, read_only=read_only)
        parent = Path(scores_root).parent
        self.suites_root = (
            Path(suites_root) if suites_root is not None else parent / "evaluation-suites"
        )
        self.imports = BaselineImportService(
            imports_root if imports_root is not None else parent / "baseline-imports",
            self.suites_root,
            exports_root=exports_root if exports_root is not None else parent / "baseline-exports",
            read_only=True,
        )
        self.read_only = read_only
        self.on_saved = on_saved

    def rule_digest(self, session: IntakeSession) -> str:
        """Identity of the rule this task's answers are judged by right now."""
        from src.workbench.business_scoring import ScoringService

        specs = ScoringService(self.scoring_root, read_only=True).list_specs(
            session_id=session.session_id
        )
        confirmed = sorted(
            record["spec_digest"] for record in specs if record["status"] == "confirmed"
        )
        if confirmed:
            return content_digest({"custom": confirmed})
        return content_digest({"default": _default_rule(session)})

    def current_suite_id(self, session: IntakeSession) -> str | None:
        reference = current_suite(session, self.suites_root)
        return reference["suite_id"] if reference else None

    def validate_score(self, session: IntakeSession, score: dict[str, Any]) -> None:
        if (
            score["task"].get("session_id") != session.session_id
            or self.current_suite_id(session) != score["suite_id"]
        ):
            raise ValueError("引用的评分不属于当前任务的固定开发题。")
        rule = _default_rule(session)
        if rule is None or self.rule_digest(session) != content_digest({"default": rule}):
            raise ValueError("当前任务使用已确认的自定义规则，现有流程评分需要按当前规则重新评估。")
        if not same_rule(score["protocol"], protocol_settings(EvaluationProtocol(**rule))):
            raise ValueError("引用的评分规则与当前任务规则不同。")
        imported = self.imports.load(score["import_id"], verify_source=True)
        if any(
            imported[key] != score[key] for key in ("suite_id", "export_id", "task", "protocol")
        ):
            raise ValueError("引用的评分与原始作答不一致。")

    def available_scores(self, session: IntakeSession) -> list[dict[str, Any]]:
        scores = []
        for score in self.scores.list_scores():
            try:
                self.validate_score(session, score)
            except (OSError, ValueError):
                continue
            scores.append(score)
        return scores

    def _evidence(self, evidence: Any) -> dict[str, Any]:
        if evidence is None:
            return {"kind": "none"}
        score_id = evidence.get("score_id") if isinstance(evidence, dict) else None
        if not isinstance(score_id, str):
            raise ValueError("引用的评分记录不存在或已改动，请先在对比现有流程中重新评分。")
        try:
            score = self.scores.load(score_id)
        except (ValueError, OSError) as exc:
            raise ValueError(
                "引用的评分记录不存在或已改动，请先在对比现有流程中重新评分。"
            ) from exc
        summary = score["summary"]
        return {
            "kind": "baseline_score",
            "score_id": score["score_id"],
            "suite_id": score["suite_id"],
            "rule_digest": score["scoring_rule_digest"],
            "current_process": _measured(summary),
        }

    def success_draft(self, session: IntakeSession, score: dict[str, Any] | None) -> dict[str, Any]:
        """Criteria as a draft: measured facts only, the target left to the user."""
        rule = (score or {}).get("protocol") or _default_rule(session)
        summary = (score or {}).get("summary")
        return {
            "metric": decision_metric(rule),
            "basis": "固定开发题" if summary else None,
            "case_count": summary["expected"] if summary else None,
            "current_process": (_measured(summary) if summary else None),
            "target": None,
            "frozen": False,
            "note": "草稿：训练前对照用，未写入验收条款。",
        }

    def _validate(self, content: dict[str, Any], evidence: dict[str, Any], has_score: bool) -> None:
        outcome = content.get("outcome")
        if outcome not in OUTCOMES:
            raise ValueError("未知的决定；请从五种结果中选择一种。")
        if not _text(content.get("reason")):
            raise ValueError("请写明理由。")
        needs_score = outcome in {"keep_current_process", "run_small_trial"}
        if needs_score and evidence["kind"] == "none":
            raise ValueError("这个决定需要先取得一份现有流程评分作为依据。")
        if outcome == "run_small_trial":
            if not _text(content.get("intended_improvement")):
                raise ValueError("请写明这一轮想验证什么。")
            if not _text(content.get("target")):
                raise ValueError("请写明成功标准（答对多少算够）；这里不预设阈值。")
        if outcome == "insufficient_evidence":
            if not _text(content.get("missing_item")):
                raise ValueError("请写明缺什么证据。")
            if not _text(content.get("next_check")):
                raise ValueError("请写明下一步核查。")
        del has_score

    def save(self, session: IntakeSession, content: dict[str, Any]) -> dict[str, Any]:
        """Store one decision. The same choice on the same basis is one entry."""
        require_writable(self.read_only)
        if session.analysis is None or session.analysis.recipe is None:
            raise ValueError("任务尚未确认转换含义，还不能记录训练前的决定。")
        evidence = self._evidence(content.get("evidence"))
        self._validate(content, evidence, evidence["kind"] != "none")
        score = None
        if evidence["kind"] == "baseline_score":
            score = self.scores.load(evidence["score_id"])
            self.validate_score(session, score)
        stored = {
            "outcome": content["outcome"],
            "reason": _clean(content["reason"]),
            "evidence": evidence,
            "missing_item": (
                _clean(content["missing_item"]) if _text(content.get("missing_item")) else None
            ),
            "next_check": _clean(content["next_check"])
            if _text(content.get("next_check"))
            else None,
            "intended_improvement": (
                _clean(content["intended_improvement"])
                if _text(content.get("intended_improvement"))
                else None
            ),
            "target": _clean(content["target"]) if _text(content.get("target")) else None,
            "unacceptable_regression": (
                {"state": "stated", "text": _clean(content["unacceptable_regression"])}
                if _text(content.get("unacceptable_regression"))
                else {"state": "unknown"}
            ),
            "cost_assumptions": _cost_assumptions(content.get("cost_assumptions")),
        }
        suite_id = self.current_suite_id(session)
        now = datetime.now().astimezone()
        basis = {
            "suite_id": suite_id,
            "data_identity": _data_identity(session),
            "rule_digest": self.rule_digest(session),
            "mapping_digest": content_digest(
                {
                    "recipe": session.analysis.recipe.model_dump(mode="json"),
                    "goal": session.goal,
                }
            ),
        }
        draft = self.success_draft(session, score)
        draft["target"] = stored["target"]
        decision_id = content_digest(
            {
                "kind": KIND,
                "session_id": session.session_id,
                "basis": basis,
                "content": stored,
                "success_criteria": draft,
            }
        )
        record = {
            "version": FORMAT_VERSION,
            "kind": KIND,
            "decision_id": decision_id,
            "recorded_at": now.strftime("%Y-%m-%d %H:%M:%S %z"),
            "session_id": session.session_id,
            "revision": session.revision,
            "basis": basis,
            "content": stored,
            "success_criteria": draft,
        }
        now = datetime.now().astimezone()
        stamp = now.strftime("%Y%m%dT%H%M%S") + f"{now.microsecond:06d}"
        from src.tracking.runner import _metadata_lock
        from src.workbench.baseline_import import _write

        self.root.mkdir(parents=True, exist_ok=True)
        with _metadata_lock(self.root / ".decisions.lock"):
            for existing in self._records():
                if existing["decision_id"] == decision_id:
                    return self._with_state(existing, session)
            _write(self.root / f"{stamp}-{decision_id[:16]}.json", canonical(record).encode())
        if self.on_saved is not None:
            from contextlib import suppress

            with suppress(OSError, ValueError):
                self.on_saved(session.session_id)
        return self._with_state(record, session)

    def records_tolerant(self) -> tuple[list[dict[str, Any]], int]:
        """Stored entries newest first, plus how many files were unreadable or edited."""
        found: list[dict[str, Any]] = []
        unreadable = 0
        for path in sorted(self.root.glob("*.json"), key=lambda item: item.stem, reverse=True):
            if not _FILE_PATTERN.match(path.stem):
                continue
            try:
                found.append(self._read_record(path))
            except (ValueError, OSError):
                unreadable += 1
        return found, unreadable

    def _records(self) -> list[dict[str, Any]]:
        """Stored entries, newest first; an unreadable or edited one is skipped."""
        return self.records_tolerant()[0]

    def get(self, decision_id: str) -> dict[str, Any]:
        """One entry, checked against its own digest."""
        if not isinstance(decision_id, str) or not _DECISION_ID_PATTERN.fullmatch(decision_id):
            raise ValueError("决定 ID 无效。")
        matches = [
            path
            for path in self.root.glob(f"*-{decision_id[:16]}.json")
            if _FILE_PATTERN.match(path.stem)
        ]
        if len(matches) != 1:
            raise ValueError("找不到这份决定。")
        record = self._read_record(matches[0])
        if record["decision_id"] != decision_id:
            raise ValueError("找不到这份决定。")
        return record

    def _read_record(self, path: Path) -> dict[str, Any]:
        record = json.loads(path.read_text(encoding="utf-8"))
        if not isinstance(record, dict):
            raise ValueError("这份决定的格式无效。")
        basis, stored = record.get("basis"), record.get("content")
        expected = content_digest(
            {
                "kind": record.get("kind"),
                "session_id": record.get("session_id"),
                "basis": basis,
                "content": stored,
                "success_criteria": record.get("success_criteria"),
            }
        )
        if (
            record.get("version") != FORMAT_VERSION
            or record.get("kind") != KIND
            or record.get("decision_id") != expected
            or record.get("success_criteria") is None
            or expected[:16] != path.stem[-16:]
        ):
            raise ValueError("这份决定的内容与其记录不一致。")
        return dict(record)

    def decorate(self, record: dict[str, Any], session: IntakeSession | None) -> dict[str, Any]:
        """Public view of one stored entry with its current or historical state."""
        return self._with_state(record, session)

    def _with_state(self, record: dict[str, Any], session: IntakeSession | None) -> dict[str, Any]:
        state, reason = "current", None
        if session is not None and session.session_id == record["session_id"]:
            reason = self._stale_reason(record, session)
        elif session is not None:
            reason = "这份决定属于另一个任务。"
        if reason:
            state = "historical"
        outcome = record["content"]["outcome"]
        return {
            **record,
            **record["content"],
            "state": state,
            "stale_reason": reason,
            "next_step": NEXT_STEPS[outcome] if state == "current" else None,
        }

    def _stale_reason(self, record: dict[str, Any], session: IntakeSession) -> str | None:
        basis = record["basis"]
        current_suite = self.current_suite_id(session)
        bound = session.dataset.evaluation_suite if session.dataset else None
        evidence = record["content"]["evidence"]
        if bound and bound["suite_id"] != basis["suite_id"]:
            return "固定评测题已更换，这份决定基于旧题目。"
        if evidence["kind"] == "baseline_score":
            try:
                score = self.scores.load(evidence["score_id"])
            except (ValueError, OSError):
                return "决定引用的评分已不可用，请重新评分后再决定。"
            if score["suite_id"] != evidence["suite_id"] or (
                current_suite and score["suite_id"] != current_suite
            ):
                return "固定评测题已更换，这份决定基于旧题目。"
        if session.analysis is None or session.analysis.recipe is None:
            return "任务的输入含义已改变或尚未确认，这份决定不能沿用。"
        if self.rule_digest(session) != basis["rule_digest"]:
            return "评分规则已改变，这份决定基于旧规则的评分。"
        mapping = content_digest(
            {
                "recipe": session.analysis.recipe.model_dump(mode="json"),
                "goal": session.goal,
            }
        )
        if mapping != basis["mapping_digest"]:
            return "输入含义或字段映射已改变，这份决定不能沿用。"
        if current_suite != basis["suite_id"] or _data_identity(session) != basis["data_identity"]:
            return "固定评测题或当前数据版本发生变化，请重新决定。"
        if evidence["kind"] == "baseline_score":
            try:
                self.validate_score(session, score)
            except (ValueError, OSError):
                return "决定引用的评分与当前任务或评分规则不一致。"
        return None

    def latest(self, session: IntakeSession) -> dict[str, Any] | None:
        records = [
            record for record in self._records() if record["session_id"] == session.session_id
        ]
        return self._with_state(records[0], session) if records else None

    def list_decisions(self, session: IntakeSession) -> list[dict[str, Any]]:
        return [
            self._with_state(record, session)
            for record in self._records()
            if record["session_id"] == session.session_id
        ]


def _cost_assumptions(value: Any) -> dict[str, Any]:
    if value is None or value == {}:
        return {"state": "unknown"}
    if not isinstance(value, dict) or not set(value) <= {
        "candidate_minutes_per_item",
        "candidate_review_rate",
        "workload",
    }:
        raise ValueError("成本假设格式无效。")
    for key, cap in (("candidate_minutes_per_item", 1e12), ("candidate_review_rate", 1)):
        amount = value.get(key)
        if key in value and (
            not isinstance(amount, (int, float))
            or isinstance(amount, bool)
            or not 0 <= amount <= cap
        ):
            raise ValueError("候选处理时间或复核占比超出范围。")
    if "workload" in value:
        from src.workbench.workload_cost import CostOption, compare_workload_cost

        account = value["workload"]
        try:
            computed = compare_workload_cost(
                account["items"],
                account["period"],
                [CostOption(**item) for item in account["inputs"]],
                current="current",
                candidate="candidate",
            )
        except (KeyError, TypeError, ValueError) as exc:
            raise ValueError("工作量成本数据无效。") from exc
        if computed != account:
            raise ValueError("工作量成本与原始输入不一致。")
    return {"state": "stated", "assumptions": value}


def _measured(summary: dict[str, Any]) -> dict[str, Any]:
    return {
        "correct": summary["correct"] if summary["exact_match"] is not None else None,
        "returned": summary["returned"],
        "expected": summary["expected"],
    }


def _data_identity(session: IntakeSession) -> str:
    artifact = session.dataset
    confirmation = session.input_confirmation
    return content_digest(
        {
            "dataset": {
                key: getattr(artifact, key)
                for key in ("name", "version", "source_digest", "recipe_digest")
            }
            if artifact
            else None,
            "sample": session.source.digest,
            "full_data": session.full_data.source.digest if session.full_data else None,
            "input_confirmation": {
                "prediction_moment": confirmation.prediction_moment,
                "binding": confirmation.binding.model_dump(mode="json")
                if confirmation.binding
                else None,
            }
            if confirmation
            else None,
        }
    )


def decision_lines(record: dict[str, Any]) -> list[str]:
    """Plain-language view of one decision, shared by the page and the CLI."""
    content = record["content"]
    lines = [f"决定：{OUTCOME_NAMES[content['outcome']]}（{record['recorded_at']}）。"]
    if record.get("state") == "historical":
        lines.append(f"这份决定已成历史：{record.get('stale_reason')}请重新决定。")
        return lines
    lines.append(f"理由：{content['reason']}")
    evidence = content["evidence"]
    if evidence["kind"] == "none":
        lines.append("依据：尚无现有流程评分。")
    else:
        current = evidence["current_process"]
        judged = f"答对 {current['correct']}" if current["correct"] is not None else "待人工核对"
        lines.append(
            f"依据：现有流程评分 {evidence['score_id'][:12]}——{current['expected']} 题{judged}，返回 {current['returned']}。"
        )
    if content["missing_item"]:
        lines.append(f"缺的证据：{content['missing_item']}")
    if content["next_check"]:
        lines.append(f"下一步核查：{content['next_check']}")
    if content["intended_improvement"]:
        lines.append(f"想验证：{content['intended_improvement']}")
    criteria = record["success_criteria"]
    measured = criteria["current_process"]
    lines.append(
        "成功标准（草稿，未冻结）："
        + (
            f"指标 {criteria['metric']}，现有流程 {measured['correct']}/{measured['expected']}；"
            if measured and measured["correct"] is not None
            else f"指标 {criteria['metric']}，现有流程成绩未知；"
        )
        + (f"目标 {criteria['target']}。" if criteria["target"] else "目标尚未写明。")
    )
    regression = content["unacceptable_regression"]
    lines.append(
        "不能接受的退步：" + (regression["text"] if regression["state"] == "stated" else "未写明。")
    )
    cost = content["cost_assumptions"]
    if cost["state"] == "unknown":
        lines.append("成本假设：未提供，试验成本待折算。")
    else:
        assumptions = cost["assumptions"]
        if "candidate_minutes_per_item" in assumptions:
            lines.append(
                f"候选每条处理时间假设：{assumptions['candidate_minutes_per_item']} 分钟。"
            )
        if "candidate_review_rate" in assumptions:
            lines.append(f"候选人工复核占比假设：{assumptions['candidate_review_rate']:.0%}。")
        if "workload" in assumptions:
            from src.workbench.workload_cost import cost_lines

            lines.append("决定引用的工作量成本：")
            lines.extend(cost_lines(assumptions["workload"]))
    lines.append("下一步：" + (record.get("next_step") or NEXT_STEPS[content["outcome"]]))
    return lines
