"""Score an incumbent process's returned answers with the workbench's own rules.

The result is development comparison evidence about an external process. It is
stored apart from model evaluation reports and is never a model run receipt.
"""

from __future__ import annotations

import json
import os
import re
import tempfile
from pathlib import Path
from typing import Any

from src.workbench.baseline_import import BaselineImportService
from src.workbench.business_evaluation import (
    EvaluationProtocol,
    _score,
    evaluation_metrics,
    protocol_settings,
    verify_evaluation_report,
)
from src.workbench.evaluation_suites import _semantic, verify_suite
from src.workbench.readonly import require_writable
from src.workbench.sources import canonical, content_digest

KIND = "incumbent_baseline"
METHOD_LABEL = "process_comparison"
PROCESS_LABEL = "现有流程（外部作答）"
EVIDENCE_KIND = "external_process"
SCORE_FORMAT_VERSION = 1
JUDGED = ("correct", "incorrect")
# Returned means an answer came back at all (blank or unreadable ones included),
# the same line the workbench draws between "generated" and "not generated".
RETURNED = ("correct", "incorrect", "blank", "malformed", "pending_review")
CASE_STATUSES = ("correct", "incorrect", "missing", "blank", "malformed", "pending_review")
USABLE_FOR = ("development_comparison",)
EXCLUDED_FROM = ("final_acceptance", "training_receipt", "label_rewrite")
PROTOCOL_KEYS = ("scorer", "fields", "strip_whitespace", "max_new_tokens")
SCORE_ID_PATTERN = re.compile(r"[0-9a-f]{64}")
CASE_ERRORS = {
    "missing": "现有流程没有返回这道题。",
    "blank": "现有流程返回了空答案。",
    "pending_review": "开放任务需要人工核对，未自动判定对错。",
}


def scoring_rule_digest(protocol: dict) -> str:
    """Identity of the judging rule; the generation limit is part of it."""
    return content_digest({key: protocol.get(key) for key in PROTOCOL_KEYS})


def same_rule(protocol: dict, report_protocol: dict) -> bool:
    """Compare a stored rule with a model report's rule field by field."""

    def field(value: Any, key: str) -> Any:
        return list(value.get(key) or ()) if key == "fields" else value.get(key)

    return all(field(protocol, key) == field(report_protocol, key) for key in PROTOCOL_KEYS)


def _protocol(record: dict) -> EvaluationProtocol:
    try:
        protocol = EvaluationProtocol(**record["protocol"])
    except (KeyError, TypeError) as exc:
        raise ValueError("评分规则记录无效。") from exc
    protocol.validate()
    if protocol.scorer == "custom_rules":
        raise ValueError("自定义评分规则需要在隔离环境执行，暂不支持给对照导入的结果评分。")
    return protocol


def _judge(prediction: str | None, expected: str, protocol: EvaluationProtocol) -> dict[str, Any]:
    """Judge one returned answer. The outcome is one workbench-shaped row."""
    row: dict[str, Any] = {
        "index": 0,
        "expected": expected,
        "output": prediction,
        "correct": False,
        "field_scores": {},
        "truncated": False,
        "generated_tokens": None,
    }
    status = "incorrect"
    if prediction is None or not prediction.strip() or protocol.scorer == "open_review":
        status = (
            "missing"
            if prediction is None
            else "blank"
            if not prediction.strip()
            else "pending_review"
        )
        row["status"] = "needs_business_review" if status == "pending_review" else "failed"
        row["correct"] = None if protocol.scorer == "open_review" else False
        row["error"] = CASE_ERRORS[status]
    else:
        try:
            correct, field_scores = _score(prediction, expected, protocol)
        except (KeyError, TypeError, ValueError) as exc:
            # Unreadable as an answer under this rule: the same verdict a model output gets.
            row.update(status="failed", error=f"{type(exc).__name__}: {exc}")
            status = "malformed"
        else:
            row.update(status="scored", correct=bool(correct), field_scores=field_scores)
            status = "correct" if correct else "incorrect"
    outcome = {"status": status, "correct": row["correct"], "field_scores": row["field_scores"]}
    return {"case": outcome, "row": row}


def _stored_case(case_id: str, judged: dict[str, Any]) -> dict[str, Any]:
    outcome = judged["case"]
    return {
        "case_id": case_id,
        "status": outcome["status"],
        "correct": outcome["correct"] if outcome["status"] in JUDGED else None,
        "field_scores": outcome["field_scores"] if outcome["status"] in JUDGED else {},
    }


def _summary(cases: list[dict[str, Any]], scorer: str) -> dict[str, Any]:
    """Derived only from stored per-case outcomes, so a stored summary can be checked."""
    expected = len(cases)
    correct = sum(case["status"] == "correct" for case in cases)
    returned = sum(case["status"] in RETURNED for case in cases)
    return {
        "expected": expected,
        "correct": correct,
        "returned": returned,
        "returned_rate": None if not expected else round(returned / expected, 4),
        "exact_match": None
        if scorer == "open_review" or not expected
        else round(correct / expected, 4),
        "counts": {
            status: sum(case["status"] == status for case in cases) for status in CASE_STATUSES
        },
    }


def _score_identity(stored: dict[str, Any]) -> dict[str, Any]:
    return {key: value for key, value in stored.items() if key != "score_id"}


def _question_identity(suite: dict) -> dict[str, str]:
    from src.data.loaders import render_alpaca_prompt

    cases = suite["cases"]["validation"]
    digest = content_digest([{"case_id": case["case_id"], **_semantic(case)} for case in cases])
    return {
        "cases_digest": suite["cases_digest"],
        "evaluation_key": content_digest(
            {"suite_id": suite["suite_id"], "split": "validation", "cases_digest": digest}
        ),
        "prompt_digest": content_digest(
            [render_alpaca_prompt({**case, "output": ""}) for case in cases]
        ),
        "answers_digest": content_digest([case["output"] for case in cases]),
    }


class BaselineScoringService:
    """Score saved incumbent answers; keep them apart from model evidence."""

    def __init__(self, root: str | Path, *, read_only: bool = False):
        self.root = Path(root).resolve()
        self.read_only = read_only

    def score(self, imports: BaselineImportService, import_id: str) -> dict[str, Any]:
        """Judge one saved result. Scoring it again returns the stored record."""
        require_writable(self.read_only)
        record = imports.load(import_id, verify_source=True)
        protocol = _protocol(record)
        suite = verify_suite({"root": str(imports.suites_root), "suite_id": record["suite_id"]})
        cases, rows = [], []
        for index, case in enumerate(suite["cases"]["validation"]):
            judged = _judge(record["predictions"][case["case_id"]], case["output"], protocol)
            judged["row"]["index"] = index
            cases.append(_stored_case(case["case_id"], judged))
            rows.append(judged["row"])
        summary = _summary(cases, protocol.scorer)
        # The workbench's own aggregate is the reference for the stored summary.
        metrics = evaluation_metrics(rows, protocol_settings(protocol), len(rows))
        if summary["returned"] != metrics["generated"] or (
            metrics["exact_match"] is not None
            and summary["correct"] != sum(row["correct"] is True for row in rows)
        ):
            raise ValueError("对照评分与工作台评分规则算出的结果不一致，未保存。")
        stored: dict[str, Any] = {
            "format_version": SCORE_FORMAT_VERSION,
            "kind": KIND,
            "method": METHOD_LABEL,
            "evidence_kind": EVIDENCE_KIND,
            "import_id": import_id,
            "export_id": record["export_id"],
            "suite_id": record["suite_id"],
            "task": record["task"],
            "questions": _question_identity(suite),
            "protocol": record["protocol"],
            "scoring_rule_digest": scoring_rule_digest(record["protocol"]),
            "cases": cases,
            "summary": summary,
            # Nothing was observed about how the external process produced its answers.
            "generation": {
                "truncated": None,
                "reported_failures": None,
                "evidence": "not_reported",
            },
            "model_run": None,
            "scope": {"usable_for": list(USABLE_FOR), "excluded_from": list(EXCLUDED_FROM)},
            "source": record["source"],
            "operator": record["operator"],
        }
        score_id = content_digest(_score_identity(stored))
        if self._path(score_id).exists():
            return self.load(score_id)
        self.root.mkdir(parents=True, exist_ok=True)
        _write(self._path(score_id), canonical({**stored, "score_id": score_id}).encode())
        return {**stored, "score_id": score_id}

    def load(self, score_id: str) -> dict[str, Any]:
        """Read a stored score and check it against its own per-case outcomes."""
        path = self._path(score_id)
        try:
            stored = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, ValueError) as exc:
            raise ValueError("找不到这份对照评分。") from exc
        if (
            not isinstance(stored, dict)
            or not isinstance(stored.get("cases"), list)
            or not isinstance(stored.get("protocol"), dict)
        ):
            raise ValueError("这份对照评分格式无效。")
        if (
            stored.get("score_id") != score_id
            or stored.get("kind") != KIND
            or content_digest(_score_identity(stored)) != score_id
            or scoring_rule_digest(stored["protocol"]) != stored.get("scoring_rule_digest")
        ):
            raise ValueError("这份对照评分内容或评分规则与其记录不一致。")
        if _summary(stored["cases"], stored["protocol"]["scorer"]) != stored.get("summary"):
            raise ValueError("这份对照评分的汇总与逐题结果不一致。")
        return dict(stored)

    def compare(
        self,
        score_id: str,
        report: Any,
        *,
        expected_rule: dict | None = None,
        model_label: str | None = None,
    ) -> dict[str, Any]:
        """Place a stored score beside a workbench model report judged by the same rule."""
        stored = self.load(score_id)
        rule = expected_rule if expected_rule is not None else stored["protocol"]
        if not same_rule(stored["protocol"], rule):
            raise ValueError(
                "评分规则已改变，旧的对照评分不能继续比较，请按新规则重新导出、导入并评分。"
            )
        if report is None:
            return {
                "kind": METHOD_LABEL,
                "baseline": _totals(stored["summary"]),
                "model": None,
                "difference": None,
                "note": "尚未指定同题的模型评测报告，这里只有现有流程结果。",
            }
        if report.status not in {"completed", "completed_with_failures", "needs_business_review"}:
            raise ValueError("模型评测尚未完整完成，不能作为对照。")
        if (
            report.dataset.get("purpose") != "development_only"
            or report.dataset.get("split") != "validation"
        ):
            raise ValueError("最终验收或其他分区的报告不能用于开发对照。")
        suite = report.dataset.get("evaluation_suite") or {}
        if suite.get("suite_id") != stored["suite_id"]:
            raise ValueError("模型评测与现有流程结果不是同一套固定开发题，不能直接比较。")
        if not same_rule(stored["protocol"], report.protocol):
            raise ValueError("模型评测与现有流程结果的评分规则不同，不能作为同题对照。")
        questions = stored["questions"]
        if (
            suite.get("cases_digest") != questions["cases_digest"]
            or report.dataset["row_count"] != stored["summary"]["expected"]
            or any(
                report.protocol.get(key) != questions[key]
                for key in ("evaluation_key", "prompt_digest", "answers_digest")
            )
        ):
            raise ValueError("模型评测的开发题、提示或标准答案与现有流程评分不一致。")
        verify_evaluation_report(report)
        if model_label is None:
            model = report.models[-1]
        else:
            model = next((item for item in report.models if item["label"] == model_label), None)
            if model is None:
                raise ValueError("模型评测中找不到指定候选模型。")
        metrics = evaluation_metrics(model["rows"], report.protocol, report.dataset["row_count"])
        baseline = stored["summary"]
        comparable = metrics["exact_match"] is not None and baseline["exact_match"] is not None
        correct = sum(row["correct"] is True for row in model["rows"]) if comparable else None
        return {
            "kind": "process_comparison",
            "baseline": _totals(baseline),
            "model": {
                "label": model.get("label"),
                "correct": correct,
            },
            "difference": (
                {
                    "correct": correct - baseline["correct"],
                    "per_case": round((correct - baseline["correct"]) / baseline["expected"], 4),
                }
                if correct is not None
                else None
            ),
            "note": "现有流程结果来自外部作答，只用于开发对照；不作为模型来源、训练记录或最终验收依据。",
        }

    def list_scores(self) -> list[dict[str, Any]]:
        """Stored scores, newest file first; unreadable or edited ones are skipped."""
        found: list[dict[str, Any]] = []
        for path in sorted(
            self.root.glob("*.json"), key=lambda path: path.stat().st_mtime_ns, reverse=True
        ):
            if not SCORE_ID_PATTERN.fullmatch(path.stem):
                continue
            try:
                found.append(self.load(path.stem))
            except ValueError:
                continue
        return found

    def _path(self, score_id: str) -> Path:
        if not isinstance(score_id, str) or not SCORE_ID_PATTERN.fullmatch(score_id):
            raise ValueError("对照评分 ID 无效。")
        return self.root / f"{score_id}.json"


def _totals(summary: dict[str, Any]) -> dict[str, Any]:
    return {
        **{key: summary[key] for key in ("returned", "expected")},
        "correct": summary["correct"] if summary["exact_match"] is not None else None,
    }


STATUS_LABELS = {
    "correct": "答对",
    "incorrect": "答错",
    "missing": "未返回",
    "blank": "空答案",
    "malformed": "无法判读",
    "pending_review": "待人工核对",
}


def score_lines(score: dict[str, Any]) -> list[str]:
    """Plain-language summary of one stored score."""
    summary = score["summary"]
    counts = summary["counts"]
    judged = f"答对 {summary['correct']}" if summary["exact_match"] is not None else "待人工核对"
    lines = [
        f"{summary['expected']} 道开发题：{judged}，"
        f"返回 {summary['returned']}（{summary['returned_rate']:.0%}）。"
    ]
    lines.append(
        "答错 {}，未返回 {}，空答案 {}，无法判读 {}，待人工核对 {}。".format(
            counts["incorrect"],
            counts["missing"],
            counts["blank"],
            counts["malformed"],
            counts["pending_review"],
        )
    )
    if summary["exact_match"] is None:
        lines.append("开放任务不自动判对错，没有准确率；请逐条人工核对。")
    lines.append(f"这是{PROCESS_LABEL}的开发对照结果：不作为模型来源、训练记录或最终验收依据。")
    return lines


def comparison_lines(comparison: dict[str, Any]) -> list[str]:
    """Plain-language summary of a process comparison."""
    baseline = comparison["baseline"]
    judged = f"答对 {baseline['correct']}" if baseline["correct"] is not None else "待人工核对"
    text = f"现有流程：{baseline['expected']} 题{judged}，返回 {baseline['returned']}。"
    if comparison["model"] is None:
        return [text, comparison["note"]]
    model, difference = comparison["model"], comparison["difference"]
    if difference is None:
        return [
            text,
            f"候选模型 {model['label']}：待人工核对，暂无准确率差值。",
            comparison["note"],
        ]
    return [
        text,
        f"候选模型 {model['label']}：{baseline['expected']} 题答对 {model['correct']}。",
        f"相差 {difference['correct']:+} 题（每题 {difference['per_case']:+.0%}）。",
        comparison["note"],
    ]


def failure_rows(
    score: dict[str, Any], predictions: dict[str, Any], cases: list[dict[str, Any]]
) -> list[dict[str, Any]]:
    """One row per case, worst outcomes first: where the current process falls short."""
    by_id = {case["case_id"]: case for case in cases}
    order = {
        status: index
        for index, status in enumerate(
            ("incorrect", "missing", "blank", "malformed", "pending_review", "correct")
        )
    }
    keyed = sorted(score["cases"], key=lambda case: (order[case["status"]], case["case_id"]))
    rows = []
    for case in keyed:
        source = by_id.get(case["case_id"], {})
        rows.append(
            {
                "结果": STATUS_LABELS[case["status"]],
                "现有流程答案": str(predictions.get(case["case_id"]) or "—")[:120],
                "标准答案": str(source.get("output", ""))[:120],
                "题目输入": str(source.get("input", ""))[:120],
            }
        )
    return rows


def _write(path: Path, payload: bytes) -> None:
    handle, temporary = tempfile.mkstemp(prefix=".pending-", dir=path.parent)
    try:
        with os.fdopen(handle, "wb") as output:
            output.write(payload)
        from contextlib import suppress

        with suppress(FileExistsError):
            os.link(temporary, path)
    finally:
        Path(temporary).unlink(missing_ok=True)
