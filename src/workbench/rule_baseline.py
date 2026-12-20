"""Answer the frozen development cases with a rule instead of a model.

A rule is the cheapest stand-in for a current process: no weights, no worker.
Its answers go through the same import and scoring path as any other returned
file, so they are judged by the workbench's rules and labelled as an external
process.
"""

from __future__ import annotations

import csv
import io
import time
from itertools import islice
from typing import Any

import regex

from src.workbench.baseline_import import BaselineImportService
from src.workbench.baseline_scoring import BaselineScoringService
from src.workbench.evaluation_suites import verify_suite
from src.workbench.sources import content_digest

RULE_MAX_CHARS = 80
TEXT_MAX_CHARS = 4_000
MATCHES_INSPECTED = 2
RULE_TIMEOUT_SECONDS = 0.05
RUN_TIMEOUT_SECONDS = 15
EXAMPLES_SHOWN = 5
OUTCOMES = ("matched", "ambiguous", "unmatched")


def compile_rule(pattern: str) -> regex.Pattern:
    """Compile a user-written rule; refuse what cannot be applied safely."""
    if not pattern or not pattern.strip():
        raise ValueError("请先写一条规则，例如 GD-[0-9]{3}。")
    if len(pattern) > RULE_MAX_CHARS:
        raise ValueError(f"规则请控制在 {RULE_MAX_CHARS} 个字符以内。")
    try:
        return regex.compile(pattern)
    except regex.error as exc:
        raise ValueError(
            f"这条规则写法有误（位置 {exc.pos}：{exc.msg}），尚未作答任何题目。"
        ) from exc


def apply_rule(rule: regex.Pattern, text: str) -> dict[str, Any]:
    """Apply one rule to one input.

    Several matches count as ambiguous but still answer with the first, because
    "take the first occurrence" is itself a rule people run. No match answers
    nothing, exactly like a process that leaves an item unhandled.
    """
    if len(text) > TEXT_MAX_CHARS:
        raise ValueError(
            f"题目输入超过 {TEXT_MAX_CHARS} 个字符，无法完整试答。请使用外部流程作答。"
        )
    try:
        found = [
            match.group(0)
            for match in islice(
                rule.finditer(text, timeout=RULE_TIMEOUT_SECONDS), MATCHES_INSPECTED
            )
        ]
    except TimeoutError as exc:
        raise ValueError("规则运行超时，请简化后重试；未保存作答。") from exc
    outcome = "unmatched" if not found else "ambiguous" if len(found) > 1 else "matched"
    return {"prediction": found[0] if found else None, "outcome": outcome}


def evaluate_rule(cases: list[dict[str, Any]], pattern: str) -> dict[str, Any]:
    """Answer development cases with a rule and describe where it falls short."""
    rule = compile_rule(pattern)
    answers, counts, problems = [], dict.fromkeys(OUTCOMES, 0), []
    started = time.monotonic()
    for case in cases:
        if time.monotonic() - started > RUN_TIMEOUT_SECONDS:
            raise ValueError("整套开发题规则试答超时，未保存作答。")
        applied = apply_rule(rule, case["input"])
        counts[applied["outcome"]] += 1
        if applied["outcome"] != "matched":
            problems.append(f"{applied['outcome']}：{case['input'][:60]}")
        answers.append((case["case_id"], applied["prediction"]))
    return {
        "pattern": pattern,
        "rule_digest": content_digest(pattern),
        "expected_count": len(cases),
        "counts": counts,
        "problems": problems[:EXAMPLES_SHOWN],
        "answers": answers,
    }


def rule_csv(result: dict[str, Any]) -> bytes:
    """The same `case_id,prediction` layout a returned file uses.

    An unanswered case has no row, so it reads as not returned rather than as
    a blank answer.
    """
    buffer = io.StringIO(newline="")
    writer = csv.writer(buffer)
    writer.writerow(("case_id", "prediction"))
    for case_id, prediction in result["answers"]:
        if prediction is not None:
            writer.writerow((case_id, prediction))
    return buffer.getvalue().encode("utf-8")


def answer_with_rule(
    imports: BaselineImportService,
    scoring: BaselineScoringService,
    export_id: str,
    pattern: str,
) -> dict[str, Any]:
    """Answer the export's development cases with a rule, then score that result."""
    from src.workbench.baseline_export import BaselineExportService

    manifest = BaselineExportService(imports.exports_root, read_only=True).load(
        export_id, imports.suites_root
    )
    suite = verify_suite({"root": str(imports.suites_root), "suite_id": manifest["suite_id"]})
    result = evaluate_rule(suite["cases"]["validation"], pattern)
    saved = imports.save(
        export_id,
        "规则作答.csv",
        rule_csv(result),
        allow_incomplete=True,
        label=f"规则 {pattern}"[:80],
        origin={
            "kind": "rule",
            "pattern": pattern,
            "rule_digest": result["rule_digest"],
            "counts": result["counts"],
        },
    )
    return {**result, "import": saved, "score": scoring.score(imports, saved["import_id"])}


def rule_summary(result: dict[str, Any]) -> str:
    counts = result["counts"]
    return (
        f"规则 `{result['pattern']}` 作答 {result['expected_count']} 道开发题："
        f"{counts['matched']} 道唯一命中，{counts['ambiguous']} 道命中多处（取第一处），"
        f"{counts['unmatched']} 道没有命中（记为未返回）。"
    )
