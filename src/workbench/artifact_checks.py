"""Immutable development-only ledger for exported-artifact checks."""

from __future__ import annotations

import json
import os
import re
from datetime import datetime, timezone
from pathlib import Path
from typing import Any
from uuid import uuid4

_LINEAGE = ("run_id", "session_id", "dataset_version", "config_digest")
_CHECK_FORMAT = 1
_CHECK_SCOPE = "development_only"
CHECK_OUTCOMES = (
    "match",
    "divergence",
    "truncated",
    "incomplete",
    "runtime_unavailable",
    "incompatible_protocol",
)
_MAX_CHECKS = 50
_REPORT_OUTCOMES = {"match", "divergence", "truncated"}


def verify_artifact_check(record: Any) -> dict:
    """Validate an immutable development-only artifact check receipt."""
    from src.workbench.sources import content_digest

    if not isinstance(record, dict) or record.get("format_version") != _CHECK_FORMAT:
        raise ValueError("核验回执格式无效。")
    if not isinstance(record.get("receipt_id"), str) or not re.fullmatch(
        r"chk-[0-9a-f]{32}", record["receipt_id"]
    ):
        raise ValueError("核验回执缺少有效 ID。")
    if record.get("scope") != _CHECK_SCOPE:
        raise ValueError("核验回执范围不是开发集同题核验。")
    if record.get("outcome") not in CHECK_OUTCOMES:
        raise ValueError("核验回执结果类型无效。")
    run = record.get("run")
    artifact = record.get("artifact")
    if not isinstance(run, dict) or any(
        not isinstance(run.get(key), str) or not run[key] for key in _LINEAGE
    ):
        raise ValueError("核验回执缺少训练来源身份。")
    if not isinstance(artifact, dict) or any(
        not isinstance(artifact.get(key), str) or not artifact[key]
        for key in ("kind", "artifact_digest", "export_evidence_sha256")
    ):
        raise ValueError("核验回执缺少导出产物身份。")
    for key in ("cases", "groups"):
        value = record.get(key)
        if value is not None and (type(value) is not int or value < 0):
            raise ValueError("核验回执题数或分组数无效。")
    limitations = record.get("limitations", [])
    if not isinstance(limitations, list) or not all(isinstance(x, str) for x in limitations):
        raise ValueError("核验回执限制说明无效。")
    binding = record.get("report_binding")
    if binding is not None and (
        not isinstance(binding, dict)
        or not isinstance(binding.get("evaluation_id"), str)
        or not re.fullmatch(r"[0-9a-f]{32}", binding["evaluation_id"])
        or not isinstance(binding.get("report_digest"), str)
        or not re.fullmatch(r"[0-9a-f]{64}", binding["report_digest"])
    ):
        raise ValueError("核验回执的开发报告绑定无效。")
    digest = record.get("receipt_digest")
    body = {key: value for key, value in record.items() if key != "receipt_digest"}
    if not isinstance(digest, str) or content_digest(body) != digest:
        raise ValueError("核验回执内容已变化，摘要不匹配。")
    return record


class ArtifactCheckService:
    """Immutable local ledger for development-only artifact checks (D2 writes, D1 reads)."""

    def __init__(
        self, root: str | Path, *, read_only: bool = True, evaluation_root: str | Path | None = None
    ):
        self.root = Path(root)
        self.read_only = read_only
        self.evaluation_root = (
            Path(evaluation_root) if evaluation_root else self.root.parent / "evaluations"
        )

    def record(
        self,
        run: dict,
        artifact: dict,
        *,
        outcome: str,
        cases: int | None = None,
        groups: int | None = None,
        limitations: list[str] | tuple[str, ...] = (),
        evaluation_id: str | None = None,
    ) -> dict:
        from src.workbench.sources import content_digest

        if self.read_only:
            raise ValueError("当前为只读模式，不能写入核验回执。")
        if not run.get("run_id") or any(
            key not in artifact for key in ("kind", "artifact_digest", "export_evidence_sha256")
        ):
            raise ValueError("核验回执缺少训练来源或导出产物身份。")
        binding = None
        if evaluation_id is not None:
            from dataclasses import asdict

            from src.workbench.artifact_recheck import verify_recheck_report
            from src.workbench.business_evaluation import BusinessEvaluationService

            report = BusinessEvaluationService(self.evaluation_root, read_only=True).get_report(
                evaluation_id
            )
            classified = verify_recheck_report(report, run, artifact)
            if (
                classified["mismatched_identity"]
                or classified["outcome"] != outcome
                or classified["cases"] != cases
                or classified["groups"] != groups
            ):
                raise ValueError("核验回执的结论或计数与已验证的开发报告不一致。")
            binding = {
                "evaluation_id": evaluation_id,
                "report_digest": content_digest(asdict(report)),
            }
        elif outcome in _REPORT_OUTCOMES:
            raise ValueError("核验结论必须绑定已保存且可验证的同题开发报告。")
        record = {
            "format_version": _CHECK_FORMAT,
            "receipt_id": "chk-" + uuid4().hex,
            "scope": _CHECK_SCOPE,
            "outcome": outcome,
            "run": {key: run.get(key) for key in _LINEAGE},
            "artifact": {
                "kind": artifact["kind"],
                "quantization": artifact.get("quantization"),
                "artifact_digest": artifact["artifact_digest"],
                "export_evidence_sha256": artifact["export_evidence_sha256"],
            },
            "cases": cases,
            "groups": groups,
            "limitations": list(limitations),
            "created_at": datetime.now(timezone.utc).isoformat(),
        }
        if binding is not None:
            record["report_binding"] = binding
        record["receipt_digest"] = content_digest(record)
        verify_artifact_check(record)
        self.root.mkdir(parents=True, exist_ok=True)
        destination = self.root / f"{record['receipt_id']}.json"
        temp = self.root / f".{record['receipt_id']}.tmp"
        temp.write_text(json.dumps(record, ensure_ascii=False, indent=2), encoding="utf-8")
        try:
            os.link(temp, destination)
        finally:
            temp.unlink(missing_ok=True)
        return record

    def list_tolerant(self, run_id: str | None = None) -> tuple[list[dict], int]:
        if not self.root.is_dir():
            return [], 0
        records: list[dict] = []
        unreadable = 0
        paths = sorted(
            (p for p in self.root.glob("*.json") if re.fullmatch(r"chk-[0-9a-f]{32}", p.stem)),
            key=lambda p: p.name,
            reverse=True,
        )
        for path in paths:
            try:
                data = json.loads(path.read_text(encoding="utf-8"))
                verify_artifact_check(data)
                if path.stem != data["receipt_id"]:
                    raise ValueError("回执文件名与 ID 不一致。")
                if run_id is not None and data["run"].get("run_id") != run_id:
                    continue
                records.append(data)
            except (OSError, ValueError, TypeError, KeyError):
                unreadable += 1
        records.sort(
            key=lambda item: (str(item.get("created_at") or ""), item["receipt_id"]),
            reverse=True,
        )
        return records[:_MAX_CHECKS], unreadable
