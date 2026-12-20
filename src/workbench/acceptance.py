"""Frozen business criteria and one-shot, independently held-out acceptance attempts."""

from __future__ import annotations

import json
import math
import re
import sqlite3
from dataclasses import asdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any
from uuid import uuid4

import src.workbench.business_evaluation as business_evaluation
from src.workbench.business_evaluation import (
    EvaluationModel,
    EvaluationProtocol,
    _model_directory,
    _model_identity,
    confirmed_scoring_identity,
    protocol_settings,
)
from src.workbench.evaluation_suites import EvalSuiteService, evaluation_cases
from src.workbench.intake_models import IntakeSession
from src.workbench.materialize import dataset_is_current
from src.workbench.readonly import open_database, require_writable
from src.workbench.sources import canonical, content_digest, is_missing

_FROZEN = (
    "session_id",
    "session_revision",
    "original_session_digest",
    "snapshot_digest",
    "model",
    "model_identity",
    "protocol",
    "criteria",
    "criteria_digest",
    "evaluation_suite",
    "exposure_keys",
    "case_count",
    "training_provenance",
)


def _frozen_payload(record):
    payload = {key: record[key] for key in _FROZEN}
    if record["protocol"]["scorer"] == "custom_rules":
        payload["scoring_identity"] = record["scoring_identity"]
    return payload


def _outcome_payload(record: dict[str, Any]) -> dict[str, Any]:
    return {key: record.get(key) for key in ("status", "report_digest", "decisions", "result")}


def independent_group_count(records: list[dict], group_columns) -> int | None:
    """Count connected groups over scored cases; None when grouping is untrustworthy.

    Reuses the materialization rule: shared business-group values or identical rendered
    input connect cases transitively. Only counts are returned, never case content.
    """
    columns = sorted(group_columns or ())
    if not records or not columns:
        return None
    parents = list(range(len(records)))

    def find(index: int) -> int:
        while parents[index] != index:
            parents[index] = parents[parents[index]]
            index = parents[index]
        return index

    seen: dict[tuple[str, str], int] = {}
    for index, row in enumerate(records):
        metadata = row.get("metadata")
        group = metadata.get("group") if isinstance(metadata, dict) else None
        input_text = row.get("input")
        if not isinstance(group, dict) or not isinstance(input_text, str):
            return None
        keys: list[tuple[str, str]] = [("input", input_text)]
        for column in columns:
            if column not in group or is_missing(group[column]):
                return None
            keys.append((f"group:{column}", canonical(group[column])))
        for key in keys:
            if key in seen:
                parents[find(index)] = find(seen[key])
            else:
                seen[key] = index
    return len({find(index) for index in range(len(records))})


def _report_group_count(rows: list[dict]) -> int | None:
    """Derive groups for the frozen scored rows using their saved group metadata."""
    sources = [row.get("source") for row in rows]
    if not sources or not all(
        isinstance(source, dict)
        and isinstance(source.get("group"), dict)
        and source["group"]
        and isinstance(row.get("prompt"), str)
        for source, row in zip(sources, rows)
    ):
        return None
    column_sets = {tuple(sorted(source["group"])) for source in sources}
    if len(column_sets) != 1:
        return None
    columns = next(iter(column_sets))
    return independent_group_count(
        [{"input": row["prompt"], "metadata": source} for source, row in zip(sources, rows)],
        columns,
    )


def _criteria(value, protocol):
    fields = {"metric", "minimum_score", "minimum_cases", "business_standard"}
    optional_fields = fields | {"minimum_groups"}
    if not isinstance(value, dict) or set(value) not in (fields, optional_fields):
        raise ValueError("请明确填写业务标准、指标、最低分数及最少题数；不使用默认达标门槛。")
    if value["metric"] not in {"exact_match", "manual_acceptance_rate", "pass_rate"}:
        raise ValueError(
            "验收指标必须为 exact_match、manual_acceptance_rate 或自定义规则 pass_rate。"
        )
    score, count = value["minimum_score"], value["minimum_cases"]
    if type(score) not in (int, float) or not math.isfinite(score) or not 0 <= score <= 1:
        raise ValueError("最低分数必须是 0 到 1 的有限数值。")
    if type(count) is not int or count < 1:
        raise ValueError("最少题数必须是正整数。")
    if not isinstance(value["business_standard"], str) or not value["business_standard"].strip():
        raise ValueError("请写清本次业务验收标准。")
    if "minimum_groups" in value:
        groups = value["minimum_groups"]
        if type(groups) is not int or groups < 1:
            raise ValueError("最低独立分组数必须是正整数。")
    expected_metric = {"open_review": "manual_acceptance_rate", "custom_rules": "pass_rate"}.get(
        protocol.scorer, "exact_match"
    )
    if value["metric"] != expected_metric:
        raise ValueError(
            "开放任务使用 manual_acceptance_rate，自定义规则使用 pass_rate，精确评分使用 exact_match。"
        )
    return {**value, "business_standard": value["business_standard"].strip()}


_SPEC_ELEMENT_KEYS = ("goal", "answer_semantics", "scoring", "temporal_split")


class AcceptanceService:
    def __init__(self, root, evaluation_root, *, read_only=False):
        self.root = Path(root).resolve()
        self.read_only = read_only
        if not read_only:
            self.root.mkdir(parents=True, exist_ok=True)
        self.database = self.root / "acceptances.sqlite"
        options = {"read_only": True} if read_only else {}
        self.evaluations = business_evaluation.BusinessEvaluationService(evaluation_root, **options)
        self.suites = EvalSuiteService(self.root / "suites", **options)
        if read_only:
            return
        with self._connect() as connection:
            connection.execute(
                "CREATE TABLE IF NOT EXISTS acceptances (id TEXT PRIMARY KEY, revision INTEGER NOT NULL, snapshot TEXT NOT NULL)"
            )
            connection.execute(
                "CREATE TABLE IF NOT EXISTS suite_criteria (suite_id TEXT PRIMARY KEY, digest TEXT NOT NULL)"
            )
            connection.execute(
                "CREATE TABLE IF NOT EXISTS revealed_cases (key TEXT PRIMARY KEY, acceptance_id TEXT NOT NULL)"
            )

    def _connect(self, **kwargs: Any) -> sqlite3.Connection:
        return open_database(self.database, read_only=self.read_only, **kwargs)

    @staticmethod
    def _verify(record):
        if content_digest(_frozen_payload(record)) != record["frozen_digest"]:
            raise ValueError("已冻结验收模型、数据或业务标准被修改。")
        if content_digest(record["criteria"]) != record["criteria_digest"]:
            raise ValueError("业务验收标准指纹不一致。")
        if (
            "outcome_digest" in record
            and content_digest(_outcome_payload(record)) != record["outcome_digest"]
        ):
            raise ValueError("验收结论或人工判断记录与保存时不一致。")

    @classmethod
    def _validated_row(cls, row):
        identity, revision, payload = row
        try:
            record = json.loads(payload)
        except (TypeError, ValueError) as exc:
            raise ValueError("验收记录格式无效。") from exc
        if (
            not isinstance(identity, str)
            or not re.fullmatch(r"ac-[0-9a-f]{32}", identity)
            or type(revision) is not int
            or revision < 0
            or not isinstance(record, dict)
            or record.get("acceptance_id") != identity
            or type(record.get("revision")) is not int
            or record["revision"] != revision
        ):
            raise ValueError("验收记录身份或版本与存储不一致。")
        try:
            cls._verify(record)
        except (KeyError, TypeError, IndexError) as exc:
            raise ValueError("验收记录格式无效。") from exc
        expected = {
            "prepared": "pending_run",
            "running": "pending_run",
            "blocked": "insufficient_evidence",
            "failed": "insufficient_evidence",
        }
        status = record.get("status")
        if not isinstance(status, str) or status not in {
            *expected,
            "completed",
            "needs_business_review",
        }:
            raise ValueError("验收记录状态无效。")
        if status in expected and (
            not isinstance(record.get("result"), dict)
            or record["result"].get("decision") != expected[status]
        ):
            raise ValueError("验收状态与结论不一致。")
        return record

    def _write(self, connection, record, *, new=False):
        require_writable(self.read_only)
        record = json.loads(canonical(record))
        previous = record.get("revision", 0)
        record["revision"] = 0 if new else previous + 1
        record["updated_at"] = datetime.now(timezone.utc).isoformat()
        record["outcome_digest"] = content_digest(_outcome_payload(record))
        if new:
            connection.execute(
                "INSERT INTO acceptances VALUES (?, ?, ?)",
                (record["acceptance_id"], 0, canonical(record)),
            )
        else:
            result = connection.execute(
                "UPDATE acceptances SET revision=?,snapshot=? WHERE id=? AND revision=?",
                (record["revision"], canonical(record), record["acceptance_id"], previous),
            )
            if result.rowcount != 1:
                raise ValueError("验收记录已更新，请重新读取。")
        return record

    def get(self, acceptance_id):
        if not isinstance(acceptance_id, str) or not re.fullmatch(
            r"ac-[0-9a-f]{32}", acceptance_id
        ):
            raise ValueError("无效验收 ID。")
        if self.read_only and not self.database.exists():
            raise ValueError("找不到这次业务验收。")
        with self._connect() as connection:
            row = connection.execute(
                "SELECT id, revision, snapshot FROM acceptances WHERE id=?", (acceptance_id,)
            ).fetchone()
        if row is None:
            raise ValueError("找不到这次业务验收。")
        record = self._validated_row(row)
        if record.get("evaluation_id"):
            report = self.evaluations.get_report(record["evaluation_id"])
            if content_digest(asdict(report)) != record.get("report_digest") or content_digest(
                record.get("report")
            ) != record.get("report_digest"):
                raise ValueError("已保存的最终验收报告被修改，不能继续采用或人工评分。")
            record["report"] = asdict(report)
        if record.get("status") in {"completed", "needs_business_review"}:
            try:
                expected = self._result(record)
                expected_status = (
                    "needs_business_review"
                    if expected["decision"] == "pending_review"
                    else "completed"
                )
                if record["status"] != expected_status or canonical(record["result"]) != canonical(
                    expected
                ):
                    raise ValueError("验收结论与已保存的报告或人工判断不一致。")
            except (KeyError, TypeError, IndexError, AttributeError) as exc:
                raise ValueError("验收结论或人工判断记录不完整。") from exc
        return record

    def list_acceptances(self, session_id=None):
        if self.read_only and not self.database.exists():
            return []
        with self._connect() as connection:
            ids = [
                row[0]
                for row in connection.execute("SELECT id FROM acceptances ORDER BY rowid DESC")
            ]
        return [
            record
            for record in (self.get(identity) for identity in ids)
            if session_id is None or record["session_id"] == session_id
        ]

    def list_acceptances_tolerant(self, session_id: str | None = None) -> tuple[list[dict], int]:
        """Return readable records and a count of damaged or unidentifiable rows."""
        if self.read_only and not self.database.exists():
            return [], 0
        with self._connect() as connection:
            rows = connection.execute(
                "SELECT id, revision, snapshot FROM acceptances ORDER BY rowid DESC"
            ).fetchall()
        records: list[dict] = []
        unreadable = 0
        for row in rows:
            try:
                initial = self._validated_row(row)
                owner = initial.get("session_id")
                if not isinstance(owner, str) or not owner.strip():
                    raise ValueError("验收记录缺少任务身份。")
                if session_id is not None and owner != session_id:
                    continue
                record = self.get(row[0])
                if record.get("session_id") != owner:
                    raise ValueError("验收记录任务身份已变化。")
                records.append(record)
            except (
                ValueError,
                OSError,
                sqlite3.DatabaseError,
                KeyError,
                TypeError,
                AttributeError,
                IndexError,
            ):
                unreadable += 1
        return records, unreadable

    def _snapshot(self, record):
        path = self.root / record["acceptance_id"] / "session.json"
        snapshot = IntakeSession.model_validate_json(path.read_text(encoding="utf-8"))
        if content_digest(snapshot.model_dump()) != record["snapshot_digest"]:
            raise ValueError("验收时冻结的数据快照已被修改。")
        return snapshot

    @staticmethod
    def _identity(model):
        AcceptanceService._require_hf_model(model)
        return {
            "base": _model_identity(Path(model["base_model"])),
            "adapter": _model_identity(Path(model["adapter_path"]))
            if model["adapter_path"]
            else None,
        }

    @staticmethod
    def _require_hf_model(model: dict[str, Any]) -> None:
        if model.get("gguf_path") or model.get("gguf_runtime_path"):
            raise ValueError("GGUF 当前仅支持开发集同题评测，不能进入最终留出验收。")

    @staticmethod
    def _training_provenance(snapshot, model, identity):
        AcceptanceService._require_hf_model(model)
        if (
            identity.get("format") == "gguf"
            or identity.get("gguf") is not None
            or identity.get("source_training") is not None
        ):
            raise ValueError("GGUF 不能作为未经微调的基座模型进入最终留出验收。")
        if not model["adapter_path"]:
            return {
                "status": "base_model",
                "scope": "本次没有微调适配器；留出隔离针对当前业务任务，不声称已审计外部预训练语料。",
            }
        from src.workbench.evaluation_diagnostics import inspect_model_training_evidence

        return inspect_model_training_evidence(
            {"requested_model": model, "identity": identity},
            snapshot,
            {"evaluation_suite": snapshot.dataset.evaluation_suite},
        )

    @staticmethod
    def _exposure_keys(session, records):
        keys = set()
        for row in records:
            # Answers cannot be changed to relabel an already revealed question as unseen.
            keys.add(
                content_digest(
                    {"kind": "question", "instruction": row["instruction"], "input": row["input"]}
                )
            )
            for name, value in row["metadata"].get("group", {}).items():
                keys.add(
                    content_digest(
                        {
                            "kind": "business_group",
                            "session_id": session.session_id,
                            "column": name,
                            "value": value,
                        }
                    )
                )
        return sorted(keys)

    @staticmethod
    def _revealed(connection, keys):
        return any(
            connection.execute("SELECT 1 FROM revealed_cases WHERE key=?", (key,)).fetchone()
            for key in keys
        )

    def prepare(
        self,
        session,
        model: EvaluationModel,
        protocol: EvaluationProtocol,
        criteria,
        *,
        task_spec: dict | None = None,
    ):
        require_writable(self.read_only)
        if not dataset_is_current(session):
            raise ValueError("请先确认全量资料并物化独立数据分区。")
        if not isinstance(model, EvaluationModel) or not model.label.strip():
            raise ValueError("请明确选择一个待验收的实际模型。")
        self._require_hf_model(asdict(model))
        protocol.validate()
        criteria = _criteria(criteria, protocol)
        _, scoring_identity = confirmed_scoring_identity(protocol, session)
        recipe = session.analysis.recipe
        default_protocol = business_evaluation.default_evaluation_protocol(session)
        if protocol.scorer == "classification_exact" and (
            default_protocol is None or default_protocol.scorer != "classification_exact"
        ):
            raise ValueError("精确匹配验收需要已确认的离散类别或短文本抽取答案。")
        if protocol.scorer == "json_fields_exact" and (
            recipe.output_format != "json"
            or not set(protocol.fields) <= {field.label for field in recipe.targets}
        ):
            raise ValueError("结构化验收字段必须来自已确认 JSON 答案方案。")
        resolved = EvaluationModel(
            model.label,
            str(_model_directory(model.base_model, model.revision)),
            str(_model_directory(model.adapter_path)) if model.adapter_path else None,
            model.revision,
        )
        snapshot = session.model_copy(deep=True)
        reference = self.suites.freeze(snapshot)
        snapshot.dataset.evaluation_suite = reference
        cases = evaluation_cases(snapshot, split="test")["records"]
        record = {
            "acceptance_id": "ac-" + uuid4().hex,
            "session_id": session.session_id,
            "session_revision": session.revision,
            "original_session_digest": content_digest(session.model_dump()),
            "snapshot_digest": content_digest(snapshot.model_dump()),
            "model": asdict(resolved),
            "model_identity": self._identity(asdict(resolved)),
            "protocol": protocol_settings(protocol),
            "criteria": criteria,
            "criteria_digest": content_digest(criteria),
            # 规约要素快照(R63 plan_trace 同例):冻结时点四要素的信息性视图,不进
            # frozen_digest——session.json 快照与 snapshot_digest 已使 goal/recipe
            # 可防篡改;旧记录无该键,摘要如实不渲染该段。
            "task_spec": {
                key: task_spec[key] for key in _SPEC_ELEMENT_KEYS if key in (task_spec or {})
            },
            "evaluation_suite": reference,
            "exposure_keys": self._exposure_keys(session, cases),
            "case_count": len(cases),
            "status": "prepared",
            "evaluation_id": None,
            "report_digest": None,
            "report": None,
            "decisions": [],
            "result": {"decision": "pending_run"},
            "created_at": datetime.now(timezone.utc).isoformat(),
        }
        record["training_provenance"] = self._training_provenance(
            snapshot, record["model"], record["model_identity"]
        )
        if scoring_identity:
            record["scoring_identity"] = scoring_identity
        record["frozen_digest"] = content_digest(_frozen_payload(record))
        contract = content_digest(
            {"criteria": criteria, "protocol": protocol_settings(protocol), **scoring_identity}
        )
        with self._connect() as connection:
            connection.execute("BEGIN IMMEDIATE")
            previous = connection.execute(
                "SELECT digest FROM suite_criteria WHERE suite_id=?", (reference["suite_id"],)
            ).fetchone()
            if previous and previous[0] != contract:
                raise ValueError(
                    "此固定套件已冻结业务标准及评分/生成协议，不能换阈值或协议伪装首次盲测。"
                )
            connection.execute(
                "INSERT OR IGNORE INTO suite_criteria VALUES (?, ?)",
                (reference["suite_id"], contract),
            )
            record["blind_test"] = not self._revealed(connection, record["exposure_keys"])
            record["exposure_note"] = (
                "尚未执行；运行时再次核验题目是否已揭示。"
                if record["blind_test"]
                else "存在已揭示题目或同任务业务对象，不能再作为独立首次验收。"
            )
            directory = self.root / record["acceptance_id"]
            directory.mkdir()
            (directory / "session.json").write_text(
                canonical(snapshot.model_dump()), encoding="utf-8"
            )
            return self._write(connection, record, new=True)

    def _verify_report(self, record, report):
        snapshot = self._snapshot(record)
        if (
            report.dataset.get("purpose") != "final_acceptance"
            or report.dataset.get("split") != "test"
            or report.dataset.get("version") != snapshot.dataset.version
            or len(report.models) != 1
            or report.models[0].get("identity") != record["model_identity"]
        ):
            raise ValueError("最终报告与已冻结模型、数据或最终测试边界不一致。")
        if any(
            canonical(report.protocol.get(key)) != canonical(value)
            for key, value in record["protocol"].items()
        ):
            raise ValueError("最终报告没有使用已确认的评分或生成协议。")
        if any(
            report.protocol.get(key) != value
            for key, value in record.get("scoring_identity", {}).items()
        ):
            raise ValueError("最终报告没有使用冻结的自定义评分规则内容。")
        from src.data.loaders import render_alpaca_prompt

        rows = report.models[0]["rows"]
        cases = evaluation_cases(snapshot, split="test")["records"]
        if len(rows) != len(cases) or {row.get("index") for row in rows} != set(range(len(cases))):
            raise ValueError("最终验收报告遗漏或重复了固定测试题。")
        for row in rows:
            source = cases[row["index"]]
            if (
                row["prompt"] != render_alpaca_prompt({**source, "output": ""})
                or row["expected"] != source["output"]
                or row["source"] != source["metadata"]
            ):
                raise ValueError("最终验收题目或答案与固定留出资料不一致。")

    @staticmethod
    def _result(record):
        criteria = record["criteria"]
        rows = record["report"]["models"][0]["rows"]
        total = len(rows)
        manual = criteria["metric"] == "manual_acceptance_rate"
        if manual:
            decisions = record["decisions"]
            if not isinstance(decisions, list):
                raise ValueError("人工验收判断记录格式无效。")
            by_index = {row["index"]: row for row in rows}
            seen = set()
            for item in decisions:
                if not isinstance(item, dict):
                    raise ValueError("人工验收判断记录格式无效。")
                index = item.get("index")
                if (
                    type(index) is not int
                    or index not in by_index
                    or index in seen
                    or item.get("decision") not in {"accepted", "rejected"}
                    or not isinstance(item.get("reason"), str)
                    or not item["reason"].strip()
                    or type(item.get("locked")) is not bool
                ):
                    raise ValueError("人工验收判断题号或内容无效。")
                seen.add(index)
                row = by_index[index]
                if (row["status"] != "needs_business_review" or row["truncated"]) and (
                    item["decision"] != "rejected" or item["locked"] is not True
                ):
                    raise ValueError("失败或截断的输出不能作为人工验收通过。")
                if (
                    row["status"] == "needs_business_review"
                    and not row["truncated"]
                    and item["locked"]
                ):
                    raise ValueError("有效输出的人工判断不能标记为自动锁定。")
            if any(
                (row["status"] != "needs_business_review" or row["truncated"])
                and row["index"] not in seen
                for row in rows
            ):
                raise ValueError("失败或截断的输出必须保留锁定的拒绝判断。")
            judged = {item["index"]: item for item in record["decisions"]}
            if len(judged) != total:
                return {
                    "decision": "pending_review",
                    "total_cases": total,
                    "reviewed_cases": len(judged),
                    "score": None,
                }
            accepted = sum(item["decision"] == "accepted" for item in judged.values())
            usable = sum(
                row["status"] == "needs_business_review" and not row["truncated"] for row in rows
            )
        else:
            accepted = sum(
                row.get("correct") is True and row["status"] == "scored" and not row["truncated"]
                for row in rows
            )
            usable = sum(row["status"] == "scored" and not row["truncated"] for row in rows)
        score = accepted / total if total else 0
        decision = "passed" if score >= criteria["minimum_score"] else "failed"
        reason = "按运行前冻结的业务标准计算，失败及截断保留在全部题目分母中。"
        if total < criteria["minimum_cases"] or not usable:
            decision, reason = "insufficient_evidence", "题目数量不足，或没有可完整核查的有效输出。"
        observed_decision = decision
        minimum_groups = criteria.get("minimum_groups")
        group_count = None
        limitation = None
        if minimum_groups is not None:
            group_count = _report_group_count(rows)
            if group_count is None:
                decision, limitation = (
                    "insufficient_evidence",
                    "minimum_groups",
                )
                reason = (
                    "无法确认独立业务分组（缺少可信的业务分组信息），不能确认达到最低独立分组数。"
                )
            elif group_count < minimum_groups:
                decision, limitation = (
                    "insufficient_evidence",
                    "minimum_groups",
                )
                reason = (
                    f"独立分组数不足：实际 {group_count} 组，少于运行前冻结的最低 {minimum_groups} 组；"
                    "同一业务对象的多个正确题不能重复计为独立证据。"
                )
        if record["training_provenance"]["status"] not in {"available", "base_model"}:
            decision, reason = (
                "insufficient_evidence",
                "未能核验适配器训练资料与本次固定留出题的隔离，数值结果不能作为独立业务验收通过。",
            )
            limitation = None
        result = {
            "decision": decision,
            "observed_decision": observed_decision,
            "metric": criteria["metric"],
            "score": score,
            "accepted_cases": accepted,
            "total_cases": total,
            "usable_cases": usable,
            "minimum_score": criteria["minimum_score"],
            "minimum_cases": criteria["minimum_cases"],
            "reason": reason,
        }
        if minimum_groups is not None:
            result["minimum_groups"] = minimum_groups
            result["independent_groups"] = group_count
        if limitation is not None:
            result["limitation"] = limitation
        if criteria["metric"] == "pass_rate":
            result["business_score"] = (
                sum(row["business_score"] for row in rows) / total if total else 0
            )
            result["business_score_note"] = (
                "业务均分仅作描述；验收结论按冻结的逐题通过门槛及整体 pass_rate 计算。"
            )
        return result

    def run(self, acceptance_id, session, *, runtime_factory=None):
        require_writable(self.read_only)
        record = self.get(acceptance_id)
        if record["status"] != "prepared":
            return record
        if content_digest(session.model_dump()) != record["original_session_digest"]:
            raise ValueError("确认验收后任务快照已变化，请重新核对当前模型、资料与标准。")
        snapshot = self._snapshot(record)
        _, scoring_identity = confirmed_scoring_identity(
            EvaluationProtocol(**record["protocol"]), snapshot
        )
        if scoring_identity != record.get("scoring_identity", {}):
            raise ValueError("确认后自定义评分规则内容发生变化，不能沿用冻结验收。")
        if self._identity(record["model"]) != record["model_identity"]:
            raise ValueError("已选择的模型内容发生变化，不能沿用冻结验收。")
        if (
            self._training_provenance(snapshot, record["model"], record["model_identity"])
            != record["training_provenance"]
        ):
            raise ValueError("验收前训练来源证据已发生变化，请重新核对留出隔离依据。")
        cases = evaluation_cases(snapshot, split="test")["records"]
        if self._exposure_keys(snapshot, cases) != record["exposure_keys"]:
            raise ValueError("固定测试题身份在确认后发生变化。")
        with self._connect() as connection:
            connection.execute("BEGIN IMMEDIATE")
            row = connection.execute(
                "SELECT id, revision, snapshot FROM acceptances WHERE id=?", (acceptance_id,)
            ).fetchone()
            if row is None:
                raise ValueError("找不到这次业务验收。")
            latest = self._validated_row(row)
            if latest["frozen_digest"] != record["frozen_digest"]:
                raise ValueError("验收记录身份或版本在检查期间发生变化，请重新核对。")
            if latest["status"] != "prepared":
                return self.get(acceptance_id)
            if canonical(latest) != canonical(record):
                raise ValueError("验收记录身份或版本在检查期间发生变化，请重新核对。")
            record = latest
            if self._revealed(connection, record["exposure_keys"]):
                record.update(
                    status="blocked",
                    blind_test=False,
                    exposure_note="这些实际题目或同任务业务对象已经揭示；换模型、重上传或换套件 ID 都不能重新变成盲测。请准备新的独立保留资料。",
                    result={
                        "decision": "insufficient_evidence",
                        "reason": "heldout_already_revealed",
                    },
                )
                return self._write(connection, record)
            for key in record["exposure_keys"]:
                connection.execute("INSERT INTO revealed_cases VALUES (?, ?)", (key, acceptance_id))
            record.update(
                status="running",
                blind_test=True,
                exposure_note="本次尝试已占用这些留出题；即使加载或生成失败，也不会再次伪装首次盲测。",
            )
            record = self._write(connection, record)
        try:
            protocol = EvaluationProtocol(**record["protocol"])
            report = self.evaluations.evaluate_final(
                snapshot,
                EvaluationModel(**record["model"]),
                protocol,
                runtime_factory=runtime_factory,
            )
            record.update(
                evaluation_id=report.evaluation_id,
                report_digest=content_digest(asdict(report)),
                report=asdict(report),
            )
            self._verify_report(record, report)
            if self._identity(record["model"]) != record["model_identity"]:
                raise ValueError("验收过程中模型内容发生变化，结果不能绑定为已选择模型的业务验收。")
            if report.status == "release_failed":
                raise ValueError("模型释放失败，最终验收没有完整完成。")
            if record["criteria"]["metric"] == "manual_acceptance_rate":
                record["decisions"] = [
                    {
                        "index": row["index"],
                        "decision": "rejected",
                        "reason": row.get("error") or "生成失败或截断，不允许覆盖为通过。",
                        "locked": True,
                    }
                    for row in report.models[0]["rows"]
                    if row["status"] != "needs_business_review" or row["truncated"]
                ]
            record["result"] = self._result(record)
            record["status"] = (
                "needs_business_review"
                if record["result"]["decision"] == "pending_review"
                else "completed"
            )
        except Exception as exc:
            record.update(
                status="failed",
                error=str(exc),
                result={"decision": "insufficient_evidence", "reason": str(exc)},
            )
        with self._connect() as connection:
            return self._write(connection, record)

    def review(self, acceptance_id, decisions):
        require_writable(self.read_only)
        record = self.get(acceptance_id)
        if (
            record["status"] != "needs_business_review"
            or record["criteria"]["metric"] != "manual_acceptance_rate"
        ):
            raise ValueError("只有等待逐题人工核查的开放任务可提交判断。")
        if not isinstance(decisions, list) or not decisions:
            raise ValueError("请提交至少一条 accepted/rejected 判断及业务理由。")
        if self._identity(record["model"]) != record["model_identity"]:
            raise ValueError("模型内容已改变，不能将旧报告作为当前模型的人工验收。")
        snapshot = self._snapshot(record)
        if (
            self._training_provenance(snapshot, record["model"], record["model_identity"])
            != record["training_provenance"]
        ):
            raise ValueError("训练来源证据已改变，不能沿用原独立性依据人工验收。")
        judged = {item["index"]: item for item in record["decisions"]}
        rows = {row["index"]: row for row in record["report"]["models"][0]["rows"]}
        seen = set()
        for item in decisions:
            if not isinstance(item, dict) or set(item) != {"index", "decision", "reason"}:
                raise ValueError("逐题判断仅接受 index、decision、reason。")
            index = item["index"]
            if type(index) is not int or index not in rows or index in seen:
                raise ValueError("人工判断题号不存在或重复。")
            seen.add(index)
            if (
                item["decision"] not in {"accepted", "rejected"}
                or not isinstance(item["reason"], str)
                or not item["reason"].strip()
            ):
                raise ValueError("每题必须明确接受或拒绝，并填写具体业务理由。")
            row = rows[index]
            if item["decision"] == "accepted" and (
                row["status"] != "needs_business_review" or row["truncated"]
            ):
                raise ValueError("生成失败或截断的输出不能被人工覆盖成通过。")
            if (
                index in judged
                and not judged[index].get("locked")
                and any(judged[index][key] != item[key] for key in item)
            ):
                raise ValueError("已记录的逐题判断不能覆盖修改；保留原验收证据。")
            if not judged.get(index, {}).get("locked"):
                judged[index] = {**item, "reason": item["reason"].strip(), "locked": False}
        record["decisions"] = [judged[index] for index in sorted(judged)]
        record["result"] = self._result(record)
        if record["result"]["decision"] != "pending_review":
            record["status"] = "completed"
        with self._connect() as connection:
            return self._write(connection, record)
