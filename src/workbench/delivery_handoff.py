"""Read-only delivery handoff: keep development, acceptance and export facts separate."""

from __future__ import annotations

import json
from dataclasses import asdict, is_dataclass
from functools import lru_cache
from hashlib import sha256
from pathlib import Path
from typing import Any

from src.workbench.acceptance import independent_group_count
from src.workbench.artifact_checks import ArtifactCheckService, verify_artifact_check
from src.workbench.report_summary import ITERATION_DECISION_NAMES
from src.workbench.sources import content_digest

_LINEAGE = ("run_id", "session_id", "dataset_version", "config_digest")
_EVIDENCE = "export_evidence.json"
_CHECK_SCOPE = "development_only"
_CHECK_OUTCOME_LABELS = {
    "match": "同题开发核验一致",
    "divergence": "同题开发核验出现分歧",
    "truncated": "同题开发核验包含截断输出",
    "incomplete": "同题开发核验未完整执行",
    "runtime_unavailable": "本地运行器当前不可用",
    "incompatible_protocol": "导出产物与本地核验协议不兼容",
}
_ACCEPTANCE_STATUS_LABELS = {
    "not_run": "尚未独立验收",
    "prepared": "已冻结条款，尚未执行",
    "running": "正在验收",
    "blocked": "验收被阻断",
    "failed": "验收执行失败",
    "passed": "达到运行前冻结的验收标准",
    "failed_standard": "未达到运行前冻结的验收标准",
    "insufficient_evidence": "证据不足，不能确认可交付",
    "pending_review": "等待逐题业务判断",
    "stale": "验收记录与当前模型内容不一致",
    "unverifiable": "验收记录当前无法复核",
}


def _value(item: Any, key: str, default: Any = None) -> Any:
    if isinstance(item, dict):
        return item.get(key, default)
    return getattr(item, key, default)


def _report_mapping(report: Any) -> dict:
    if isinstance(report, dict):
        return report
    if is_dataclass(report) and not isinstance(report, type):
        return asdict(report)
    return {}


def _same_path(left: Any, right: Any) -> bool:
    if not isinstance(left, str) or not left.strip() or not isinstance(right, str) or not right:
        return False
    try:
        return Path(left).expanduser().resolve() == Path(right).expanduser().resolve()
    except (OSError, ValueError):
        return False


@lru_cache(maxsize=32)
def _cached_model_identity(directory: str, signature: tuple[tuple, ...]) -> dict:
    from src.workbench.business_evaluation import _model_identity

    return _model_identity(Path(directory))


def _current_model_identity(directory: Path) -> dict:
    if not directory.is_dir():
        raise FileNotFoundError(directory)
    entries = []
    for path in directory.iterdir():
        if path.is_file():
            stat = path.stat()
            entries.append(
                (
                    path.name,
                    stat.st_size,
                    stat.st_mtime_ns,
                    stat.st_ctime_ns,
                    stat.st_dev,
                    stat.st_ino,
                )
            )
    signature = tuple(sorted(entries))
    return _cached_model_identity(str(directory), signature)


def _group_count(rows: Any) -> int | None:
    """Count independent groups over saved rows; only the count leaves this function."""
    if not isinstance(rows, list) or not rows:
        return None
    records: list[dict] = []
    columns: set[tuple[str, ...]] = set()
    for row in rows:
        if not isinstance(row, dict):
            return None
        source = row.get("source")
        if (
            not isinstance(source, dict)
            or not isinstance(source.get("group"), dict)
            or not source["group"]
            or not all(isinstance(key, str) for key in source["group"])
            or not isinstance(row.get("prompt"), str)
        ):
            return None
        records.append({"input": row["prompt"], "metadata": source})
        columns.add(tuple(sorted(source["group"])))
    if len(columns) != 1:
        return None
    return independent_group_count(records, next(iter(columns)))


def _report_model(report: Any, run: dict) -> dict | None:
    models = _value(report, "models") or []
    matched = []
    for model in models:
        requested = _value(model, "requested_model")
        if isinstance(requested, dict) and _same_path(
            requested.get("adapter_path"), run.get("output_dir")
        ):
            if isinstance(model, dict):
                matched.append(model)
            elif is_dataclass(model) and not isinstance(model, type):
                matched.append(asdict(model))
    return matched[0] if len(matched) == 1 else None


def _development_fact(
    run: dict,
    iterations: list[dict],
    reports: list[Any],
    current_identity: dict | None,
    development_decisions: list[dict] | None = None,
) -> dict:
    linked = [
        item
        for item in iterations
        if item.get("session_id") == run.get("session_id")
        and run.get("run_id")
        and run.get("run_id")
        == (item.get("effective_run_id") or item.get("new_run_id") or item.get("run_id"))
    ]
    linked.extend(
        item
        for item in (development_decisions or [])
        if item.get("session_id") == run.get("session_id")
        and run.get("run_id")
        and item.get("run_id") == run["run_id"]
        and item.get("kind") == "direct_development_decision"
    )
    linked.sort(
        key=lambda item: (
            str(item.get("created_at") or ""),
            str(item.get("decision_id") or item.get("iteration_id") or ""),
        ),
        reverse=True,
    )
    limitations: list[str] = []
    if not linked:
        return {
            "status": "not_recorded",
            "decision": None,
            "label": "没有记录与这个版本关联的开发采用决定",
            "applies_to": "tested_version_only",
            "evaluation": None,
            "limitations": ["此版本没有可核对的开发决定记录；不要把训练完成当作开发采用。"],
        }
    iteration = linked[0]
    direct = iteration.get("kind") == "direct_development_decision"
    decision_ref = {
        "decision_source": "direct" if direct else "iteration",
        "decision_id": iteration.get("decision_id"),
        "iteration_id": iteration.get("iteration_id"),
    }
    decision = iteration.get("decision")
    status = iteration.get("status")
    report_id = iteration.get("evaluation_id")
    report = next(
        (item for item in reports if _value(item, "evaluation_id") == report_id),
        None,
    )
    digest_verified = None
    stale = False
    unverifiable = False
    if direct and (
        iteration.get("dataset_version") != run.get("dataset_version")
        or content_digest({k: v for k, v in iteration.items() if k != "record_digest"})
        != iteration.get("record_digest")
    ):
        stale = True
        limitations.append("首次开发决定的内容或数据版本已变化，不能沿用。")
    digest = iteration.get("evaluation_report_digest")
    if report_id:
        if report is None:
            limitations.append("已记录决定指向的开发对照报告已缺失，无法复核决定依据。")
            unverifiable = True
        elif digest:
            plain_report = _report_mapping(report)
            digest_verified = bool(plain_report) and content_digest(plain_report) == digest
            if not digest_verified:
                limitations.append("决定绑定的报告摘要已变化，旧决定不能沿用。")
                stale = True
        else:
            limitations.append("旧决定记录没有绑定报告摘要，仅复述已记录决定。")
            unverifiable = True
    else:
        unverifiable = True
    evaluation = None
    if report is not None:
        report_plain = _report_mapping(report)
        model = _report_model(report_plain, run)
        dataset = report_plain.get("dataset") if isinstance(report_plain, dict) else {}
        rows = model.get("rows") if isinstance(model, dict) else None
        report_status = report_plain.get("status")
        if report_status == "completed_with_failures":
            limitations.append("开发对照包含生成失败或截断记录，全部保留在分母中。")
        elif report_status not in {"completed", "completed_with_failures"}:
            limitations.append(f"开发对照尚未完整完成（状态：{report_status or '未知'}）。")
        if model is not None and current_identity is not None:
            if model.get("identity") != current_identity:
                limitations.append(
                    "开发对照时的基座或适配器内容与当前文件不一致，旧决定不能覆盖当前版本。"
                )
                stale = True
        else:
            limitations.append("开发对照记录未提供可核对的当前模型内容摘要。")
            unverifiable = True
        reference = iteration.get("evaluation_suite") or {}
        report_reference = (dataset or {}).get("evaluation_suite") or {}
        report_suite = report_reference.get("suite_id")
        expected_suite = reference.get("suite_id") or iteration.get("suite_id")
        if direct and expected_suite is None and report_suite is None:
            limitations.append("直接决定基于同一数据版本的开发分区，未绑定跨版本固定评测套件。")
        if direct and expected_suite:
            try:
                from src.workbench.evaluation_suites import verify_suite

                if verify_suite(report_reference)["suite_id"] != expected_suite:
                    raise ValueError("套件身份不一致")
                if reference and verify_suite(reference) != verify_suite(report_reference):
                    raise ValueError("固定套件内容不一致")
            except (ValueError, KeyError, OSError, TypeError):
                limitations.append("直接开发决定绑定的固定评测套件无法验证。")
                unverifiable = True
        if (
            (dataset or {}).get("purpose") != "development_only"
            or (dataset or {}).get("split") != "validation"
            or (dataset or {}).get("version") != run.get("dataset_version")
            or (not direct and not expected_suite)
            or report_suite != expected_suite
            or run.get("status") != "succeeded"
            or (direct and iteration.get("comparison_key") != report_plain.get("comparison_key"))
            or report_status not in {"completed", "completed_with_failures"}
        ):
            limitations.append("决定依据不是本版本完整可核对的开发报告。")
            unverifiable = True
        try:
            from src.workbench.business_evaluation import verify_evaluation_report

            verify_evaluation_report(report)
        except (ValueError, TypeError, KeyError, AttributeError):
            limitations.append("开发报告的实际题目、协议或结果无法验证。")
            unverifiable = True
        evaluation = {
            "evaluation_id": report_id,
            "status": report_status,
            "suite_id": (dataset or {}).get("evaluation_suite", {}).get("suite_id")
            if isinstance((dataset or {}).get("evaluation_suite"), dict)
            else None,
            "cases": (dataset or {}).get("row_count"),
            "groups": _group_count(rows),
            "report_digest_verified": digest_verified,
        }
    if status != "decided" or not decision:
        return {
            "status": "pending",
            "decision": None,
            "label": f"尚未记录开发决定（轮次状态：{status or '未知'}）",
            **decision_ref,
            "hypothesis": iteration.get("hypothesis"),
            "applies_to": "tested_version_only",
            "evaluation": evaluation,
            "limitations": limitations,
        }
    if stale or unverifiable:
        return {
            "status": "stale" if stale else "unverifiable",
            "decision": decision,
            "label": (
                "已记录开发决定，但绑定的报告或模型内容已变化，不能沿用"
                if stale
                else "已记录开发决定，但决定依据缺失，无法复核"
            ),
            "recorded_decision_label": ITERATION_DECISION_NAMES.get(decision, decision),
            **decision_ref,
            "hypothesis": iteration.get("hypothesis"),
            "reason": iteration.get("decision_reason"),
            "applies_to": "tested_version_only",
            "evaluation": evaluation,
            "limitations": limitations,
        }
    label = ITERATION_DECISION_NAMES.get(decision, decision)
    return {
        "status": "adopted" if decision == "adopt" else "decided",
        "decision": decision,
        "label": label,
        **decision_ref,
        "hypothesis": iteration.get("hypothesis"),
        "reason": iteration.get("decision_reason"),
        "applies_to": "tested_version_only",
        "evaluation": evaluation,
        "limitations": limitations,
    }


def _acceptance_fact(
    run: dict,
    acceptances: list[dict],
    current_identity: dict | None,
) -> dict:
    matching = [
        item
        for item in acceptances
        if item.get("session_id") == run.get("session_id")
        and _same_path((item.get("model") or {}).get("adapter_path"), run.get("output_dir"))
    ]
    matching.sort(
        key=lambda item: (str(item.get("created_at") or ""), str(item.get("acceptance_id") or "")),
        reverse=True,
    )
    if not matching:
        return {
            "status": "not_run",
            "decision": None,
            "label": _ACCEPTANCE_STATUS_LABELS["not_run"],
            "applies_to": "tested_model_only",
            "does_not_certify_exports": True,
            "cases": None,
            "groups": None,
            "limitations": ["没有与这个适配器关联的独立最终验收记录。"],
        }
    record = matching[0]
    result = record.get("result") or {}
    raw_status = record.get("status") or "prepared"
    decision = result.get("decision")
    if raw_status in {"completed", "needs_business_review"}:
        status = decision or "pending_review"
    else:
        status = raw_status
    limitations: list[str] = []
    if raw_status in {"completed", "needs_business_review"} and decision == "failed":
        status = "failed_standard"
    recorded_identity = record.get("model_identity")
    identity_current = None
    if isinstance(recorded_identity, dict) and current_identity is not None:
        identity_current = recorded_identity == current_identity
    if identity_current is False:
        limitations.append("验收时冻结的模型内容与当前模型文件不一致，结论不能认证当前版本。")
        status = "stale"
    elif identity_current is None:
        limitations.append("当前无法重新核验验收模型文件，以下只复述已冻结记录。")
        if status == "passed":
            status = "unverifiable"
    if status == "passed":
        report = record.get("report")
        if (
            not isinstance(report, dict)
            or not record.get("report_digest")
            or content_digest(report) != record["report_digest"]
            or (report.get("dataset") or {}).get("purpose") != "final_acceptance"
            or (report.get("dataset") or {}).get("split") != "test"
            or len(report.get("models") or []) != 1
            or report["models"][0].get("identity") != recorded_identity
        ):
            limitations.append("没有可核对的冻结最终报告依据，不能确认当前已验收。")
            status = "unverifiable"
    if raw_status == "prepared" or status == "prepared":
        limitations.append("验收条款已冻结但尚未执行，没有最终留出结论。")
    elif raw_status == "running":
        limitations.append("验收仍在执行，尚无最终结论。")
    elif status in {"blocked", "failed"}:
        limitations.append("验收执行未形成可用结论，请回到验收记录查看原因。")
    elif status == "pending_review":
        limitations.append("仍有题目等待逐题业务判断，尚未形成最终结论。")
    elif status == "insufficient_evidence":
        limitations.append("独立验收证据不足，请核对已冻结的业务条件与报告。")
    elif status in {"passed", "failed_standard"}:
        accepted, total, score = (
            result.get("accepted_cases"),
            result.get("total_cases"),
            result.get("score"),
        )
        if total and score is not None:
            limitations.append(
                f"冻结标准下通过 {accepted if accepted is not None else '?'}/{total} 题（{score:.1%}）；失败与截断保留在分母。"
            )
    recorded_report = record.get("report")
    report = recorded_report if isinstance(recorded_report, dict) else {}
    report_rows = None
    if report:
        report_models = report.get("models") or []
        if report_models and isinstance(report_models[0], dict):
            report_rows = report_models[0].get("rows")
    cases = result.get("total_cases")
    if not isinstance(cases, int):
        cases = record.get("case_count")
    if not isinstance(cases, int) and report:
        cases = (report.get("dataset") or {}).get("row_count")
    groups = result.get("independent_groups")
    if not isinstance(groups, int):
        groups = _group_count(report_rows)
    return {
        "status": status,
        "decision": decision,
        "label": _ACCEPTANCE_STATUS_LABELS.get(status, str(status)),
        "acceptance_id": record.get("acceptance_id"),
        "evaluation_id": record.get("evaluation_id"),
        "applies_to": "tested_model_only",
        "tested_model": {
            "label": (record.get("model") or {}).get("label"),
            "base_model": (record.get("model") or {}).get("base_model"),
            "adapter_path": (record.get("model") or {}).get("adapter_path"),
            "model_identity_digest": (
                content_digest(recorded_identity) if isinstance(recorded_identity, dict) else None
            ),
        },
        "identity_current": identity_current,
        "dataset_version": (report.get("dataset") or {}).get("version"),
        "does_not_certify_exports": True,
        "cases": cases if isinstance(cases, int) else None,
        "groups": groups if isinstance(groups, int) else None,
        "criteria": {
            key: (record.get("criteria") or {}).get(key)
            for key in ("metric", "minimum_score", "minimum_cases", "minimum_groups")
            if key in (record.get("criteria") or {})
        },
        "limitations": limitations,
    }


def _artifact_fact(
    run: dict,
    artifact_dir: str | Path | None,
    checks: list[dict],
    unreadable_checks: int,
    reports: list[Any] | None = None,
) -> dict:
    limitations: list[str] = []
    if unreadable_checks:
        limitations.append(f"有 {unreadable_checks} 条产物核验回执无法验证，未采用。")
    if artifact_dir is None or not str(artifact_dir).strip():
        return {
            "path": None,
            "kind": "missing",
            "status": "not_exported",
            "export_verified": False,
            "trial_export": False,
            "identity": None,
            "validation": {"status": "not_applicable", "label": "尚未导出，无产物可核验"},
            "does_not_inherit_acceptance": True,
            "limitations": limitations + ["尚未选择或导出合并/量化产物。"],
        }
    supplied_path = Path(str(artifact_dir)).expanduser()
    path = supplied_path.resolve()
    if supplied_path.is_symlink() or not path.is_dir() or not any(path.iterdir()):
        return {
            "path": str(path),
            "kind": "missing",
            "status": "not_exported",
            "export_verified": False,
            "trial_export": False,
            "identity": None,
            "validation": {"status": "not_applicable", "label": "尚未导出，无产物可核验"},
            "does_not_inherit_acceptance": True,
            "limitations": limitations + [f"导出目录不存在或为空：{path}"],
        }
    evidence_path = path / _EVIDENCE
    if not evidence_path.is_file():
        from src.inference.discovery import looks_merged

        kind = "legacy_merged" if looks_merged(path) else "unknown"
        limitations.append(
            "旧导出目录缺少 export_evidence.json，无法绑定精确产物身份；仍可阅读，但不能沿用任何验收或核验结论。"
        )
        return {
            "path": str(path),
            "kind": kind,
            "status": "legacy_missing_evidence",
            "export_verified": False,
            "trial_export": False,
            "identity": None,
            "validation": {"status": "not_validated", "label": "缺少导出证据，无法核验"},
            "does_not_inherit_acceptance": True,
            "limitations": limitations,
        }
    try:
        raw = evidence_path.read_bytes()
        evidence = json.loads(raw.decode("utf-8"))
        if not isinstance(evidence, dict):
            raise ValueError("导出证据不是有效对象。")
    except (OSError, ValueError, UnicodeDecodeError) as exc:
        return {
            "path": str(path),
            "kind": "unknown",
            "status": "export_unreadable",
            "export_verified": False,
            "trial_export": False,
            "identity": None,
            "validation": {"status": "not_validated", "label": "导出证据不可读"},
            "does_not_inherit_acceptance": True,
            "limitations": limitations + [f"export_evidence.json 不可读：{exc}"],
        }
    kind = "gguf" if evidence.get("export_format") == "gguf" else "merged_hf"
    export_format = "gguf" if kind == "gguf" else "hf"
    quantization = evidence.get("quantization") if kind == "gguf" else None
    trial_export = evidence.get("trial_export") is True
    evidence_sha = sha256(raw).hexdigest()
    from src.workbench.sources import content_digest

    identity_payload = {
        "format_version": evidence.get("format_version"),
        "export_format": kind,
        "quantization": quantization,
        **{key: evidence.get(key) for key in (*_LINEAGE, "base_model_path", "adapter_dir")},
        "source_identity": evidence.get("source_identity"),
        "output_files": evidence.get("output_files"),
        "conversion": evidence.get("conversion") if kind == "gguf" else None,
    }
    identity = {
        "kind": kind,
        "quantization": quantization,
        "run_id": evidence.get("run_id"),
        "session_id": evidence.get("session_id"),
        "dataset_version": evidence.get("dataset_version"),
        "config_digest": evidence.get("config_digest"),
        "export_evidence_sha256": evidence_sha,
        "artifact_digest": content_digest(identity_payload),
    }
    if kind == "gguf":
        identity["gguf_sha256"] = (
            (evidence.get("output_files") or {}).get(f"model-{quantization}.gguf", {}).get("sha256")
        )
    lineage_matches = all(evidence.get(key) == run.get(key) for key in _LINEAGE)
    if not lineage_matches:
        limitations.append("导出证据属于另一次训练或数据版本，不能归到当前选中的版本。")
    export_verified = False
    if lineage_matches:
        if evidence.get("format_version") != 1:
            limitations.append("旧版导出证据格式；结构与内容按当前规则核验。")
        from src.workbench.model_export import plan_model_export

        plan = plan_model_export(
            run,
            path,
            export_format=export_format,
            quantization=quantization or "q4_k_m",
            trial_export=trial_export,
            _verify_content=True,
        )
        if plan.get("status") == "already_exported":
            export_verified = True
        else:
            reason = "；".join(plan.get("reasons") or [])
            limitations.append(
                f"导出证据尚未通过当前内容核验（{plan.get('status')}）：{reason or '来源或文件摘要不匹配'}。"
            )
            if kind == "gguf" and evidence.get("tokenizer_directory") is None:
                limitations.append(
                    "旧 GGUF 导出没有携带 hf_tokenizer，无法进行同题开发核验；需要重新导出。"
                )
            elif kind == "gguf" and evidence.get("tokenizer_directory") != "hf_tokenizer":
                limitations.append("GGUF 导出证据的 tokenizer 目录无效，不能用于同题核验。")
    if kind == "gguf" and evidence.get("tokenizer_directory") is None:
        limitations.append(
            "旧 GGUF 导出缺少 hf_tokenizer 目录，不能继承开发/验收结论，也不能做同题核验。"
        )
    if not lineage_matches:
        artifact_status = "export_mismatch"
    elif export_verified:
        artifact_status = "export_verified"
    else:
        artifact_status = "export_unverified"
    validation: dict[str, Any] = {
        "status": "not_validated",
        "label": "尚未对该导出产物做同题核验",
        "scope": _CHECK_SCOPE,
        "does_not_inherit_acceptance": True,
    }
    checkable = export_verified and not (
        kind == "gguf" and evidence.get("tokenizer_directory") != "hf_tokenizer"
    )
    applicable: list[dict] = []
    mismatched = 0
    if checkable and identity is not None:
        for check in checks:
            check_run = check.get("run") or {}
            check_artifact = check.get("artifact") or {}
            if any(check_run.get(key) != run.get(key) for key in _LINEAGE):
                continue
            if (
                check_artifact.get("kind") == kind
                and check_artifact.get("quantization") == quantization
                and check_artifact.get("artifact_digest") == identity["artifact_digest"]
                and check_artifact.get("export_evidence_sha256") == evidence_sha
            ):
                try:
                    verify_artifact_check(check)
                    binding = check.get("report_binding")
                    if binding is not None:
                        from src.workbench.artifact_recheck import verify_recheck_report

                        report = next(
                            (
                                item
                                for item in (reports or [])
                                if _value(item, "evaluation_id") == binding["evaluation_id"]
                            ),
                            None,
                        )
                        if (
                            report is None
                            or content_digest(asdict(report)) != binding["report_digest"]
                        ):
                            raise ValueError("核验报告已缺失或变化。")
                        classified = verify_recheck_report(report, run, identity)
                        if (
                            classified["mismatched_identity"]
                            or classified["outcome"] != check["outcome"]
                            or classified["cases"] != check.get("cases")
                            or classified["groups"] != check.get("groups")
                        ):
                            raise ValueError("核验报告与回执不一致。")
                    elif check["outcome"] in {"match", "divergence", "truncated"}:
                        raise ValueError("旧核验回执未绑定开发报告，不能证实实际运行结果。")
                    applicable.append(check)
                except (ValueError, OSError, TypeError, KeyError):
                    limitations.append("有核验回执缺少可复核的同题报告或证据已变化，未采用。")
            else:
                mismatched += 1
    elif checks and identity is not None:
        mismatched = sum(
            1
            for check in checks
            if all((check.get("run") or {}).get(key) == run.get(key) for key in _LINEAGE)
            and (check.get("artifact") or {}).get("artifact_digest") != identity["artifact_digest"]
        )
    if mismatched:
        limitations.append(f"有 {mismatched} 条核验回执绑定的是不同导出产物，已拒绝沿用。")
    if applicable:
        latest = applicable[0]
        outcome = latest["outcome"]
        validation = {
            "status": "validated" if outcome == "match" else outcome,
            "label": _CHECK_OUTCOME_LABELS[outcome],
            "scope": _CHECK_SCOPE,
            "receipt_id": latest["receipt_id"],
            "outcome": outcome,
            "cases": latest.get("cases"),
            "groups": latest.get("groups"),
            "does_not_inherit_acceptance": True,
            "limitations": list(latest.get("limitations") or []),
        }
        limitations.extend(validation["limitations"])
    elif export_verified:
        limitations.append("导出产物本身已核验，但还没有绑定该精确产物的同题开发核验回执。")
    return {
        "path": str(path),
        "kind": kind,
        "export_format": export_format,
        "quantization": quantization,
        "status": artifact_status,
        "trial_export": trial_export,
        "export_verified": export_verified,
        "identity": identity,
        "check_capable": checkable,
        "validation": validation,
        "available_checks": len(applicable),
        "does_not_inherit_acceptance": True,
        "limitations": limitations,
    }


def _method_summary(run: dict) -> dict:
    def optional_mapping(value: Any) -> dict:
        return value if isinstance(value, dict) else {}

    config = optional_mapping(run.get("config"))
    model = optional_mapping(config.get("model"))
    lora = optional_mapping(config.get("lora"))
    data = optional_mapping(config.get("data"))
    preflight = optional_mapping(run.get("preflight"))
    rank = lora.get("r", lora.get("rank"))
    base = model.get("name") or run.get("model_path")
    protocol = data.get("sft_protocol") or preflight.get("sft_protocol")
    if rank:
        label = f"SFT + LoRA（r={rank}）"
    elif run.get("output_dir"):
        label = "SFT / LoRA 微调"
    else:
        label = "未记录训练方法"
    return {"label": label, "base_model": base, "lora_rank": rank, "sft_protocol": protocol}


def _next_check(
    development: dict,
    acceptance: dict,
    artifact: dict,
) -> str:
    dev_status = development.get("status")
    if dev_status in {"not_recorded", "pending"}:
        return "先在固定开发集上完成同题对照，并记录采用/继续/停止决定。"
    if dev_status in {"stale", "unverifiable"}:
        return (
            "开发决定绑定的报告或模型内容与当前证据不一致，先重新核对当前版本并完成开发对照决定。"
        )
    if development.get("decision") != "adopt":
        return "开发决定不是采用；按记录继续改进、停止或补充证据，不进入最终交付。"
    accept_status = acceptance.get("status")
    if accept_status == "passed" and acceptance.get("identity_current") is not True:
        return "验收记录当前无法与模型文件复核；恢复文件或对当前模型重新执行独立验收。"
    if accept_status != "passed":
        if accept_status in {"prepared", "running", "pending_review"}:
            return "最终验收尚未完成；按已冻结条款执行并形成独立结论。"
        if accept_status == "stale":
            return "验收记录与当前模型不一致；对当前模型重新冻结并执行最终验收。"
        return "在固定独立测试集上按冻结业务标准执行最终验收。"
    if artifact.get("status") == "not_exported":
        return "合并导出所选版本；导出产物需要单独核验，不能直接继承模型验收结论。"
    if not artifact.get("export_verified"):
        return "重新按工作台导出或核验导出证据；旧导出或内容不符不能沿用任何结论。"
    validation = artifact.get("validation") or {}
    status = validation.get("status")
    if status == "validated":
        return "核对限制与导出证据后由人工决定是否交付；本摘要不执行部署、别名或注册表变更。"
    if status in {
        "divergence",
        "truncated",
        "incomplete",
        "runtime_unavailable",
        "incompatible_protocol",
    }:
        return "导出产物的同题开发核验尚未一致或未完整；查看回执限制并修复后重新核验。"
    return "对该精确导出产物单独运行同题开发核验；模型验收不能证明不同导出文件的效果。"


def build_handoff_summary(
    run: dict,
    *,
    session_goal: str | None,
    iterations: list[dict],
    reports: list[Any],
    acceptances: list[dict],
    checks: list[dict],
    unreadable_checks: int = 0,
    artifact_dir: str | Path | None = None,
    read_errors: list[str] | None = None,
    development_decisions: list[dict] | None = None,
) -> dict:
    """Build a compact portable summary; final test content never enters this function output."""
    current_identity = None
    adapter_path = run.get("output_dir")
    base_path = run.get("model_path")
    try:
        if adapter_path:
            current_identity = {
                "base": _current_model_identity(Path(str(base_path))),
                "adapter": _current_model_identity(Path(str(adapter_path))),
            }
    except (OSError, ValueError, TypeError):
        current_identity = None
    development = _development_fact(
        run, iterations, reports, current_identity, development_decisions
    )
    acceptance = _acceptance_fact(run, acceptances, current_identity)
    artifact = _artifact_fact(run, artifact_dir, checks, unreadable_checks, reports)
    limitations: list[str] = []
    seen: set[str] = set()
    for item in [
        *(read_errors or []),
        *development.get("limitations", []),
        *acceptance.get("limitations", []),
        *artifact.get("limitations", []),
    ]:
        if item and item not in seen:
            seen.add(item)
            limitations.append(item)
    if artifact.get("trial_export"):
        limitations.append("当前导出标记为试用导出，尚未替换最终验收结论。")
    task = {"session_id": run.get("session_id"), "goal": session_goal}
    summary = {
        "format_version": 1,
        "summary_kind": "delivery_handoff",
        "run_id": run.get("run_id"),
        "session_id": run.get("session_id"),
        "task": task,
        "dataset_version": run.get("dataset_version"),
        "method": _method_summary(run),
        "development_decision": development,
        "acceptance": acceptance,
        "artifact": artifact,
        "counts": {
            "development_cases": (development.get("evaluation") or {}).get("cases"),
            "development_groups": (development.get("evaluation") or {}).get("groups"),
            "acceptance_cases": acceptance.get("cases"),
            "acceptance_groups": acceptance.get("groups"),
            "artifact_check_cases": (artifact.get("validation") or {}).get("cases"),
            "artifact_check_groups": (artifact.get("validation") or {}).get("groups"),
        },
        "limitations": limitations,
        "next_check": _next_check(development, acceptance, artifact),
        "portable": True,
        "excludes_final_test_content": True,
    }
    return summary


class DeliveryHandoffService:
    """Read-only assembly of a selected version's verified handoff facts."""

    def __init__(
        self,
        project_root: str | Path,
        *,
        evaluation_root: str | Path | None = None,
        check_root: str | Path | None = None,
    ):
        self.project_root = Path(project_root).resolve()
        self.workbench = self.project_root / "outputs/workbench"
        self.evaluation_root = (
            Path(evaluation_root) if evaluation_root else self.workbench / "evaluations"
        )
        self.check_root = Path(check_root) if check_root else self.workbench / "handoff-checks"

    def summarize(self, run: dict, *, artifact_dir: str | Path | None = None) -> dict:
        from src.workbench.intake_service import IntakeService
        from src.workbench.iterations import IterationService
        from src.workbench.task_next_action import load_task_records

        session_goal = None
        read_errors: list[str] = []
        try:
            session = IntakeService(self.workbench / "intake", read_only=True).load(
                str(run.get("session_id") or "")
            )
            session_goal = session.goal
        except (OSError, ValueError, KeyError, TypeError):
            read_errors.append("任务说明当前不可读，仅按训练记录显示。")
        records = load_task_records(self.project_root, read_only=True)
        for name in records.store_errors:
            read_errors.append(f"工作台 {name} 记录当前不可读，相关事实未纳入摘要。")
        if records.unreadable_runs:
            read_errors.append(f"有 {records.unreadable_runs} 条训练记录损坏，未纳入摘要。")
        if records.report_errors:
            read_errors.append(f"有 {records.report_errors} 条评测报告损坏，未纳入摘要。")
        if records.unreadable_iterations:
            read_errors.append(f"有 {records.unreadable_iterations} 条轮次记录损坏，未纳入摘要。")
        if records.unreadable_acceptances:
            read_errors.append(f"有 {records.unreadable_acceptances} 条验收记录损坏，未纳入摘要。")
        checks, unreadable_checks = ArtifactCheckService(
            self.check_root, read_only=True
        ).list_tolerant(run.get("run_id"))
        direct_decisions: list[dict] = []
        try:
            direct_decisions, unreadable_direct = IterationService(
                self.workbench / "iterations",
                self.workbench / "training",
                self.evaluation_root,
                read_only=True,
            ).list_development_decisions_tolerant(run.get("session_id"))
            if unreadable_direct:
                read_errors.append(f"有 {unreadable_direct} 条直接开发决定无法读取，未纳入摘要。")
        except (OSError, ValueError, KeyError, TypeError):
            read_errors.append("直接开发决定当前不可读。")
        reports = list(records.reports)
        if self.evaluation_root != self.workbench / "evaluations":
            from src.workbench.business_evaluation import BusinessEvaluationService

            # Only load this receipt's referenced report from the explicit alternative store.
            receipt_reports = BusinessEvaluationService(self.evaluation_root, read_only=True)
            for check in checks:
                evaluation_id = (check.get("report_binding") or {}).get("evaluation_id")
                if evaluation_id:
                    try:
                        report = receipt_reports.get_report(evaluation_id)
                        reports = [item for item in reports if item.evaluation_id != evaluation_id]
                        reports.append(report)
                    except (OSError, ValueError, TypeError, KeyError):
                        read_errors.append("指定核验报告库中的报告无法复核。")
        return build_handoff_summary(
            run,
            session_goal=session_goal,
            iterations=list(records.iterations),
            reports=reports,
            acceptances=list(records.acceptances),
            checks=checks,
            unreadable_checks=unreadable_checks,
            artifact_dir=artifact_dir,
            read_errors=read_errors,
            development_decisions=direct_decisions,
        )


def _counts_text(cases: Any, groups: Any) -> str:
    case_text = f"{cases} 题" if isinstance(cases, int) else "题数未知"
    group_text = f"{groups} 个独立分组" if isinstance(groups, int) else "分组数未知"
    return f"{case_text}、{group_text}"


def handoff_lines(summary: dict) -> list[str]:
    """Compact human-readable lines with development, acceptance and artifact kept distinct."""
    task = summary.get("task") or {}
    method = summary.get("method") or {}
    development = summary.get("development_decision") or {}
    acceptance = summary.get("acceptance") or {}
    artifact = summary.get("artifact") or {}
    eval_counts = development.get("evaluation") or {}
    validation = artifact.get("validation") or {}
    lines = [
        f"任务：{task.get('goal') or '未记录'} · 数据版本：{summary.get('dataset_version') or '未知'}",
        f"方法：{method.get('label') or '未记录'}，底座 {method.get('base_model') or '未知'}",
        "开发决定（只针对测试版本）："
        + str(development.get("label") or "未记录")
        + (
            f" · {_counts_text(eval_counts.get('cases'), eval_counts.get('groups'))}"
            if development.get("evaluation")
            else ""
        ),
        "独立验收（只针对测试时的模型，不认证合并/量化导出文件）："
        + str(acceptance.get("label") or "未记录")
        + (
            f" · {_counts_text(acceptance.get('cases'), acceptance.get('groups'))}"
            if acceptance.get("cases") is not None
            else ""
        ),
    ]
    if artifact.get("status") == "not_exported":
        artifact_line = "导出产物验证：尚未导出。"
    elif (
        not artifact.get("export_evidence_sha256")
        and artifact.get("status") == "legacy_missing_evidence"
    ):
        artifact_line = (
            "导出产物验证：旧导出缺少 export_evidence.json，可阅读但不能核验或沿用结论。"
        )
    else:
        kind = artifact.get("kind") or "未知"
        quant = f" · {artifact.get('quantization')}" if artifact.get("quantization") else ""
        verify = (
            "导出证据与文件已核验" if artifact.get("export_verified") else "导出证据/文件未通过核验"
        )
        artifact_line = (
            f"导出产物验证（{kind}{quant}）：{verify} · {validation.get('label') or '未核验'}"
            + (
                f" · {_counts_text(validation.get('cases'), validation.get('groups'))}"
                if validation.get("cases") is not None
                else ""
            )
        )
    lines.append(artifact_line)
    if artifact.get("trial_export"):
        lines.append("导出标记：这是试用导出（尚未替换最终验收）。")
    lines.append(
        "已知限制："
        + (
            "；".join(summary.get("limitations") or [])
            if summary.get("limitations")
            else "无额外记录"
        )
    )
    lines.append("下一步检查：" + str(summary.get("next_check") or ""))
    lines.append("可携带摘要不包含最终测试题内容或逐题输出；摘要只读，不改变注册表别名或部署。")
    return lines
