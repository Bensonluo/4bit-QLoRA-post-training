"""D2: recheck one exact exported artifact on the fixed development cases.

The check reuses the existing local GGUF evaluation path and development comparison.
It never installs tools, downloads weights or starts an external service, and its
receipt is development evidence only; it cannot inherit final approval.
"""

from __future__ import annotations

import hashlib
import json
import os
from collections import Counter
from pathlib import Path
from typing import Any

from src.workbench.artifact_checks import ArtifactCheckService
from src.workbench.business_evaluation import (
    TOKEN_GENERATION,
    BusinessEvaluationService,
    EvaluationModel,
    EvaluationProtocol,
    verify_evaluation_report,
)
from src.workbench.delivery_handoff import (
    DeliveryHandoffService,
    _artifact_fact,
    _group_count,
)
from src.workbench.intake_models import IntakeSession

SOURCE_LABEL = "本轮微调"
ARTIFACT_LABEL = "导出 GGUF"
BACKEND_LABEL = "基座"
_SCOPE_NOTE = (
    "仅为精确导出产物在固定开发集的同题开发核验，不含最终测试；"
    "不继承独立验收结论，也不构成部署许可。"
)
_ISSUE_LABELS = {
    "unavailable_tools": "本地工具不可用",
    "changed_files": "产物或来源文件已变化",
    "timeout": "同题核验超时",
    "partial_outputs": "运行器输出不完整",
    "incompatible_protocol": "核验协议不兼容",
    "mismatched_identity": "产物或运行器身份不匹配",
    "missing_export_evidence": "缺少可绑定的导出证据",
    "unsupported_format": "当前只支持 GGUF 同题核验",
    "dev_cases_unavailable": "固定开发题当前不可用",
    "execution_failure": "同题核验执行失败",
    "reference_incomplete": "参照模型未完整生成",
    "truncation": "导出产物包含长度截断",
    "divergence": "导出产物输出与参照模型不一致",
}


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _issue(kind: str, message: str) -> dict[str, str]:
    return {"kind": kind, "label": _ISSUE_LABELS.get(kind, kind), "message": message}


def _inspect_runtime(runtime_path: str | Path | None) -> dict[str, Any]:
    from src.utils import gguf_runtime_tools

    result: dict[str, Any] = {
        "provided": bool(runtime_path and str(runtime_path).strip()),
        "path": None,
        "ready": False,
        "sha256": None,
        "protocol": gguf_runtime_tools.PROTOCOL,
        "revision": gguf_runtime_tools.REVISION,
        "issues": [],
    }
    if not result["provided"]:
        result["issues"].append(
            _issue("unavailable_tools", "尚未填写本地 GGUF 评测运行器；不会自动安装或下载工具。")
        )
        return result
    supplied = Path(str(runtime_path)).expanduser()
    result["path"] = str(supplied)
    if supplied.is_symlink():
        result["issues"].append(_issue("unavailable_tools", "评测运行器不能是符号链接。"))
        return result
    try:
        binary = supplied.resolve(strict=True)
        executable = binary.is_file() and os.access(binary, os.X_OK)
    except OSError:
        result["issues"].append(_issue("unavailable_tools", f"找不到评测运行器：{supplied}"))
        return result
    if not executable:
        result["issues"].append(
            _issue("unavailable_tools", f"评测运行器不是可执行文件：{supplied}")
        )
        return result
    sidecar = binary.with_name(binary.name + ".json")
    if sidecar.is_symlink() or not sidecar.is_file():
        result["issues"].append(
            _issue("unavailable_tools", "评测运行器缺少准备证据（.json）；请先完成本地工具准备。")
        )
        return result
    try:
        manifest = json.loads(sidecar.read_text(encoding="utf-8"))
    except (OSError, ValueError, UnicodeDecodeError) as exc:
        result["issues"].append(_issue("unavailable_tools", f"评测运行器准备证据不可读：{exc}"))
        return result
    if not isinstance(manifest, dict):
        result["issues"].append(_issue("unavailable_tools", "评测运行器准备证据不是有效对象。"))
        return result
    result["sha256"] = _sha256_file(binary)
    if (
        manifest.get("protocol") != gguf_runtime_tools.PROTOCOL
        or manifest.get("revision") != gguf_runtime_tools.REVISION
        or manifest.get("format_version") != 1
        or manifest.get("linkage") != "static_llama_cpp_cpu"
    ):
        result["issues"].append(
            _issue(
                "incompatible_protocol",
                "评测运行器的协议或固定版本与当前核验协议不兼容；请使用匹配的已准备工具。",
            )
        )
        return result
    if manifest.get("sha256") != result["sha256"]:
        result["issues"].append(
            _issue("changed_files", "评测运行器二进制与准备证据摘要不一致，文件已变化。")
        )
        return result
    try:
        identity = gguf_runtime_tools.evaluation_runtime_identity(binary)
    except (OSError, ValueError, TypeError) as exc:
        text = str(exc)
        if "协议" in text or "版本" in text:
            kind = "incompatible_protocol"
        elif "不匹配" in text:
            kind = "changed_files"
        else:
            kind = "unavailable_tools"
        result["issues"].append(_issue(kind, f"评测运行器当前不可用：{text}"))
        return result
    if not isinstance(identity, dict) or identity.get("protocol") != gguf_runtime_tools.PROTOCOL:
        result["issues"].append(
            _issue("incompatible_protocol", "评测运行器返回了不兼容的协议身份。")
        )
        return result
    result.update(ready=True, sha256=identity.get("sha256") or result["sha256"])
    return result


def _session_issues(run: dict, session: Any | None) -> list[dict[str, str]]:
    if session is None:
        return [_issue("dev_cases_unavailable", "无法读取训练来源对应的任务及固定开发题。")]
    issues: list[dict[str, str]] = []
    if getattr(session, "session_id", None) != run.get("session_id"):
        issues.append(
            _issue(
                "dev_cases_unavailable", "当前任务与所选训练版本不是同一任务，无法使用固定开发题。"
            )
        )
    dataset = getattr(session, "dataset", None)
    version = getattr(dataset, "version", None)
    if dataset is None or version != run.get("dataset_version"):
        issues.append(
            _issue(
                "dev_cases_unavailable", "当前任务数据版本与该训练版本不一致，不能直接沿用开发题。"
            )
        )
        return issues
    try:
        from src.workbench.materialize import dataset_is_current

        if not dataset_is_current(session):
            issues.append(
                _issue(
                    "dev_cases_unavailable", "当前全量资料已变化，固定开发题需要重新确认后再核验。"
                )
            )
    except (ValueError, TypeError, OSError) as exc:
        issues.append(_issue("dev_cases_unavailable", f"当前固定开发题无法核验：{exc}"))
    if not issues:
        try:
            from src.workbench.evaluation_suites import evaluation_cases, verify_training_membership

            reference = dataset.evaluation_suite
            if not reference:
                raise ValueError("尚未绑定固定开发题套件。")
            verify_training_membership(reference, session)
            evaluation_cases(session, "validation")
        except (OSError, ValueError, TypeError, KeyError):
            # Do not include held-out case IDs, prompts or answers from suite validation errors.
            issues.append(_issue("dev_cases_unavailable", "训练来源未绑定可核验的固定开发题套件。"))
    return issues


def inspect_readiness(
    run: dict,
    artifact_dir: str | Path | None,
    *,
    runtime_path: str | Path | None = None,
    session: Any | None = None,
) -> dict[str, Any]:
    """Inspect the exact artifact and local runtime without generating or writing."""
    artifact = _artifact_fact(run, artifact_dir, [], 0)
    issues: list[dict[str, str]] = []
    status = artifact.get("status")
    kind = artifact.get("kind")
    if status in {"not_exported", "legacy_missing_evidence", "export_unreadable"}:
        issues.append(
            _issue(
                "missing_export_evidence",
                "尚未选择可绑定身份的完整导出；旧目录或缺少 export_evidence.json 时不能核验。",
            )
        )
    elif status == "export_mismatch":
        issues.append(
            _issue("mismatched_identity", "导出证据属于另一次训练或数据版本，与当前训练不一致。")
        )
    elif status == "export_unverified":
        joined = " ".join(artifact.get("limitations") or [])
        if "hf_tokenizer" in joined or "tokenizer" in joined:
            issues.append(
                _issue(
                    "incompatible_protocol",
                    "旧 GGUF 导出缺少有效 hf_tokenizer，不能进行当前协议的同题核验；请重新导出。",
                )
            )
        else:
            issues.append(
                _issue(
                    "changed_files", "导出证据、产物或训练来源内容已变化，当前无法绑定精确产物。"
                )
            )
    elif kind != "gguf":
        issues.append(
            _issue(
                "unsupported_format",
                "当前离线同题核验只支持 GGUF 导出产物，HF 合并文件不在此路径。",
            )
        )
    elif artifact.get("export_verified") and not artifact.get("check_capable", False):
        issues.append(
            _issue(
                "incompatible_protocol",
                "该 GGUF 导出缺少 hf_tokenizer 或协议不完整，不能进行同题核验；请重新导出。",
            )
        )
    issues.extend(_session_issues(run, session))
    runtime = _inspect_runtime(runtime_path)
    issues.extend(runtime["issues"])
    ready = (
        status == "export_verified"
        and kind == "gguf"
        and bool(artifact.get("check_capable", False))
        and runtime["ready"]
        and not any(issue["kind"] != "timeout" for issue in issues)
    )
    limitations = [
        line for line in artifact.get("limitations") or [] if "还没有绑定该精确产物" not in line
    ]
    blocking = list(dict.fromkeys(issue["kind"] for issue in issues))
    return {
        "status": "ready" if ready else "blocked",
        "ready": ready,
        "artifact": {
            "path": artifact.get("path"),
            "kind": kind,
            "quantization": artifact.get("quantization"),
            "status": status,
            "export_verified": artifact.get("export_verified"),
            "check_capable": artifact.get("check_capable", False),
            "trial_export": artifact.get("trial_export"),
            "identity": artifact.get("identity"),
            "limitations": limitations,
        },
        "runtime": runtime,
        "issues": issues,
        "blocking": blocking,
        "limitations": limitations,
        "does_not_inherit_acceptance": True,
    }


def _classify_generation_errors(texts: list[str]) -> tuple[list[dict[str, str]], bool]:
    issues: list[dict[str, str]] = []
    mismatch = False
    timeout = False
    partial = False
    protocol = False
    execution = False
    for text in texts:
        if not text:
            continue
        if "发生变化" in text or "身份不一致" in text or "身份无法核验" in text:
            mismatch = True
        elif "超时" in text:
            timeout = True
        elif (
            "提前退出" in text
            or "未获得完整" in text
            or "超长或不完整" in text
            or "无法接收完整" in text
        ):
            partial = True
        elif "上下文" in text or "协议" in text:
            protocol = True
        elif "运行器已关闭" in text or any(
            token in text for token in ("Error:", "Exception:", "失败", "无效", "缺少", "拒绝")
        ):
            execution = True
    if mismatch:
        issues.append(
            _issue(
                "mismatched_identity", "核验期间产物、来源或运行器发生变化，本次结果未作为回执。"
            )
        )
    if timeout:
        issues.append(
            _issue(
                "timeout",
                "同题核验超时：运行器未在限制时间内完成，进程已释放，未把部分输出当作答案。",
            )
        )
    if partial:
        issues.append(
            _issue(
                "partial_outputs",
                "运行器输出不完整：进程提前退出或返回不完整记录，未作为完整答案。",
            )
        )
    if protocol:
        issues.append(_issue("incompatible_protocol", "当前上下文或运行协议与所选评测配置不兼容。"))
    if execution:
        issues.append(_issue("execution_failure", "同题核验中有生成失败，未形成完整答案。"))
    return issues, mismatch


def _classify_report(report: Any) -> dict[str, Any]:
    models = {item.get("label"): item for item in report.models if isinstance(item, dict)}
    artifact_model = models.get(ARTIFACT_LABEL)
    source_model = models.get(SOURCE_LABEL)
    cases = report.dataset.get("row_count")
    issues: list[dict[str, str]] = []
    rows = sorted(
        (artifact_model or {}).get("rows") or [],
        key=lambda row: row.get("index", 0) if isinstance(row, dict) else 0,
    )
    groups = _group_count(rows)
    if artifact_model is None or not rows:
        issues.append(_issue("execution_failure", "核验报告缺少导出产物的逐题记录。"))
        return {
            "outcome": "incomplete",
            "mismatched_identity": False,
            "cases": cases,
            "groups": groups,
            "issues": issues,
            "limitations": [issues[-1]["message"], _SCOPE_NOTE],
        }
    error_texts = [str(item) for item in (artifact_model.get("errors") or [])]
    error_texts.extend(
        str(row.get("error") or "")
        for row in rows
        if isinstance(row, dict) and row.get("status") == "failed"
    )
    generation_issues, mismatch = _classify_generation_errors(error_texts)
    issues.extend(generation_issues)
    if mismatch:
        return {
            "outcome": None,
            "mismatched_identity": True,
            "cases": cases,
            "groups": groups,
            "issues": issues,
            "limitations": [item["message"] for item in issues] + [_SCOPE_NOTE],
        }
    if report.status not in {"completed", "completed_with_failures", "needs_business_review"}:
        issues.append(_issue("execution_failure", "核验报告未完整完成或运行器释放失败。"))
    if not generation_issues and any(
        row.get("status") == "failed" or row.get("output") is None for row in rows
    ):
        issues.append(_issue("execution_failure", "导出产物未完整返回逐题输出。"))
    if source_model is None:
        issues.append(_issue("reference_incomplete", "核验报告缺少参照的本轮 HF 模型记录。"))
        source_rows: dict[int, dict] = {}
    else:
        source_rows = {
            row["index"]: row
            for row in source_model.get("rows") or []
            if isinstance(row, dict) and type(row.get("index")) is int
        }
    if source_model is not None:
        source_errors = [str(item) for item in source_model.get("errors") or []]
        source_errors.extend(
            str(row.get("error") or "")
            for row in source_rows.values()
            if row.get("status") == "failed"
        )
        _, source_mismatch = _classify_generation_errors(source_errors)
        if source_mismatch:
            issues.append(_issue("mismatched_identity", "参照模型在核验期间发生身份变化。"))
            mismatch = True
    truncated_rows = 0
    divergent_rows = 0
    reference_incomplete = False
    for row in rows:
        if not isinstance(row, dict):
            issues.append(_issue("execution_failure", "逐题核验记录格式无效。"))
            continue
        index = row.get("index")
        source = source_rows.get(index) if isinstance(index, int) else None
        if row.get("status") == "truncated" or row.get("truncated"):
            truncated_rows += 1
        if (
            source is None
            or source.get("status") == "failed"
            or source.get("output") is None
            or (source.get("truncated") and not row.get("truncated"))
        ):
            reference_incomplete = True
        elif (row.get("output"), bool(row.get("truncated"))) != (
            source.get("output"),
            bool(source.get("truncated")),
        ):
            divergent_rows += 1
    if reference_incomplete:
        issues.append(
            _issue(
                "reference_incomplete",
                "参照的本轮 HF 模型未完整生成，不能逐题判定导出产物是否一致。",
            )
        )
    incomplete_kinds = {
        "timeout",
        "partial_outputs",
        "incompatible_protocol",
        "execution_failure",
        "reference_incomplete",
        "mismatched_identity",
    }
    if any(issue["kind"] in incomplete_kinds for issue in issues):
        outcome = "incomplete"
    elif truncated_rows:
        outcome = "truncated"
        issues.append(
            _issue(
                "truncation",
                f"导出产物有 {truncated_rows}/{len(rows)} 题达到生成长度上限被截断，保留在分母中。",
            )
        )
    elif divergent_rows:
        outcome = "divergence"
        issues.append(
            _issue(
                "divergence",
                f"导出产物有 {divergent_rows}/{len(rows)} 题输出与参照模型不一致。",
            )
        )
    elif rows:
        outcome = "match"
    else:
        outcome = "incomplete"
        issues.append(_issue("execution_failure", "没有可用的同题核验结果。"))
    return {
        "outcome": outcome,
        "mismatched_identity": mismatch,
        "cases": cases,
        "groups": groups,
        "issues": issues,
        "limitations": [item["message"] for item in issues] + [_SCOPE_NOTE],
    }


def verify_recheck_report(report: Any, run: dict, artifact: dict) -> dict[str, Any]:
    """Bind saved generation evidence to the exact source run and exported GGUF."""
    from src.data.loaders import render_alpaca_prompt
    from src.workbench.evaluation_suites import verify_suite

    verify_evaluation_report(report)
    reference = report.dataset.get("evaluation_suite")
    if (
        report.dataset.get("purpose") != "development_only"
        or report.dataset.get("split") != "validation"
        or report.dataset.get("version") != run.get("dataset_version")
        or report.protocol.get("generation") != TOKEN_GENERATION
        or not isinstance(reference, dict)
        or artifact.get("kind") != "gguf"
    ):
        raise ValueError("同题核验报告不是本训练版本的固定开发题 GGUF 评测。")
    try:
        cases = verify_suite(reference)["cases"]["validation"]
    except (OSError, ValueError, TypeError, KeyError) as exc:
        raise ValueError("同题核验的固定开发题套件无法重新验证。") from exc
    if len(cases) != report.dataset["row_count"]:
        raise ValueError("同题核验题数与固定开发题不一致。")
    expected_ids = [case["case_id"] for case in cases]
    expected_prompts = [render_alpaca_prompt({**case, "output": ""}) for case in cases]
    models = {model["label"]: model for model in report.models}
    source = models.get(SOURCE_LABEL, {})
    exported = models.get(ARTIFACT_LABEL, {})
    identity = exported.get("identity") or {}
    training = identity.get("source_training") or {}
    gguf = identity.get("gguf") or {}
    runtime = identity.get("runtime") or {}
    if (
        any(
            training.get(key) != run.get(key)
            for key in ("run_id", "session_id", "dataset_version", "config_digest")
        )
        or gguf.get("export_evidence_sha256") != artifact.get("export_evidence_sha256")
        or gguf.get("quantization") != artifact.get("quantization")
        or (artifact.get("gguf_sha256") and gguf.get("sha256") != artifact["gguf_sha256"])
        or (artifact.get("runtime_sha256") and runtime.get("sha256") != artifact["runtime_sha256"])
        or source.get("identity") != training.get("identity")
    ):
        raise ValueError("同题核验报告的模型、运行器或导出文件身份与所选产物不一致。")
    rows = sorted(exported.get("rows") or [], key=lambda row: row["index"])
    if (
        [row["source"].get("evaluation_case_id") for row in rows] != expected_ids
        or [row["prompt"] for row in rows] != expected_prompts
        or [row["expected"] for row in rows] != [case["output"] for case in cases]
    ):
        raise ValueError("同题核验报告的提示或标注与固定开发题不一致。")
    return _classify_report(report)


def preferred_runtime(evaluation_root: str | Path) -> str | None:
    """Return the most-used local GGUF runtime in existing evaluations, when known."""
    root = Path(evaluation_root)
    if not root.is_dir():
        return None
    counts: Counter[str] = Counter()
    try:
        reports = BusinessEvaluationService(root, read_only=True).list_reports(purpose=None)
    except (OSError, ValueError, KeyError, TypeError):
        return None
    for report in reports[:200]:
        for model in report.models:
            if not isinstance(model, dict):
                continue
            requested = model.get("requested_model")
            runtime = requested.get("gguf_runtime_path") if isinstance(requested, dict) else None
            if isinstance(runtime, str) and runtime.strip():
                counts[runtime.strip()] += 1
    if not counts:
        return None
    return max(counts.items(), key=lambda item: (item[1], item[0]))[0]


class ArtifactRecheckService:
    """Run or inspect one exact artifact's development recheck; write D1-read receipts."""

    def __init__(
        self,
        project_root: str | Path,
        *,
        intake_root: str | Path | None = None,
        evaluation_root: str | Path | None = None,
        check_root: str | Path | None = None,
        suites_root: str | Path | None = None,
    ):
        self.project_root = Path(project_root).resolve()
        workbench = self.project_root / "outputs/workbench"
        self.intake_root = Path(intake_root) if intake_root else workbench / "intake"
        self.evaluation_root = (
            Path(evaluation_root) if evaluation_root else workbench / "evaluations"
        )
        self.check_root = Path(check_root) if check_root else workbench / "handoff-checks"
        self.suites_root = Path(suites_root) if suites_root else workbench / "evaluation-suites"

    def _resolve_session(self, run: dict, session: IntakeSession | None) -> IntakeSession | None:
        from src.workbench.baseline_export import current_suite
        from src.workbench.intake_service import IntakeService

        if session is None:
            try:
                session = IntakeService(self.intake_root, read_only=True).load(
                    str(run.get("session_id") or "")
                )
            except (OSError, ValueError, KeyError, TypeError):
                return None
        if (
            session.session_id == run.get("session_id")
            and session.dataset
            and session.dataset.version == run.get("dataset_version")
            and not session.dataset.evaluation_suite
        ):
            reference = current_suite(session, self.suites_root)
            if reference is not None:
                # Bind only a verified anchor copy; do not modify the live task.
                session = session.model_copy(deep=True)
                if session.dataset is None:
                    return None
                session.dataset.evaluation_suite = reference
        return session

    def readiness(
        self,
        run: dict,
        *,
        artifact_dir: str | Path | None,
        runtime_path: str | Path | None,
        session: IntakeSession | None = None,
    ) -> dict[str, Any]:
        session = self._resolve_session(run, session)
        return inspect_readiness(run, artifact_dir, runtime_path=runtime_path, session=session)

    def _record(
        self,
        run: dict,
        readiness: dict[str, Any],
        *,
        outcome: str,
        cases: int | None,
        groups: int | None,
        limitations: list[str],
        evaluation_id: str | None = None,
    ) -> dict[str, Any]:
        return ArtifactCheckService(
            self.check_root, read_only=False, evaluation_root=self.evaluation_root
        ).record(
            run,
            {**readiness["artifact"]["identity"], "runtime_sha256": readiness["runtime"]["sha256"]},
            evaluation_id=evaluation_id,
            outcome=outcome,
            cases=cases,
            groups=groups,
            limitations=limitations,
        )

    def _handoff(self, run: dict, artifact_dir: str | Path | None) -> dict[str, Any] | None:
        try:
            return DeliveryHandoffService(
                self.project_root, evaluation_root=self.evaluation_root, check_root=self.check_root
            ).summarize(run, artifact_dir=artifact_dir)
        except (OSError, ValueError, KeyError, TypeError):
            return None

    def recheck(
        self,
        run: dict,
        *,
        artifact_dir: str | Path,
        runtime_path: str | Path,
        protocol: EvaluationProtocol,
        session: IntakeSession | None = None,
        runtime_factory: Any | None = None,
        record_receipt: bool = True,
    ) -> dict[str, Any]:
        session = self._resolve_session(run, session)
        readiness = self.readiness(
            run,
            artifact_dir=artifact_dir,
            runtime_path=runtime_path,
            session=session,
        )
        if session is None or not readiness["ready"]:
            blocking = set(readiness["blocking"])
            if "runtime_unavailable" in blocking or "unavailable_tools" in blocking:
                outcome = "runtime_unavailable"
            elif "incompatible_protocol" in blocking:
                outcome = "incompatible_protocol"
            elif "dev_cases_unavailable" in blocking:
                outcome = "incomplete"
            else:
                outcome = None
            receipt = None
            limitations = [issue["message"] for issue in readiness["issues"]] + [_SCOPE_NOTE]
            if (
                record_receipt
                and outcome is not None
                and readiness["artifact"]["identity"] is not None
                and readiness["artifact"]["export_verified"]
            ):
                receipt = self._record(
                    run,
                    readiness,
                    outcome=outcome,
                    cases=None,
                    groups=None,
                    limitations=list(dict.fromkeys(limitations)),
                )
            return {
                "status": "blocked",
                "ready": False,
                "outcome": outcome,
                "readiness": readiness,
                "receipt": receipt,
                "report_id": None,
                "cases": None,
                "groups": None,
                "issues": readiness["issues"],
                "limitations": list(dict.fromkeys(limitations)),
                "handoff": self._handoff(run, artifact_dir),
                "development_only": True,
                "does_not_inherit_acceptance": True,
            }
        from src.workbench.gguf_evaluation import gguf_evaluation_model

        try:
            gguf_model = gguf_evaluation_model(run, artifact_dir, runtime_path)
        except (ValueError, OSError) as exc:
            text = str(exc)
            kind = (
                "incompatible_protocol"
                if "tokenizer" in text or "协议" in text
                else "mismatched_identity"
            )
            issue = _issue(kind, f"无法绑定精确导出产物：{text}")
            return {
                "status": "blocked",
                "ready": False,
                "outcome": None,
                "readiness": readiness,
                "receipt": None,
                "report_id": None,
                "cases": None,
                "groups": None,
                "issues": [issue],
                "limitations": [issue["message"], _SCOPE_NOTE],
                "handoff": self._handoff(run, artifact_dir),
                "development_only": True,
                "does_not_inherit_acceptance": True,
            }
        models = [
            EvaluationModel(BACKEND_LABEL, run["model_path"]),
            EvaluationModel(SOURCE_LABEL, run["model_path"], adapter_path=run["output_dir"]),
            gguf_model,
        ]
        evaluation = BusinessEvaluationService(self.evaluation_root)
        report = None
        try:
            report = evaluation.compare(session, models, protocol, runtime_factory=runtime_factory)
            report = evaluation.get_report(report.evaluation_id)
        except (ValueError, OSError, RuntimeError) as exc:
            text = str(exc)
            if "超时" in text:
                kind = "timeout"
            elif "协议" in text or "tokenizer" in text:
                kind = "incompatible_protocol"
            elif "变化" in text or "身份" in text:
                kind = "mismatched_identity"
            else:
                kind = "execution_failure"
            issue = _issue(kind, f"同题核验未完成：{text}")
            outcome = None
            receipt = None
            if kind in {"timeout", "incompatible_protocol"} and record_receipt:
                outcome = "incomplete" if kind == "timeout" else "incompatible_protocol"
                receipt = self._record(
                    run,
                    readiness,
                    outcome=outcome,
                    cases=None,
                    groups=None,
                    limitations=[issue["message"], _SCOPE_NOTE],
                )
            return {
                "status": "blocked",
                "ready": True,
                "outcome": outcome,
                "readiness": readiness,
                "receipt": receipt,
                "report_id": report.evaluation_id if report is not None else None,
                "cases": None,
                "groups": None,
                "issues": [issue],
                "limitations": [issue["message"], _SCOPE_NOTE],
                "handoff": self._handoff(run, artifact_dir),
                "development_only": True,
                "does_not_inherit_acceptance": True,
            }
        # The generation can outlive the filesystem identity initially inspected.
        # Re-read the exact artifact, native tool and source before issuing a receipt.
        after = self.readiness(
            run, artifact_dir=artifact_dir, runtime_path=runtime_path, session=session
        )
        try:
            if (
                not after["ready"]
                or after["artifact"]["identity"] != readiness["artifact"]["identity"]
                or after["runtime"]["sha256"] != readiness["runtime"]["sha256"]
            ):
                raise ValueError("核验期间产物、运行器或固定开发题发生变化。")
            classified = verify_recheck_report(
                report,
                run,
                {
                    **readiness["artifact"]["identity"],
                    "runtime_sha256": readiness["runtime"]["sha256"],
                },
            )
        except (ValueError, OSError, TypeError, KeyError) as exc:
            issue = _issue("mismatched_identity", f"核验报告无法绑定当前产物：{exc}")
            classified = {
                "mismatched_identity": True,
                "cases": None,
                "groups": None,
                "issues": [issue],
                "limitations": [issue["message"], _SCOPE_NOTE],
            }
        if classified["mismatched_identity"]:
            return {
                "status": "blocked",
                "ready": True,
                "outcome": None,
                "readiness": readiness,
                "receipt": None,
                "report_id": report.evaluation_id,
                "cases": classified["cases"],
                "groups": classified["groups"],
                "issues": classified["issues"],
                "limitations": classified["limitations"],
                "handoff": self._handoff(run, artifact_dir),
                "development_only": True,
                "does_not_inherit_acceptance": True,
            }
        receipt = None
        if record_receipt:
            receipt = self._record(
                run,
                readiness,
                outcome=classified["outcome"],
                cases=classified["cases"],
                groups=classified["groups"],
                limitations=classified["limitations"],
                evaluation_id=report.evaluation_id,
            )
        return {
            "status": "incomplete" if classified["outcome"] == "incomplete" else "completed",
            "ready": True,
            "outcome": classified["outcome"],
            "readiness": readiness,
            "receipt": receipt,
            "report_id": report.evaluation_id,
            "cases": classified["cases"],
            "groups": classified["groups"],
            "issues": classified["issues"],
            "limitations": classified["limitations"],
            "handoff": self._handoff(run, artifact_dir),
            "development_only": True,
            "does_not_inherit_acceptance": True,
        }


def readiness_lines(readiness: dict[str, Any]) -> list[str]:
    """Compact human-readable runtime readiness lines."""
    artifact = readiness.get("artifact") or {}
    runtime = readiness.get("runtime") or {}
    lines = [
        "精确产物："
        + f"{artifact.get('kind') or '未选择'}"
        + (f" · {artifact.get('quantization')}" if artifact.get("quantization") else "")
        + f" · 导出证据{'已核验' if artifact.get('export_verified') else '未通过'}",
        "本地运行器："
        + (str(runtime.get("path")) if runtime.get("path") else "未填写")
        + f" · {'就绪' if runtime.get('ready') else '未就绪'}",
    ]
    for issue in readiness.get("issues") or []:
        lines.append(f"阻断（{issue.get('label')}）：{issue.get('message')}")
    if readiness.get("ready"):
        lines.append("结论：可以运行同题开发核验；不会自动安装工具、下载权重或调用外部服务。")
    else:
        lines.append("结论：尚不能运行同题开发核验；按上面的具体原因处理后重试。")
    return lines


def recheck_lines(result: dict[str, Any]) -> list[str]:
    """Compact human-readable lines for a recheck result."""
    labels = {
        "match": "一致",
        "divergence": "分歧",
        "truncated": "含截断",
        "incomplete": "未完整执行",
        "runtime_unavailable": "运行器不可用",
        "incompatible_protocol": "协议不兼容",
    }
    outcome = result.get("outcome")
    lines = [
        "同题开发核验结果："
        + (labels.get(str(outcome), str(outcome or "未执行")) if outcome else "未执行"),
        "状态："
        + {
            "completed": "核验执行结束",
            "incomplete": "核验未完整执行",
            "blocked": "已阻断",
        }.get(str(result.get("status") or ""), "未知"),
    ]
    if result.get("report_id"):
        lines.append(f"对照报告：{result['report_id']}")
    if result.get("cases") is not None:
        groups = result.get("groups")
        lines.append(
            f"固定开发题：{result.get('cases')} 题"
            + (f"，{groups} 个独立分组" if isinstance(groups, int) else "，分组数未知")
        )
    if result.get("receipt"):
        lines.append(f"开发核验回执：{result['receipt']['receipt_id']}")
    for issue in result.get("issues") or []:
        lines.append(f"问题（{issue.get('label')}）：{issue.get('message')}")
    if result.get("development_only"):
        lines.append("范围：仅固定开发集同题开发证据，不继承最终验收，也不代表可部署。")
    return lines
