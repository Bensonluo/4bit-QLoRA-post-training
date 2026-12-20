"""Review and apply approved task correction proposals as a new data revision.

Applying a pending proposal is an explicit, reviewable action. It appends one raw
record to the supported single-table source, runs the normal full validation,
confirmation and materialization workflow, and preserves every earlier dataset
version, parent run, and frozen development/test suite. Repeated clicks and stale
tabs return or refuse without creating a second correction.
"""

from __future__ import annotations

import csv
import hashlib
import io
import json
import os
import re
import tempfile
from contextlib import suppress
from pathlib import Path
from typing import Any

from src.workbench.correction_proposals import (
    ProposalService,
    TaskContext,
    _object_fields,
    build_proposal,
    load_task_context,
    verify_loaded_model_for_run,
)
from src.workbench.evaluation_suites import (
    EvalSuiteService,
    assert_compatible,
    verify_suite,
    verify_training_membership,
)
from src.workbench.full_data import validate_full_source
from src.workbench.intake_models import BusinessExample, IntakeSession
from src.workbench.intake_service import IntakeService
from src.workbench.materialize import dataset_is_current, materialize_dataset
from src.workbench.readonly import require_writable
from src.workbench.sources import content_digest, read_source
from src.workbench.training_runs import TrainingRunService

APPLICATION_ID_PATTERN = re.compile(r"cp-[0-9a-f]{32}")
_SUPPORTED_SOURCE_FORMATS = ("csv", "jsonl")


def _now() -> str:
    from datetime import datetime, timezone

    return datetime.now(timezone.utc).isoformat()


def applications_root(project_root: str | Path) -> Path:
    return Path(project_root) / "outputs" / "workbench" / "corrections" / "applications"


def _proposal_session_id(proposal: dict[str, Any]) -> str:
    lineage = proposal.get("lineage")
    task = lineage.get("task") if isinstance(lineage, dict) else None
    session_id = task.get("session_id") if isinstance(task, dict) else None
    if not isinstance(session_id, str) or not re.fullmatch(r"[0-9a-f]{32}", session_id):
        raise ValueError("纠正提案缺少可核验的任务身份，不能应用。")
    return session_id


def _source_file(intake: IntakeService, session: IntakeSession) -> tuple[Any, bytes]:
    report = session.full_data
    source = report.source if report is not None else None
    if source is None:
        raise ValueError("缺少已确认的全量原始来源，不能还原纠正记录。")
    path = intake.root / session.session_id / "full" / f"{source.digest}.{source.format}"
    if not path.is_file():
        raise ValueError("找不到已保存的全量原始来源文件，请补充原始来源资料。")
    original = path.read_bytes()
    if hashlib.sha256(original).hexdigest() != source.digest:
        raise ValueError("已保存的全量原始来源文件内容异常，请补充原始来源资料。")
    return source, original


def _new_row_values(source: Any, raw_values: dict[str, Any]) -> list[Any]:
    return [raw_values.get(column) for column in source.columns]


def _append_row_bytes(source: Any, original: bytes, raw_values: dict[str, Any]) -> bytes:
    """Append one raw row without rewriting any earlier source bytes or row ids."""
    if source.format not in _SUPPORTED_SOURCE_FORMATS:
        raise ValueError("当前原始来源格式无法安全追加单条记录；请补充原始来源资料。")
    codec = source.encoding or "utf-8"
    try:
        text = original.decode(codec)
    except (LookupError, UnicodeDecodeError) as exc:
        raise ValueError("已保存的原始来源编码无法读取；请补充原始来源资料。") from exc
    newline = "\r\n" if "\r\n" in text else "\n"
    if source.format == "csv":
        buffer = io.StringIO(newline="")
        writer = csv.writer(buffer, delimiter=source.delimiter or ",", lineterminator=newline)
        cells: list[str] = []
        for value in _new_row_values(source, raw_values):
            if value is None:
                cells.append("")
            elif isinstance(value, str):
                cells.append(value)
            else:
                cells.append(json.dumps(value, ensure_ascii=False, sort_keys=True))
        writer.writerow(cells)
        row_text = buffer.getvalue().removesuffix(newline)
    else:
        payload = {column: raw_values.get(column) for column in source.columns}
        row_text = json.dumps(payload, ensure_ascii=False, sort_keys=False)
    prefix = "" if text.endswith(("\n", "\r")) else newline
    output_codec = codec
    if codec == "utf-8-sig" and not original.startswith(b"\xef\xbb\xbf"):
        output_codec = "utf-8"
    try:
        appended = (text + prefix + row_text + newline).encode(output_codec)
    except UnicodeEncodeError as exc:
        raise ValueError(
            "这条纠正包含当前原始来源编码无法保存的字符；请补充原始来源资料。"
        ) from exc
    if not appended.startswith(original):
        raise ValueError("追加纠正会改动已保存的原始来源；已停止，请补充原始来源资料。")
    return appended


def _supported_recipe_ready(session: IntakeSession) -> bool:
    return bool(
        session.analysis
        and session.analysis.recipe
        and session.full_data
        and session.dataset
        and dataset_is_current(session)
    )


class CorrectionApplyService:
    """Explicit review/approval workflow for task-bound correction proposals."""

    def __init__(
        self,
        intake: IntakeService,
        project_root: str | Path,
        *,
        proposals_root: str | Path | None = None,
        suites_root: str | Path | None = None,
        applications_dir: str | Path | None = None,
        read_only: bool = False,
    ):
        self.intake = intake
        self.project_root = Path(project_root).resolve()
        self.proposals_root = (
            Path(proposals_root)
            if proposals_root is not None
            else self.project_root / "outputs" / "workbench" / "corrections" / "proposals"
        )
        self.suites_root = (
            Path(suites_root)
            if suites_root is not None
            else self.project_root / "outputs" / "workbench" / "evaluation-suites"
        )
        self.applications_dir = (
            Path(applications_dir)
            if applications_dir is not None
            else applications_root(self.project_root)
        )
        self.read_only = read_only

    def _proposals(self, *, read_only: bool = False) -> ProposalService:
        return ProposalService(self.proposals_root, read_only=read_only or self.read_only)

    def _application_path(self, proposal_id: str) -> Path:
        if not isinstance(proposal_id, str) or not APPLICATION_ID_PATTERN.fullmatch(proposal_id):
            raise ValueError("无效的纠正提案编号。")
        return self.applications_dir / f"{proposal_id}.json"

    @staticmethod
    def _verify_application(record: Any, path: Path) -> dict[str, Any]:
        if not isinstance(record, dict):
            raise ValueError("纠正应用记录格式不正确。")
        payload = {key: value for key, value in record.items() if key != "application_digest"}
        if record.get("application_digest") != content_digest(payload):
            raise ValueError("纠正应用记录哈希不匹配，不能信任。")
        if record.get("proposal_id") != path.stem or record.get("status") != "applied":
            raise ValueError("纠正应用记录身份或状态无效。")
        return record

    def get_application(self, proposal_id: str) -> dict[str, Any] | None:
        path = self._application_path(proposal_id)
        committed = self.intake.correction_application_records(proposal_id)
        receipt = self._verify_application(committed[0], path) if committed else None
        if not path.is_file():
            return receipt
        try:
            record = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as exc:
            raise ValueError("纠正应用记录无法读取。") from exc
        historical = self._verify_application(record, path)
        if receipt is not None and historical != receipt:
            raise ValueError("纠正应用记录与已提交的修订回执不一致。")
        return historical

    def _write_application(self, record: dict[str, Any]) -> dict[str, Any]:
        require_writable(self.read_only)
        path = self._application_path(record["proposal_id"])
        self.applications_dir.mkdir(parents=True, exist_ok=True)
        payload = dict(record)
        payload["application_digest"] = content_digest(
            {key: value for key, value in payload.items() if key != "application_digest"}
        )
        handle, temporary = tempfile.mkstemp(prefix=".pending-", dir=self.applications_dir)
        try:
            with os.fdopen(handle, "w", encoding="utf-8") as stream:
                stream.write(json.dumps(payload, ensure_ascii=False, indent=2, sort_keys=True))
            try:
                os.link(temporary, path)
            except FileExistsError:
                try:
                    existing = json.loads(path.read_text(encoding="utf-8"))
                except (OSError, json.JSONDecodeError) as exc:
                    raise ValueError("纠正应用记录无法读取。") from exc
                return self._verify_application(existing, path)
        finally:
            Path(temporary).unlink(missing_ok=True)
        return self._verify_application(payload, path)

    def _correction_origin(
        self, proposal: dict[str, Any], session: IntakeSession
    ) -> tuple[IntakeSession | None, list[dict[str, Any]]]:
        """Verify correction-only ancestry before allowing an older proposal's fresh review."""
        task = proposal.get("lineage", {}).get("task", {})
        original_revision = task.get("revision")
        original_version = task.get("dataset_version")
        if not _supported_recipe_ready(session) or task.get("session_id") != session.session_id:
            return None, []
        assert session.dataset is not None and session.analysis is not None
        if original_revision == session.revision and original_version == session.dataset.version:
            return None, []
        if type(original_revision) is not int or original_revision >= session.revision:
            raise ValueError("任务已更新且无法确认是同一批纠正；请重新登记提案。")
        reference = session.dataset.evaluation_suite
        if reference is None:
            raise ValueError("当前任务缺少固定评测题集，不能沿用历史纠正提案。")
        suite = verify_suite(reference)
        origin = self.intake.revision_snapshot(session.session_id, original_revision)
        if (
            origin.dataset is None
            or origin.dataset.version != original_version
            or origin.dataset.name != session.dataset.name
            or origin.analysis is None
            or origin.analysis.recipe != session.analysis.recipe
        ):
            raise ValueError("历史数据版本或业务方案与纠正登记不一致。")
        verify_training_membership(reference, origin)
        current = origin
        chain: list[dict[str, Any]] = []
        # Only receipts committed atomically with the task revision authorize a
        # rebase. A legacy standalone JSON receipt isn't enough to prove ancestry.
        committed = [
            item
            for item in self.intake.correction_application_records()
            if item.get("session_id") == session.session_id
        ]
        by_revision: dict[int, list[dict[str, Any]]] = {}
        for item in committed:
            before = item.get("before") or {}
            old_revision = before.get("revision")
            if type(old_revision) is int:
                by_revision.setdefault(old_revision, []).append(item)
        while current.revision < session.revision:
            candidates = by_revision.get(current.revision, [])
            if len(candidates) != 1:
                raise ValueError("任务包含未核验或其他资料修订；请重新登记提案。")
            receipt = candidates[0]
            identity = receipt["proposal_id"]
            if self.get_application(identity) != receipt:
                raise ValueError("先前纠正应用记录无法核验，请重新登记提案。")
            before, after = receipt["before"], receipt["after"]
            assert current.dataset is not None
            if (
                before.get("dataset_version") != current.dataset.version
                or before.get("full_source_digest") != current.dataset.source_digest
                or before.get("evaluation_suite_id")
                != ((current.dataset.evaluation_suite or {}).get("suite_id"))
                or after.get("revision") != current.revision + 3
                or after.get("evaluation_suite_id") != reference["suite_id"]
                or after.get("frozen_cases_digest") != suite["cases_digest"]
            ):
                raise ValueError("先前纠正与当前固定题集或历史资料不一致。")
            following = self.intake.revision_snapshot(session.session_id, after["revision"])
            if (
                following.dataset is None
                or following.dataset.version != after.get("dataset_version")
                or following.dataset.source_digest != after.get("full_source_digest")
                or (following.dataset.evaluation_suite or {}).get("suite_id")
                != reference["suite_id"]
                or following.analysis is None
                or following.analysis.recipe != origin.analysis.recipe
            ):
                raise ValueError("先前纠正结果与历史修订记录不一致。")
            chain.append(
                {
                    "proposal_id": identity,
                    "application_digest": receipt["application_digest"],
                    "from_revision": current.revision,
                    "to_revision": following.revision,
                }
            )
            current = following
        if current.revision != session.revision or current.dataset != session.dataset:
            raise ValueError("任务已更新且不完全属于已核验的纠正批次；请重新登记提案。")
        return origin, chain

    def _lineage_conflicts(
        self,
        proposal: dict[str, Any],
        session: IntakeSession,
        *,
        verified_origin: IntakeSession | None = None,
    ) -> list[str]:
        lineage = proposal.get("lineage")
        if not isinstance(lineage, dict):
            return ["纠正提案缺少来源与任务绑定信息，不能应用。"]
        model = _object_fields(lineage.get("model"))
        task = _object_fields(lineage.get("task"))
        parent = _object_fields(lineage.get("parent_run"))
        conflicts: list[str] = []
        recipe = session.analysis.recipe if session.analysis else None
        if not _supported_recipe_ready(session):
            conflicts.append("当前任务的数据版本或方案已变化，需要重新核对。")
            return conflicts
        assert session.dataset is not None and recipe is not None
        if model.get("verification") != "verified":
            conflicts.append("来源模型没有通过任务归属核验，不能应用。")
        if task.get("session_id") != session.session_id:
            conflicts.append("纠正提案属于另一个任务，不能应用。")
        bound = verified_origin or session
        if task.get("revision") != bound.revision:
            conflicts.append("任务已更新，这个提案基于旧修订；请重新审查或重新登记提案。")
        if bound.dataset is None or task.get("dataset_version") != bound.dataset.version:
            conflicts.append("任务数据版本已变化，这个提案基于旧数据版本；请重新审查。")
        if task.get("recipe_digest") != content_digest(recipe.model_dump()):
            conflicts.append("当前任务方案与登记提案时不一致，需要重新核对。")
        run_id = parent.get("run_id")
        if not isinstance(run_id, str) or not run_id:
            conflicts.append("缺少可核验的父训练运行，不能应用。")
        else:
            training = TrainingRunService(
                self.project_root / "outputs" / "workbench" / "training",
                project_root=self.project_root,
                read_only=True,
            )
            try:
                record = training.get_status(run_id)
            except (OSError, ValueError, TypeError, KeyError) as exc:
                conflicts.append(f"父训练运行记录无法核验，不能应用：{exc}")
            else:
                if record.get("status") != "succeeded":
                    conflicts.append("父训练运行不是已核验的成功产物，不能应用。")
                if record.get("session_id") != session.session_id:
                    conflicts.append("父训练运行与当前任务不一致，不能应用。")
                if record.get("dataset_version") != task.get("dataset_version"):
                    conflicts.append("父训练运行使用的数据版本与提案记录不一致，不能应用。")
                adapter_dir = model.get("adapter_dir")
                output_dir = record.get("output_dir")
                if (
                    isinstance(adapter_dir, str)
                    and isinstance(output_dir, str)
                    and Path(adapter_dir).expanduser().resolve()
                    != Path(output_dir).expanduser().resolve()
                ):
                    conflicts.append("来源模型目录与父训练运行产物不一致，不能应用。")
                loaded_path = model.get("loaded_path")
                if not isinstance(adapter_dir, str) or not isinstance(loaded_path, str):
                    conflicts.append("来源模型目录或已加载路径缺失，不能应用。")
                else:
                    try:
                        verify_loaded_model_for_run(
                            record, Path(adapter_dir).expanduser().resolve(), loaded_path
                        )
                    except (OSError, ValueError, TypeError) as exc:
                        conflicts.append(str(exc))
                base_model = model.get("base_model")
                run_model = record.get("model_path")
                if (
                    isinstance(base_model, str)
                    and isinstance(run_model, str)
                    and base_model != run_model
                    and Path(base_model).expanduser().resolve()
                    != Path(run_model).expanduser().resolve()
                ):
                    conflicts.append("来源底座与父训练运行记录不一致，不能应用。")
        return list(dict.fromkeys(conflicts))

    def _rebuild_conflicts(
        self,
        proposal: dict[str, Any],
        session: IntakeSession,
        *,
        verified_origin: IntakeSession | None = None,
    ) -> tuple[list[str], dict[str, Any] | None]:
        stored, unreadable = self._proposals(read_only=True).list_proposals_tolerant()
        if unreadable:
            return ["已有纠正提案记录损坏，无法复查重复与冲突；未应用。"], None
        others = [
            record for record in stored if record.get("proposal_id") != proposal["proposal_id"]
        ]
        context: TaskContext = load_task_context(session)
        proposal_data = _object_fields(proposal.get("proposal"))
        lineage = proposal.get("lineage")
        if not isinstance(lineage, dict):
            return ["纠正提案缺少来源与任务绑定信息，不能应用。"], None
        try:
            rebuilt = build_proposal(
                session,
                lineage,
                input_values=proposal_data.get("input_values"),
                answer=proposal_data.get("answer"),
                group_values=proposal_data.get("group"),
                model_output=str(_object_fields(proposal.get("context")).get("model_output", "")),
                existing_proposals=others,
                task_context=context,
                verified_origin=verified_origin,
            )
        except (ValueError, TypeError, KeyError) as exc:
            return [f"无法按当前任务重新核对提案：{exc}"], None
        conflicts: list[str] = []
        checks = rebuilt.get("checks") or {}
        if checks.get("protected_overlap"):
            conflicts.append("与受保护的开发或最终测试题重叠，不能进入训练。")
        if checks.get("duplicate"):
            conflicts.append("当前数据或提案中已存在相同的输入与答案，不能重复加入。")
        if checks.get("conflict"):
            conflicts.append("当前数据或提案中已有相同输入的不同答案，需要人工核对冲突。")
        if checks.get("repeated_rendered_input") and not (
            checks.get("duplicate") or checks.get("conflict")
        ):
            conflicts.append("相同模型输入已出现在当前资料中，需要人工复核。")
        if context.issue:
            conflicts.append(context.issue)
        if not checks.get("task_binding_verified"):
            conflicts.append("提案与当前任务的来源绑定未通过复核。")
        if not checks.get("group_complete"):
            conflicts.append("缺少业务分组信息，无法把纠正安全放入训练数据。")
        if not checks.get("raw_source_supported"):
            conflicts.append(
                checks.get("raw_source_issue")
                or "当前原始来源无法安全还原这条纠正；请补充原始来源资料。"
            )
        for issue in checks.get("issues") or []:
            conflicts.append(str(issue))
        conflicts.extend(str(item) for item in rebuilt.get("reasons", []) or [])
        if rebuilt.get("proposal", {}).get("input") != proposal_data.get("input") or rebuilt.get(
            "proposal", {}
        ).get("answer") != proposal_data.get("answer"):
            conflicts.append("提案内容与当前任务转换结果不一致，需要重新核对。")
        if not conflicts and rebuilt.get("status") != "pending":
            conflicts.append("这份提案当前不能进入训练，需要人工复核。")
        return list(dict.fromkeys(conflicts)), rebuilt

    def _analyze(
        self,
        session: IntakeSession,
        proposal: dict[str, Any],
        temp_root: Path,
        *,
        materialize: bool = False,
    ) -> dict[str, Any]:
        """Build and verify a prospective new revision without mutating the task."""
        if not _supported_recipe_ready(session):
            raise ValueError("当前任务的数据版本或方案已变化，需要重新核对。")
        assert session.dataset is not None and session.full_data is not None
        source, original = _source_file(self.intake, session)
        proposal_data = proposal.get("proposal") or {}
        raw_source = proposal.get("raw_source") or {}
        raw_values = raw_source.get("values") if isinstance(raw_source, dict) else None
        if not (
            isinstance(raw_source, dict)
            and raw_source.get("supported") is True
            and isinstance(raw_values, dict)
        ):
            raise ValueError("当前原始来源无法安全还原这条纠正；请补充原始来源资料，提案保持待审。")
        new_bytes = _append_row_bytes(source, original, raw_values)
        if hashlib.sha256(new_bytes).hexdigest() == source.digest:
            raise ValueError("新增纠正未改变原始来源内容，已停止。")
        new_source = read_source(
            source.name,
            new_bytes,
            scope="full",
            encoding=source.encoding or None,
            delimiter=source.delimiter or None,
            sheet=source.sheet or None,
        )
        if len(new_source.rows) != len(source.rows) + 1:
            raise ValueError("追加后全量记录数不符合预期，已停止。")
        for old_row, new_row in zip(source.rows, new_source.rows, strict=False):
            if old_row.row_id != new_row.row_id or old_row.values != new_row.values:
                raise ValueError("追加纠正会改动既有原始记录，已停止。")
        new_row = new_source.rows[-1]
        expected_values = {column: raw_values.get(column) for column in new_source.columns}
        if new_row.values != expected_values:
            raise ValueError("追加纠正后原始记录与提案不一致，已停止。")
        candidate = session.model_copy(deep=True)
        report = validate_full_source(candidate, new_source)
        report.sources = {"main": new_source}
        candidate.full_data = report
        candidate.dataset = None
        candidate.training_preflight = None
        blocking = [issue.message for issue in report.issues if issue.severity == "blocking"]
        if blocking:
            raise ValueError("新增纠正未通过全量转换检查：" + "；".join(blocking))
        if report.status != "review" or report.preview is None:
            raise ValueError("新增纠正的全量报告尚未达到可确认状态，需要人工复核。")
        matching = [row for row in report.preview.rows if row.row_id == new_row.row_id]
        if len(matching) != 1:
            raise ValueError("新增纠正未形成唯一预览记录，需要人工复核。")
        preview_row = matching[0]
        if (
            preview_row.status != "ready"
            or preview_row.input != proposal_data.get("input")
            or preview_row.target != proposal_data.get("answer")
        ):
            raise ValueError("新增纠正与当前方案的转换结果不一致，需要人工复核。")
        proposed_group = proposal_data.get("group")
        if isinstance(proposed_group, dict):
            for column, value in proposed_group.items():
                if preview_row.group.get(column) != value:
                    raise ValueError("新增纠正的业务分组与提案不一致，需要人工复核。")
        mature_ids = {
            row.row_id
            for row in report.preview.rows
            if row.status == "ready" and row.target is not None
        }
        if not mature_ids:
            raise ValueError("新增纠正后没有可确认的成熟记录，不能继续。")
        validated = candidate.model_copy(deep=True)
        validated.revision = session.revision + 1
        report.confirmed_examples = [
            BusinessExample(row_id=row.row_id, expected_input=row.input, expected_target=row.target)
            for row in report.preview.rows
            if row.row_id in mature_ids
        ]
        report.confirmed_revision = session.revision + 1
        report.status = "confirmed"
        candidate.revision = session.revision + 2
        if session.dataset.evaluation_suite is not None:
            reference = session.dataset.evaluation_suite
            verify_suite(reference)
            would_freeze = False
        else:
            reference = EvalSuiteService(temp_root / "suites").freeze(session)
            verify_suite(reference)
            would_freeze = True
        assignment = assert_compatible(candidate, reference)
        preview_rows = report.preview.rows
        new_index = next(
            index for index, row in enumerate(preview_rows) if row.row_id == new_row.row_id
        )
        destination_split = next(
            (
                split
                for split in ("train", "validation", "test")
                if new_index in assignment["assignments"][split]
            ),
            None,
        )
        if destination_split != "train":
            raise ValueError("新增纠正会被分入受保护分区，不能进入训练；请检查业务分组。")
        dry_dataset: dict[str, Any] | None = None
        if materialize:
            dry = materialize_dataset(
                candidate,
                registry_root=temp_root / "datasets",
                name=session.dataset.name,
                evaluation_suite=reference,
            )
            from src.data_flywheel.dataset_registry import LocalDatasetRegistry

            registry = LocalDatasetRegistry(dry.registry_root)
            by_split = {
                split: registry.load_split(dry.name, dry.version, split)
                for split in ("train", "validation", "test")
            }
            matches = [
                record
                for record in by_split["train"]
                if record.get("metadata", {}).get("source_row_id") == new_row.row_id
                and record.get("input") == proposal_data.get("input")
                and record.get("output") == proposal_data.get("answer")
            ]
            if len(matches) != 1:
                raise ValueError("新增纠正在训练分区中没有恰好出现一次，已停止。")
            if any(
                record.get("input") == proposal_data.get("input")
                for split in ("validation", "test")
                for record in by_split[split]
            ):
                raise ValueError("新增纠正出现在受保护分区，已停止。")
            dry_dataset = {
                "version": dry.version,
                "row_counts": dry.statistics.get("row_counts", {}),
                "source_row_id": new_row.row_id,
            }
        return {
            "candidate": candidate,
            "validated": validated,
            "source": source,
            "new_source": new_source,
            "new_bytes": new_bytes,
            "new_row_id": new_row.row_id,
            "reference": reference,
            "would_freeze": would_freeze,
            "assignment": assignment,
            "destination_split": destination_split,
            "dry_dataset": dry_dataset,
        }

    def _build_review(
        self,
        proposal: dict[str, Any],
        session: IntakeSession,
        *,
        already_applied: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        proposal_id = proposal["proposal_id"]
        proposal_data = _object_fields(proposal.get("proposal"))
        lineage = _object_fields(proposal.get("lineage"))
        parent = _object_fields(lineage.get("parent_run"))
        model = _object_fields(lineage.get("model"))
        source_summary: dict[str, Any] = {
            "model_loaded_path": model.get("loaded_path"),
            "model_adapter_dir": model.get("adapter_dir"),
            "model_base": model.get("base_model"),
            "parent_run_id": parent.get("run_id"),
            "parent_dataset_version": parent.get("dataset_version"),
            "full_source_name": session.full_data.source.name if session.full_data else None,
            "full_source_format": session.full_data.source.format if session.full_data else None,
            "full_source_digest": (
                session.full_data.source.digest if session.full_data is not None else None
            ),
            "source_row_count": (
                len(session.full_data.source.rows) if session.full_data is not None else None
            ),
            "new_row_id": None,
        }
        raw = _object_fields(proposal.get("raw_source"))
        if isinstance(raw.get("values"), dict):
            source_summary["new_record"] = dict(raw["values"])
        source_summary["standalone_new_training_separate"] = True
        destination: dict[str, Any] = {
            "dataset_name": session.dataset.name if session.dataset else None,
            "from_version": session.dataset.version if session.dataset else None,
            "to_version": "新的数据版本（旧版本与证据保留）",
            "split": "train",
            "action": "使用正常全量验证、确认与物化流程生成同任务的新数据版本",
            "preserves_old_files": True,
            "preserves_parent_evidence": True,
            "preserves_frozen_suite": True,
            "requires_new_preflight": True,
            "requires_label_reverification": True,
            "standalone_new_training_separate": True,
            "evaluation_suite": "沿用现有固定题集"
            if session.dataset and session.dataset.evaluation_suite
            else "应用时从当前版本固定开发与最终测试题集",
        }
        conflicts: list[str] = []
        checks: dict[str, Any] = {}
        rebase: dict[str, Any] | None = None
        if already_applied is not None:
            conflicts.append("该纠正提案已经生成新的数据版本，不能重复应用。")
            status = "already_applied"
            can_apply = False
        else:
            verified_origin = None
            try:
                verified_origin, chain = self._correction_origin(proposal, session)
            except (OSError, ValueError, TypeError, KeyError, AttributeError) as exc:
                conflicts.append(str(exc))
            if verified_origin is not None:
                assert verified_origin.dataset is not None and session.dataset is not None
                rebase = {
                    "original_revision": verified_origin.revision,
                    "original_dataset_version": verified_origin.dataset.version,
                    "current_revision": session.revision,
                    "current_dataset_version": session.dataset.version,
                    "verified_corrections": chain,
                }
            conflicts.extend(
                self._lineage_conflicts(proposal, session, verified_origin=verified_origin)
            )
            rebuilt_conflicts, rebuilt = self._rebuild_conflicts(
                proposal, session, verified_origin=verified_origin
            )
            conflicts.extend(rebuilt_conflicts)
            if rebuilt is not None:
                checks = dict(rebuilt.get("checks") or {})
            prepared: dict[str, Any] | None = None
            if not conflicts:
                with tempfile.TemporaryDirectory(
                    prefix="tunesmith-correction-review-"
                ) as temporary:
                    try:
                        prepared = self._analyze(
                            session, proposal, Path(temporary), materialize=False
                        )
                    except (ValueError, OSError, TypeError, KeyError) as exc:
                        conflicts.append(str(exc))
                    else:
                        source_summary["new_row_id"] = prepared["new_row_id"]
                        source_summary["new_full_source_digest"] = prepared["new_source"].digest
                        source_summary["new_full_source_format"] = prepared["new_source"].format
                        destination["split"] = prepared["destination_split"]
                        destination["expected_revision"] = session.revision + 3
                        reference = prepared["reference"]
                        destination["evaluation_suite_id"] = reference["suite_id"]
                        destination["frozen_cases_digest"] = reference["cases_digest"]
                        destination["will_freeze_suite"] = prepared["would_freeze"]
            conflicts = list(dict.fromkeys(item for item in conflicts if item))
            status = "ready" if not conflicts else "blocked"
            can_apply = bool(
                not conflicts
                and proposal.get("status") == "pending"
                and proposal.get("eligible") is True
                and checks.get("raw_source_supported") is True
            )
            if (
                not can_apply
                and not conflicts
                and (proposal.get("status") != "pending" or proposal.get("eligible") is not True)
            ):
                conflicts.append("这份提案当前不是可应用的待审状态，需要人工复核。")
                status = "blocked"
        change = {
            "instruction": proposal_data.get("instruction"),
            "input": proposal_data.get("input"),
            "answer": proposal_data.get("answer"),
            "group": proposal_data.get("group"),
            "group_provenance": proposal.get("group_provenance"),
            "proposal_status": proposal.get("status"),
            "proposal_reasons": list(proposal.get("reasons") or []),
            "answer_origin": _object_fields(proposal.get("context")).get("answer_origin"),
        }
        core: dict[str, Any] = {
            "kind": "correction_application_review",
            "proposal_id": proposal_id,
            "proposal_digest": proposal.get("proposal_digest"),
            "session_id": session.session_id,
            "session_revision": session.revision,
            "dataset_version": session.dataset.version if session.dataset else None,
            "before": {
                "revision": session.revision,
                "dataset_version": session.dataset.version if session.dataset else None,
                "dataset_name": session.dataset.name if session.dataset else None,
                "row_counts": session.dataset.statistics.get("row_counts")
                if session.dataset
                else {},
                "full_source_digest": (
                    session.full_data.source.digest if session.full_data is not None else None
                ),
                "evaluation_suite_id": (
                    session.dataset.evaluation_suite["suite_id"]
                    if session.dataset and session.dataset.evaluation_suite
                    else None
                ),
            },
            "change": change,
            "rebase": rebase,
            "source": source_summary,
            "conflicts": conflicts,
            "checks": checks,
            "destination": destination,
            "status": status,
            "can_apply": can_apply,
            "blocking_reasons": conflicts,
            "already_applied": already_applied,
        }
        review_digest = content_digest(core)
        return {**core, "review_digest": review_digest}

    def review(self, proposal_id: str, *, session: IntakeSession | None = None) -> dict[str, Any]:
        """Read-only review of change, source, conflicts and destination."""
        proposal = self._proposals(read_only=True).get(proposal_id)
        already = self.get_application(proposal_id)
        session_id = _proposal_session_id(proposal)
        if already is not None:
            ledger_session = already.get("session_id")
            if isinstance(ledger_session, str) and ledger_session != session_id:
                raise ValueError("纠正应用记录与提案的任务身份不一致。")
            if session is not None and session.session_id != session_id:
                raise ValueError("纠正提案不属于当前任务，不能查看或应用。")
            try:
                live_session = session or self.intake.load(session_id)
            except ValueError:
                live_session = None
            if live_session is None:
                return {
                    "kind": "correction_application_review",
                    "proposal_id": proposal_id,
                    "proposal_digest": proposal.get("proposal_digest"),
                    "session_id": session_id,
                    "status": "already_applied",
                    "can_apply": False,
                    "blocking_reasons": ["该纠正提案已经生成新的数据版本，不能重复应用。"],
                    "already_applied": already,
                    "review_digest": already.get("review_digest"),
                }
            return self._build_review(proposal, live_session, already_applied=already)
        live = self.intake.load(session_id)
        if session is not None and session.session_id != session_id:
            raise ValueError("纠正提案不属于当前任务，不能查看或应用。")
        return self._build_review(proposal, live)

    def apply(
        self,
        proposal_id: str,
        *,
        expected_revision: int,
        review_digest: str,
        approved: bool = False,
    ) -> dict[str, Any]:
        """Apply one explicitly approved proposal, writing a new immutable version once."""
        require_writable(self.read_only)
        existing = self.get_application(proposal_id)
        if existing is not None:
            if review_digest and existing.get("review_digest") != review_digest:
                raise ValueError("该纠正提案已经应用，不能再次应用或改写既有结果。")
            return existing
        if approved is not True:
            raise ValueError("需要明确批准这份纠正提案；未修改任何数据。")
        proposal = self._proposals(read_only=True).get(proposal_id)
        session_id = _proposal_session_id(proposal)
        session = self.intake.load(session_id)
        if session.revision != expected_revision:
            raise ValueError("任务已更新，请重新审查这份纠正提案后再批准。")
        live_review = self._build_review(proposal, session)
        if review_digest != live_review["review_digest"]:
            raise ValueError("提议、任务或受保护题集已发生变化，请重新审查后再批准。")
        if not live_review["can_apply"]:
            raise ValueError("不能应用这份纠正：" + "；".join(live_review["blocking_reasons"]))
        with tempfile.TemporaryDirectory(prefix="tunesmith-correction-apply-") as temporary:
            prepared = self._analyze(session, proposal, Path(temporary), materialize=True)
            old_dataset = session.dataset
            assert old_dataset is not None
            old_manifest = Path(old_dataset.paths["manifest"])
            old_manifest_bytes = old_manifest.read_bytes() if old_manifest.is_file() else None
            if prepared["would_freeze"]:
                real_reference = EvalSuiteService(self.suites_root).freeze(session)
                if (
                    real_reference["suite_id"] != prepared["reference"]["suite_id"]
                    or real_reference["cases_digest"] != prepared["reference"]["cases_digest"]
                ):
                    raise ValueError("固定评测题集在应用前发生变化，请重新审查后再批准。")
            else:
                real_reference = prepared["reference"]
                verify_suite(real_reference)
            before_cases = verify_suite(real_reference)
        if self.intake.load(session_id).revision != expected_revision:
            raise ValueError("任务已更新，请重新审查这份纠正提案后再批准。")
        validated = prepared["validated"]
        confirmed = prepared["candidate"]
        final = confirmed.model_copy(deep=True)
        final.dataset = materialize_dataset(
            confirmed,
            name=old_dataset.name,
            registry_root=old_dataset.registry_root,
            evaluation_suite=real_reference,
        )
        final.revision = expected_revision + 3
        final.label_verification = None
        final_dataset = final.dataset
        after_suite = verify_suite(real_reference)
        if (
            after_suite["cases_digest"] != before_cases["cases_digest"]
            or after_suite["cases"] != before_cases["cases"]
        ):
            raise ValueError("应用后固定开发与最终测试题发生变化，已停止。")
        if old_manifest_bytes is not None and old_manifest.read_bytes() != old_manifest_bytes:
            raise ValueError("应用后旧数据版本清单发生变化，已停止。")
        if (
            final_dataset.version == old_dataset.version
            or final_dataset.source_digest != prepared["new_source"].digest
        ):
            raise ValueError("应用后没有形成新的数据版本，已停止。")
        from src.data_flywheel.dataset_registry import LocalDatasetRegistry

        registry = LocalDatasetRegistry(final_dataset.registry_root)
        splits = {
            split: registry.load_split(final_dataset.name, final_dataset.version, split)
            for split in ("train", "validation", "test")
        }
        matches = [
            record
            for record in splits["train"]
            if record.get("metadata", {}).get("source_row_id") == prepared["new_row_id"]
            and record.get("input") == proposal["proposal"].get("input")
            and record.get("output") == proposal["proposal"].get("answer")
        ]
        if len(matches) != 1:
            raise ValueError("应用后新增纠正没有在训练分区恰好出现一次，已停止。")
        if any(
            record.get("input") == proposal["proposal"].get("input")
            for split in ("validation", "test")
            for record in splits[split]
        ):
            raise ValueError("应用后新增纠正出现在受保护分区，已停止。")
        if (
            final.label_verification
            and not final.label_verification.get("stale")
            and final.label_verification.get("verdict") == "verified"
        ):
            raise ValueError("应用后旧盲标核验不应继续有效，已停止。")
        record: dict[str, Any] = {
            "kind": "correction_application",
            "proposal_id": proposal_id,
            "proposal_digest": proposal.get("proposal_digest"),
            "review_digest": review_digest,
            "session_id": session_id,
            "status": "applied",
            "before": live_review["before"],
            "after": {
                "revision": final.revision,
                "dataset_version": final_dataset.version,
                "dataset_name": final_dataset.name,
                "row_counts": final_dataset.statistics.get("row_counts", {}),
                "full_source_digest": final_dataset.source_digest,
                "source_row_id": prepared["new_row_id"],
                "split": "train",
                "evaluation_suite_id": real_reference["suite_id"],
                "frozen_cases_digest": after_suite["cases_digest"],
                "suite_frozen_on_apply": prepared["would_freeze"],
                "requires_new_preflight": True,
                "requires_label_reverification": True,
            },
            "source": live_review["source"],
            "rebase": live_review["rebase"],
            "applied_at": _now(),
        }
        # Source artifacts are immutable and fully prepared before the live CAS.
        # An interrupted publication cannot expose a partially confirmed task.
        source_path = (
            self.intake.root
            / session_id
            / "full"
            / f"{prepared['new_source'].digest}.{prepared['new_source'].format}"
        )
        source_path.parent.mkdir(parents=True, exist_ok=True)
        handle, temporary = tempfile.mkstemp(prefix=".pending-", dir=source_path.parent)
        try:
            with os.fdopen(handle, "wb") as stream:
                stream.write(prepared["new_bytes"])
            try:
                os.link(temporary, source_path)
            except FileExistsError:
                if source_path.read_bytes() != prepared["new_bytes"]:
                    raise ValueError("已保存来源内容异常，未覆盖原始资料。") from None
        finally:
            Path(temporary).unlink(missing_ok=True)
        record["application_digest"] = content_digest(record)
        self.intake.publish_correction_application(
            expected_revision, [validated, confirmed, final], record
        )
        # A JSON mirror preserves earlier tooling/receipt format. The database
        # receipt is authoritative and can be reopened even if mirroring fails.
        with suppress(OSError):
            self._write_application(record)
        return self.get_application(proposal_id) or record

    def list_applications(self, *, session_id: str | None = None) -> list[dict[str, Any]]:
        committed = self.intake.correction_application_records()
        identities = {record["proposal_id"] for record in committed}
        if self.applications_dir.is_dir():
            identities.update(
                path.stem
                for path in self.applications_dir.glob("cp-*.json")
                if APPLICATION_ID_PATTERN.fullmatch(path.stem)
            )
        records: list[dict[str, Any]] = []
        for identity in identities:
            try:
                record = self.get_application(identity)
            except (OSError, ValueError, json.JSONDecodeError):
                continue
            if record is not None and (
                session_id is None or record.get("session_id") == session_id
            ):
                records.append(record)
        records.sort(key=lambda item: str(item.get("applied_at", "")), reverse=True)
        return records
