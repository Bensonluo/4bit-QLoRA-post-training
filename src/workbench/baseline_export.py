"""Export the frozen development inputs so an incumbent process can answer them.

Only `case_id`, `instruction` and `input` leave the workbench. Reference answers,
group IDs, raw source rows, the training partition and the final test partition
stay in the suite manifest on this machine.
"""

from __future__ import annotations

import csv
import io
import json
import os
import re
import tempfile
from pathlib import Path
from typing import Any
from zipfile import ZIP_DEFLATED, ZipFile, ZipInfo

from src.workbench.business_evaluation import EvaluationProtocol, protocol_settings
from src.workbench.evaluation_suites import (
    EVALUATION_SPLITS,
    assert_compatible,
    verify_suite,
)
from src.workbench.intake_models import IntakeSession
from src.workbench.readonly import require_writable
from src.workbench.sources import canonical, content_digest

EXPORT_SPLIT = "validation"
EXPORT_FIELDS = ("case_id", "instruction", "input")
EXPORT_FORMAT_VERSION = 1
METHOD_LABEL = "process_comparison"
RENDERING = {
    "columns": list(EXPORT_FIELDS),
    "split": EXPORT_SPLIT,
    "row_order": "suite_order",
    "value_handling": "exact",
    "csv": "utf-8-sig, RFC 4180 quoting, LF line breaks",
}
XLSX_ROW_LIMIT = 1_048_575
_CSV_NOTES = (
    f"表格只含 {', '.join(EXPORT_FIELDS)} 三列：参考答案、业务分组、原始行和最终测试题都留在本机。",
    "单元格内容原样导出；含逗号、引号或换行的值按 CSV 规则加引号，程序读取后与原值一致。",
    "CSV 用 Excel 直接打开会把前导零和长数字改成数值，请用表格版（.xlsx）查看，或用程序读取 CSV。",
    "以 = + - @ 开头的值是数据本身，表格版按文本保存；请勿在表格软件里把它当公式计算。",
)


def _development_identity(manifest: dict) -> dict:
    cases = manifest["cases"][EXPORT_SPLIT]
    return {
        "count": len(cases),
        "case_ids_digest": content_digest([case["case_id"] for case in cases]),
    }


def _identity(manifest: dict, protocol: EvaluationProtocol, session_id: str | None = None) -> dict:
    other = [split for split in EVALUATION_SPLITS if split != EXPORT_SPLIT]
    return {
        "format_version": EXPORT_FORMAT_VERSION,
        "method": METHOD_LABEL,
        "suite_id": manifest["suite_id"],
        "cases_digest": manifest["cases_digest"],
        "development_cases": _development_identity(manifest),
        "input_rendering": RENDERING,
        "protocol": protocol_settings(protocol),
        "task": {
            "session_id": session_id,
            "instruction": manifest["instruction"],
            "group_columns": manifest["group_columns"],
            # Version and digests only: the local registry path stays behind.
            "anchor_dataset": {
                key: manifest["anchor_dataset"][key]
                for key in ("name", "version", "source_digest", "recipe_digest")
            },
        },
        "withheld_splits": other,
    }


class BaselineExportService:
    """Preview and write a local export bound to one frozen suite and scoring protocol."""

    def __init__(self, root: str | Path, *, read_only: bool = False):
        self.root = Path(root).resolve()
        self.read_only = read_only

    def preview(
        self,
        reference: dict,
        protocol: EvaluationProtocol,
        *,
        session: IntakeSession | None = None,
    ) -> dict:
        """Describe the export without writing anything."""
        protocol.validate()
        try:
            manifest = verify_suite(reference)
        except OSError as exc:
            raise ValueError("找不到这套固定评测题，请先冻结开发与最终测试题。") from exc
        if session is not None:
            bound = (session.dataset.evaluation_suite or {}) if session.dataset else {}
            if bound and bound.get("suite_id") != manifest["suite_id"]:
                raise ValueError("当前任务绑定的不是这套固定评测题，请先确认任务与题集后导出。")
            # A dataset frozen after materialization is not bound to its suite yet;
            # compatibility with this exact data and recipe is what makes it this task's.
            assert_compatible(session, reference)
            if session.dataset is None or (
                not bound and session.dataset.name != manifest["anchor_dataset"]["name"]
            ):
                raise ValueError("固定评测题不属于当前任务。")
        name = manifest["anchor_dataset"]["name"]
        session_id = (
            session.session_id
            if session is not None
            else (name.removeprefix("intake-") if name.startswith("intake-") else None)
        )
        return describe(manifest, _identity(manifest, protocol, session_id), self.root)

    def export(
        self,
        reference: dict,
        protocol: EvaluationProtocol,
        *,
        session: IntakeSession | None = None,
    ) -> dict:
        """Write manifest, CSV and spreadsheet for one suite and protocol (repeatable)."""
        require_writable(self.read_only)
        preview = self.preview(reference, protocol, session=session)
        manifest = verify_suite(reference)
        files = export_files(self.root, preview["export_id"])
        self.root.mkdir(parents=True, exist_ok=True)
        payloads = {
            "manifest": canonical(preview["manifest"]).encode(),
            "csv": _csv_bytes(manifest),
        }
        if _already_written(files, payloads, manifest):
            # Nothing changed: leave every file, the spreadsheet included, untouched.
            return dict(preview)
        for name, payload in payloads.items():
            _write(files[name], payload)
        preview = dict(preview)
        try:
            _write(files["xlsx"], _xlsx_bytes(manifest))
        except ValueError as exc:
            # The spreadsheet is a viewing convenience; the CSV is the contract.
            Path(files["xlsx"]).unlink(missing_ok=True)
            preview["spreadsheet_note"] = f"未生成表格版：{exc}"
        return preview

    def load(self, export_id: str, suites_root: str | Path) -> dict:
        """Read a written export and verify its files still match its suite."""
        try:
            record = json.loads(export_files(self.root, export_id)["manifest"].read_text())
        except (OSError, ValueError) as exc:
            raise ValueError("找不到这份开发题导出清单。") from exc
        if not isinstance(record, dict):
            raise ValueError("开发题导出清单格式无效。")
        identity = {key: value for key, value in record.items() if key != "export_id"}
        if record.get("export_id") != export_id or content_digest(identity) != export_id:
            raise ValueError("开发题导出清单内容与其身份不一致。")
        try:
            suite = verify_suite(
                {"root": str(Path(suites_root).resolve()), "suite_id": record["suite_id"]}
            )
            csv_bytes = export_files(self.root, export_id)["csv"].read_bytes()
        except OSError as exc:
            raise ValueError("这份导出依赖的固定评测题或题目文件已不在本机，请重新导出。") from exc
        try:
            protocol = EvaluationProtocol(**record["protocol"])
            protocol.validate()
            expected = _identity(suite, protocol, record["task"]["session_id"])
        except (KeyError, TypeError) as exc:
            raise ValueError("开发题导出清单格式无效。") from exc
        if content_digest(expected) != export_id:
            raise ValueError("固定评测题或评分规则已改变，这份导出不再有效，请重新导出。")
        if csv_bytes != _csv_bytes(suite):
            raise ValueError("导出的题目文件已被修改，不能用于对照，请重新导出。")
        return dict(record)


def current_suite(session: IntakeSession, suites_root: str | Path) -> dict | None:
    """Resolve the current task's bound suite or the unique suite frozen from its data."""
    from src.workbench.evaluation_suites import EvalSuiteService
    from src.workbench.materialize import dataset_is_current

    if session.dataset is None or not dataset_is_current(session):
        return None
    bound = session.dataset.evaluation_suite
    if bound:
        try:
            assert_compatible(session, bound)
        except (OSError, ValueError):
            return None
        return dict(bound)
    service = EvalSuiteService(suites_root, read_only=True)
    matches = []
    for path in service.root.glob("*.json"):
        try:
            reference = service.get(path.stem)
            suite = verify_suite(reference)
            if any(
                suite["anchor_dataset"][key] != getattr(session.dataset, key)
                for key in ("name", "version", "source_digest", "recipe_digest")
            ):
                continue
            assert_compatible(session, reference)
        except (OSError, ValueError):
            continue
        matches.append(reference)
    return matches[0] if len(matches) == 1 else None


def export_files(root: Path, export_id: str) -> dict[str, Path]:
    if not isinstance(export_id, str) or not re.fullmatch(r"[0-9a-f]{64}", export_id):
        raise ValueError("开发题导出 ID 无效。")
    return {name: root / f"{export_id}.{name}" for name in ("manifest", "csv", "xlsx")}


def describe(manifest: dict, identity: dict, root: Path) -> dict[str, Any]:
    """Public description plus the manifest to store."""
    export_id = content_digest(identity)
    cases = manifest["cases"][EXPORT_SPLIT]
    return {
        "export_id": export_id,
        "manifest": {**identity, "export_id": export_id},
        "expected_count": len(cases),
        "exported_fields": list(EXPORT_FIELDS),
        "quoted_cells": {
            field: sum(_needs_quoting(case[field]) for case in cases) for field in EXPORT_FIELDS[1:]
        },
        "files": [path.name for path in export_files(root, export_id).values()],
        "notes": list(_CSV_NOTES),
    }


def _needs_quoting(value: str) -> bool:
    return any(character in value for character in (",", '"', "\n", "\r"))


def _csv_bytes(manifest: dict) -> bytes:
    buffer = io.StringIO(newline="")
    csv.writer(buffer, lineterminator="\n").writerows(_rows(manifest))
    return buffer.getvalue().encode("utf-8-sig")


def _rows(manifest: dict) -> list[list[str]]:
    return [
        list(EXPORT_FIELDS),
        *(
            [case["case_id"], case["instruction"], case["input"]]
            for case in manifest["cases"][EXPORT_SPLIT]
        ),
    ]


def _xlsx_bytes(manifest: dict) -> bytes:
    from src.workbench.text_workbook import text_workbook

    if len(manifest["cases"][EXPORT_SPLIT]) + 1 > XLSX_ROW_LIMIT:
        raise ValueError("题目数量超过 Excel 的行限制，请使用原始 CSV。")
    raw = text_workbook(_rows(manifest), title="开发题输入")
    # Canonicalize the ZIP metadata and generated workbook timestamps so an
    # identical export is byte-for-byte stable and can be verified before use.
    output = io.BytesIO()
    with ZipFile(io.BytesIO(raw)) as original, ZipFile(output, "w") as stable:
        for name in original.namelist():
            data = original.read(name)
            if name == "docProps/core.xml":
                data = re.sub(
                    rb"(<dcterms:(?:created|modified)[^>]*>)[^<]*(</dcterms:(?:created|modified)>)",
                    rb"\g<1>2000-01-01T00:00:00Z\g<2>",
                    data,
                )
            entry = ZipInfo(name)
            entry.compress_type = ZIP_DEFLATED
            stable.writestr(entry, data)
    return output.getvalue()


def _already_written(files: dict[str, Path], payloads: dict[str, bytes], manifest: dict) -> bool:
    try:
        return spreadsheet_matches(files["xlsx"], manifest) and all(
            files[name].read_bytes() == payload for name, payload in payloads.items()
        )
    except OSError:
        return False


def spreadsheet_matches(path: Path, manifest: dict) -> bool:
    """Verify that the spreadsheet contains exactly the generated file."""
    try:
        return path.read_bytes() == _xlsx_bytes(manifest)
    except (OSError, ValueError):
        return False


def _write(path: Path, payload: bytes) -> None:
    handle, temporary = tempfile.mkstemp(prefix=".pending-", dir=path.parent)
    try:
        with os.fdopen(handle, "wb") as output:
            output.write(payload)
        os.replace(temporary, path)
    finally:
        Path(temporary).unlink(missing_ok=True)
