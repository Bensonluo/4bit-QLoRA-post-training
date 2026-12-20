"""Align externally produced predictions with one development-input export.

The returned file carries only `case_id,prediction`. Case IDs stay strings and are
matched against the export's frozen development cases, never against row position
or file name.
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

from src.workbench.baseline_export import BaselineExportService
from src.workbench.evaluation_suites import verify_suite
from src.workbench.readonly import require_writable
from src.workbench.sources import canonical, content_digest

IMPORT_FIELDS = ("case_id", "prediction")
IMPORT_FORMAT_VERSION = 1
METHOD_LABEL = "process_comparison"
MAX_FILE_BYTES = 16 * 1024 * 1024
MAX_CELL_CHARS = 32_769
MAX_LABEL_CHARS = 80
EXAMPLES_SHOWN = 5
IMPORT_ID_PATTERN = re.compile(r"[0-9a-f]{64}")


def _decode(data: bytes) -> str:
    if not data.strip():
        raise ValueError("文件是空的，没有可读取的预测结果。")
    try:
        return data.decode("utf-8-sig")
    except UnicodeDecodeError as exc:
        raise ValueError(
            "无法按 UTF-8 读取文件；请另存为 UTF-8 CSV 后重试，原文件未修改。"
        ) from exc


def _parse(text: str, expected: int) -> list[tuple[int, list[str]]]:
    """Strict CSV: exact header, no duplicate columns, rectangular rows, bounded size."""
    reader = csv.reader(io.StringIO(text, newline=""), delimiter=",", strict=True)
    try:
        header = next(reader, None)
    except csv.Error as exc:
        raise ValueError(f"CSV 解析失败：{exc}") from exc
    if header is None:
        raise ValueError("文件是空的，没有表头。")
    header = [name.strip() for name in header]
    if len(header) != len(set(header)):
        raise ValueError("存在重复列名，无法明确引用字段；请先区分列名。")
    if header != list(IMPORT_FIELDS):
        raise ValueError("文件表头必须是 case_id,prediction 两列；请在导出的题目文件旁作答。")
    rows: list[tuple[int, list[str]]] = []
    row_cap = max(expected * 2, expected + 100)
    try:
        for values in reader:
            if values and all(not value.strip() for value in values):
                continue
            if len(values) != len(IMPORT_FIELDS):
                raise ValueError(
                    f"第 {reader.line_num} 行有 {len(values)} 列，表头为 {len(IMPORT_FIELDS)} 列；"
                    "请检查分隔符或引号，未读取该行。"
                )
            if any(len(value) > MAX_CELL_CHARS for value in values):
                raise ValueError(f"第 {reader.line_num} 行的单元格过长。")
            rows.append((reader.line_num, values))
            if len(rows) > row_cap:
                raise ValueError("文件的行数远多于题目数量，请确认导入的是这次的作答结果。")
    except csv.Error as exc:
        raise ValueError(f"CSV 第 {reader.line_num} 行解析失败：{exc}") from exc
    return rows


def _align(
    case_ids: list[str], rows: list[tuple[int, list[str]]]
) -> tuple[dict[str, str | None], set[str], list[str], bool]:
    """Return aligned predictions, blank case IDs, example problems and rejectability."""
    predictions: dict[str, str | None] = dict.fromkeys(case_ids)
    blank: set[str] = set()
    problems: list[str] = []
    rejected = False
    for line, (case_id, prediction) in rows:
        if case_id not in predictions:
            rejected = True
            problems.append(f"第 {line} 行的 case_id 不属于这份导出的开发题。")
        elif predictions[case_id] is not None:
            rejected = True
            problems.append(f"第 {line} 行的 case_id 重复出现，无法确定以哪一行为准。")
        elif prediction.strip():
            predictions[case_id] = prediction
        else:
            # A blank answer is returned but empty; a missing one stays None.
            predictions[case_id] = ""
            blank.add(case_id)
    return predictions, blank, problems, rejected


def _summary(predictions: dict[str, str | None], blank: set[str]) -> dict[str, Any]:
    aligned = sum(1 for value in predictions.values() if value is not None)
    expected = len(predictions)
    return {
        "expected_count": expected,
        "aligned_count": aligned,
        "blank_count": len(blank),
        "missing_count": expected - aligned,
        "coverage": None if expected == 0 else round(aligned / expected, 4),
        "complete": aligned == expected and not blank,
    }


def _identity(manifest: dict, predictions: dict[str, str | None]) -> dict[str, Any]:
    """Content identity: row order and file name never change it."""
    return {
        "format_version": IMPORT_FORMAT_VERSION,
        "method": METHOD_LABEL,
        "export_id": manifest["export_id"],
        "suite_id": manifest["suite_id"],
        "task": manifest["task"],
        "protocol": manifest["protocol"],
        "predictions_digest": content_digest(predictions),
    }


IDENTITY_KEYS = (
    "format_version",
    "method",
    "export_id",
    "suite_id",
    "task",
    "protocol",
    "predictions_digest",
    "import_id",
)
SUMMARY_KEYS = (
    "expected_count",
    "aligned_count",
    "blank_count",
    "missing_count",
    "coverage",
    "complete",
)


def _example_lines(problems: list[str]) -> list[str]:
    if not problems:
        return []
    return [
        f"共 {len(problems)} 处问题，按文件顺序列出前 {min(len(problems), EXAMPLES_SHOWN)} 处：",
        *problems[:EXAMPLES_SHOWN],
    ]


class BaselineImportService:
    """Dry-preview and save predictions against one written export."""

    def __init__(
        self,
        root: str | Path,
        suites_root: str | Path,
        *,
        exports_root: str | Path | None = None,
        read_only: bool = False,
    ):
        self.root = Path(root).resolve()
        self.suites_root = Path(suites_root).resolve()
        self.exports_root = Path(
            exports_root if exports_root is not None else self.root.parent / "baseline-exports"
        ).resolve()
        self.read_only = read_only

    def _manifest(self, export_id: str) -> dict:
        # Refuses a missing export, a changed suite or rule, and an edited question file.
        exports = BaselineExportService(self.exports_root, read_only=True)
        manifest = exports.load(export_id, self.suites_root)
        return dict(manifest)

    def _case_ids(self, manifest: dict) -> list[str]:
        suite = verify_suite({"root": str(self.suites_root), "suite_id": manifest["suite_id"]})
        development = suite["cases"]["validation"]
        digest = content_digest([case["case_id"] for case in development])
        if digest != manifest["development_cases"]["case_ids_digest"]:
            raise ValueError("开发题与导出清单不一致，请重新导出后再导入。")
        return [case["case_id"] for case in development]

    def preview(
        self,
        export_id: str,
        name: str,
        data: bytes,
    ) -> dict:
        """Describe the alignment. Nothing is written; unusable files raise."""
        if len(data) > MAX_FILE_BYTES:
            raise ValueError("文件超过 16 MB，无法导入；请只保留这次的作答结果。")
        if not name.lower().endswith(".csv"):
            raise ValueError("请选择 CSV 文件（.csv）。")
        manifest = self._manifest(export_id)
        case_ids = self._case_ids(manifest)
        rows = _parse(_decode(data), len(case_ids))
        predictions, blank, problems, rejected = _align(case_ids, rows)
        return {
            **_identity(manifest, predictions),
            "import_id": content_digest(_identity(manifest, predictions)),
            **_summary(predictions, blank),
            "rejected": rejected,
            "problems": _example_lines(problems),
            "source": {"name": name, "rows": len(rows), "file_digest": content_digest(data.hex())},
            "_predictions": predictions,
        }

    def save(
        self,
        export_id: str,
        name: str,
        data: bytes,
        *,
        allow_incomplete: bool = False,
        label: str = "",
        origin: dict[str, Any] | None = None,
    ) -> dict:
        """Store an aligned result. An identical resubmission changes nothing.

        `origin` records how the answers were produced when the workbench itself
        applied them (a rule); it is description, not part of the identity.
        """
        require_writable(self.read_only)
        if len(label) > MAX_LABEL_CHARS:
            raise ValueError(f"说明请控制在 {MAX_LABEL_CHARS} 个字符以内。")
        preview = self.preview(export_id, name, data)
        if preview["rejected"]:
            raise ValueError("；".join(preview["problems"]))
        if not preview["complete"] and not allow_incomplete:
            raise ValueError(
                "这份结果不完整："
                f"缺 {preview['missing_count']} 条、空 {preview['blank_count']} 条，"
                "共 {expected} 条题都会计入分母。确认按不完整保存时请明确选择。".format(
                    expected=preview["expected_count"]
                )
            )
        predictions = preview.pop("_predictions")
        record = {
            **{key: preview[key] for key in (*IDENTITY_KEYS, *SUMMARY_KEYS)},
            "source": preview["source"],
            "operator": {"label": label.strip()},
            "origin": origin,
            "predictions": predictions,
        }
        # Created only once the result is accepted: a refused import leaves no trace.
        self.root.mkdir(parents=True, exist_ok=True)
        path = self._path(preview["import_id"])
        if path.exists():
            return self.load(preview["import_id"], verify_source=True)
        _write(path, canonical(record).encode())
        return self.load(preview["import_id"], verify_source=True)

    def load(self, import_id: str, *, verify_source: bool = False) -> dict[str, Any]:
        if not IMPORT_ID_PATTERN.fullmatch(import_id):
            raise ValueError("预测结果 ID 无效。")
        try:
            record = json.loads(self._path(import_id).read_text(encoding="utf-8"))
        except (OSError, ValueError) as exc:
            raise ValueError("找不到这份预测结果。") from exc
        if (
            not isinstance(record, dict)
            or record.get("import_id") != import_id
            or record.get("predictions_digest") != content_digest(record.get("predictions"))
            or content_digest({key: record.get(key) for key in IDENTITY_KEYS if key != "import_id"})
            != import_id
        ):
            raise ValueError("预测结果内容与其身份不一致。")
        stored = record.get("predictions")
        if not isinstance(stored, dict) or any(
            value is not None and not isinstance(value, str) for value in stored.values()
        ):
            raise ValueError("预测结果没有保存逐题结果。")
        if verify_source:
            manifest = self._manifest(record["export_id"])
            if set(stored) != set(self._case_ids(manifest)) or _identity(manifest, stored) != {
                key: record[key] for key in IDENTITY_KEYS if key != "import_id"
            }:
                raise ValueError("预测结果与原开发题导出清单不一致。")
        blank = {key for key, value in stored.items() if value == ""}
        if any(record.get(key) != value for key, value in _summary(stored, blank).items()):
            raise ValueError("预测结果的题数与保存的逐题结果不一致。")
        return dict(record)

    def list_imports(self) -> list[dict[str, Any]]:
        """Stored results by identifier; unreadable rows are skipped."""
        found: list[dict[str, Any]] = []
        for path in sorted(self.root.glob("*.json"), reverse=True):
            if not IMPORT_ID_PATTERN.fullmatch(path.stem):
                continue
            try:
                found.append(self.load(path.stem))
            except ValueError:
                continue
        return found

    def _path(self, import_id: str) -> Path:
        if not IMPORT_ID_PATTERN.fullmatch(import_id):
            raise ValueError("预测结果 ID 无效。")
        return self.root / f"{import_id}.json"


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
