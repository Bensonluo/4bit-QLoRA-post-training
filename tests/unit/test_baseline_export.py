"""B1: only the frozen development inputs leave the workbench."""

import csv
import io
import json

import pytest
from openpyxl import load_workbook

from src.workbench.baseline_export import (
    EXPORT_FIELDS,
    METHOD_LABEL,
    BaselineExportService,
    export_files,
)
from src.workbench.business_evaluation import EvaluationProtocol
from src.workbench.evaluation_suites import EvalSuiteService
from src.workbench.intake_service import IntakeService
from tests.unit.test_data_materialize import _analysis

# Each value combines several CSV and spreadsheet hazards in one cell.
SPECIAL = {
    "formula": '=1+1,"a,b",007,中文😀\nsecond line,12345678901234567890',
    "at-plus": '@SUM(A1)+852\ttab\t2026-01-02\n"x,y"\nline',
    "quote": 'he said "yes", café\n007',
}
CLASSIFICATION = EvaluationProtocol("classification_exact")
STRUCTURED = EvaluationProtocol("json_fields_exact", fields=("类别",))
HEADERS = ["customer", "order", "text", "label"]


def _csv(rows):
    buffer = io.StringIO(newline="")
    csv.writer(buffer, lineterminator="\n").writerows([HEADERS, *rows])
    return buffer.getvalue().encode()


def _rows(attempt, extra=()):
    plain = [
        [f"c{index}-{attempt}", f"o{index}", f"plain text {index:02d}", "类别乙"]
        for index in range(30)
    ]
    special = [
        [
            f"sp-{name}-{repeat}-{attempt}",
            f"o-{name}-{repeat}",
            f"{value} #{name} {repeat}",
            "类别甲",
        ]
        for name, value in SPECIAL.items()
        for repeat in range(30)
    ]
    return [*plain, *special, *extra]


def _confirmed(service, rows, seed=42):
    session = service.create(
        "根据业务文本分类", "sample.csv", _csv([["s1", "s1-o", "sample", "样例类别"]])
    )
    session = service.apply_analysis(session, _analysis(["customer"]))
    session = service.confirm(session.session_id, session.revision)
    session = service.validate_full_data(
        session.session_id, session.revision, "full.csv", _csv(rows)
    )
    session = service.confirm_full_data(session.session_id, session.revision)
    return service.materialize_dataset(session.session_id, session.revision)


@pytest.fixture
def frozen(tmp_path):
    """A frozen suite whose development split holds every special value."""
    for attempt in range(60):
        place = tmp_path / f"w{attempt}"
        service = IntakeService(place / "intake")
        session = _confirmed(service, _rows(0), seed=attempt)
        suites = EvalSuiteService(place / "suites")
        reference = suites.freeze(session)
        inputs = [case["input"] for case in suites.load(reference)["cases"]["validation"]]
        if all(any(f" #{name} " in value for value in inputs) for name in SPECIAL):
            return service, session, suites, reference
    raise AssertionError("no attempt put every special value into the development split")


def _read(path):
    return list(csv.reader(io.StringIO(path.read_text(encoding="utf-8-sig"), newline="")))


def _sentinels(suites, reference):
    """Values that exist only in the test cases, or only outside every scored case."""
    cases = suites.load(reference)["cases"]
    development = {case[field] for case in cases["validation"] for field in ("input", "output")}
    scored_inputs = {case["input"] for part in cases.values() for case in part}
    return {
        "test": sorted(
            {case[field] for case in cases["test"] for field in ("input", "output")} - development
        ),
        "unscored": sorted(
            {f"plain text {index:02d}" for index in range(30)}
            - {value.removeprefix("内容: ") for value in scored_inputs}
        ),
    }


def test_preview_writes_nothing_and_names_what_leaves(frozen, tmp_path):
    _, _, suites, reference = frozen
    root = tmp_path / "exports"
    preview = BaselineExportService(root).preview(reference, CLASSIFICATION)
    assert not root.exists()
    assert preview["exported_fields"] == list(EXPORT_FIELDS)
    assert preview["expected_count"] == reference["case_counts"]["validation"]
    assert preview["manifest"]["method"] == METHOD_LABEL
    assert preview["manifest"]["withheld_splits"] == ["test"]
    assert preview["manifest"]["development_cases"]["count"] == preview["expected_count"]
    assert any("最终测试题" in note for note in preview["notes"])


def test_export_contains_only_development_inputs_with_exact_values(frozen, tmp_path):
    _, _, suites, reference = frozen
    preview = BaselineExportService(tmp_path / "exports").export(reference, CLASSIFICATION)
    files = export_files(tmp_path / "exports", preview["export_id"])
    stored = json.loads(files["manifest"].read_text())
    rows = _read(files["csv"])
    manifest = suites.load(reference)
    cases = manifest["cases"]["validation"]
    assert rows[0] == list(EXPORT_FIELDS)
    assert rows[1:] == [[case["case_id"], case["instruction"], case["input"]] for case in cases]
    stored = json.loads(files["manifest"].read_text())
    assert stored == json.loads(json.dumps(preview["manifest"]))
    sheet_text = files["csv"].read_text(encoding="utf-8-sig") + json.dumps(
        stored, ensure_ascii=False
    )
    assert not [
        case for part in manifest["cases"].values() for case in part if case["output"] in sheet_text
    ]
    sentinels = _sentinels(suites, reference)
    assert sentinels["test"] and sentinels["unscored"]
    assert not [value for values in sentinels.values() for value in values if value in sheet_text]
    workbook = load_workbook(files["xlsx"])
    assert [list(row) for row in workbook.active.iter_rows(values_only=True)] == rows


def test_special_values_survive_quoting_zeros_unicode_and_formulas(frozen, tmp_path):
    _, _, suites, reference = frozen
    preview = BaselineExportService(tmp_path / "exports").export(reference, CLASSIFICATION)
    files = export_files(tmp_path / "exports", preview["export_id"])
    cases = {case["case_id"]: case for case in suites.load(reference)["cases"]["validation"]}
    by_id = {row[0]: row for row in _read(files["csv"])[1:]}
    assert len(by_id) == len(cases)
    for case_id, case in cases.items():
        assert by_id[case_id] == [case_id, case["instruction"], case["input"]]
    quoted = sum(
        any(ch in case[field] for ch in (",", '"', "\n", "\r"))
        for case in cases.values()
        for field in ("instruction", "input")
    )
    assert quoted == sum(preview["quoted_cells"].values())
    sheet = load_workbook(files["xlsx"]).active
    for row in sheet.iter_rows(min_row=2):
        cell = row[2]
        assert cell.value == cases[row[0].value]["input"]
        if cell.value.startswith(("=", "+", "@")):
            assert cell.data_type == "s"


def test_same_suite_keeps_stable_identities_and_repeats_identically(frozen, tmp_path):
    _, _, suites, reference = frozen
    service = BaselineExportService(tmp_path / "exports")
    first = service.export(reference, CLASSIFICATION)
    files = export_files(service.root, first["export_id"])
    before = {name: path.read_bytes() for name, path in files.items()}
    second = service.export(reference, CLASSIFICATION)
    assert second["export_id"] == first["export_id"]
    assert {name: path.read_bytes() for name, path in files.items()} == before
    # An unchanged repeat is a true no-op: the spreadsheet's own timestamps stay put.
    stamps = {name: path.stat().st_mtime_ns for name, path in files.items()}
    service.export(reference, CLASSIFICATION)
    assert {name: path.stat().st_mtime_ns for name, path in files.items()} == stamps
    ids = [row[0] for row in _read(files["csv"])[1:]]
    assert len(ids) == len(set(ids)) == first["expected_count"]
    # A different scoring rule is a different manifest, never a relabel of this one.
    assert service.export(reference, STRUCTURED)["export_id"] != first["export_id"]
    assert service.load(first["export_id"], suites.root) == json.loads(
        json.dumps(first["manifest"])
    )
    assert suites.load(reference)["suite_id"] == reference["suite_id"]


def test_export_leaves_the_task_and_suite_untouched(frozen, tmp_path):
    service, session, suites, reference = frozen
    session = service.materialize_dataset(
        session.session_id, session.revision, evaluation_suite=reference
    )
    dump = json.dumps(
        service.load(session.session_id).model_dump(), sort_keys=True, ensure_ascii=False
    )
    path = suites.root / f"{reference['suite_id']}.json"
    suite_before = path.read_bytes()
    preview = BaselineExportService(tmp_path / "exports").export(
        reference, CLASSIFICATION, session=service.load(session.session_id)
    )
    assert preview["expected_count"] > 0
    assert (
        json.dumps(
            service.load(session.session_id).model_dump(), sort_keys=True, ensure_ascii=False
        )
        == dump
    )
    assert path.read_bytes() == suite_before
    assert set(json.loads(suite_before)["cases"]) == {"validation", "test"}


def test_stale_unbound_and_invalid_inputs_are_rejected(frozen, tmp_path):
    service, session, suites, reference = frozen
    exports = BaselineExportService(tmp_path / "exports")
    with pytest.raises(ValueError):
        exports.preview({"root": str(suites.root), "suite_id": "0" * 64}, CLASSIFICATION)
    with pytest.raises(ValueError):
        exports.preview({**reference, "root": str(tmp_path / "missing")}, CLASSIFICATION)
    # Frozen after materialization, the dataset is not bound yet: the same data and
    # recipe are what make the suite this task's.
    exports.preview(reference, CLASSIFICATION, session=service.load(session.session_id))
    other = _confirmed(
        IntakeService(tmp_path / "other"), [[f"x{i}", "y", f"other {i}", "甲"] for i in range(40)]
    )
    foreign = EvalSuiteService(tmp_path / "other-suites").freeze(other)
    with pytest.raises(ValueError):
        exports.preview(foreign, CLASSIFICATION, session=service.load(session.session_id))
    with pytest.raises(ValueError, match="结构化评分"):
        exports.preview(reference, EvaluationProtocol("json_fields_exact"))


def test_read_only_mode_previews_but_writes_nothing(frozen, tmp_path):
    _, _, _, reference = frozen
    exports = BaselineExportService(tmp_path / "exports", read_only=True)
    assert exports.preview(reference, CLASSIFICATION)["expected_count"] > 0
    with pytest.raises(PermissionError):
        exports.export(reference, CLASSIFICATION)
    assert not (tmp_path / "exports").exists()


def test_load_refuses_an_edited_or_missing_export(frozen, tmp_path):
    _, _, suites, reference = frozen
    exports = BaselineExportService(tmp_path / "exports")
    preview = exports.export(reference, CLASSIFICATION)
    files = export_files(exports.root, preview["export_id"])
    files["csv"].write_bytes(files["csv"].read_bytes().replace(b"007", b"7"))
    with pytest.raises(ValueError, match="已被修改"):
        exports.load(preview["export_id"], suites.root)
    with pytest.raises(ValueError, match="找不到"):
        exports.load("f" * 64, suites.root)


def test_values_a_spreadsheet_cannot_hold_still_leave_a_valid_csv(tmp_path):
    service = IntakeService(tmp_path / "intake")
    session = _confirmed(service, _rows(0, [["ctrl", "o-ctrl", "bad\x07bell", "类别丙"]]))
    suites = EvalSuiteService(tmp_path / "suites")
    reference = suites.freeze(session)
    exports = BaselineExportService(tmp_path / "exports")
    preview = exports.export(reference, CLASSIFICATION)
    files = export_files(exports.root, preview["export_id"])
    cases = suites.load(reference)["cases"]["validation"]
    bell = [case for case in cases if "\x07" in case["input"]]
    if bell:
        assert "未生成表格版" in preview["spreadsheet_note"]
        assert not files["xlsx"].exists()
    else:
        assert "spreadsheet_note" not in preview
    rows = _read(files["csv"])
    assert [row[2] for row in rows[1:]] == [case["input"] for case in cases]
    assert preview["expected_count"] == len(cases)
