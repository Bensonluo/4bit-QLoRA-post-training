"""B2: returned predictions align strictly with one development export."""

import csv
import io
import random

import pytest

from src.workbench.baseline_export import BaselineExportService
from src.workbench.baseline_import import BaselineImportService
from src.workbench.business_evaluation import EvaluationProtocol
from src.workbench.evaluation_suites import EvalSuiteService
from src.workbench.intake_service import IntakeService
from tests.unit.test_baseline_export import _confirmed

CLASSIFICATION = EvaluationProtocol("classification_exact")
STRUCTURED = EvaluationProtocol("json_fields_exact", fields=("类别",))


def _csv(rows):
    buffer = io.StringIO(newline="")
    csv.writer(buffer, lineterminator="\n").writerows([["case_id", "prediction"], *rows])
    return buffer.getvalue().encode("utf-8-sig")


@pytest.fixture
def exported(tmp_path):
    """One export with exactly four development cases and four final-test cases."""
    rows = [
        [f"c{index}", f"o{index}", f"text {index:02d}", "类别甲" if index % 3 else "类别乙"]
        for index in range(40)
    ]
    service = IntakeService(tmp_path / "intake")
    session = _confirmed(service, rows)
    suites = EvalSuiteService(tmp_path / "suites")
    reference = suites.freeze(session)
    manifest = suites.load(reference)
    assert reference["case_counts"] == {"validation": 4, "test": 4}
    preview = BaselineExportService(tmp_path / "exports").export(reference, CLASSIFICATION)
    cases = manifest["cases"]["validation"]
    return {
        "exports": tmp_path / "exports",
        "suites": tmp_path / "suites",
        "export_id": preview["export_id"],
        "ids": [case["case_id"] for case in cases],
        "test_ids": [case["case_id"] for case in manifest["cases"]["test"]],
        "reference": reference,
    }


def _service(tmp_path, exported, **options):
    return BaselineImportService(
        tmp_path / "imports",
        exported["suites"],
        exports_root=exported["exports"],
        **options,
    )


def _answers(ids):
    return {case_id: f"类别-{index}" for index, case_id in enumerate(ids)}


def test_shuffled_rows_align_exactly_and_resubmission_is_idempotent(tmp_path, exported):
    service = _service(tmp_path, exported)
    answers = _answers(exported["ids"])
    rows = list(answers.items())
    random.Random(7).shuffle(rows)
    data = _csv(rows)
    preview = service.preview(exported["export_id"], "回答.csv", data)
    assert preview["import_id"] and not preview["rejected"] and preview["problems"] == []
    assert preview["complete"] and preview["aligned_count"] == preview["expected_count"] == 4
    assert not (tmp_path / "imports").exists()
    saved = service.save(exported["export_id"], "回答.csv", data, label="销售表格")
    assert saved["predictions"] == answers
    assert saved["method"] == "process_comparison" and saved["operator"] == {"label": "销售表格"}
    assert saved["source"]["name"] == "回答.csv"
    path = tmp_path / "imports" / f"{saved['import_id']}.json"
    before = path.read_bytes()
    again = service.save(
        exported["export_id"], "另存.csv", _csv(list(reversed(list(answers.items()))))
    )
    assert again == saved and path.read_bytes() == before
    assert [row["import_id"] for row in service.list_imports()] == [saved["import_id"]]


def test_blank_and_omitted_predictions_stay_in_the_denominator(tmp_path, exported):
    service = _service(tmp_path, exported)
    answers = _answers(exported["ids"])
    ids = exported["ids"]
    data = _csv([[ids[0], answers[ids[0]]], [ids[1], "  "], [ids[3], ""]])
    preview = service.preview(exported["export_id"], "回答.csv", data)
    assert (preview["aligned_count"], preview["blank_count"], preview["missing_count"]) == (
        3,
        2,
        1,
    )
    assert preview["expected_count"] == 4 and not preview["complete"] and not preview["rejected"]
    with pytest.raises(ValueError, match="不完整"):
        service.save(exported["export_id"], "回答.csv", data)
    assert service.list_imports() == []
    saved = service.save(exported["export_id"], "回答.csv", data, allow_incomplete=True)
    assert saved["predictions"] == {
        ids[0]: answers[ids[0]],
        ids[1]: "",
        ids[2]: None,
        ids[3]: "",
    }
    assert saved["expected_count"] == 4 and saved["aligned_count"] == 3


def test_duplicates_and_foreign_ids_are_rejected_without_touching_evidence(tmp_path, exported):
    service = _service(tmp_path, exported)
    answers = _answers(exported["ids"])
    ids = exported["ids"]
    good = service.save(exported["export_id"], "好.csv", _csv(list(answers.items())))
    path = tmp_path / "imports" / f"{good['import_id']}.json"
    before = path.read_bytes()
    foreign = "e" * 64
    bad = _csv(
        [[case_id, "x"] for case_id in ids[:1]]
        + [[case_id, "x"] for case_id in ids[:1]]
        + [[foreign, "x"], [exported["test_ids"][0], "x"]]
    )
    preview = service.preview(exported["export_id"], "坏.csv", bad)
    assert preview["rejected"]
    assert len(preview["problems"]) == 1 + 3 and preview["problems"][1].startswith("第 3 行")
    with pytest.raises(ValueError, match="重复出现"):
        service.save(exported["export_id"], "坏.csv", bad, allow_incomplete=True)
    assert path.read_bytes() == before and len(service.list_imports()) == 1
    # A foreign ID and a final-test ID read the same: the test set is not revealed.
    for case_id in (foreign, exported["test_ids"][0]):
        one = service.preview(exported["export_id"], "x.csv", _csv([[case_id, "x"]]))
        assert one["problems"] == [
            "共 1 处问题，按文件顺序列出前 1 处：",
            "第 2 行的 case_id 不属于这份导出的开发题。",
        ]


def test_more_than_five_problems_are_bounded_in_source_order(tmp_path, exported):
    service = _service(tmp_path, exported)
    rows = [[f"{index:064x}", "x"] for index in range(9)]
    preview = service.preview(exported["export_id"], "x.csv", _csv(rows))
    assert len(preview["problems"]) == 6 and "第 10 行" not in preview["problems"][-1]
    assert preview["problems"][1].startswith("第 2 行") and preview["problems"][-1].startswith(
        "第 6 行"
    )


def test_unreadable_files_cannot_replace_valid_evidence(tmp_path, exported):
    service = _service(tmp_path, exported)
    answers = _answers(exported["ids"])
    good = service.save(exported["export_id"], "好.csv", _csv(list(answers.items())))
    before = (tmp_path / "imports" / f"{good['import_id']}.json").read_bytes()
    wide = _csv([list(answers.values())[:2]])
    broken = b'case_id,prediction\n"a,b\n'
    header = ",".join(["case_id", "prediction", "prediction"]).encode() + b"\n"
    files = {
        "空.csv": b"",
        "乱码.csv": b"\xff\xfe\x00case",
        "表头.csv": b"case_id,answer\n" + b"x,y\n",
        "重复列.csv": header + b"x,y\n",
        "缺列.csv": wide,
        "引号.csv": broken,
        "类型.txt": _csv(list(answers.items())),
        "超大.csv": b"a" * (16 * 1024 * 1024 + 1),
    }
    for name, data in files.items():
        with pytest.raises(ValueError):
            service.save(exported["export_id"], name, data, allow_incomplete=True)
    with pytest.raises(ValueError, match="远多于"):
        service.save(
            exported["export_id"],
            "超行.csv",
            _csv([[f"{index:064x}", "x"] for index in range(500)]),
            allow_incomplete=True,
        )
    assert (tmp_path / "imports" / f"{good['import_id']}.json").read_bytes() == before
    assert len(service.list_imports()) == 1


def test_stale_manifests_and_other_rules_need_a_fresh_comparison(tmp_path, exported):
    service = _service(tmp_path, exported)
    answers = _answers(exported["ids"])
    data = _csv(list(answers.items()))
    first = service.save(exported["export_id"], "a.csv", data)
    structured = BaselineExportService(exported["exports"]).export(
        exported["reference"], STRUCTURED
    )
    second = service.save(structured["export_id"], "a.csv", data)
    assert second["import_id"] != first["import_id"]
    assert second["protocol"] != first["protocol"] and second["suite_id"] == first["suite_id"]
    with pytest.raises(ValueError, match="找不到"):
        service.preview("f" * 64, "a.csv", data)
    files = exported["exports"] / f"{exported['export_id']}.csv"
    files.write_bytes(files.read_bytes().replace(b"case_id", b"case_ld"))
    with pytest.raises(ValueError, match="已被修改"):
        service.preview(exported["export_id"], "a.csv", data)
    (exported["suites"] / f"{exported['reference']['suite_id']}.json").unlink()
    with pytest.raises(ValueError):
        service.preview(exported["export_id"], "a.csv", data)
    assert service.load(first["import_id"]) == first


def test_read_only_mode_previews_and_writes_nothing(tmp_path, exported):
    service = _service(tmp_path, exported, read_only=True)
    data = _csv(list(_answers(exported["ids"]).items()))
    assert service.preview(exported["export_id"], "a.csv", data)["complete"]
    with pytest.raises(PermissionError):
        service.save(exported["export_id"], "a.csv", data)
    assert not (tmp_path / "imports").exists()


def test_case_ids_stay_strings_and_tampered_records_are_refused(tmp_path, exported):
    service = _service(tmp_path, exported)
    answers = _answers(exported["ids"])
    saved = service.save(exported["export_id"], "a.csv", _csv(list(answers.items())))
    assert all(isinstance(key, str) and len(key) == 64 for key in saved["predictions"])
    with pytest.raises(ValueError, match="无效"):
        service.load("../../etc")
    path = tmp_path / "imports" / f"{saved['import_id']}.json"
    path.write_text(path.read_text().replace('"aligned_count":4', '"aligned_count":3'))
    with pytest.raises(ValueError, match="逐题结果不一致"):
        service.load(saved["import_id"])
    path.write_text(path.read_text().replace("类别-0", "类别-9"))
    with pytest.raises(ValueError, match="身份不一致"):
        service.load(saved["import_id"])
    assert service.list_imports() == []


def test_all_returned_but_blank_requires_explicit_acceptance(tmp_path, exported):
    service = _service(tmp_path, exported)
    rows = [[case_id, " "] for case_id in exported["ids"]]
    preview = service.preview(exported["export_id"], "answers.csv", _csv(rows))
    assert preview["aligned_count"] == preview["blank_count"] == 4
    assert preview["missing_count"] == 0 and not preview["complete"]
    with pytest.raises(ValueError, match="不完整"):
        service.save(exported["export_id"], "answers.csv", _csv(rows))
    assert not service.root.exists()
