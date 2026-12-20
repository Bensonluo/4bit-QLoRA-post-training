"""Freezing and selecting an immutable suite through real CLI commands."""

import csv
import io
import json
import re
import subprocess
import sys
from pathlib import Path

from src.workbench.baseline_export import export_files
from src.workbench.evaluation_suites import EvalSuiteService
from src.workbench.intake_service import IntakeService
from tests.unit.test_data_materialize import FULL, _full

CLI = Path(__file__).resolve().parents[2] / "scripts/data_intake.py"


def invoke(service, suite_root, *args):
    return subprocess.run(
        [
            sys.executable,
            str(CLI),
            "--store",
            str(service.root),
            "--suite-root",
            str(suite_root),
            *map(str, args),
        ],
        capture_output=True,
        text=True,
        check=False,
    )


def test_cli_freezes_original_questions_and_materializes_with_same_suite(tmp_path):
    service = IntakeService(tmp_path / "intake")
    session = _full(service)
    session = service.materialize_dataset(session.session_id, session.revision)
    original_version = session.dataset.version
    root = tmp_path / "suites"
    result = invoke(
        service, root, "suite-freeze", session.session_id, "--revision", session.revision
    )
    assert result.returncode == 0, result.stderr
    ref = json.loads(result.stdout)
    assert len(ref["suite_id"]) == 64
    assert set(ref["case_counts"]) == {"validation", "test"}
    # 与其他业务子命令同口径：stdout 纯 JSON，stderr 追加题集人话摘要。
    assert "这套固定题集含开发题" in result.stderr
    assert "原评分题不能修改" in result.stderr
    assert "不代表业务效果达标" in result.stderr
    assert service.load(session.session_id).dataset.version == original_version
    shown = invoke(service, root, "suite-show", ref["suite_id"])
    assert shown.returncode == 0, shown.stderr
    assert ref["suite_id"] in shown.stdout
    assert "原开发/最终测试评分题固定" in shown.stderr
    assert "锚定数据版本" in shown.stderr
    materialized = invoke(
        service,
        root,
        "materialize",
        session.session_id,
        "--revision",
        session.revision,
        "--suite-id",
        ref["suite_id"],
    )
    assert materialized.returncode == 0, materialized.stderr
    updated = json.loads(materialized.stdout)
    assert updated["dataset"]["evaluation_suite"]["suite_id"] == ref["suite_id"]
    assert updated["dataset"]["evaluation_suite"]["cases_digest"] == ref["cases_digest"]


def test_cli_suite_freeze_rejects_stale_revision(tmp_path):
    service = IntakeService(tmp_path / "intake")
    session = _full(service)
    session = service.materialize_dataset(session.session_id, session.revision)
    result = invoke(
        service,
        tmp_path / "suites",
        "suite-freeze",
        session.session_id,
        "--revision",
        session.revision + 1,
    )
    assert result.returncode == 2
    assert "任务已更新" in result.stderr


def test_cli_exports_only_frozen_development_inputs(tmp_path):
    service = IntakeService(tmp_path / "intake")
    session = _full(service)
    session = service.materialize_dataset(session.session_id, session.revision)
    root = tmp_path / "suites"
    exports = tmp_path / "exports"

    def run(*args):
        return invoke(service, root, "--export-root", str(exports), *args)

    frozen = run("suite-freeze", session.session_id, "--revision", session.revision)
    assert frozen.returncode == 0, frozen.stderr
    reference = json.loads(frozen.stdout)
    unknown = run("baseline-export", "0" * 64)
    assert unknown.returncode == 2 and "找不到这套固定评测题" in unknown.stderr
    result = run("baseline-export", reference["suite_id"])
    assert result.returncode == 0, result.stderr
    preview = json.loads(result.stdout)
    assert preview["expected_count"] == reference["case_counts"]["validation"] == 1
    assert "最终测试题" in result.stderr
    files = export_files(exports, preview["export_id"])
    text = files["csv"].read_text(encoding="utf-8-sig")
    rows = list(csv.reader(io.StringIO(text, newline="")))
    suite = json.loads((root / f"{reference['suite_id']}.json").read_text())
    development = suite["cases"]["validation"]
    assert rows == [["case_id", "instruction", "input"]] + [
        [case["case_id"], case["instruction"], case["input"]] for case in development
    ]
    everything = text + files["manifest"].read_text()
    assert not [case for case in suite["cases"]["test"] if case["input"] in everything]
    assert not [case for case in development if case["output"] in everything]
    shown = run("baseline-show", preview["export_id"])
    assert shown.returncode == 0, shown.stderr
    assert json.loads(shown.stdout)["export_id"] == preview["export_id"]
    # A dataset frozen after materialization is not bound yet; the same task may export.
    same = run(
        "baseline-export",
        reference["suite_id"],
        "--session-id",
        session.session_id,
        "--revision",
        session.revision,
    )
    assert same.returncode == 0, same.stderr
    assert json.loads(same.stdout)["export_id"] == preview["export_id"]
    # Another task's suite does not fit this task's data and recipe.
    other = IntakeService(tmp_path / "other-intake")
    other_data = re.sub(rb"(c\d,o\d,)([a-g])(,yes)", rb"\1other-\2\2\3", FULL)
    other_session = _full(other, data=other_data)
    other_session = other.materialize_dataset(other_session.session_id, other_session.revision)
    foreign = EvalSuiteService(root).freeze(other_session)
    assert foreign["suite_id"] != reference["suite_id"]
    stale = run(
        "baseline-export",
        foreign["suite_id"],
        "--session-id",
        session.session_id,
        "--revision",
        session.revision,
    )
    assert stale.returncode == 2


def test_cli_aligns_returned_predictions_with_one_export(tmp_path):
    from src.workbench.baseline_export import export_files
    from src.workbench.intake_service import IntakeService

    service = IntakeService(tmp_path / "intake")
    session = _full(service)
    session = service.materialize_dataset(session.session_id, session.revision)
    root = tmp_path / "suites"
    exports = tmp_path / "exports"
    imports = tmp_path / "imports"

    def run(*args):
        return invoke(
            service,
            root,
            "--export-root",
            str(exports),
            "--import-root",
            str(imports),
            *args,
        )

    reference = json.loads(
        run("suite-freeze", session.session_id, "--revision", session.revision).stdout
    )
    preview = json.loads(run("baseline-export", reference["suite_id"]).stdout)
    case_id = _cells(export_files(exports, preview["export_id"])["csv"])[0]
    answers = tmp_path / "answers.csv"
    incomplete = tmp_path / "incomplete.csv"
    answers.write_text(f"case_id,prediction\n{case_id},同意\n")
    incomplete.write_text("case_id,prediction\n")
    refused = run("baseline-import", preview["export_id"], str(incomplete))
    assert refused.returncode == 2 and "不完整" in refused.stderr
    assert not imports.exists()
    result = run("baseline-import", preview["export_id"], str(answers), "--label", "销售表格")
    assert result.returncode == 0, result.stderr
    saved = json.loads(result.stdout)
    assert saved["complete"] and saved["predictions"] == {case_id: "同意"}
    assert saved["operator"] == {"label": "销售表格"}
    again = run("baseline-import", preview["export_id"], str(answers))
    assert json.loads(again.stdout)["import_id"] == saved["import_id"]
    listed = run("baseline-list")
    assert [row["import_id"] for row in json.loads(listed.stdout)] == [saved["import_id"]]


def _cells(path):
    return [
        row["case_id"]
        for row in csv.DictReader(io.StringIO(path.read_text(encoding="utf-8-sig"), newline=""))
    ]
