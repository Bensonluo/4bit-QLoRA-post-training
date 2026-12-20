"""B4 CLI round trip: rule answers, scoring, comparison and workload cost."""

import json
import subprocess
import sys
from pathlib import Path

import pytest

pytest.importorskip("datasets")
pytest.importorskip("transformers")

from src.workbench.baseline_export import export_files
from src.workbench.intake_service import IntakeService
from tests.unit.test_full_data import FULL, approved

CLI = Path(__file__).resolve().parents[2] / "scripts/data_intake.py"


def _ready(service):
    session = approved(service)
    session = service.validate_full_data(session.session_id, session.revision, "full.csv", FULL)
    session = service.confirm_full_data(session.session_id, session.revision)
    return service.materialize_dataset(session.session_id, session.revision)


def _run(service, roots, *args):
    options = [str(item) for name, value in roots.items() for item in (f"--{name}", value)]
    return subprocess.run(
        [sys.executable, str(CLI), "--store", str(service.root), *options, *map(str, args)],
        capture_output=True,
        text=True,
        check=False,
    )


@pytest.fixture()
def exported(tmp_path):
    service = IntakeService(tmp_path / "intake")
    session = _ready(service)
    roots = {
        "suite-root": tmp_path / "suites",
        "export-root": tmp_path / "exports",
        "import-root": tmp_path / "imports",
        "baseline-score-root": tmp_path / "scores",
        "evaluation-root": tmp_path / "evaluations",
    }
    frozen = _run(
        service, roots, "suite-freeze", session.session_id, "--revision", session.revision
    )
    reference = json.loads(frozen.stdout)
    result = _run(service, roots, "baseline-export", reference["suite_id"])
    assert result.returncode == 0, result.stderr
    return service, roots, json.loads(result.stdout)


def test_rule_answers_are_scored_listed_and_stay_process_evidence(exported):
    service, roots, preview = exported
    result = _run(service, roots, "baseline-rule", preview["export_id"], "客[户户]")
    assert result.returncode == 0, result.stderr
    score = json.loads(result.stdout)["score"]
    assert score["method"] == "process_comparison" and score["model_run"] is None
    assert score["summary"]["expected"] == preview["expected_count"]
    assert "不作为模型来源" in result.stderr
    listed = json.loads(_run(service, roots, "baseline-scores").stdout)
    assert [item["score_id"] for item in listed] == [score["score_id"]]
    again = json.loads(
        _run(service, roots, "baseline-score", json.loads(result.stdout)["import_id"]).stdout
    )
    assert again == score
    # Nothing about this path touched the model evaluation store.
    assert not roots["evaluation-root"].exists()


def test_comparison_without_a_report_is_labelled_and_a_missing_one_is_refused(exported):
    service, roots, preview = exported
    score = json.loads(_run(service, roots, "baseline-rule", preview["export_id"], "x").stdout)[
        "score"
    ]
    alone = _run(service, roots, "baseline-compare", score["score_id"])
    assert alone.returncode == 0, alone.stderr
    compared = json.loads(alone.stdout)
    assert compared["model"] is None and compared["difference"] is None
    assert "尚未指定同题的模型评测报告" in alone.stderr
    missing = _run(
        service, roots, "baseline-compare", score["score_id"], "--evaluation-id", "0" * 32
    )
    assert missing.returncode == 2 and "找不到这个业务评测报告" in missing.stderr
    invalid = _run(service, roots, "baseline-score", "not-an-id")
    assert invalid.returncode == 2 and "无效" in invalid.stderr


COMPLETE_COST = (
    "--current-seconds-per-item",
    "30",
    "--current-tokens-per-item",
    "0",
    "--current-price",
    "0",
    "--current-review-rate",
    "0.2",
    "--current-seconds-per-review",
    "120",
    "--current-rework-rate",
    "0",
    "--current-seconds-per-rework",
    "0",
    "--current-setup-minutes",
    "0",
    "--candidate-seconds-per-item",
    "3",
    "--candidate-tokens-per-item",
    "400",
    "--candidate-price",
    "2",
    "--candidate-review-rate",
    "0.1",
    "--candidate-seconds-per-review",
    "120",
    "--candidate-rework-rate",
    "0",
    "--candidate-seconds-per-rework",
    "0",
    "--candidate-setup-minutes",
    "240",
)


def test_workload_cost_states_missing_inputs_and_never_claims_a_return(tmp_path):
    service = IntakeService(tmp_path / "intake")
    complete = _run(
        service, {}, "baseline-cost", "--items", "600", "--period", "月", *COMPLETE_COST
    )
    assert complete.returncode == 0, complete.stderr
    account = json.loads(complete.stdout)
    assert account["difference"]["state"] == "complete"
    assert account["difference"]["candidate_minus_current"]["measured_minutes"] < 0
    partial = _run(
        service,
        {},
        "baseline-cost",
        "--items",
        "600",
        "--current-seconds-per-item",
        "30",
        "--candidate-seconds-per-item",
        "3",
    )
    assert partial.returncode == 0, partial.stderr
    account = json.loads(partial.stdout)
    assert account["difference"]["candidate_minus_current"] is None
    assert "未提供" in partial.stderr and "不给回报结论" in partial.stderr
    invalid = _run(service, {}, "baseline-cost", "--items", "0")
    assert invalid.returncode == 2 and "条数" in invalid.stderr


def test_returned_files_go_through_score(tmp_path, exported):
    service, roots, preview = exported
    files = export_files(roots["export-root"], preview["export_id"])
    lines = files["csv"].read_text(encoding="utf-8-sig").splitlines()
    answers = tmp_path / "回答.csv"
    # Every answer blank: kept in the denominator and counted apart.
    answers.write_text(
        "\n".join(["case_id,prediction", *(f"{line.split(',')[0]}," for line in lines[1:])]),
        encoding="utf-8",
    )
    saved = _run(
        service, roots, "baseline-import", preview["export_id"], answers, "--allow-incomplete"
    )
    assert saved.returncode == 0, saved.stderr
    scored = _run(service, roots, "baseline-score", json.loads(saved.stdout)["import_id"])
    assert scored.returncode == 0, scored.stderr
    score = json.loads(scored.stdout)
    assert score["summary"]["counts"]["blank"] == len(lines) - 1 == score["summary"]["expected"]


def test_decisions_are_saved_listed_and_stay_local(exported, tmp_path):
    service, roots, preview = exported
    roots = {**roots, "decision-root": tmp_path / "decisions"}
    session = service.load(service.list_sessions()[0].session_id)
    scored = _run(service, roots, "baseline-rule", preview["export_id"], "客[户户]")
    assert scored.returncode == 0, scored.stderr
    score = json.loads(scored.stdout)["score"]
    identity = ("--session-id", session.session_id, "--revision", str(session.revision))

    def decide(*args):
        return _run(service, roots, "decision-save", *identity, *args)

    choice = (
        "--outcome",
        "keep_current_process",
        "--reason",
        "现有规则答对了全部开发题。",
        "--score-id",
        score["score_id"],
    )
    stopped = decide(*choice)
    assert stopped.returncode == 0, stopped.stderr
    saved = json.loads(stopped.stdout)
    assert saved["state"] == "current" and "不启动训练" in stopped.stderr
    # The same decision saved again is the same entry.
    assert json.loads(decide(*choice).stdout)["decision_id"] == saved["decision_id"]
    listed = json.loads(_run(service, roots, "decision-list", *identity).stdout)
    assert [item["decision_id"] for item in listed] == [saved["decision_id"]]
    assert "不启动训练" in _run(service, roots, "decision-latest", *identity).stderr
    # A trial without its parts is refused with the missing part; so is a stale revision.
    refused = decide(
        "--outcome", "run_small_trial", "--reason", "有差距。", "--score-id", score["score_id"]
    )
    assert refused.returncode == 2 and "想验证什么" in refused.stderr
    stale = _run(
        service,
        roots,
        "decision-latest",
        "--session-id",
        session.session_id,
        "--revision",
        str(session.revision + 1),
    )
    assert stale.returncode == 2 and "任务已更新" in stale.stderr
    assert not roots["evaluation-root"].exists()
    assert not (tmp_path / "training").exists()


def test_cli_infers_open_review_for_a_generation_task(tmp_path):
    from src.workbench.baseline_analysis import propose_baseline_analysis
    from src.workbench.evaluation_suites import EvalSuiteService
    from tests.unit.keyless_confirmation import confirm_inputs

    examples = CLI.parent.parent / "data/custom/examples"
    service = IntakeService(tmp_path / "intake")
    session = service.create(
        "回答客户问题",
        "generation_qa_sample.csv",
        (examples / "generation_qa_sample.csv").read_bytes(),
    )
    analysis = propose_baseline_analysis(session, target_column="标准答复", group_columns=("编号",))
    session = confirm_inputs(service, session, analysis)
    session = service.apply_analysis(session, analysis, model="baseline-deterministic")
    session = service.confirm(session.session_id, session.revision)
    session = service.validate_full_data(
        session.session_id,
        session.revision,
        "generation_qa_full.csv",
        (examples / "generation_qa_full.csv").read_bytes(),
    )
    session = service.confirm_full_data(session.session_id, session.revision)
    session = service.materialize_dataset(session.session_id, session.revision)
    roots = {"suite-root": tmp_path / "suites", "export-root": tmp_path / "exports"}
    suite = EvalSuiteService(roots["suite-root"]).freeze(session)
    result = _run(service, roots, "baseline-export", suite["suite_id"])
    assert result.returncode == 0, result.stderr
    assert json.loads(result.stdout)["manifest"]["protocol"]["scorer"] == "open_review"
