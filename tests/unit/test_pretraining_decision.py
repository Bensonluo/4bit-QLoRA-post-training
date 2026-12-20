"""B5: a first pre-training decision, saved with its reasons and its basis."""

import json

import pytest

pytest.importorskip("datasets")
pytest.importorskip("transformers")

from src.workbench.baseline_scoring import BaselineScoringService
from src.workbench.pretraining_decision import (
    OUTCOMES,
    PretrainingDecisionService,
    decision_lines,
)
from tests.unit import test_baseline_scoring as scoring_tests

KEEP = "keep_current_process"
TRIAL = "run_small_trial"
UNKNOWN = "insufficient_evidence"


@pytest.fixture()
def frozen(tmp_path):
    workspace = scoring_tests.frozen.__wrapped__(tmp_path)
    workspace["decisions"] = PretrainingDecisionService(
        tmp_path / "decisions",
        scoring_root=tmp_path / "business-scoring",
        scores_root=workspace["scores"],
        suites_root=workspace["suites"],
        imports_root=workspace["imports_root"],
        exports_root=workspace["exports"],
    )
    return workspace


def _scored(frozen, answers):
    """Save returned answers and judge them; return the stored score."""
    imports = scoring_tests._imports(frozen)
    saved = imports.save(
        scoring_tests._export(frozen),
        "回答.csv",
        scoring_tests._csv(list(answers.items())),
        allow_incomplete=True,
    )
    return BaselineScoringService(frozen["scores"]).score(imports, saved["import_id"])


def _good_score(frozen):
    expected = scoring_tests._expected(frozen)
    return _scored(frozen, dict(zip(scoring_tests._ids(frozen), expected, strict=True)))


def _bad_score(frozen):
    return _scored(frozen, {})


def _keep(frozen, score, **extra):
    return {
        "outcome": KEEP,
        "reason": "现有规则在开发题上全部答对，不需要训练。",
        "evidence": {"kind": "baseline_score", "score_id": score["score_id"]},
        **extra,
    }


def test_an_adequate_rule_gives_a_durable_stop_without_starting_anything(frozen):
    service, decisions = frozen["service"], frozen["decisions"]
    score = _good_score(frozen)
    saved = decisions.save(service.load(frozen["session"].session_id), _keep(frozen, score))
    assert saved["outcome"] == KEEP and saved["state"] == "current"
    # Durable: reopening reads the same entry; saving it again adds no second one.
    loaded = decisions.latest(frozen["session"])
    assert loaded["decision_id"] == saved["decision_id"] and loaded["state"] == "current"
    again = decisions.save(service.load(frozen["session"].session_id), _keep(frozen, score))
    assert again["decision_id"] == saved["decision_id"]
    assert len(decisions.list_decisions(frozen["session"])) == 1
    assert len(list((frozen["decisions"].root).glob("*.json"))) == 1
    # Nothing was started, frozen or registered: no worker, no training record,
    # no iteration, no acceptance term.
    assert not (frozen["service"].root.parent / "training").exists()
    assert not (frozen["service"].root.parent / "acceptance").exists()
    assert not (frozen["service"].root.parent / "iterations").exists()
    assert saved["success_criteria"]["frozen"] is False
    lines = decision_lines(loaded)
    assert any("不启动训练" in line for line in lines)
    assert any("4/4" in line for line in lines)


def test_a_gap_leads_to_a_small_trial_with_criteria_stated_before_compute(frozen):
    service, decisions = frozen["service"], frozen["decisions"]
    score = _bad_score(frozen)
    draft = decisions.success_draft(service.load(frozen["session"].session_id), score)
    # The draft shows the measured current process and no invented target.
    assert draft["current_process"] == {"correct": 0, "returned": 0, "expected": 4}
    assert draft["target"] is None and draft["frozen"] is False
    content = {
        "outcome": TRIAL,
        "reason": "现有规则 4 题全部没有返回，输入格式比规则预期的多。",
        "evidence": {"kind": "baseline_score", "score_id": score["score_id"]},
        "intended_improvement": "用 200 条已标注记录做小规模训练，看能否返回并答对这些输入。",
        "target": "开发题答对不低于 3/4，且返回不少于 4/4。",
        "unacceptable_regression": None,
        "cost_assumptions": None,
    }
    saved = decisions.save(service.load(frozen["session"].session_id), content)
    assert saved["outcome"] == TRIAL
    assert saved["success_criteria"]["target"] == content["target"]
    # Unknown states stay unknown; nothing is filled in for the user.
    assert saved["unacceptable_regression"] == {"state": "unknown"}
    assert saved["cost_assumptions"] == {"state": "unknown"}
    assert any("继续训练前检查" in line for line in decision_lines(saved))


@pytest.mark.parametrize(
    ("missing", "message"),
    [
        ("evidence", "先取得一份现有流程评分"),
        ("intended_improvement", "想验证什么"),
        ("target", "成功标准"),
    ],
)
def test_a_trial_without_its_parts_is_refused_with_the_missing_part(frozen, missing, message):
    service, decisions = frozen["service"], frozen["decisions"]
    score = _bad_score(frozen)
    content = {
        "outcome": TRIAL,
        "reason": "有差距。",
        "evidence": {"kind": "baseline_score", "score_id": score["score_id"]},
        "intended_improvement": "小规模训练",
        "target": "3/4",
    }
    content[missing] = None
    with pytest.raises(ValueError, match=message):
        decisions.save(service.load(frozen["session"].session_id), content)
    assert decisions.latest(frozen["session"]) is None


def test_insufficient_evidence_names_what_is_missing_and_the_next_check(frozen):
    service, decisions = frozen["service"], frozen["decisions"]
    content = {
        "outcome": UNKNOWN,
        "reason": "还没有现有流程的作答。",
        "missing_item": "现有流程在这 4 道开发题上的答案",
        "next_check": "把开发题导出交给现有流程作答并导入。",
    }
    saved = decisions.save(service.load(frozen["session"].session_id), content)
    assert saved["evidence"] == {"kind": "none"}
    assert saved["success_criteria"]["current_process"] is None
    with pytest.raises(ValueError, match="缺什么"):
        decisions.save(service.load(frozen["session"].session_id), {**content, "missing_item": " "})
    with pytest.raises(ValueError, match="下一步核查"):
        decisions.save(service.load(frozen["session"].session_id), {**content, "next_check": None})


def test_evidence_must_be_a_real_score_of_this_task(frozen):
    service, decisions = frozen["service"], frozen["decisions"]
    session = service.load(frozen["session"].session_id)
    with pytest.raises(ValueError, match="评分记录不存在"):
        decisions.save(session, _keep(frozen, {"score_id": "0" * 64}))
    with pytest.raises(ValueError, match="先取得一份现有流程评分"):
        decisions.save(session, {**_keep(frozen, {"score_id": "x"}), "evidence": None})
    with pytest.raises(ValueError, match="理由"):
        decisions.save(
            session,
            {**_keep(frozen, _good_score(frozen)), "reason": "   "},
        )


def test_a_changed_mapping_or_rule_makes_the_old_decision_history(frozen, monkeypatch):
    service, decisions = frozen["service"], frozen["decisions"]
    saved = decisions.save(
        service.load(frozen["session"].session_id), _keep(frozen, _good_score(frozen))
    )
    assert saved["state"] == "current"
    # The input meaning changes: the recipe no longer maps the same way.
    changed = service.load(frozen["session"].session_id).model_copy(deep=True)
    changed.analysis.recipe.instruction = "换成另一种问法"
    historical = decisions.latest(changed)
    assert historical["decision_id"] == saved["decision_id"]
    assert historical["state"] == "historical" and "输入含义" in historical["stale_reason"]
    assert any("已成历史" in line for line in decision_lines(historical))
    assert not any("不启动训练" in line for line in decision_lines(historical))
    # A new decision is needed; the old entry stays readable and unchanged.
    assert decisions.list_decisions(changed)[0]["state"] == "historical"
    # The judging rule changes: scores and the decision built on them no longer apply.
    monkeypatch.setattr(PretrainingDecisionService, "rule_digest", lambda self, session: "f" * 64)
    assert decisions.latest(frozen["session"])["stale_reason"].startswith("评分规则")
    monkeypatch.undo()
    # Another suite replaces the frozen questions.
    replaced = service.load(frozen["session"].session_id).model_copy(deep=True)
    replaced.dataset.evaluation_suite = {
        **frozen["reference"],
        "suite_id": "e" * 64,
    }
    replaced_state = decisions.latest(replaced)
    assert replaced_state["state"] == "historical" and "评测题" in replaced_state["stale_reason"]


def test_reloading_writes_nothing_and_an_edited_entry_is_refused(frozen):
    service, decisions = frozen["service"], frozen["decisions"]
    session = service.load(frozen["session"].session_id)
    saved = decisions.save(session, _keep(frozen, _good_score(frozen)))
    before = {path.name: path.read_bytes() for path in decisions.root.iterdir()}
    for _ in range(3):
        assert decisions.latest(session)["decision_id"] == saved["decision_id"]
    assert {path.name: path.read_bytes() for path in decisions.root.iterdir()} == before
    path = next(decisions.root.glob(f"*-{saved['decision_id'][:16]}.json"))
    record = json.loads(path.read_text(encoding="utf-8"))
    record["content"]["reason"] = "改过的理由"
    path.write_text(json.dumps(record, ensure_ascii=False), encoding="utf-8")
    with pytest.raises(ValueError, match="不一致"):
        decisions.get(saved["decision_id"])
    assert decisions.latest(session) is None


def test_a_new_decision_becomes_the_latest_and_keeps_the_old_one(frozen):
    service, decisions = frozen["service"], frozen["decisions"]
    session = service.load(frozen["session"].session_id)
    first = decisions.save(session, _keep(frozen, _good_score(frozen)))
    second = decisions.save(
        session,
        {
            "outcome": "improve_data",
            "reason": "答案字段里有空白。",
            "evidence": None,
        },
    )
    assert first["decision_id"] != second["decision_id"]
    listed = decisions.list_decisions(session)
    assert [item["outcome"] for item in listed] == ["improve_data", KEEP]
    assert decisions.latest(session)["decision_id"] == second["decision_id"]
    assert set(OUTCOMES) == {
        KEEP,
        TRIAL,
        UNKNOWN,
        "improve_data",
        "revise_prompt_or_rule",
    }
    with pytest.raises(ValueError, match="决定"):
        decisions.save(session, {"outcome": "deploy", "reason": "x"})


def test_display_mode_reads_and_refuses_to_write(frozen):
    service = frozen["service"]
    session = service.load(frozen["session"].session_id)
    score = _good_score(frozen)
    reader = PretrainingDecisionService(
        frozen["service"].root.parent / "ro-decisions",
        scoring_root=frozen["decisions"].scoring_root,
        scores_root=frozen["scores"],
        suites_root=frozen["suites"],
        imports_root=frozen["imports_root"],
        exports_root=frozen["exports"],
        read_only=True,
    )
    with pytest.raises(PermissionError):
        reader.save(session, _keep(frozen, score))
    assert not reader.root.exists()
    assert reader.latest(session) is None
    writer = PretrainingDecisionService(
        frozen["decisions"].root,
        scoring_root=frozen["decisions"].scoring_root,
        scores_root=frozen["scores"],
        suites_root=frozen["suites"],
        imports_root=frozen["imports_root"],
        exports_root=frozen["exports"],
    )
    writer.save(session, _keep(frozen, score))
    viewing = PretrainingDecisionService(
        frozen["decisions"].root,
        scoring_root=frozen["decisions"].scoring_root,
        scores_root=frozen["scores"],
        suites_root=frozen["suites"],
        imports_root=frozen["imports_root"],
        exports_root=frozen["exports"],
        read_only=True,
    )
    assert viewing.latest(session)["state"] == "current"


def test_saving_records_the_initial_decision_milestone_once(frozen):
    service = frozen["service"]
    session = service.load(frozen["session"].session_id)
    calls = []
    hooked = PretrainingDecisionService(
        frozen["decisions"].root,
        scoring_root=frozen["decisions"].scoring_root,
        scores_root=frozen["scores"],
        suites_root=frozen["suites"],
        imports_root=frozen["imports_root"],
        exports_root=frozen["exports"],
        on_saved=lambda sid: calls.append(sid),
    )
    hooked.save(session, _keep(frozen, _good_score(frozen)))
    hooked.save(session, _keep(frozen, _good_score(frozen)))
    assert calls == [session.session_id]


def test_decision_rejects_foreign_task_and_changed_baseline(frozen):
    decisions, session = frozen["decisions"], frozen["session"]
    score = _good_score(frozen)
    foreign = session.model_copy(update={"session_id": "foreign"})
    with pytest.raises(ValueError, match="不属于当前任务"):
        decisions.save(foreign, _keep(frozen, score))
    saved = decisions.save(session, _keep(frozen, score))
    (frozen["exports"] / f"{score['export_id']}.csv").write_bytes(b"edited")
    assert decisions.latest(session)["state"] == "historical"
    assert decisions.available_scores(session) == []
    record_path = next(decisions.root.glob(f"*-{saved['decision_id'][:16]}.json"))
    record = json.loads(record_path.read_text())
    record["success_criteria"]["frozen"] = True
    record_path.write_text(json.dumps(record))
    with pytest.raises(ValueError, match="不一致"):
        decisions.get(saved["decision_id"])


def test_decision_reopens_cost_assumptions_with_measured_inputs(frozen):
    from src.workbench.workload_cost import compare_workload_cost
    from tests.unit.test_workload_cost import CANDIDATE, CURRENT

    decisions, session = frozen["decisions"], frozen["session"]
    account = compare_workload_cost(
        600, "月", [CURRENT, CANDIDATE], current="current", candidate="candidate"
    )
    decisions.save(
        session, _keep(frozen, _good_score(frozen), cost_assumptions={"workload": account})
    )
    lines = decision_lines(decisions.latest(session))
    assert any("450.0 分钟" in line and "0.48 元" in line for line in lines)
    assert any("600 条" in line for line in lines)
