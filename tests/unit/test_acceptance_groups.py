"""Final acceptance counts independent business groups without exposing test content."""

import json
import sqlite3

import pytest

from src.workbench.acceptance import AcceptanceService, independent_group_count
from src.workbench.business_evaluation import EvaluationProtocol
from src.workbench.report_summary import summarize_acceptance
from tests.unit.test_acceptance import criteria, runtime
from tests.unit.test_acceptance import model_paths as model_paths
from tests.unit.test_data_materialize import SAMPLE, _analysis

pytest.importorskip("datasets")
pytest.importorskip("transformers")


def v09_task(tmp_path):
    from src.workbench.intake_service import IntakeService

    service = IntakeService(tmp_path / "intake")
    session = service.create("根据业务文本分类", "sample.csv", SAMPLE)
    session = service.apply_analysis(session, _analysis(["customer"]))
    session = service.confirm(session.session_id, session.revision)
    rows = ["customer,order,text,label"]
    for group in range(1, 5):
        for item in range(1, 5):
            rows.append(f"g{group},o{group}-{item},text-{group}-{item},yes")
    session = service.validate_full_data(
        session.session_id, session.revision, "full.csv", ("\n".join(rows) + "\n").encode()
    )
    session = service.confirm_full_data(session.session_id, session.revision)
    session = service.materialize_dataset(
        session.session_id,
        session.revision,
        registry_root=tmp_path / "registry",
        validation_fraction=0.25,
        test_fraction=0.5,
        seed=42,
    )
    return service, session


def test_connected_groups_follow_transitive_business_links_and_rendered_input():
    records = [
        {"input": "一", "metadata": {"group": {"customer": "a", "order": "1"}}},
        {"input": "二", "metadata": {"group": {"customer": "b", "order": "1"}}},
        {"input": "三", "metadata": {"group": {"customer": "b", "order": "2"}}},
        {"input": "四", "metadata": {"group": {"customer": "c", "order": "3"}}},
    ]
    assert independent_group_count(records, ["customer", "order"]) == 2
    records[3]["input"] = "一"
    assert independent_group_count(records, ["customer", "order"]) == 1
    assert independent_group_count(records, []) is None
    records[0]["metadata"]["group"]["order"] = None
    assert independent_group_count(records, ["customer", "order"]) is None


def update(service, identity, edit):
    with sqlite3.connect(service.database) as db:
        payload = db.execute("SELECT snapshot FROM acceptances WHERE id=?", (identity,)).fetchone()[
            0
        ]
        record = json.loads(payload)
        edit(record)
        db.execute("UPDATE acceptances SET snapshot=? WHERE id=?", (json.dumps(record), identity))


def test_eight_correct_cases_from_two_groups_cannot_meet_three_required_groups(
    tmp_path, model_paths
):
    from src.workbench.evaluation_suites import evaluation_cases

    _, session = v09_task(tmp_path)
    cases = evaluation_cases(session, split="test")["records"]
    assert len(cases) == 8
    assert independent_group_count(cases, ["customer"]) == 2
    service = AcceptanceService(tmp_path / "acceptance", tmp_path / "eval")
    record = service.prepare(
        session,
        model_paths[0],
        EvaluationProtocol("classification_exact"),
        criteria(minimum_cases=8, minimum_groups=3),
    )
    result = service.run(
        record["acceptance_id"], session, runtime_factory=runtime(service, record, [])
    )
    assert result["status"] == "completed"
    summary = result["result"]
    assert summary["decision"] == "insufficient_evidence"
    assert summary["observed_decision"] == "passed"
    assert summary["score"] == 1.0
    assert summary["accepted_cases"] == 8
    assert summary["independent_groups"] == 2
    assert summary["minimum_groups"] == 3
    assert summary["limitation"] == "minimum_groups"
    assert "独立分组数不足" in summary["reason"] and "2 组" in summary["reason"]
    assert service.get(record["acceptance_id"]) == result
    lines = "\n".join(summarize_acceptance(result))
    assert "至少 3 个独立业务分组" in lines
    assert "独立分组 2 个" in lines
    assert "独立分组数不足或无法确认" in lines
    # Re-preparing the same frozen suite with a lower group threshold is rejected.
    with pytest.raises(ValueError, match="阈值"):
        service.prepare(
            session,
            model_paths[1],
            EvaluationProtocol("classification_exact"),
            criteria(minimum_cases=8, minimum_groups=2),
        )


@pytest.mark.parametrize(
    ("minimum_groups", "expected"),
    [(None, "passed"), (2, "passed"), (3, "insufficient_evidence")],
)
def test_optional_minimum_groups_preserves_decision_and_old_criteria_shape(
    tmp_path, model_paths, minimum_groups, expected
):
    _, session = v09_task(tmp_path)
    service = AcceptanceService(tmp_path / "acceptance", tmp_path / "eval")
    standard = criteria(minimum_cases=8)
    if minimum_groups is not None:
        standard["minimum_groups"] = minimum_groups
    record = service.prepare(
        session, model_paths[0], EvaluationProtocol("classification_exact"), standard
    )
    result = service.run(
        record["acceptance_id"], session, runtime_factory=runtime(service, record, [])
    )
    assert result["result"]["decision"] == expected
    if minimum_groups is None:
        assert set(result["criteria"]) == {
            "metric",
            "minimum_score",
            "minimum_cases",
            "business_standard",
        }
        assert "minimum_groups" not in result["result"]
        assert "independent_groups" not in result["result"]
        update(service, record["acceptance_id"], lambda item: item.pop("outcome_digest"))
        legacy = service.get(record["acceptance_id"])
        assert legacy["result"] == result["result"]
        assert legacy["frozen_digest"] == record["frozen_digest"]
    else:
        assert result["result"]["independent_groups"] == 2
        assert result["result"]["minimum_groups"] == minimum_groups


def test_changed_criteria_and_tampered_group_results_are_rejected(tmp_path, model_paths):
    _, session = v09_task(tmp_path)
    service = AcceptanceService(tmp_path / "acceptance", tmp_path / "eval")
    record = service.prepare(
        session,
        model_paths[0],
        EvaluationProtocol("classification_exact"),
        criteria(minimum_cases=8, minimum_groups=3),
    )
    result = service.run(
        record["acceptance_id"], session, runtime_factory=runtime(service, record, [])
    )
    identity = record["acceptance_id"]
    update(service, identity, lambda item: item["criteria"].update(minimum_groups=1))
    with pytest.raises(ValueError, match="已冻结验收模型、数据或业务标准被修改"):
        service.get(identity)
    update(service, identity, lambda item: item["criteria"].update(minimum_groups=3))
    update(service, identity, lambda item: item["result"].update(decision="passed"))
    with pytest.raises(ValueError, match="验收结论或人工判断记录与保存时不一致|结论与已保存"):
        service.get(identity)

    def rewrite_result(item):
        item.pop("outcome_digest")
        item["result"].update(
            decision="passed", independent_groups=3, observed_decision="passed", limitation=None
        )
        item["result"].pop("limitation", None)

    update(service, identity, rewrite_result)
    with pytest.raises(ValueError, match="结论与已保存的报告"):
        service.get(identity)
    assert result["result"]["decision"] == "insufficient_evidence"


def test_unknown_grouping_yields_insufficient_evidence_only_when_required(tmp_path, model_paths):
    from src.workbench.intake_service import IntakeService
    from tests.unit.test_data_materialize import _full

    intake = IntakeService(tmp_path / "intake")
    session = _full(intake, group_columns=[])
    session = intake.materialize_dataset(
        session.session_id, session.revision, independent_rows_confirmed=True
    )
    for minimum_groups, expected in ((None, "passed"), (1, "insufficient_evidence")):
        service = AcceptanceService(tmp_path / f"acceptance-{minimum_groups}", tmp_path / "eval")
        standard = criteria(minimum_cases=1)
        if minimum_groups is not None:
            standard["minimum_groups"] = minimum_groups
        record = service.prepare(
            session, model_paths[0], EvaluationProtocol("classification_exact"), standard
        )
        result = service.run(
            record["acceptance_id"], session, runtime_factory=runtime(service, record, [])
        )
        assert result["result"]["decision"] == expected
        if minimum_groups is not None:
            assert result["result"]["independent_groups"] is None
            assert "无法确认独立业务分组" in result["result"]["reason"]
            lines = "\n".join(summarize_acceptance(result))
            assert "独立分组数未知" in lines


def test_manual_review_still_enforces_minimum_groups(tmp_path, model_paths):
    _, session = v09_task(tmp_path)
    service = AcceptanceService(tmp_path / "acceptance", tmp_path / "eval")
    record = service.prepare(
        session,
        model_paths[0],
        EvaluationProtocol("open_review"),
        criteria(metric="manual_acceptance_rate", minimum_cases=8, minimum_groups=3),
    )
    result = service.run(
        record["acceptance_id"], session, runtime_factory=runtime(service, record, [])
    )
    assert result["status"] == "needs_business_review"
    assert result["result"]["decision"] == "pending_review"
    decisions = [
        {"index": index, "decision": "accepted", "reason": "人工核对符合业务标准"}
        for index in range(8)
    ]
    reviewed = service.review(record["acceptance_id"], decisions)
    assert reviewed["status"] == "completed"
    assert reviewed["result"]["decision"] == "insufficient_evidence"
    assert reviewed["result"]["score"] == 1.0
    assert reviewed["result"]["independent_groups"] == 2
    assert reviewed["result"]["limitation"] == "minimum_groups"


def test_repeated_input_connects_distinct_groups_in_report_rows():
    from src.workbench.acceptance import _report_group_count

    rows = [
        {"prompt": "同一模型输入", "source": {"group": {"customer": "a"}}},
        {"prompt": "同一模型输入", "source": {"group": {"customer": "b"}}},
        {"prompt": "另一输入", "source": {"group": {"customer": "c"}}},
    ]
    assert _report_group_count(rows) == 2
    rows[1]["source"]["group"] = {}
    assert _report_group_count(rows) is None
