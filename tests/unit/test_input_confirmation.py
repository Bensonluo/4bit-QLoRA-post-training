"""A2 · The operator's input confirmation is bound to the task and enforced by the service."""

from unittest.mock import patch

import pytest

from src.workbench.baseline_analysis import propose_baseline_analysis
from src.workbench.demo_task import demo_baseline_fields, demo_sample
from src.workbench.input_confirmation import (
    KEYLESS_MODEL,
    input_confirmation_problem,
)
from src.workbench.intake_models import IntakeSession
from src.workbench.intake_service import IntakeService
from tests.unit import test_workbench_training_runs as training_tests
from tests.unit.test_input_review import GOAL, late_field_rows

MOMENT_FIRST_CONTACT = "客户第一次留言、客服还没有做任何处理的时候"
MOMENT_AFTER_CLOSURE = "工单结案之后做质量抽查的时候"


def _csv(rows, columns=("ticket_id", "first_message", "closure_action", "channel", "category")):
    lines = [",".join(columns)] + [",".join(str(cell) for cell in row) for row in rows]
    return ("\n".join(lines) + "\n").encode()


@pytest.fixture()
def custom(tmp_path):
    service = IntakeService(tmp_path / "intake")
    data = _csv(
        [
            (1, "Damaged parcel", "replace", "web", "quality"),
            (2, "Late delivery", "claim", "email", "shipping"),
        ]
    )
    return service, service.create(GOAL, "tickets.csv", data)


def _confirm(service, session, columns, moment=MOMENT_FIRST_CONTACT):
    return service.confirm_inputs(
        session.session_id,
        session.revision,
        prediction_moment=moment,
        available_columns=columns,
        target_column="category",
        group_columns=["ticket_id"],
    )


def _keyless(session, excluded=()):
    return propose_baseline_analysis(
        session, target_column="category", group_columns=["ticket_id"], excluded_columns=excluded
    )


def _apply(service, session, excluded=("closure_action",)):
    return service.apply_analysis(
        session, _keyless(session, excluded), model="baseline-deterministic"
    )


def test_first_contact_analysis_cannot_be_stored_without_confirmation(custom):
    service, session = custom
    with pytest.raises(ValueError, match="确认预测时刻"):
        _apply(service, session)
    assert service.load(session.session_id).revision == session.revision
    assert service.load(session.session_id).analysis is None


def test_confirmation_needs_an_explicit_moment_and_column_list(custom):
    service, session = custom
    with pytest.raises(ValueError, match="预测时刻"):
        _confirm(service, session, ["first_message"], moment="  ")
    with pytest.raises(ValueError, match="至少确认一个"):
        _confirm(service, session, [])
    with pytest.raises(ValueError, match="不在数据中"):
        _confirm(service, session, ["first_message", "no_such_column"])
    with pytest.raises(ValueError, match="答案列"):
        _confirm(service, session, ["first_message", "category"])
    with pytest.raises(ValueError, match="分组"):
        _confirm(service, session, ["first_message", "ticket_id"])
    with pytest.raises(ValueError, match="重复"):
        _confirm(service, session, ["first_message", "first_message"])
    # Nothing inferred: omitting the list is a contract error, not "everything".
    with pytest.raises(TypeError):
        service.confirm_inputs(
            session.session_id, session.revision, prediction_moment=MOMENT_FIRST_CONTACT
        )
    assert service.load(session.session_id).input_confirmation is None


def test_stale_tab_cannot_confirm_an_older_view(custom):
    service, session = custom
    _confirm(service, session, ["first_message"])
    first = service.load(session.session_id)
    with pytest.raises(ValueError, match="已更新"):
        service.confirm_inputs(
            session.session_id,
            session.revision,
            prediction_moment="旧页面提交的时刻",
            available_columns=["first_message", "closure_action"],
            target_column="category",
            group_columns=["ticket_id"],
        )
    kept = service.load(session.session_id)
    assert kept.revision == first.revision
    assert kept.input_confirmation.prediction_moment == MOMENT_FIRST_CONTACT
    assert kept.input_confirmation.available_columns == ["first_message"]


def test_confirmed_inputs_apply_and_survive_a_harmless_reload(custom):
    service, session = custom
    confirmed = _confirm(service, session, ["first_message", "channel"])
    assert confirmed.revision == session.revision + 1
    binding = confirmed.input_confirmation.binding
    assert binding.session_id == session.session_id
    assert binding.revision == confirmed.revision
    assert binding.source_digests == {
        alias: source.digest for alias, source in session.sources.items()
    }
    assert binding.columns == session.source.columns
    applied = _apply(service, confirmed)
    inputs = [field.column for field in applied.analysis.recipe.inputs]
    assert inputs == ["first_message", "channel"]
    assert applied.input_confirmation == confirmed.input_confirmation
    assert service.load(session.session_id).input_confirmation == confirmed.input_confirmation


def test_unconfirmed_column_stays_outside_the_recipe(custom):
    service, session = custom
    confirmed = _confirm(service, session, ["first_message", "channel"])
    with pytest.raises(ValueError, match="closure_action"):
        _apply(service, confirmed, excluded=())
    assert service.load(session.session_id).analysis is None
    # Fewer inputs than confirmed is still an available-input recipe.
    applied = _apply(service, confirmed, excluded=("closure_action", "channel"))
    assert [field.column for field in applied.analysis.recipe.inputs] == ["first_message"]


def test_confirmed_target_cannot_be_swapped_for_another_answer(custom):
    service, session = custom
    confirmed = _confirm(service, session, ["first_message", "channel", "closure_action"])
    other = propose_baseline_analysis(
        confirmed, target_column="channel", group_columns=["ticket_id"]
    )
    with pytest.raises(ValueError, match="答案列"):
        service.apply_analysis(confirmed, other, model="baseline-deterministic")


def test_confirmed_grouping_cannot_be_swapped(custom):
    service, session = custom
    confirmed = _confirm(service, session, ["first_message", "channel"])
    analysis = propose_baseline_analysis(
        confirmed,
        target_column="category",
        group_columns=["ticket_id", "channel"],
        excluded_columns=["closure_action"],
    )
    with pytest.raises(ValueError, match="分组字段已变化"):
        service.apply_analysis(confirmed, analysis, model=KEYLESS_MODEL)


def test_same_file_different_parsed_view_needs_new_confirmation(custom):
    service, session = custom
    confirmed = _confirm(service, session, ["first_message", "channel"])
    changed = confirmed.model_copy(deep=True)
    changed.sources["main"].sheet = "another view"
    changed.source.sheet = "another view"
    assert "解析后的数据视图已变化" in input_confirmation_problem(
        changed, _keyless(changed, ("closure_action",))
    )


def test_new_moment_invalidates_existing_dataset_and_checks(training_environment):
    intake, _, training, model = training_environment
    session, prepared = _keyless_dataset(intake, model, training)
    pairing = intake.start_contrast_check(session.session_id, session.revision)
    targets = {row.row_id: row.target for row in session.preview.rows}
    intake.submit_contrast_check(
        session.session_id,
        pairing["check_id"],
        {item["row_id"]: targets[item["row_id"]] for item in pairing["items"]},
    )
    same = _confirm(intake, session, ["first_message", "closure_action", "channel"])
    assert same.revision == session.revision
    assert same.dataset == session.dataset
    changed = _confirm(
        intake, session, ["first_message", "closure_action", "channel"], MOMENT_AFTER_CLOSURE
    )
    assert changed.dataset is None
    assert changed.confirmed_revision is None
    assert changed.label_verification["stale"]
    assert intake.contrast_check_status(changed.session_id) is None
    with patch.object(training.runner, "launch_training") as launch:
        with pytest.raises(ValueError, match="已变化"):
            training.start(prepared["run_id"], changed)
        launch.assert_not_called()


def test_deliberately_confirmed_post_closure_task_can_proceed(tmp_path):
    service = IntakeService(tmp_path / "intake")
    session = service.create("工单结案后复核处理动作是否正确", "tickets.csv", late_field_rows(4))
    confirmed = service.confirm_inputs(
        session.session_id,
        session.revision,
        prediction_moment=MOMENT_AFTER_CLOSURE,
        available_columns=["first_message", "closure_action"],
        target_column="category",
        group_columns=["ticket_id"],
    )
    applied = service.apply_analysis(
        session=confirmed, analysis=_keyless(confirmed), model="baseline-deterministic"
    )
    assert applied.preview.counts == {
        "ready": 8,
        "needs_label": 0,
        "invalid": 0,
        "conflict": 0,
    }
    problem = input_confirmation_problem(applied)
    assert problem is None


def test_late_field_fixture_needs_the_operator_to_exclude_or_confirm(tmp_path):
    service = IntakeService(tmp_path / "intake")
    session = service.create(GOAL, "tickets.csv", late_field_rows(4))
    with pytest.raises(ValueError, match="确认预测时刻"):
        _apply(service, session)
    confirmed = _confirm(service, session, ["first_message"])
    applied = _apply(service, confirmed, excluded=("closure_action",))
    assert applied.preview.counts["conflict"] == 8
    assert input_confirmation_problem(applied) is None


FULL_ROWS = [
    (1, "Damaged parcel a", "replace", "web", "quality"),
    (2, "Damaged parcel b", "replace", "web", "quality"),
    (3, "Late delivery c", "claim", "email", "shipping"),
    (4, "Late delivery d", "claim", "email", "shipping"),
    (5, "Wrong item e", "reship", "web", "quality"),
    (6, "Late delivery d", "claim", "email", "shipping"),
    (7, "Missing part g", "reship", "email", "quality"),
    (8, "Lost parcel h", "claim", "web", "shipping"),
    (9, "Lost parcel i", "claim", "web", "shipping"),
]
TRAINING_OPTIONS = {
    "num_epochs": 1,
    "batch_size": 4,
    "gradient_accumulation_steps": 1,
    "gradient_checkpointing": False,
    "logging_steps": 1,
}


@pytest.fixture()
def training_environment(tmp_path, monkeypatch):
    return training_tests.environment.__wrapped__(tmp_path, monkeypatch)


def _keyless_dataset(intake, model, training):
    """A custom keyless task carried to a verified dataset and a prepared run."""
    sample = _csv([FULL_ROWS[0], FULL_ROWS[2]])
    session = intake.create(GOAL, "tickets.csv", sample)
    session = _confirm(intake, session, ["first_message", "closure_action", "channel"])
    session = _apply(intake, session, excluded=())
    session = intake.confirm(session.session_id, session.revision)
    session = intake.validate_full_data(
        session.session_id, session.revision, "full.csv", _csv(FULL_ROWS)
    )
    session = intake.confirm_full_data(session.session_id, session.revision)
    session = intake.materialize_dataset(session.session_id, session.revision)
    session = training_tests._verify_labels(intake, session)
    assert session.label_verification["verdict"] == "verified"
    record = training.prepare(session, model, max_length=64, training_options=TRAINING_OPTIONS)
    return session, record


def test_launch_gate_blocks_an_unconfirmed_keyless_task(training_environment):

    intake, _, training, model = training_environment
    confirmed, prepared = _keyless_dataset(intake, model, training)
    # A task stored before confirmations existed, or by a direct service call.
    old = confirmed.model_copy(update={"input_confirmation": None})
    options = {"max_length": 32, "training_options": TRAINING_OPTIONS}
    record = training.prepare(old, model, **options)
    assert record["status"] == "blocked"
    assert any("确认预测时刻" in issue["message"] for issue in record["issues"])
    assert prepared["status"] == "prepared"
    with patch("src.tracking.runner.TrainingRunner.launch_training") as launch:
        # A stale view without the confirmation cannot start the prepared run.
        with pytest.raises(ValueError, match="确认预测时刻"):
            training.start(prepared["run_id"], old)
        launch.assert_not_called()
        with pytest.raises(ValueError, match="当前任务存储"):
            training.start(prepared["run_id"], confirmed)
        training.start(prepared["run_id"], confirmed, recovery_intake_root=intake.root)
        launch.assert_called_once()


def test_stale_prepared_keyless_snapshot_cannot_launch_after_live_revision(training_environment):
    intake, _, training, model = training_environment
    previous, prepared = _keyless_dataset(intake, model, training)
    _confirm(intake, previous, ["first_message", "channel"])
    with patch.object(training.runner, "launch_training") as launch:
        with pytest.raises(ValueError, match="任务已变化"):
            training.start(prepared["run_id"], previous, recovery_intake_root=intake.root)
        # Changing the caller's model label cannot bypass the prepared snapshot gate.
        with pytest.raises(ValueError, match="当前任务存储"):
            training.start(prepared["run_id"], previous.model_copy(update={"agent_model": "agent"}))
        launch.assert_not_called()


def test_changing_inputs_invalidates_pairing_supervision_and_launch(training_environment):
    intake, _, training, model = training_environment
    session, prepared = _keyless_dataset(intake, model, training)
    assert prepared["status"] == "prepared"
    # The operator narrows the inputs to what is certain to exist at first contact.
    changed = _apply(intake, session, excluded=("closure_action", "channel"))
    assert [field.column for field in changed.analysis.recipe.inputs] == ["first_message"]
    assert changed.confirmed_revision is None
    assert changed.full_data.status == "stale"
    assert changed.dataset is None
    from unittest.mock import patch

    # The earlier blind check answered with the old inputs; it cannot vouch for these.
    assert changed.label_verification["stale"] is True
    reviewed = intake.confirm(changed.session_id, changed.revision)
    reviewed = intake.load(
        intake.validate_full_data(
            reviewed.session_id, reviewed.revision, "full.csv", _csv(FULL_ROWS)
        ).session_id
    )
    assert reviewed.full_data.approved_recipe_digest != session.full_data.approved_recipe_digest
    assert reviewed.label_verification["stale"] is True
    assert intake.contrast_check_status(reviewed.session_id) is None
    with patch("src.tracking.runner.TrainingRunner.launch_training") as launch:
        with pytest.raises(ValueError, match="已变化"):
            training.start(prepared["run_id"], reviewed)
        launch.assert_not_called()
    blocked = training.prepare(changed, model, max_length=64, training_options=TRAINING_OPTIONS)
    assert blocked["status"] == "blocked"
    assert any("全量数据" in issue["message"] for issue in blocked["issues"])


def test_source_change_invalidates_the_confirmation(custom):
    service, session = custom
    confirmed = _confirm(service, session, ["first_message", "channel"])
    changed = confirmed.model_copy(deep=True)
    changed.source.digest = "0" * 64
    changed.sources["main"].digest = "0" * 64
    with pytest.raises(ValueError, match="失效"):
        _apply(service, changed)
    columns_changed = confirmed.model_copy(deep=True)
    columns_changed.source.columns = [*confirmed.source.columns, "added_later"]
    assert "字段已变化" in input_confirmation_problem(columns_changed, _keyless(confirmed))


def test_agent_path_is_not_subject_to_the_keyless_confirmation(custom):
    service, session = custom
    applied = service.apply_analysis(session, _keyless(session), model="agent-fixture")
    assert applied.analysis is not None
    assert applied.input_confirmation is None


def test_builtin_examples_are_recognized_by_content_not_by_name(tmp_path):
    from pathlib import Path

    repo_root = Path(__file__).resolve().parents[2]
    name, data = demo_sample(repo_root)
    service = IntakeService(tmp_path / "intake")
    renamed = service.create(GOAL, "my-export.csv", data)
    fields = demo_baseline_fields(renamed.source.digest, renamed.source.columns, repo_root)
    applied = service.apply_analysis(
        renamed,
        propose_baseline_analysis(
            renamed,
            target_column=fields["target"],
            group_columns=fields["groups"],
            excluded_columns=fields["excluded"],
        ),
        model="baseline-deterministic",
    )
    assert applied.analysis is not None
    # Changing the sample mapping to include the late closure result no
    # longer inherits the demo's knowledge of the intended inputs.
    changed = propose_baseline_analysis(
        applied,
        target_column=fields["target"],
        group_columns=fields["groups"],
        excluded_columns=[column for column in fields["excluded"] if column != "处理结果"],
    )
    with pytest.raises(ValueError, match="确认预测时刻"):
        service.apply_analysis(applied, changed, model=KEYLESS_MODEL)
    lookalike = service.create(GOAL, name, b"a,b\n1,2\n")
    other = propose_baseline_analysis(lookalike, target_column="b")
    assert "确认预测时刻" in input_confirmation_problem(lookalike, other)


def test_old_snapshot_without_the_field_still_loads(custom):
    service, session = custom
    payload = session.model_dump()
    payload.pop("input_confirmation", None)
    restored = IntakeSession.model_validate(payload)
    assert restored.input_confirmation is None
    assert service.load(session.session_id).analysis is None
    with pytest.raises(ValueError, match="确认预测时刻"):
        _apply(service, restored)
