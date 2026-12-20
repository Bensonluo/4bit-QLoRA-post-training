"""The keyless form never guesses the answer column, and never drops what is applied.

The answer column decides what the model learns. The form used to preselect the
first column silently; on every built-in example that column is the row id, so a
first-run user on the product's own onboarding path produced a preview whose
supervised answer was "001" while the real label and the post-hoc outcome were fed
in as model inputs. The form may only preselect what the product already knows:
the column meanings of a built-in demo sample, or the baseline analysis the same
form produced earlier. For anything else the business owner chooses explicitly.

Showing what is applied has to be complete: a reopened task brings back the whole
applied baseline. Before, the form opened on the first column as the answer with
both lists empty, so regenerating after another edit dropped the time partition
(the leakage protection) and an edited instruction without a word. The partition
and the instruction come back only together with the field selection they were
applied with, and the caption above the form names what is in effect.

The widgets of an open page keep what their user picked, so the form can show
another selection than its preselection — and a dropdown drops a stored column the
moment it leaves its options. A caption therefore holds only for the selection the
form shows, and leaving the preselection of the built-in sample is announced
together with the way back.
"""

import hashlib
from pathlib import Path

import pytest

pytest.importorskip("streamlit")

from streamlit.testing.v1 import AppTest  # noqa: E402

from src.workbench.baseline_analysis import (  # noqa: E402
    applied_baseline_instruction,
    applied_baseline_mapping,
    baseline_form_defaults,
    baseline_form_view,
    propose_baseline_analysis,
)
from src.workbench.demo_task import (
    DEMO_SAMPLE_BUTTON,
    DEMO_SAMPLE_NAME,
    demo_baseline_fields,
    demo_create_payload,
)
from src.workbench.intake_service import IntakeService
from tests.unit import test_baseline_analysis_ui as baseline_ui
from tests.unit import test_data_intake_ui as intake_ui
from tests.unit.keyless_confirmation import confirm_inputs, state_moment
from tests.unit.test_data_intake import analysis

data_page = intake_ui.data_page
button = intake_ui.button
stage_demo_files = intake_ui.stage_demo_files
temporal_page = baseline_ui.temporal_page
TIME_CSV = baseline_ui.TEMPORAL_CSV

ROOT = Path(__file__).resolve().parents[2]

# (variant, answer column, model inputs, columns kept out of the model input)
DEMO_CASES = [
    (None, "类别", ["客户描述"], ["首次咨询时间", "受理时间", "处理结果", "结案时间"]),
    ("generation", "标准答复", ["客户问题"], []),
    ("extraction", "工单号", ["客户描述"], []),
]

# Same columns as the classification demo, different content: a real task. (The shared
# fixture CSV is byte-identical to the demo sample, so it is a demo source by digest.)
DEMO_GOAL = "根据客户首次咨询判断售后问题类型"
REAL = "编号,客户描述,类别,处理结果\n101,把手松动,质量,维修\n102,配送延迟,物流,补偿\n".encode()


def _demo(variant):
    _, raw, name, _ = demo_create_payload(ROOT, variant)
    return raw, name


def _select(page, prefix):
    return next(item for item in page.selectbox if item.label.startswith(prefix))


def _multi(page, prefix):
    return next(item for item in page.multiselect if item.label.startswith(prefix))


def apply_keyless(service, session, analysis, **options):
    """Apply a baseline analysis to custom data: the operator's statement comes first."""
    session = confirm_inputs(service, session, analysis)
    return service.apply_analysis(session, analysis, **options)


def _apply(page):
    # The operator's own data states its prediction moment before the form generates.
    return state_moment(page)


def _analysed(service):
    """The one analysed task, as (session, role by column, input columns in order)."""
    analysed = [item for item in service.list_sessions() if item.analysis is not None]
    assert len(analysed) == 1
    session = service.load(analysed[0].session_id)
    roles = {role.column: role.role for role in session.analysis.task.field_roles}
    inputs = [field.column for field in session.analysis.recipe.inputs]
    return session, roles, inputs


@pytest.mark.parametrize("variant,target,inputs,excluded", DEMO_CASES)
def test_demo_fields_are_the_demo_spec_for_every_variant(variant, target, inputs, excluded):
    raw, _ = _demo(variant)
    columns = raw.decode("utf-8-sig").splitlines()[0].split(",")
    fields = demo_baseline_fields(hashlib.sha256(raw).hexdigest(), columns, ROOT)
    assert fields == {
        "target": target,
        "inputs": inputs,
        "groups": ["编号"],
        "excluded": excluded,
    }


def test_demo_fields_ignore_other_data_even_under_the_demo_file_name(tmp_path):
    raw, name = _demo(None)
    (tmp_path / "data/custom/examples").mkdir(parents=True)
    (tmp_path / "data/custom/examples" / name).write_bytes("编号,客户描述,类别\n1,x,y\n".encode())
    columns = ["编号", "客户描述", "类别"]
    digest = hashlib.sha256(raw).hexdigest()
    # Same file name, different content: the match is by content digest only.
    assert demo_baseline_fields(digest, columns, tmp_path) is None
    # Real user data is never treated as a demo, whichever name it carries.
    assert demo_baseline_fields(hashlib.sha256(REAL).hexdigest(), ["编号"], ROOT) is None
    # The demo file name under a different content digest: still not a demo.
    assert (
        demo_baseline_fields(
            hashlib.sha256(REAL).hexdigest(),
            ["编号", "客户描述", "类别", "处理结果"],
            ROOT,
        )
        is None
    )
    # Missing example files degrade to "nothing is known".
    assert demo_baseline_fields(digest, columns, tmp_path / "absent") is None


def test_demo_fields_only_offer_columns_that_exist(tmp_path):
    raw, _ = _demo(None)
    digest = hashlib.sha256(raw).hexdigest()
    narrow = demo_baseline_fields(digest, ["客户描述", "类别"], ROOT)
    assert narrow == {"target": "类别", "inputs": ["客户描述"], "groups": [], "excluded": []}
    # Without the answer column, or without any input, there is no workable prefill.
    assert demo_baseline_fields(digest, ["编号", "客户描述", "处理结果"], ROOT) is None
    assert demo_baseline_fields(digest, ["编号", "类别", "处理结果"], ROOT) is None


def test_demo_fields_offer_only_the_input_columns_that_exist(monkeypatch):
    """Each input column is offered on its own; the rule matters once a sample has two.

    Every shipped sample has one input column, so the rule is stated here for a sample
    with two: one of them missing leaves the other, as with the group and excluded lists.
    """
    import src.workbench.demo_task as demo_module

    raw, _ = _demo(None)
    digest = hashlib.sha256(raw).hexdigest()
    monkeypatch.setitem(demo_module._SAMPLE_FIELDS, None, (("客户描述", "备注"), "类别"))
    assert demo_baseline_fields(digest, ["编号", "客户描述", "类别"], ROOT) == {
        "target": "类别",
        "inputs": ["客户描述"],
        "groups": ["编号"],
        "excluded": [],
    }
    assert demo_baseline_fields(digest, ["编号", "备注", "类别"], ROOT) == {
        "target": "类别",
        "inputs": ["备注"],
        "groups": ["编号"],
        "excluded": [],
    }


def test_form_defaults_prefer_the_demo_spec_then_the_applied_baseline_then_nothing(tmp_path):
    service = IntakeService(tmp_path / "intake")
    # Same goal text as the demo, different data: nothing is known.
    real = service.create(DEMO_GOAL, "工单.csv", REAL)
    assert baseline_form_defaults(real, ROOT) is None

    # An Agent analysis is not something the keyless form can reproduce.
    agent = service.apply_analysis(real, analysis(), model="ui")
    assert agent.analysis is not None
    assert baseline_form_defaults(agent, ROOT) is None

    baseline = apply_keyless(
        service,
        service.load(real.session_id),
        propose_baseline_analysis(
            real, target_column="类别", group_columns=["编号"], excluded_columns=["处理结果"]
        ),
        model="baseline-deterministic",
    )
    assert baseline_form_defaults(baseline, ROOT) == {
        "target": "类别",
        "groups": ["编号"],
        "excluded": ["处理结果"],
        "source": "applied_baseline",
        "matches_applied": True,
        "temporal": None,
        "instruction": baseline.analysis.recipe.instruction,
    }

    raw, name = _demo(None)
    demo = service.create("演示目标", name, raw)
    assert baseline_form_defaults(demo, ROOT) == {
        "target": "类别",
        "groups": ["编号"],
        "excluded": ["首次咨询时间", "受理时间", "处理结果", "结案时间"],
        "source": "demo",
        "matches_applied": False,  # nothing is applied to this task yet
        "temporal": None,
        "instruction": None,
    }


@pytest.mark.parametrize("variant,target,inputs,excluded", DEMO_CASES)
def test_demo_task_analyses_the_real_label_on_the_first_click(
    data_page, variant, target, inputs, excluded
):
    """The demo entry promises to replace "find the file + fill the form": the form is prefilled."""
    import ui.config

    stage_demo_files(ui.config.PROJECT_ROOT)
    service, _, page = data_page
    page.run()
    assert not page.exception
    entry = (
        button(page, DEMO_SAMPLE_BUTTON) if variant is None else page.button(key=f"demo_{variant}")
    )
    entry.click().run()
    assert not page.exception

    assert _select(page, "答案列").value == target
    assert _multi(page, "业务分组字段").value == ["编号"]
    assert _multi(page, "排除字段").value == excluded
    assert any(
        "内置示例" in item.value and target in item.value and inputs[0] in item.value
        for item in page.caption
    ), "The preselection must say where it comes from"

    assert not _apply(page).disabled
    _apply(page).click().run()
    assert not page.exception
    session, roles, analysed_inputs = _analysed(service)
    assert roles[target] == "target"
    assert analysed_inputs == inputs
    assert roles["编号"] == "group"
    for excluded_column in excluded:
        assert roles[excluded_column] == "metadata"
    # The supervised answer is the business label, never the row id.
    assert all(row.target == row.original[target] for row in session.preview.rows)
    assert all(row.target != row.original["编号"] for row in session.preview.rows)


def test_real_task_asks_for_the_answer_column_instead_of_defaulting_to_the_first(data_page):
    """For data the product does not know, the first column is not a safe default."""
    service, _, page = data_page
    # The demo goal text alone must not trigger the demo prefill: only the content does.
    session = service.create(DEMO_GOAL, "工单.csv", REAL)
    assert session.source.columns[0] == "编号"  # the id-first layout of real business tables
    page.run()
    page.selectbox(key="intake_select").select(session.session_id).run()
    assert not page.exception

    assert _select(page, "答案列").value is None
    assert _apply(page).disabled
    assert _multi(page, "业务分组字段").disabled
    assert _multi(page, "排除字段").disabled
    assert _select(page, "答案列").placeholder  # an empty dropdown must say what to pick

    _select(page, "答案列").select("类别").run()
    assert not page.exception
    assert not _apply(page).disabled
    assert not _multi(page, "业务分组字段").disabled
    assert any(item.label.startswith("数据推断的任务形态") for item in page.expander)

    _apply(page).click().run()
    assert not page.exception
    _, roles, _ = _analysed(service)
    assert roles["类别"] == "target"


def test_form_shows_the_applied_baseline_on_a_fresh_page(data_page):
    """Reopening a task must show what is applied, not offer to replace it with another column."""
    service, _, page = data_page
    session = service.create(DEMO_GOAL, "工单.csv", REAL)
    apply_keyless(
        service,
        session,
        propose_baseline_analysis(
            session, target_column="类别", group_columns=["编号"], excluded_columns=["处理结果"]
        ),
        model="baseline-deterministic",
    )
    page.run()
    page.selectbox(key="intake_select").select(session.session_id).run()
    assert not page.exception
    assert _select(page, "答案列").value == "类别"
    assert _multi(page, "业务分组字段").value == ["编号"]
    assert _multi(page, "排除字段").value == ["处理结果"]
    # No time partition is applied, so none is offered and nothing warns about dropping one.
    assert _check(page, "按时间分区切分").value is False
    assert not any("时间分区" in item.value and "重新生成" in item.value for item in page.caption)
    # The caption says the preselection is the applied analysis itself.
    assert any("当前已有一份基础分析，表单已按它预选字段" in item.value for item in page.caption)

    # Regenerating without touching the form reproduces the applied mapping.
    _apply(page).click().run()
    assert not page.exception
    _, roles, inputs = _analysed(service)
    assert roles["类别"] == "target"
    assert inputs == ["客户描述"]


TIME_POLICY = {
    "available_at_column": "记录时间",
    "prediction_at_column": "决策时间",
    "label_end_at_column": "窗口结束",
    "validation_start": "2026-02-01T00:00:00Z",
    "test_start": "2026-03-01T00:00:00Z",
    "observation_end": "2026-04-01T00:00:00Z",
}
EDITED_INSTRUCTION = "判断售后类别，答案只给一个词。"


def _check(page, prefix):
    return next(item for item in page.checkbox if item.label.startswith(prefix))


def _text(page, prefix):
    return next(item for item in page.text_input if item.label.startswith(prefix))


def _apply_time_partition(service, session):
    """Apply a baseline that splits by time and carries an instruction the user edited."""
    return apply_keyless(
        service,
        session,
        propose_baseline_analysis(
            session,
            target_column="类别",
            excluded_columns=["编号"],
            instruction=EDITED_INSTRUCTION,
            temporal_policy=TIME_POLICY,
        ),
        model="baseline-deterministic",
    )


def test_form_defaults_carry_the_time_partition_and_instruction_that_are_applied(tmp_path):
    service = IntakeService(tmp_path / "intake")
    applied = _apply_time_partition(
        service, service.create("根据描述判断售后类别", "工单.csv", TIME_CSV)
    )
    assert baseline_form_defaults(applied, ROOT) == {
        "target": "类别",
        "groups": [],
        "excluded": ["编号", "窗口结束"],
        "source": "applied_baseline",
        "matches_applied": True,
        "temporal": TIME_POLICY,
        "instruction": EDITED_INSTRUCTION,
    }


def test_time_partition_and_instruction_belong_to_their_own_mapping(tmp_path):
    """They come back only while the form shows the mapping they were applied with."""
    raw, name = _demo(None)
    service = IntakeService(tmp_path / "intake")
    demo = service.create("演示目标", name, raw)
    other = apply_keyless(
        service,
        demo,
        propose_baseline_analysis(demo, target_column="处理结果", instruction=EDITED_INSTRUCTION),
        model="baseline-deterministic",
    )
    # The demo spec decides the columns, so the applied analysis is not what the form shows.
    defaults = baseline_form_defaults(other, ROOT)
    assert defaults["source"] == "demo" and defaults["target"] == "类别"
    assert defaults["matches_applied"] is False
    assert defaults["instruction"] is None and defaults["temporal"] is None

    # The same demo under the demo mapping: the edited instruction is what is applied.
    same = apply_keyless(
        service,
        service.load(demo.session_id),
        propose_baseline_analysis(
            service.load(demo.session_id),
            target_column="类别",
            group_columns=["编号"],
            excluded_columns=["首次咨询时间", "受理时间", "处理结果", "结案时间"],
            instruction=EDITED_INSTRUCTION,
        ),
        model="baseline-deterministic",
    )
    defaults = baseline_form_defaults(same, ROOT)
    assert defaults["source"] == "demo" and defaults["matches_applied"] is True
    assert defaults["instruction"] == EDITED_INSTRUCTION and defaults["temporal"] is None


def test_form_brings_back_the_applied_time_partition_on_a_fresh_page(temporal_page):
    """Reopened, regenerated after another edit: the partition must not drop out unseen."""
    service, session, page = temporal_page
    _apply_time_partition(service, session)
    page.run()
    page.selectbox(key="intake_select").select(session.session_id).run()
    assert not page.exception

    assert _check(page, "按时间分区切分").value is True
    assert _select(page, "信息实际可获得时间字段").value == "记录时间"
    assert _select(page, "作出预测时间字段").value == "决策时间"
    assert _select(page, "标签窗口结束时间字段").value == "窗口结束"
    assert _text(page, "验证起点").value == "2026-02-01T00:00:00Z"
    assert _text(page, "测试起点").value == "2026-03-01T00:00:00Z"
    assert _text(page, "观察截止").value == "2026-04-01T00:00:00Z"
    assert any("取消勾选后重新生成会去掉时间分区" in item.value for item in page.caption)

    _apply(page).click().run()
    assert not page.exception
    policy = service.load(session.session_id).analysis.recipe.temporal_split
    assert policy is not None, "regenerating without touching the form keeps what is applied"
    assert policy.available_at_column == "记录时间"
    assert policy.label_end_at_column == "窗口结束"
    assert policy.observation_end == "2026-04-01T00:00:00Z"


def test_form_brings_back_an_edited_instruction_on_a_fresh_page(data_page):
    service, _, page = data_page
    session = service.create(DEMO_GOAL, "工单.csv", REAL)
    apply_keyless(
        service,
        session,
        propose_baseline_analysis(
            session,
            target_column="类别",
            group_columns=["编号"],
            excluded_columns=["处理结果"],
            instruction=EDITED_INSTRUCTION,
        ),
        model="baseline-deterministic",
    )
    page.run()
    page.selectbox(key="intake_select").select(session.session_id).run()
    assert not page.exception
    box = next(t for t in page.text_area if t.label.startswith("任务指令（由推断组装"))
    assert box.value == EDITED_INSTRUCTION, "the draft is what is applied, not a new composition"

    _apply(page).click().run()
    assert not page.exception
    assert service.load(session.session_id).analysis.recipe.instruction == EDITED_INSTRUCTION

    # A changed field selection still recomposes the draft: the old text names other columns.
    _multi(page, "排除字段").set_value([]).run()
    assert not page.exception
    box = next(t for t in page.text_area if t.label.startswith("任务指令（由推断组装"))
    assert box.value != EDITED_INSTRUCTION
    assert "答案必须且只能是以下之一" in box.value

    # Back on the applied selection, the draft is the applied instruction again.
    _multi(page, "排除字段").set_value(["处理结果"]).run()
    assert not page.exception
    box = next(t for t in page.text_area if t.label.startswith("任务指令（由推断组装"))
    assert box.value == EDITED_INSTRUCTION


def test_unticking_is_the_only_way_a_regeneration_drops_the_time_partition(temporal_page):
    service, session, page = temporal_page
    _apply_time_partition(service, session)
    page.run()
    page.selectbox(key="intake_select").select(session.session_id).run()
    assert not page.exception
    _check(page, "按时间分区切分").uncheck().run()
    assert not page.exception

    _apply(page).click().run()
    assert not page.exception
    assert service.load(session.session_id).analysis.recipe.temporal_split is None


def test_page_says_so_when_it_cannot_bring_the_time_partition_back(temporal_page):
    """Only the CLI can apply a partition whose time field is the answer column itself."""
    service, session, page = temporal_page
    apply_keyless(
        service,
        session,
        propose_baseline_analysis(
            session,
            target_column="记录时间",
            excluded_columns=["编号"],
            temporal_policy=TIME_POLICY,
        ),
        model="baseline-deterministic",
    )
    page.run()
    page.selectbox(key="intake_select").select(session.session_id).run()
    assert not page.exception
    # The time dropdowns never offer the answer column, so this partition cannot be shown.
    assert _check(page, "按时间分区切分").value is False
    assert any(
        "重新生成会去掉时间分区" in item.value and "记录时间" in item.value for item in page.caption
    ), "a partition the form cannot bring back is still stated before it is dropped"


@pytest.mark.parametrize("column", ["编号", "处理结果"])
def test_answering_with_a_prefilled_column_keeps_the_form_usable(data_page, column):
    """The caption invites 「改选后再生成」; a prefilled group or excluded column may become the answer."""
    import ui.config

    stage_demo_files(ui.config.PROJECT_ROOT)
    _, _, page = data_page
    page.run()
    button(page, DEMO_SAMPLE_BUTTON).click().run()
    assert not page.exception
    _select(page, "答案列").select(column).run()
    assert not page.exception
    # The answer column leaves the group and the excluded lists of the same rerun.
    assert column not in _multi(page, "业务分组字段").value
    assert column not in _multi(page, "排除字段").value
    assert not _apply(page).disabled


def test_page_says_when_the_demo_prefill_differs_from_the_applied_analysis(data_page):
    """The built-in example decides the columns of its own sample; the caption must say so."""
    import ui.config

    stage_demo_files(ui.config.PROJECT_ROOT)
    service, _, page = data_page
    page.run()
    button(page, DEMO_SAMPLE_BUTTON).click().run()
    assert not page.exception
    demo = next(item for item in service.list_sessions() if item.source.name == DEMO_SAMPLE_NAME)
    apply_keyless(
        service,
        demo,
        propose_baseline_analysis(demo, target_column="处理结果", instruction=EDITED_INSTRUCTION),
        model="baseline-deterministic",
    )
    page.run()
    assert not page.exception
    captions = [item.value for item in page.caption]
    assert _select(page, "答案列").value == "类别", "the demo spec still decides the columns"
    assert not any("表单已按它预选字段" in value for value in captions), (
        "the form is not prefilled from the applied analysis here"
    )
    assert any(
        "答案列是「处理结果」" in value
        and "按内置示例的字段说明预选" in value
        and "任务指令也会按预选重新组装" in value
        and "会替换当前分析" in value
        for value in captions
    ), "the caption must say what regenerating from the preselection leaves out"
    box = next(t for t in page.text_area if t.label.startswith("任务指令（由推断组装"))
    assert box.value != EDITED_INSTRUCTION, "the applied instruction belongs to other columns"


def test_page_names_the_applied_analysis_as_the_preselection_when_both_match(data_page):
    """The first-run path: generate from the untouched preselection, then look at the form again."""
    import ui.config

    stage_demo_files(ui.config.PROJECT_ROOT)
    service, _, page = data_page
    page.run()
    button(page, DEMO_SAMPLE_BUTTON).click().run()
    _apply(page).click().run()
    assert not page.exception

    captions = [item.value for item in page.caption]
    assert any("当前已有一份基础分析，表单已按它预选字段" in value for value in captions), captions
    assert not any("与下面的预选不同" in value for value in captions), (
        f"the applied analysis is the preselection here: nothing differs; shown: {captions}"
    )


# The selection the built-in classification sample is prefilled with.
DEMO_SELECTION = {
    "target": "类别",
    "groups": ["编号"],
    "excluded": ["首次咨询时间", "受理时间", "处理结果", "结案时间"],
}


def _held(page):
    """The selection the form's widgets hold on this run."""
    return {
        "target": _select(page, "答案列").value,
        "groups": list(_multi(page, "业务分组字段").value),
        "excluded": list(_multi(page, "排除字段").value),
    }


def _form_keys(page):
    """The session keys of the form's widgets."""
    return {
        str(item.key)
        for kind in (page.selectbox, page.multiselect)
        for item in kind
        if str(item.key).startswith("baseline_")
    }


def _restored_under_new_keys(page, before):
    """The way back holds in a browser only when the form moves to new keys.

    A browser keeps the value it shows for a widget whose key did not change, and
    sends it back with the next rerun: checked in one, a restore that left the keys
    alone showed the prefill caption above a list that still lacked its column, and
    the old selection came back on the next rerun. AppTest takes every widget value
    from what the server rendered, so it cannot show that: the new keys are asserted.
    """
    assert _form_keys(page).isdisjoint(before), (
        f"the form kept its keys {sorted(before)}: a browser would keep the old values"
    )


def _applied_mapping(session):
    """The form choices that reproduce the applied baseline, read from the recipe itself."""
    recipe = session.analysis.recipe
    groups = list(recipe.group_columns)
    used = {field.column for field in recipe.inputs} | set(groups) | {recipe.targets[0].column}
    return {
        "target": recipe.targets[0].column,
        "groups": groups,
        "excluded": [column for column in session.source.columns if column not in used],
    }


def _assert_captions_speak_about_the_form(page, preselection, applied):
    """Every caption about the columns holds exactly while the widgets show what it names."""
    captions = [item.value for item in page.caption]
    held = _held(page)
    preselected = any("已按内置示例的字段说明预选" in value for value in captions)
    assert preselected == (preselection is not None and held == preselection), (
        f"prefill caption shown: {preselected}; the widgets hold {held}; shown: {captions}"
    )
    # Once the form left the preselection without carrying what is applied, the page says
    # so and offers the way back: a dropdown silently drops a column that leaves its options.
    lost = (
        preselection is not None and held != preselection and (applied is None or held != applied)
    )
    hint = any("表单当前的选择与内置示例的预选不同" in value for value in captions)
    assert hint == lost, (
        f"hint that the form left the preselection shown: {hint}; the widgets hold {held}; "
        f"shown: {captions}"
    )
    assert (_restore(page) is not None) == lost, "the way back is offered exactly with the hint"
    if applied is None:
        return
    named = any("表单已按它预选字段" in value for value in captions)
    differs = any("与下面的预选不同" in value for value in captions)
    assert named == (held == applied), (
        f"caption naming the applied analysis shown: {named}; the widgets hold {held}, "
        f"the analysis was applied with {applied}; shown: {captions}"
    )
    assert differs == (
        preselection is not None and held == preselection and preselection != applied
    ), f"caption 「与下面的预选不同」 shown: {differs}; the widgets hold {held}; shown: {captions}"


RESTORE_LABEL = "恢复内置示例的预选"


def _restore(page):
    return next((item for item in page.button if item.label == RESTORE_LABEL), None)


def _draft(page):
    return next(t for t in page.text_area if t.label.startswith("任务指令（由推断组装")).value


def test_page_offers_the_preselection_again_after_a_changed_selection(data_page):
    """Back on the answer column of the preselection, its excluded column has left the list.

    A dropdown drops a stored column the moment it leaves the options, so picking the
    excluded column as the answer and going back leaves it in no list: the form would
    feed the post-hoc outcome of the sample to the model without a word.
    """
    import ui.config

    stage_demo_files(ui.config.PROJECT_ROOT)
    service, _, page = data_page
    page.run()
    button(page, DEMO_SAMPLE_BUTTON).click().run()
    first_draft = _draft(page)
    _select(page, "答案列").select("处理结果").run()
    _select(page, "答案列").select("类别").run()
    assert not page.exception
    assert _held(page) == {
        "target": "类别",
        "groups": ["编号"],
        "excluded": ["首次咨询时间", "受理时间", "结案时间"],
    }
    captions = [item.value for item in page.caption]
    assert any(
        "表单当前的选择与内置示例的预选不同" in value
        and "「首次咨询时间、受理时间、处理结果、结案时间」不作为模型输入" in value
        and f"点「{RESTORE_LABEL}」可回到它" in value
        for value in captions
    ), captions
    assert _draft(page) != first_draft, "the draft followed the other inputs"

    keys = _form_keys(page)
    _restore(page).click().run()
    assert not page.exception
    keyless = next(e for e in page.expander if e.label == KEYLESS_EXPANDER_LABEL)
    assert keyless.proto.expanded is True, "the demo restore render stays on screen too"
    assert _held(page) == DEMO_SELECTION, "the form is built again from the preselection"
    _restored_under_new_keys(page, keys)
    assert _draft(page) == first_draft, "the draft of the preselection comes back with it"
    captions = [item.value for item in page.caption]
    assert any("已按内置示例的字段说明预选" in value for value in captions), captions
    assert not any("表单当前的选择与内置示例的预选不同" in value for value in captions), captions
    assert _restore(page) is None, "nothing is left to restore"

    # What the first click of a new user produces comes back with the preselection.
    _apply(page).click().run()
    assert not page.exception
    _, roles, inputs = _analysed(service)
    assert inputs == ["客户描述"]
    assert roles["处理结果"] == "metadata"


def _demo_task(service, **choices):
    """A built-in demo task, with the baseline of `choices` applied when any are given."""
    raw, name = _demo(None)
    task = service.create("演示目标", name, raw)
    if choices:
        task = apply_keyless(
            service,
            task,
            propose_baseline_analysis(task, **choices),
            model="baseline-deterministic",
        )
    return task


# What the demo form holds right after its user picked another answer column and generated.
APPLIED_OTHER = {"target": "处理结果", "groups": ["编号"], "excluded": []}


@pytest.mark.parametrize(
    ("shown", "expected"),
    [
        (None, ("demo_differs", True)),  # the run that creates the widgets
        (DEMO_SELECTION, ("demo_differs", True)),
        (APPLIED_OTHER, ("applied", False)),  # an open page right after that generation
        ({"target": "处理结果", "groups": ["客户描述"], "excluded": []}, ("unrelated", False)),
        ({"target": "处理结果", "groups": ["编号"], "excluded": ["类别"]}, ("unrelated", False)),
        ({"target": "编号", "groups": [], "excluded": []}, ("unrelated", False)),
        # The answer column of the preselection with its excluded column taken out of the list
        ({"target": "类别", "groups": ["编号"], "excluded": []}, ("unrelated", False)),
    ],
)
def test_view_relates_the_shown_selection_to_a_baseline_made_from_another(
    tmp_path, shown, expected
):
    """A caption about the columns holds only for the selection the form shows."""
    service = IntakeService(tmp_path / "intake")
    demo = _demo_task(service, target_column="处理结果", group_columns=["编号"])
    assert applied_baseline_mapping(demo) == APPLIED_OTHER
    assert baseline_form_view(demo, ROOT, shown) == {
        "analysis": expected[0],
        "shows_preselection": expected[1],
    }
    # What a form that opens now shows is not moved by what an open page holds.
    assert baseline_form_defaults(demo, ROOT)["matches_applied"] is False


@pytest.mark.parametrize(
    ("shown", "expected"),
    [
        (None, ("unrelated", True)),
        (DEMO_SELECTION, ("unrelated", True)),
        (APPLIED_OTHER, ("unrelated", False)),
    ],
)
def test_view_of_a_task_that_carries_no_analysis(tmp_path, shown, expected):
    service = IntakeService(tmp_path / "intake")
    demo = _demo_task(service)
    assert baseline_form_view(demo, ROOT, shown) == {
        "analysis": expected[0],
        "shows_preselection": expected[1],
    }


@pytest.mark.parametrize(
    ("shown", "expected"),
    [
        (None, ("applied", True)),
        ({"target": "类别", "groups": ["编号"], "excluded": ["处理结果"]}, ("applied", True)),
        ({"target": "类别", "groups": [], "excluded": ["处理结果"]}, ("unrelated", False)),
        ({"target": "类别", "groups": ["编号"], "excluded": []}, ("unrelated", False)),
    ],
)
def test_view_of_a_real_task(tmp_path, shown, expected):
    """For data the product does not know, the preselection is the applied baseline itself."""
    service = IntakeService(tmp_path / "intake")
    task = service.create(DEMO_GOAL, "工单.csv", REAL)
    task = apply_keyless(
        service,
        task,
        propose_baseline_analysis(
            task, target_column="类别", group_columns=["编号"], excluded_columns=["处理结果"]
        ),
        model="baseline-deterministic",
    )
    assert baseline_form_view(task, ROOT, shown) == {
        "analysis": expected[0],
        "shows_preselection": expected[1],
    }


def test_view_reads_a_selection_by_its_columns_not_by_the_order_of_a_list(tmp_path):
    """A dropdown keeps the order its user picked; a recipe names its columns in table order."""
    service = IntakeService(tmp_path / "intake")
    demo = _demo_task(service, target_column="处理结果", excluded_columns=["类别", "客户描述"])
    assert applied_baseline_mapping(demo) == {
        "target": "处理结果",
        "groups": [],
        "excluded": ["客户描述", "类别"],
    }
    shown = {"target": "处理结果", "groups": [], "excluded": ["类别", "客户描述"]}
    assert baseline_form_view(demo, ROOT, shown) == {
        "analysis": "applied",
        "shows_preselection": False,
    }
    fresh = _demo_task(service)
    assert (
        baseline_form_view(
            fresh,
            ROOT,
            {
                "target": "类别",
                "groups": ["编号"],
                "excluded": ["结案时间", "受理时间", "处理结果", "首次咨询时间"],
            },
        )["shows_preselection"]
        is True
    )


def test_page_speaks_about_the_selection_the_widgets_hold(data_page):
    """The page invites 「改选后再生成」: from then on the form shows that selection."""
    import ui.config

    stage_demo_files(ui.config.PROJECT_ROOT)
    service, _, page = data_page
    page.run()
    button(page, DEMO_SAMPLE_BUTTON).click().run()
    demo = next(item for item in service.list_sessions() if item.source.name == DEMO_SAMPLE_NAME)
    _assert_captions_speak_about_the_form(page, DEMO_SELECTION, None)
    _select(page, "答案列").select("处理结果").run()
    assert not page.exception
    _assert_captions_speak_about_the_form(page, DEMO_SELECTION, None)
    _apply(page).click().run()
    assert not page.exception
    assert _held(page)["target"] == "处理结果", "the widgets keep the selection that was applied"
    _assert_captions_speak_about_the_form(
        page, DEMO_SELECTION, _applied_mapping(service.load(demo.session_id))
    )


def test_page_names_the_preselection_again_when_the_widgets_show_it(data_page):
    """Back on the preselection its captions hold again; a fresh page always starts there."""
    import ui.config

    stage_demo_files(ui.config.PROJECT_ROOT)
    service, _, page = data_page
    page.run()
    button(page, DEMO_SAMPLE_BUTTON).click().run()
    demo = next(item for item in service.list_sessions() if item.source.name == DEMO_SAMPLE_NAME)
    _select(page, "答案列").select("处理结果").run()
    _select(page, "答案列").select("类别").run()
    assert not page.exception
    _assert_captions_speak_about_the_form(page, DEMO_SELECTION, None)
    _apply(page).click().run()
    assert not page.exception
    _assert_captions_speak_about_the_form(
        page, DEMO_SELECTION, _applied_mapping(service.load(demo.session_id))
    )
    # Another analysis replaces the task's while this page is open: the widgets keep their
    # selection, which now is neither the preselection nor what is applied.
    replaced = service.load(demo.session_id)
    apply_keyless(
        service,
        replaced,
        propose_baseline_analysis(replaced, target_column="处理结果", group_columns=["编号"]),
        model="baseline-deterministic",
    )
    page.run()
    assert not page.exception
    _assert_captions_speak_about_the_form(
        page, DEMO_SELECTION, _applied_mapping(service.load(demo.session_id))
    )
    fresh = AppTest.from_file(str(intake_ui.PAGE), default_timeout=20)
    fresh.session_state["intake_id"] = demo.session_id
    fresh.run()
    assert not fresh.exception
    assert _held(fresh) == DEMO_SELECTION, "a fresh page shows the preselection"
    _assert_captions_speak_about_the_form(
        fresh, DEMO_SELECTION, _applied_mapping(service.load(demo.session_id))
    )


def test_page_announces_a_changed_list_as_it_announces_a_changed_answer(data_page):
    """A column taken out of one of the lists is a changed selection too.

    The lists decide what the model may see: without the announcement the page would
    keep calling the form prefilled while the post-hoc outcome had become a model input.
    """
    import ui.config

    stage_demo_files(ui.config.PROJECT_ROOT)
    _, _, page = data_page
    page.run()
    button(page, DEMO_SAMPLE_BUTTON).click().run()
    _multi(page, "排除字段").unselect("处理结果").run()
    assert not page.exception
    assert _held(page) == {
        "target": "类别",
        "groups": ["编号"],
        "excluded": ["首次咨询时间", "受理时间", "结案时间"],
    }
    _assert_captions_speak_about_the_form(page, DEMO_SELECTION, None)

    keys = _form_keys(page)
    _restore(page).click().run()
    assert not page.exception
    assert _held(page) == DEMO_SELECTION, "the form is built again from the preselection"
    _restored_under_new_keys(page, keys)
    _multi(page, "业务分组字段").unselect("编号").run()
    assert not page.exception
    assert _held(page) == {
        "target": "类别",
        "groups": [],
        "excluded": ["首次咨询时间", "受理时间", "处理结果", "结案时间"],
    }
    _assert_captions_speak_about_the_form(page, DEMO_SELECTION, None)


def test_partition_follows_the_answer_column_instead_of_staying_ticked_with_other_fields(
    temporal_page,
):
    """In the same session the answer column visits one of the partition's time fields.

    The time dropdowns never offer the answer column, so the partition cannot be shown
    while it is there. A tick kept through that used to leave the dropdowns on whatever
    they fell back to — the first column, a row id — under a caption saying the fields
    were filled per the plan. The partition now leaves with the answer column, said as on
    a reopened page, and comes back with the plan's fields when the answer column moves.
    """
    service, session, page = temporal_page
    _apply_time_partition(service, session)
    page.run()
    page.selectbox(key="intake_select").select(session.session_id).run()
    assert _check(page, "按时间分区切分").value is True

    _select(page, "答案列").select("窗口结束").run()
    assert not page.exception
    assert _check(page, "按时间分区切分").value is False
    assert not any(item.label.startswith("标签窗口结束时间字段") for item in page.selectbox), (
        "the time fields of a partition the form cannot show are not offered"
    )
    assert any(
        "答案列「窗口结束」也是它的时间字段" in item.value
        and "无法原样带回" in item.value
        and "重新生成会去掉时间分区" in item.value
        for item in page.caption
    ), [item.value for item in page.caption]

    _select(page, "答案列").select("类别").run()
    assert not page.exception
    assert _check(page, "按时间分区切分").value is True, "nothing was unticked: it comes back"
    assert _select(page, "信息实际可获得时间字段").value == "记录时间"
    assert _select(page, "作出预测时间字段").value == "决策时间"
    assert _select(page, "标签窗口结束时间字段").value == "窗口结束"
    assert any("时间字段与边界已按当前方案填入" in item.value for item in page.caption)

    _apply(page).click().run()
    assert not page.exception
    policy = service.load(session.session_id).analysis.recipe.temporal_split
    assert policy is not None and policy.label_end_at_column == "窗口结束"


def test_agent_analysis_has_no_keyless_entry_that_could_replace_it(data_page):
    """The keyless form is only offered where it can reproduce what is applied."""
    service, session, page = data_page
    service.apply_analysis(session, analysis(), model="ui")
    page.run()
    page.selectbox(key="intake_select").select(session.session_id).run()
    assert not page.exception
    assert not any(item.label.startswith("答案列") for item in page.selectbox)
    assert not any(item.label == "生成基础分析并预览" for item in page.button)


def test_keyless_entry_does_not_call_a_time_partition_agent_only(data_page):
    """The form offers 「按时间分区切分」; its own caption must not send that task to the Agent."""
    service, session, page = data_page
    page.run()
    page.selectbox(key="intake_select").select(session.session_id).run()
    assert not page.exception
    assert any(item.label.startswith("按时间分区切分") for item in page.checkbox)
    assert not any(
        "时间分区" in item.value and "再配置 Agent" in item.value for item in page.caption
    )


def _applied(service, session, **choices):
    """The task with a baseline applied from `choices`."""
    return apply_keyless(
        service,
        session,
        propose_baseline_analysis(session, **choices),
        model="baseline-deterministic",
    )


def _leave_and_come_back(page, session_id):
    """The new-task view for one run: Streamlit drops the state of the widgets it did not show."""
    next(item for item in page.button if item.label.endswith("新建数据任务")).click().run()
    assert not [item for item in page.text_area if item.label.startswith("任务指令（由推断组装")]
    page.selectbox(key="intake_select").select(session_id).run()


def _captions(page):
    return [item.value for item in page.caption]


def test_applied_instruction_is_read_from_the_baseline_that_is_applied(tmp_path):
    service = IntakeService(tmp_path / "intake")
    task = _applied(
        service,
        service.create(DEMO_GOAL, "工单.csv", REAL),
        target_column="类别",
        instruction=EDITED_INSTRUCTION,
    )
    assert applied_baseline_instruction(task) == EDITED_INSTRUCTION
    # A baseline proposed without an instruction carries the one the service composed.
    plain = _applied(service, service.create(DEMO_GOAL, "工单.csv", REAL), target_column="类别")
    assert applied_baseline_instruction(plain) == plain.analysis.recipe.instruction
    assert applied_baseline_instruction(service.create(DEMO_GOAL, "工单.csv", REAL)) is None


@pytest.mark.parametrize("way", ["another view", "no input column"])
def test_a_form_built_again_shows_the_instruction_that_is_applied(data_page, way):
    """A text area that a run did not show is built again: the draft is what is applied.

    The form shows the text area only while a column is a model input, and another
    view of the page shows none of the form. Streamlit drops the state of a widget a
    run does not show, while the plain key that holds the signature of the field
    selection stays. The draft used to be written only when that signature changed,
    so the text area came back empty under the caption 「表单已按它预选字段」, and
    「生成」 stored a composed text in place of the edit.
    """
    service, _, page = data_page
    task = _applied(
        service,
        service.create(DEMO_GOAL, "工单.csv", REAL),
        target_column="类别",
        group_columns=["编号"],
        excluded_columns=["处理结果"],
        instruction=EDITED_INSTRUCTION,
    )
    page.run()
    page.selectbox(key="intake_select").select(task.session_id).run()
    assert not page.exception
    assert _draft(page) == EDITED_INSTRUCTION

    if way == "another view":
        _leave_and_come_back(page, task.session_id)
    else:
        _multi(page, "排除字段").set_value(["处理结果", "客户描述"]).run()
        assert not [t for t in page.text_area if t.label.startswith("任务指令（由推断组装")]
        _multi(page, "排除字段").set_value(["处理结果"]).run()
    assert not page.exception
    assert any("表单已按它预选字段" in value for value in _captions(page)), _captions(page)
    assert _draft(page) == EDITED_INSTRUCTION, "a form built again starts from what is applied"

    _apply(page).click().run()
    assert not page.exception
    assert service.load(task.session_id).analysis.recipe.instruction == EDITED_INSTRUCTION


def test_a_form_built_again_shows_what_it_showed_instead_of_the_preselection(data_page):
    """Another answer column and a draft that was not generated, then another view for one run.

    Built again from the preselection, the page said 「表单已按它预选字段」 over a
    form that a browser still showed with the other answer column, and the draft
    that was not generated was gone. A form built again shows what it showed last.
    """
    service, _, page = data_page
    task = _applied(
        service,
        service.create(DEMO_GOAL, "工单.csv", REAL),
        target_column="类别",
        group_columns=["编号"],
        excluded_columns=["处理结果"],
    )
    page.run()
    page.selectbox(key="intake_select").select(task.session_id).run()
    _select(page, "答案列").select("处理结果").run()
    box = next(t for t in page.text_area if t.label.startswith("任务指令（由推断组装"))
    box.set_value("还没有生成的草稿").run()
    assert not page.exception
    shown = {"target": "处理结果", "groups": ["编号"], "excluded": []}
    assert _held(page) == shown

    _leave_and_come_back(page, task.session_id)
    assert not page.exception
    assert _held(page) == shown, "the first run after the return shows the selection it showed"
    assert _draft(page) == "还没有生成的草稿"
    captions = _captions(page)
    assert not any("表单已按它预选字段" in value for value in captions), captions
    assert any("当前已有一份基础分析：调整字段重新生成会替换它" in value for value in captions)

    # Only a widget that lost its state is given a value back. A widget that keeps
    # its state shows the change that reaches it, not what it showed earlier.
    _select(page, "答案列").select("类别").run()
    assert not page.exception
    assert _held(page) == {**shown, "target": "类别"}
    assert _draft(page) != "还没有生成的草稿", "another selection composes its own draft"


def test_page_does_not_announce_a_difference_the_dropdowns_already_dropped(data_page):
    """The lists are read as their dropdowns show them, in the run that drops the column.

    「类别」 was added to the excluded list and then picked as the answer column. The
    list drops it in that run — the answer column is never excluded — but the stored
    list still named it until the dropdown was created, and the page read it before:
    it announced 「表单当前的选择与内置示例的预选不同」 and offered the way back above
    a form that showed the preselection.
    """
    import ui.config

    stage_demo_files(ui.config.PROJECT_ROOT)
    _, _, page = data_page
    page.run()
    button(page, DEMO_SAMPLE_BUTTON).click().run()
    _select(page, "答案列").select("客户描述").run()
    _multi(page, "排除字段").set_value(
        ["首次咨询时间", "受理时间", "处理结果", "结案时间", "类别"]
    ).run()
    assert not page.exception
    assert _held(page) == {
        "target": "客户描述",
        "groups": ["编号"],
        "excluded": ["首次咨询时间", "受理时间", "处理结果", "结案时间", "类别"],
    }

    _select(page, "答案列").select("类别").run()
    assert not page.exception
    assert _held(page) == DEMO_SELECTION
    _assert_captions_speak_about_the_form(page, DEMO_SELECTION, None)


def test_form_brings_the_partition_back_once_its_time_field_is_no_longer_the_answer(
    temporal_page,
):
    """A box that opens unticked because the partition cannot be shown is not an untick.

    Only the CLI applies a partition whose time field is the answer column. Such a
    page opened with the box unticked, and it stayed unticked once the answer column
    moved off the time field: 「生成」 then dropped a partition nobody had unticked,
    and no caption said so.
    """
    service, session, page = temporal_page
    _applied(
        service,
        session,
        target_column="记录时间",
        excluded_columns=["编号"],
        temporal_policy=TIME_POLICY,
    )
    page.run()
    page.selectbox(key="intake_select").select(session.session_id).run()
    assert not page.exception
    assert _check(page, "按时间分区切分").value is False
    assert any("无法原样带回" in value for value in _captions(page)), _captions(page)

    _select(page, "答案列").select("类别").run()
    assert not page.exception
    assert _check(page, "按时间分区切分").value is True, "nothing was unticked: it comes back"
    assert _select(page, "标签窗口结束时间字段").value == "窗口结束"
    assert _text(page, "观察截止").value == "2026-04-01T00:00:00Z"
    captions = _captions(page)
    assert not any("无法原样带回" in value for value in captions), captions
    assert any("时间字段与边界已按当前方案填入" in value for value in captions), captions

    _multi(page, "排除字段").set_value(["编号", "窗口结束"]).run()
    _apply(page).click().run()
    assert not page.exception
    policy = service.load(session.session_id).analysis.recipe.temporal_split
    assert policy is not None, "regenerating keeps the partition the form shows"
    assert policy.available_at_column == "记录时间"
    assert policy.label_end_at_column == "窗口结束"


def test_page_says_when_the_applied_partition_is_left_unticked(temporal_page):
    """Unticked, the time fields are hidden: no caption may say they are filled."""
    service, session, page = temporal_page
    _apply_time_partition(service, session)
    page.run()
    page.selectbox(key="intake_select").select(session.session_id).run()
    _check(page, "按时间分区切分").uncheck().run()
    assert not page.exception
    assert not [s for s in page.selectbox if s.label.startswith("标签窗口结束时间字段")]
    captions = _captions(page)
    assert not any("时间字段与边界已按当前方案填入" in value for value in captions), captions
    assert any("没有勾选" in value and "重新生成会去掉时间分区" in value for value in captions), (
        captions
    )

    # The untick is the user's own: it stays while the answer column visits a time
    # field and comes back.
    _select(page, "答案列").select("记录时间").run()
    assert any("无法原样带回" in value for value in _captions(page)), _captions(page)
    _select(page, "答案列").select("类别").run()
    assert not page.exception
    assert _check(page, "按时间分区切分").value is False
    assert any("没有勾选" in value for value in _captions(page)), _captions(page)

    # Ticked again, the fields are the ones that are applied.
    _check(page, "按时间分区切分").check().run()
    assert not page.exception
    assert _select(page, "标签窗口结束时间字段").value == "窗口结束"
    assert any("时间字段与边界已按当前方案填入" in value for value in _captions(page))


def test_page_says_what_a_partition_ticked_over_an_unshowable_one_does_to_the_plan(
    temporal_page,
):
    """The fields of a plan that cannot be shown are not the plan's: 「生成」 replaces it.

    Ticked while the answer column is one of the plan's time fields, the page showed
    six empty fields and said nothing about the partition that is applied.
    """
    service, session, page = temporal_page
    _applied(
        service,
        session,
        target_column="记录时间",
        excluded_columns=["编号"],
        temporal_policy=TIME_POLICY,
    )
    page.run()
    page.selectbox(key="intake_select").select(session.session_id).run()
    _check(page, "按时间分区切分").check().run()
    assert not page.exception
    assert _select(page, "标签窗口结束时间字段").value != "窗口结束", (
        "the plan's fields are not prefilled"
    )
    captions = _captions(page)
    assert not any("无法原样带回" in value for value in captions), captions
    assert not any("时间字段与边界已按当前方案填入" in value for value in captions), captions
    assert any("与当前方案不同" in value and "替换时间分区" in value for value in captions), (
        captions
    )


def test_a_partition_ticked_again_keeps_the_fields_that_were_typed(temporal_page):
    """Unticked, the time fields leave the page; ticked again they come back as they were.

    Streamlit drops the state of a widget a run does not show, so the fields came
    back empty, with their dropdowns on the first column.
    """
    service, session, page = temporal_page
    page.run()
    page.selectbox(key="intake_select").select(session.session_id).run()
    _check(page, "按时间分区切分").check().run()
    assert not page.exception
    assert _text(page, "观察截止").value == ""
    _select(page, "信息实际可获得时间字段").select("记录时间").run()
    _select(page, "作出预测时间字段").select("决策时间").run()
    _select(page, "标签窗口结束时间字段").select("窗口结束").run()
    _text(page, "观察截止").set_value("2026-09-01T00:00:00Z").run()

    _check(page, "按时间分区切分").uncheck().run()
    _check(page, "按时间分区切分").check().run()
    assert not page.exception
    assert _select(page, "信息实际可获得时间字段").value == "记录时间"
    assert _select(page, "作出预测时间字段").value == "决策时间"
    assert _select(page, "标签窗口结束时间字段").value == "窗口结束"
    assert _text(page, "观察截止").value == "2026-09-01T00:00:00Z"
    assert not any("当前方案按时间分区切分" in value for value in _captions(page)), _captions(page)


def test_draft_is_the_applied_instruction_whenever_the_form_shows_the_applied_columns(
    data_page,
):
    """Also on the built-in sample, whose preselection is another mapping.

    The draft of the applied selection used to be the applied instruction only while
    that selection was also the preselection. Navigating to the applied columns on the
    sample replaced the edited instruction with a composed text, and 「生成」 stored
    that in its place.
    """
    import ui.config

    stage_demo_files(ui.config.PROJECT_ROOT)
    service, _, page = data_page
    page.run()
    button(page, DEMO_SAMPLE_BUTTON).click().run()
    demo = next(item for item in service.list_sessions() if item.source.name == DEMO_SAMPLE_NAME)
    _applied(
        service,
        demo,
        target_column="处理结果",
        group_columns=["编号"],
        excluded_columns=["首次咨询时间", "受理时间", "结案时间"],
        instruction=EDITED_INSTRUCTION,
    )
    page.run()
    assert not page.exception
    assert _draft(page) != EDITED_INSTRUCTION, "the sample's preselection composes its own draft"

    _select(page, "答案列").select("处理结果").run()
    assert not page.exception
    assert _held(page) == {
        "target": "处理结果",
        "groups": ["编号"],
        "excluded": ["首次咨询时间", "受理时间", "结案时间"],
    }
    assert _draft(page) == EDITED_INSTRUCTION
    captions = _captions(page)
    assert any("表单已按它预选字段" in value for value in captions), captions
    assert not any("与下面的预选不同" in value for value in captions), captions
    assert _restore(page) is None

    _apply(page).click().run()
    assert not page.exception
    assert service.load(demo.session_id).analysis.recipe.instruction == EDITED_INSTRUCTION


def test_page_says_when_the_time_fields_no_longer_match_the_applied_plan(temporal_page):
    """「时间字段与边界已按当前方案填入」 holds only while the six fields show the plan."""
    service, session, page = temporal_page
    _apply_time_partition(service, session)
    page.run()
    page.selectbox(key="intake_select").select(session.session_id).run()
    assert any("时间字段与边界已按当前方案填入" in value for value in _captions(page))

    _select(page, "标签窗口结束时间字段").select("描述").run()
    assert not page.exception
    captions = _captions(page)
    assert not any("时间字段与边界已按当前方案填入" in value for value in captions), captions
    assert any("与当前方案不同" in value and "替换时间分区" in value for value in captions), (
        captions
    )

    _select(page, "标签窗口结束时间字段").select("窗口结束").run()
    assert any("时间字段与边界已按当前方案填入" in value for value in _captions(page))

    _text(page, "验证起点").set_value("2026-01-15T00:00:00Z").run()
    assert any("与当前方案不同" in value for value in _captions(page))
    # What the form shows is what a generation applies.
    _apply(page).click().run()
    assert not page.exception
    policy = service.load(session.session_id).analysis.recipe.temporal_split
    assert policy is not None and policy.validation_start == "2026-01-15T00:00:00Z"
    assert any("时间字段与边界已按当前方案填入" in value for value in _captions(page))


def test_generating_right_after_a_change_applies_it_and_the_form_stays_on_it(temporal_page):
    """A change and 「生成」 that reach the page in one rerun."""
    service, session, page = temporal_page
    _apply_time_partition(service, session)
    page.run()
    page.selectbox(key="intake_select").select(session.session_id).run()
    _text(page, "观察截止").set_value("2026-05-01T00:00:00Z")
    _apply(page).click().run()
    assert not page.exception
    policy = service.load(session.session_id).analysis.recipe.temporal_split
    assert policy is not None and policy.observation_end == "2026-05-01T00:00:00Z"
    assert _text(page, "观察截止").value == "2026-05-01T00:00:00Z", (
        "the form stays on what was applied"
    )
    # What was applied is what a form built again starts from.
    _leave_and_come_back(page, session.session_id)
    assert not page.exception
    assert _text(page, "观察截止").value == "2026-05-01T00:00:00Z"


# --- The fourth review's unrun leads (R179): partition state honesty ---


def test_stale_tick_on_the_unshown_partition_box_is_not_given_back(temporal_page):
    """A tick left on the box that shows while the answer column is a time field of the
    plan must not come back on a later visit to such an answer column: the user's
    standing decision on the other box is what the page keeps speaking for."""
    service, session, page = temporal_page
    _apply_time_partition(service, session)
    page.run()
    page.selectbox(key="intake_select").select(session.session_id).run()
    assert not page.exception
    _check(page, "按时间分区切分").uncheck().run()
    assert not page.exception
    _select(page, "答案列").select("记录时间").run()
    assert not page.exception
    assert _check(page, "按时间分区切分").value is False
    _check(page, "按时间分区切分").check().run()
    assert not page.exception
    _select(page, "答案列").select("类别").run()
    _select(page, "答案列").select("记录时间").run()
    assert not page.exception
    assert _check(page, "按时间分区切分").value is False, (
        "a tick left on the unshown box must not be given back on a later visit"
    )
    assert any("无法原样带回" in item.value for item in page.caption), (
        "the page must again state that this partition cannot be brought back as is"
    )


def test_a_time_field_that_leaves_its_dropdown_is_named(temporal_page):
    """A stored time field that falls out of its dropdown's options resets the dropdown
    to its default; the page must name the dropped column and the field it belonged to."""
    service, session, page = temporal_page
    _apply_time_partition(service, session)
    page.run()
    page.selectbox(key="intake_select").select(session.session_id).run()
    assert not page.exception
    assert _select(page, "作出预测时间字段").value == "决策时间"
    _select(page, "信息实际可获得时间字段").select("决策时间").run()
    assert not page.exception
    assert _select(page, "作出预测时间字段").value != "决策时间"
    assert any(
        "决策时间" in item.value and "作出预测时间字段" in item.value for item in page.caption
    ), "a silently reset time field must be named with the field it belonged to"


def test_the_page_states_a_partition_the_demo_prefill_does_not_carry(temporal_page):
    """A demo task whose applied baseline came from another mapping may hold a time
    partition (once its sample carries time columns): the preselection caption already
    says a generation replaces the analysis, and the page must also say the partition
    goes with it. The demo sample is rewritten with time columns for this task only."""
    import ui.config
    from src.workbench.demo_task import DEMO_SAMPLE_NAME

    stage_demo_files(ui.config.PROJECT_ROOT)
    demo_path = ui.config.PROJECT_ROOT / "data" / "custom" / "examples" / DEMO_SAMPLE_NAME
    demo_path.write_bytes(
        "编号,客户描述,类别,处理结果,记录时间,决策时间,窗口结束\n"
        "A1,把手松动,质量,维修,2026-01-01T00:00:00Z,2026-01-01T00:00:00Z,2026-01-02T00:00:00Z\n"
        "A2,配送延迟,物流,补偿,2026-01-05T00:00:00Z,2026-01-05T00:00:00Z,2026-01-06T00:00:00Z\n"
        "A3,屏幕碎裂,质量,换新,2026-02-01T00:00:00Z,2026-02-01T00:00:00Z,2026-02-02T00:00:00Z\n"
        "A4,发票问题,财务,补开,2026-03-01T00:00:00Z,2026-03-01T00:00:00Z,2026-03-02T00:00:00Z\n".encode()
    )
    service, _, page = temporal_page
    session = service.create("根据客户描述判断售后类别", DEMO_SAMPLE_NAME, demo_path.read_bytes())
    apply_keyless(
        service,
        session,
        propose_baseline_analysis(
            session,
            target_column="处理结果",
            excluded_columns=["编号"],
            temporal_policy=TIME_POLICY,
        ),
        model="baseline-deterministic",
    )
    page.run()
    page.selectbox(key="intake_select").select(session.session_id).run()
    assert not page.exception
    captions = [item.value for item in page.caption]
    assert any("按内置示例的字段说明预选" in value for value in captions), (
        "the demo spec still decides the columns the form shows"
    )
    assert any(
        "当前方案按时间分区切分" in value and "去掉时间分区" in value for value in captions
    ), "the applied plan's partition must be stated even when the form carries none of it"


APPLIED_RESTORE_LABEL = "恢复当前方案的字段选择"
KEYLESS_EXPANDER_LABEL = "没有 Agent 服务？用基础分析开始（产品内置判断，无需任何密钥）"


def test_real_task_offers_the_applied_selection_again_after_a_change(data_page):
    """The demo task has 「恢复内置示例的预选」; a real task whose applied baseline the
    user moved away from needs the same way back — the applied columns are not picked
    again by hand."""
    service, _, page = data_page
    session = service.create(DEMO_GOAL, "工单.csv", REAL)
    apply_keyless(
        service,
        session,
        propose_baseline_analysis(
            session,
            target_column="类别",
            group_columns=["编号"],
            excluded_columns=["处理结果"],
            instruction=EDITED_INSTRUCTION,
        ),
        model="baseline-deterministic",
    )
    page.run()
    page.selectbox(key="intake_select").select(session.session_id).run()
    assert not page.exception
    # While the form shows the applied selection there is no way back to offer.
    assert not any("与当前方案不同" in item.value for item in page.caption)
    before = _form_keys(page)
    _select(page, "答案列").select("处理结果").run()
    assert not page.exception
    assert any("与当前方案不同" in item.value and "类别" in item.value for item in page.caption), (
        "the hint must name the applied selection"
    )
    restore = next((item for item in page.button if item.label == APPLIED_RESTORE_LABEL), None)
    assert restore is not None, "a real task needs the same way back the demo has"
    restore.click().run()
    assert not page.exception
    _restored_under_new_keys(page, before)
    assert _held(page) == {"target": "类别", "groups": ["编号"], "excluded": ["处理结果"]}
    box = next(t for t in page.text_area if t.label.startswith("任务指令（由推断组装"))
    assert box.value == EDITED_INSTRUCTION, "the draft is the applied instruction again"
    _apply(page).click().run()
    assert not page.exception
    assert service.load(session.session_id).analysis.recipe.instruction == EDITED_INSTRUCTION


def test_the_restore_render_keeps_the_keyless_expander_open(data_page):
    """The restore buttons live inside the keyless expander. The rerun they trigger
    rebuilds the form under new keys; the expander must not fold away on the user at
    that moment — the restored selection has to be on screen the instant it lands,
    or the click looks like it did nothing."""
    service, _, page = data_page
    session = service.create(DEMO_GOAL, "工单.csv", REAL)
    apply_keyless(
        service,
        session,
        propose_baseline_analysis(
            session,
            target_column="类别",
            group_columns=["编号"],
            excluded_columns=["处理结果"],
            instruction=EDITED_INSTRUCTION,
        ),
        model="baseline-deterministic",
    )
    page.run()
    page.selectbox(key="intake_select").select(session.session_id).run()
    assert not page.exception
    _select(page, "答案列").select("处理结果").run()
    assert not page.exception

    def keyless():
        return next(e for e in page.expander if e.label == KEYLESS_EXPANDER_LABEL)

    assert keyless().proto.expanded is False, "a plain render leaves the user in control"
    restore = next(item for item in page.button if item.label == APPLIED_RESTORE_LABEL)
    restore.click().run()
    assert not page.exception
    assert keyless().proto.expanded is True, "the restore render keeps the form on screen"
    page.run()
    assert not page.exception
    assert keyless().proto.expanded is False, "the forced open lasts one render only"


def test_the_demo_task_walks_the_time_partition_with_real_time_columns(data_page):
    """The built-in demo sample carries time columns: a first-time user can walk
    「按时间分区切分」 end to end with real fields. Without them the checkbox led to
    nonsense options (row numbers as timestamps) — the product's anti-leakage story
    was invisible on the first touch."""
    import ui.config

    stage_demo_files(ui.config.PROJECT_ROOT)
    service, _, page = data_page
    page.run()
    button(page, DEMO_SAMPLE_BUTTON).click().run()
    assert not page.exception
    _check(page, "按时间分区切分").check().run()
    assert not page.exception
    available = _select(page, "信息实际可获得时间字段")
    assert "首次咨询时间" in available.options, (
        "the demo must offer its own time column, not nonsense fields"
    )
    available.select("首次咨询时间").run()
    _select(page, "作出预测时间字段").select("受理时间").run()
    _select(page, "标签窗口结束时间字段").select("结案时间").run()

    def boundary(prefix):
        return next(t for t in page.text_input if t.label.startswith(prefix))

    boundary("验证起点").set_value("2026-02-01T00:00:00Z").run()
    boundary("测试起点").set_value("2026-02-10T00:00:00Z").run()
    boundary("观察截止").set_value("2026-02-20T00:00:00Z").run()
    _apply(page).click().run()
    assert not page.exception, [str(e.value) for e in page.exception]
    analysed = [item for item in service.list_sessions() if item.analysis is not None]
    recipe = service.load(analysed[0].session_id).analysis.recipe
    assert recipe.temporal_split is not None, "the demo walk must land a temporal split"
    policy = recipe.temporal_split
    assert (
        policy.available_at_column,
        policy.prediction_at_column,
        policy.label_end_at_column,
    ) == (
        "首次咨询时间",
        "受理时间",
        "结案时间",
    )
    inputs = [field.column for field in recipe.inputs]
    assert inputs == ["客户描述"], "time columns are partition machinery, not model inputs"


def test_the_generation_render_keeps_the_keyless_expander_open(data_page):
    """「生成」 reruns the page with the new analysis. The caption that says what the
    form now shows — the applied selection, and that a regeneration replaces it —
    lives inside the keyless expander: folded away, the click lands on a page that
    gives no sign of where the form went. The render after a generation keeps it
    open, one render only, like the two restore buttons."""
    service, _, page = data_page
    session = service.create(DEMO_GOAL, "工单.csv", REAL)
    page.run()
    page.selectbox(key="intake_select").select(session.session_id).run()
    assert not page.exception
    _select(page, "答案列").select("类别").run()
    assert not page.exception

    def keyless():
        return next(e for e in page.expander if e.label == KEYLESS_EXPANDER_LABEL)

    _apply(page).click().run()
    assert not page.exception
    assert service.load(session.session_id).analysis is not None
    assert keyless().proto.expanded is True, "the generation render keeps the form on screen"
    page.run()
    assert not page.exception
    assert keyless().proto.expanded is False, "the forced open lasts one render only"
