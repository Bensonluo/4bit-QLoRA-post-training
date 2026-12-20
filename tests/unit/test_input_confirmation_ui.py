"""A3 · The keyless form asks for the input confirmation on the operator's own data.

The product does not infer when a field exists in the business. Before a baseline
analysis of custom data is generated, the form shows what the model will receive,
the first field whose removal changes the results, and asks for the moment of
prediction. Built-in examples are exempt. Nothing is written before 「生成」.
"""

import pytest
from streamlit.testing.v1 import AppTest

from src.workbench.demo_task import demo_create_payload
from src.workbench.input_confirmation import input_confirmation_problem
from src.workbench.intake_service import IntakeService
from tests.unit import test_data_intake_ui as intake_ui
from tests.unit.keyless_confirmation import MOMENT
from tests.unit.test_input_review import late_field_rows

data_page = intake_ui.data_page
ROOT = intake_ui.PAGE.parents[1]
LATE = late_field_rows(6)


@pytest.fixture()
def late_page(tmp_path, monkeypatch):
    import ui.config

    for name in ("PROVIDER", "BASE_URL", "MODEL", "API_KEY"):
        monkeypatch.delenv(f"TUNESMITH_AGENT_{name}", raising=False)
    monkeypatch.setattr(ui.config, "PROJECT_ROOT", tmp_path)
    service = IntakeService(tmp_path / "outputs/workbench/intake")
    session = service.create("根据客户留言判断售后问题类型", "工单.csv", LATE)
    page = AppTest.from_file(str(intake_ui.PAGE), default_timeout=20)
    return service, session, page


def _box(page, kind, prefix):
    return next(item for item in getattr(page, kind) if item.label.startswith(prefix))


def _open(session, page):
    page.run()
    page.selectbox(key="intake_select").select(session.session_id).run()
    _box(page, "selectbox", "答案列").select("category").run()
    _box(page, "multiselect", "业务分组字段").set_value(["ticket_id"]).run()
    return page


def test_no_provider_opens_the_keyless_entry(late_page):
    """Without a saved analysis service the keyless form is on the first screen."""
    import ui.config

    _, session, page = late_page
    assert not (ui.config.PROJECT_ROOT / "outputs/workbench/agent-settings.json").exists()
    page.run()
    page.selectbox(key="intake_select").select(session.session_id).run()
    assert not page.exception
    assert any(item.label.startswith("没有 Agent 服务") for item in page.expander)
    # The keyless form's widgets are built, so a first-screen visitor sees them.
    assert any(item.label.startswith("答案列") for item in page.selectbox)
    assert not any(item.label.startswith("预测时刻") for item in page.text_input)


def test_form_shows_the_inputs_the_first_risk_and_asks_for_the_moment(late_page):
    service, session, page = late_page
    _open(session, page)
    assert not page.exception
    shown = "\n".join(item.value for item in page.code)
    assert "first_message" in shown and "closure_action" in shown and "→ 预测「category」" in shown
    warning = "\n".join(item.value for item in page.warning)
    assert "「closure_action」" in warning
    assert "排除「closure_action」" in [item.label for item in page.button]
    assert "保留「closure_action」" in [item.label for item in page.button]
    # Nothing is written by looking at it.
    assert service.load(session.session_id).input_confirmation is None
    assert service.load(session.session_id).revision == session.revision


def test_generating_without_a_moment_is_refused_and_writes_nothing(late_page):
    service, session, page = late_page
    _open(session, page)
    _box(page, "button", "生成基础分析并预览").click().run()
    error = "\n".join(item.value for item in page.error)
    assert "请说明预测时刻" in error
    assert service.load(session.session_id).analysis is None
    assert service.load(session.session_id).input_confirmation is None


def test_a_moment_alone_does_not_confirm_inputs(late_page):
    service, session, page = late_page
    _open(session, page)
    _box(page, "text_input", "预测时刻").input(MOMENT).run()
    _box(page, "multiselect", "预测时已存在的输入字段").set_value(["first_message"]).run()
    _box(page, "button", "生成基础分析并预览").click().run()
    assert any("closure_action" in item.value and "尚未确认" in item.value for item in page.error)
    current = service.load(session.session_id)
    assert current.revision == session.revision
    assert current.input_confirmation is None
    assert current.analysis is None


def test_changing_the_moment_requires_a_new_availability_choice(late_page):
    service, session, page = late_page
    _open(session, page)
    _box(page, "text_input", "预测时刻").input("工单结案之后").run()
    _box(page, "multiselect", "预测时已存在的输入字段").set_value(
        ["first_message", "closure_action"]
    ).run()
    _box(page, "text_input", "预测时刻").input(MOMENT).run()
    assert _box(page, "multiselect", "预测时已存在的输入字段").value == []
    _box(page, "button", "生成基础分析并预览").click().run()
    assert service.load(session.session_id).input_confirmation is None


def test_exclude_repairs_the_first_risk_without_a_key(late_page):
    service, session, page = late_page
    _open(session, page)
    _box(page, "button", "排除「closure_action」").click().run()
    assert not page.exception
    assert _box(page, "multiselect", "排除字段").value == ["closure_action"]
    moment = _box(page, "text_input", "预测时刻")
    assert not moment.disabled
    moment.input(MOMENT).run()
    _box(page, "multiselect", "预测时已存在的输入字段").set_value(["first_message"]).run()
    _box(page, "button", "生成基础分析并预览").click().run()
    assert not page.exception
    applied = service.load(session.session_id)
    assert applied.agent_model == "baseline-deterministic"
    assert [field.column for field in applied.analysis.recipe.inputs] == ["first_message"]
    assert applied.input_confirmation.prediction_moment == MOMENT
    assert applied.input_confirmation.available_columns == ["first_message"]
    assert input_confirmation_problem(applied) is None
    # Without the post-closure field the message alone does not tell the two
    # answers apart: every row is now an honest conflict for the operator to resolve.
    assert applied.preview.counts["conflict"] == len(LATE.decode().splitlines()) - 1


def test_keep_confirms_a_field_that_exists_at_the_moment(late_page):
    service, session, page = late_page
    _open(session, page)
    _box(page, "text_input", "预测时刻").input("工单结案之后复盘").run()
    _box(page, "button", "保留「closure_action」").click().run()
    assert "已确认「closure_action」" in "\n".join(item.value for item in page.info)
    assert service.load(session.session_id).input_confirmation is None
    _box(page, "multiselect", "预测时已存在的输入字段").set_value(
        ["first_message", "closure_action"]
    ).run()
    _box(page, "button", "生成基础分析并预览").click().run()
    applied = service.load(session.session_id)
    assert applied.input_confirmation.available_columns == ["first_message", "closure_action"]


def test_returning_to_the_page_shows_the_last_confirmation(late_page):
    service, session, page = late_page
    _open(session, page)
    _box(page, "button", "排除「closure_action」").click().run()
    _box(page, "text_input", "预测时刻").input(MOMENT).run()
    _box(page, "multiselect", "预测时已存在的输入字段").set_value(["first_message"]).run()
    _box(page, "button", "生成基础分析并预览").click().run()
    assert not page.exception
    caption = "\n".join(item.value for item in page.caption)
    assert f"上次确认：{MOMENT}" in caption


def test_builtin_example_asks_for_nothing(data_page):
    import ui.config

    service, _, page = data_page
    intake_ui.stage_demo_files(ui.config.PROJECT_ROOT)
    payload = demo_create_payload(ui.config.PROJECT_ROOT, None)
    assert payload is not None
    goal, raw, name, description = payload
    session = service.create(goal, name, raw, data_description=description)
    page.run()
    page.selectbox(key="intake_select").select(session.session_id).run()
    assert not page.exception
    assert not any(item.label.startswith("预测时刻") for item in page.text_input)
    assert not any(item.label.startswith("排除「") for item in page.button)


def test_display_only_shows_the_confirmation_and_cannot_write(monkeypatch, tmp_path):
    """A visitor of the showcase sees the question; every control is inert."""
    from tests.unit import test_intake_display_readonly_ui as display

    root = tmp_path / "workspace"
    service = IntakeService(root / "outputs/workbench/intake")
    session = service.create("根据客户留言判断售后问题类型", "工单.csv", LATE)
    before = display.snapshot(root)
    display.configure(monkeypatch, root)
    mkdirs, _, statements = display.observe_storage(monkeypatch, root)
    page = display.direct()
    display.clean(page)
    page.selectbox(key="intake_select").select(session.session_id).run()
    display.clean(page)
    _box(page, "selectbox", "答案列").select("category").run()
    _box(page, "multiselect", "业务分组字段").set_value(["ticket_id"]).run()
    display.clean(page)
    assert "「closure_action」" in "\n".join(item.value for item in page.warning)
    assert _box(page, "text_input", "预测时刻").disabled
    assert _box(page, "multiselect", "预测时已存在的输入字段").disabled
    for label in ("排除「closure_action」", "保留「closure_action」", "生成基础分析并预览"):
        assert _box(page, "button", label).disabled, label
    display.unchanged(root, before)
    assert not mkdirs, f"Display mode attempted mkdir: {mkdirs}"
    writes = [
        sql
        for sql in statements
        if sql.lstrip().split()[0].upper()
        in {"CREATE", "ALTER", "DROP", "INSERT", "UPDATE", "DELETE", "REPLACE"}
    ]
    assert not writes, f"Display mode executed write SQL: {writes}"
