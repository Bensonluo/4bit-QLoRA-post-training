"""B4 task-page section: current process, no weights, evidence kept apart."""

import pytest

pytest.importorskip("streamlit")

from src.workbench.evaluation_suites import EvalSuiteService
from tests.unit import test_data_intake_ui as intake_ui
from tests.unit.test_full_data import FULL, approved

data_page = intake_ui.data_page


def _ready(service):
    session = approved(service)
    session = service.validate_full_data(session.session_id, session.revision, "full.csv", FULL)
    session = service.confirm_full_data(session.session_id, session.revision)
    session = service.materialize_dataset(session.session_id, session.revision)
    # The page reads suites from <PROJECT_ROOT>/outputs/workbench/evaluation-suites.
    EvalSuiteService(service.root.parent / "evaluation-suites").freeze(
        service.load(session.session_id)
    )
    return session


@pytest.fixture()
def frozen_page(data_page):
    """A task with a frozen development suite; the section renders with it."""
    service, _, page = data_page
    session = _ready(service)
    return service, session, page


def _open(page, session):
    page.run()
    page.selectbox(key="intake_select").select(session.session_id).run()
    assert not page.exception
    return page


def _button(page, label):
    return next(item for item in page.button if item.label == label)


def _texts(page):
    return [item.value for item in (*page.markdown, *page.caption, *page.error, *page.success)]


def _evidence(page):
    return next(table.value for table in page.table if "证据" in table.value.columns)


def _store_names(page_root):
    workbench = page_root / "outputs" / "workbench"
    return sorted(path.name for path in workbench.iterdir()) if workbench.exists() else []


def test_no_baseline_state_is_labelled_and_reads_nothing_into_existence(frozen_page, tmp_path):
    service, session, page = frozen_page
    _open(page, session)
    before = _store_names(tmp_path)
    evidence = _evidence(page).set_index("证据")
    assert evidence.loc["现有流程结果", "状态"] == "尚无"
    assert "没有对照也能继续训练" in evidence.loc["现有流程结果", "说明"]
    assert evidence.loc["零样本探针（可选）", "状态"] == "未运行"
    assert evidence.loc["候选模型对照", "状态"] == "尚无"
    assert evidence.loc["最终验收", "状态"] == "未进行"
    assert _store_names(tmp_path) == before
    assert not (tmp_path / "outputs/workbench/baseline-exports").exists()


def test_a_rule_is_answered_scored_and_shown_where_it_falls_short(frozen_page):
    service, session, page = frozen_page
    _open(page, session)
    assert _button(page, "用规则作答开发题").disabled
    next(area for area in page.text_input if area.label == "规则").input("不存在的词").run()
    _button(page, "用规则作答开发题").click().run()
    assert not page.exception
    texts = _texts(page)
    assert any("规则 `不存在的词` 作答" in text for text in texts)
    assert any("不作为模型来源" in text for text in texts)
    assert _evidence(page).set_index("证据").loc["现有流程结果", "状态"] == "已有"
    rows = next(frame.value for frame in page.dataframe if "结果" in frame.value.columns)
    assert rows.iloc[0]["结果"] == "未返回"
    assert set(rows.columns) == {"结果", "现有流程答案", "标准答案", "题目输入"}
    assert _button(page, "生成开发题导出").disabled is False


def test_a_broken_rule_reports_the_reason_and_leaves_no_score(frozen_page, tmp_path):
    service, session, page = frozen_page
    _open(page, session)
    next(area for area in page.text_input if area.label == "规则").input("(未闭合").run()
    _button(page, "用规则作答开发题").click().run()
    assert not page.exception
    assert any("写法有误" in item.value for item in page.error)
    assert not (tmp_path / "outputs/workbench/baseline-scores").exists()
    assert _evidence(page).set_index("证据").loc["现有流程结果", "状态"] == "尚无"


class _Upload:
    name = "回答.csv"

    def __init__(self, body):
        self._body = body.encode("utf-8")

    def getvalue(self):
        return self._body


def test_a_returned_file_is_previewed_then_saved_on_an_explicit_choice(
    frozen_page, tmp_path, monkeypatch
):
    from ui.components import process_baseline

    service, session, page = frozen_page
    _open(page, session)
    _button(page, "生成开发题导出").click().run()
    assert not page.exception
    assert any("已导出" in text for text in _texts(page))
    assert not (tmp_path / "outputs/workbench/baseline-imports").exists()

    monkeypatch.setattr(
        process_baseline, "_uploaded_file", lambda _sid: _Upload("case_id,prediction\n")
    )
    page.run()
    assert not page.exception
    assert any("已对齐 0" in text and "缺" in text for text in _texts(page))
    save = _button(page, "保存这份结果")
    assert not save.disabled
    save.click().run()
    # Incomplete by default: refused, and earlier evidence is untouched.
    assert any("不完整" in item.value for item in page.error)
    assert not (tmp_path / "outputs/workbench/baseline-imports").exists()
    next(item for item in page.checkbox if item.label.startswith("接受不完整")).check().run()
    _button(page, "保存这份结果").click().run()
    assert not page.exception
    assert any("已保存" in item.value for item in page.success)
    scores = page.selectbox(key=f"pb_score_{session.session_id}")
    page.run()
    assert "答对 0/" in scores.options[0]
    # Reopening shows the stored score; nothing is scored or saved a second time.
    count = len(list((tmp_path / "outputs/workbench/baseline-scores").glob("*.json")))
    page.run()
    assert len(scores.options) == 1
    assert len(list((tmp_path / "outputs/workbench/baseline-scores").glob("*.json"))) == count


def test_cost_never_fills_a_blank_input_with_zero(frozen_page):
    service, session, page = frozen_page
    _open(page, session)
    prefix = f"pb_cost_current_seconds_per_item_{session.session_id}"
    page.number_input(key=prefix).set_value(30).run()
    page.number_input(key=f"pb_cost_candidate_seconds_per_item_{session.session_id}").set_value(
        3
    ).run()
    _button(page, "折算成本").click().run()
    assert not page.exception
    texts = _texts(page)
    assert any("未提供" in text and "合计 未提供" in text for text in texts)
    assert any("成本输入不完整" in text and "不给回报结论" in text for text in texts)
    assert not any("候选相对当前做法" in text for text in texts)


def test_display_only_mode_shows_the_section_and_disables_every_write(tmp_path, monkeypatch):
    from tests.unit import test_intake_display_readonly_ui as readonly

    root = tmp_path / "workspace"
    service = readonly.IntakeService(root / readonly.INTAKE)
    session = _ready(service)
    readonly.configure(monkeypatch, root)
    page = readonly.direct()
    readonly.clean(page)
    _open(page, session)
    readonly.unchanged(root, readonly.snapshot(root))
    assert _evidence(page).set_index("证据").loc["现有流程结果", "状态"] == "尚无"
    for label in ("用规则作答开发题", "生成开发题导出", "折算成本"):
        assert _button(page, label).disabled
    assert next(area for area in page.text_input if area.label == "规则").disabled
    assert not (root / "outputs/workbench/baseline-scores").exists()
