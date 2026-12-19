"""01 实验页空态死端指路(R109 双切片之二):st.stop 封页无出路修复。

选点依据(r109-scout 次级扫描裁决采纳):01:38-40 空态 st.info「暂无实验
记录。请先在训练实验室(Training Lab)发起训练。」+ st.stop() 封整页——
比 app.py 更死(整页无任何出路,用户只能靠侧栏导航自救)。与 app:181/
06:112 同族,一轮清完「空态死端」族(app 首页 + 01 + 06),04_Registry
空态指路质量登记 R110。

TDD 坑与实证(R108/R109 双实证在案):01 页内按钮的 switch click 旅程钉
必须入口锚定——ui/views/ 目录下无嵌套 views/,AppTest.from_file(01 页
文件)直点 switch 按钮会抛 StreamlitAPIException「Could not find page」;
须 from_file(ui/app.py) 后 at.switch_page("views/01_Experiments.py")
进入(scout 场景 C 同机制)。

非空分支保活双钉并用:源码钉直锁本轮结构 delta(info 文案+按钮先于
st.stop+switch 接线,成本最低);旅程特征化钉锁运行时保活(最小假 DF
{run_id, status}——r109-reviewer 探针实证 01 非空路径全程列守卫,完整
跑通 KPI/筛选/表格,原「会碎在下游列依赖」的论据已证伪并修正)。
"""

from pathlib import Path

import pandas as pd
import pytest

pytest.importorskip("streamlit")
pytest.importorskip("mlflow")

ROOT = Path(__file__).resolve().parents[2]
UI = ROOT / "ui"
PAGE_EXP = UI / "views/01_Experiments.py"


def _source(path: Path) -> str:
    return path.read_text(encoding="utf-8")


def _nav_to_experiments_empty(monkeypatch):
    """入口锚定导航到 01 页空态:app.py 真实根先跑(不对其内容断言),
    跑完再打桩 ui.queries(fetch_runs→空 DF/fetch_experiments→[]),
    switch 进 01 时页模块运行时导入读到已替换属性。"""
    from streamlit.testing.v1 import AppTest

    import ui.queries

    at = AppTest.from_file(str(UI / "app.py"), default_timeout=60)
    at.run()
    assert not at.exception, [e.message for e in at.exception]
    monkeypatch.setattr(ui.queries, "fetch_runs", lambda *a, **k: pd.DataFrame())
    monkeypatch.setattr(ui.queries, "fetch_experiments", lambda *a, **k: [])
    return at.switch_page("views/01_Experiments.py").run()


def test_experiments_empty_state_offers_training_exit(monkeypatch):
    """空态指路钉:无实验记录时 info 在场且紧跟可点的「去训练实验室」
    主按钮——st.stop 封页前给出最后一条出路。"""
    at = _nav_to_experiments_empty(monkeypatch)
    assert not at.exception, [e.message for e in at.exception]
    assert any("暂无实验记录" in i.value for i in at.info), "空态 info 必须在场"
    assert any(b.label == "🏋️ 去训练实验室" for b in at.button), "空态必须有接线的主按钮"


def test_experiments_empty_state_button_navigates_to_training_lab(monkeypatch):
    """switch 旅程钉(入口锚定):点「去训练实验室」元素树切到 00 页。"""
    at = _nav_to_experiments_empty(monkeypatch)
    btn = next(b for b in at.button if b.label == "🏋️ 去训练实验室")
    btn.click().run()
    assert not at.exception, [e.message for e in at.exception]
    assert any(t.value == "🏋️ 训练实验室" for t in at.title), "必须切到 00 训练实验室"


def test_experiments_empty_branch_exit_before_stop():
    """空态分支出路结构钉(源码钉,r111-scout 建议随轮携带改名:原名
    nonempty_branch 名实不符,钉的是空态分支内 info/按钮→st.stop 顺序,
    与 R110 兄弟 test_registry_empty_branch_exit_before_stop 同构):
    只在 info 与 st.stop 之间插入按钮,不碰其他任何结构。直锁结构 delta
    成本最低;非空页面的运行时保活由兄弟旅程钉承担(见下)。R112 兄弟
    钉批量同步补 switch<stop 断言(生而绿,披露):旧三断言下把 switch
    挪到 st.stop 之后仍全绿——接线死了只有旅程钉能抓,补上后结构钉也抓。"""
    source = _source(PAGE_EXP)
    assert 'st.info("暂无实验记录。请先在训练实验室（Training Lab）发起训练。")' in source
    block = source.split('st.info("暂无实验记录。请先在训练实验室（Training Lab）发起训练。")', 1)[
        1
    ]
    stop_pos = block.find("st.stop()")
    btn_pos = block.find('st.button("🏋️ 去训练实验室"')
    switch_pos = block.find('st.switch_page("views/00_Training_Lab.py")')
    assert stop_pos != -1, "空态分支必须保持 st.stop 封页语义"
    assert btn_pos != -1 and btn_pos < stop_pos, "出路按钮必须在 st.stop 之前"
    assert switch_pos != -1 and btn_pos < switch_pos, "按钮必须接线到 00 页"
    assert switch_pos < stop_pos, "switch 接线必须在 st.stop 之前(R112)"


def test_experiments_nonempty_page_renders(monkeypatch):
    """非空页面运行时保活(旅程特征化钉,r109-reviewer nit-1 采纳升级:
    原「最小假 DF 会碎在下游列依赖」的论据被探针证伪——01 非空路径全程
    列守卫,最小 DF 完整跑通 KPI/筛选/表格)。有实验记录时空态分支
    退场、整页照常渲染。"""
    from streamlit.testing.v1 import AppTest

    import ui.queries

    at = AppTest.from_file(str(UI / "app.py"), default_timeout=60)
    at.run()
    assert not at.exception, [e.message for e in at.exception]
    monkeypatch.setattr(
        ui.queries,
        "fetch_runs",
        lambda *a, **k: pd.DataFrame([{"run_id": "abcdef1234567890", "status": "FINISHED"}]),
    )
    monkeypatch.setattr(ui.queries, "fetch_experiments", lambda *a, **k: [])
    at.switch_page("views/01_Experiments.py").run()
    assert not at.exception, [e.message for e in at.exception]
    assert not any("暂无实验记录" in i.value for i in at.info), "非空不得渲染空态分支"


def test_a_run_without_an_end_is_called_unfinished_not_running(monkeypatch):
    """R283：真实浏览器里实验页写着「运行中 1」，那条记录是 5 月留下的，训练动态里
    没有任何运行在进行。MLflow 的 RUNNING 只表示记录没有结束标记，不表示进程还在。"""
    from streamlit.testing.v1 import AppTest

    from ui import queries, runtime
    from ui.components import archive_navigation

    monkeypatch.setattr(runtime, "DISPLAY_ONLY", False)
    monkeypatch.setattr(archive_navigation, "render_archive_source", lambda **kwargs: False)
    monkeypatch.setattr(
        queries,
        "fetch_runs",
        lambda *_: pd.DataFrame(
            [
                {"run_id": "a" * 32, "status": "FINISHED", "experiment_id": "1"},
                {"run_id": "b" * 32, "status": "RUNNING", "experiment_id": "2"},
            ]
        ),
    )
    monkeypatch.setattr(queries, "fetch_experiments", lambda *_: [("1", "售后")])
    at = AppTest.from_file(str(PAGE_EXP), default_timeout=30).run()
    assert not at.exception, [e.message for e in at.exception]
    metric = {m.label: m.value for m in at.metric}
    assert "运行中" not in metric, metric
    assert metric["未结束"] == "1", metric
    note = next(c.value for c in at.caption if "结束标记" in c.value)
    assert "结束标记" in note and "训练实验室" in note, note


def test_unfinished_note_offers_a_way_to_the_activity_tab(monkeypatch):
    """R291 / R292：「未结束」的小字让人去训练动态确认，却要自己找入口；给一个次级按钮
    直接落到训练实验室的「训练动态」页签（不是默认的「配置」）。"""
    from streamlit.testing.v1 import AppTest

    from ui import queries, runtime
    from ui.components import archive_navigation

    monkeypatch.setattr(runtime, "DISPLAY_ONLY", False)
    monkeypatch.setattr(archive_navigation, "render_archive_source", lambda **kwargs: False)
    monkeypatch.setattr(
        queries,
        "fetch_runs",
        lambda *_: pd.DataFrame([{"run_id": "b" * 32, "status": "RUNNING", "experiment_id": "2"}]),
    )
    monkeypatch.setattr(queries, "fetch_experiments", lambda *_: [("2", "售后")])
    at = AppTest.from_file("ui/app.py", default_timeout=60).run()
    at = at.switch_page("views/01_Experiments.py").run()
    assert not at.exception, [e.message for e in at.exception]
    btn = next(b for b in at.button if b.label == "查看训练动态")
    assert btn.proto.type != "primary", "只指路、不抢主操作，用次级按钮"
    at = btn.click().run()
    assert not at.exception, [e.message for e in at.exception]
    assert any(t.value == "🏋️ 训练实验室" for t in at.title)
    # 测试框架读不到页签控件，落点由 `st.switch_page` 的地址参数决定：钉住这个参数。
    source = PAGE_EXP.read_text()
    assert 'switch_page("views/00_Training_Lab.py", query_params={"tab": "activity"})' in source


def test_training_lab_opens_on_the_activity_tab_only_when_asked():
    """R292：带 tab=activity 进来开「训练动态」，其余情况照旧开「配置」。"""
    from ui.views._lab_tab import default_lab_tab

    assert default_lab_tab({"tab": "activity"}) == "📋 训练动态"
    assert default_lab_tab({"tab": "configure"}) == "⚙️ 配置"
    assert default_lab_tab({}) == "⚙️ 配置"


def _unfinished_runs_at(monkeypatch, select_value):
    from streamlit.testing.v1 import AppTest

    from ui import queries, runtime
    from ui.components import archive_navigation

    monkeypatch.setattr(runtime, "DISPLAY_ONLY", False)
    monkeypatch.setattr(archive_navigation, "render_archive_source", lambda **kwargs: False)

    def fake_fetch(*_):
        return pd.DataFrame(
            [
                {"run_id": "a" * 32, "status": "FINISHED", "tags.mlflow.runName": "ok-run"},
                {"run_id": "b" * 32, "status": "RUNNING", "tags.mlflow.runName": "stale-run"},
            ]
        )

    fake_fetch.clear = lambda: None  # 页面改完状态后会清缓存
    monkeypatch.setattr(queries, "fetch_runs", fake_fetch)
    monkeypatch.setattr(queries, "fetch_experiments", lambda *_: [("1", "售后")])
    at = AppTest.from_file("ui/app.py", default_timeout=60).run()
    at = at.switch_page("views/01_Experiments.py").run()
    box = next(s for s in at.selectbox if s.label == "选择一个运行")
    return box, box.set_value(select_value).run()


def test_an_unfinished_run_can_be_marked_as_interrupted(monkeypatch):
    """R293：训练进程被强制结束后，记录会一直停在「未结束」。详情里给一个带确认的
    「标记为已中断」，把它改成 MLflow 的 KILLED 状态。"""
    from mlflow.tracking import MlflowClient

    calls: list[tuple] = []
    monkeypatch.setattr(
        MlflowClient,
        "set_terminated",
        lambda self, run_id, status=None: calls.append((run_id, status)),
    )
    _, at = _unfinished_runs_at(monkeypatch, "b" * 32)
    assert not at.exception, [e.message for e in at.exception]
    btn = next(b for b in at.button if b.label == "标记为已中断")
    assert btn.proto.type == "primary", "会改写记录状态，用主按钮样式并放在确认弹层里"
    at = btn.click().run()
    assert not at.exception, [e.message for e in at.exception]
    assert calls == [("b" * 32, "KILLED")]


def test_a_finished_run_offers_no_way_to_mark_it_interrupted(monkeypatch):
    _, at = _unfinished_runs_at(monkeypatch, "a" * 32)
    assert not at.exception, [e.message for e in at.exception]
    assert not any(b.label == "标记为已中断" for b in at.button)
