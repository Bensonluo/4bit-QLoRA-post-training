"""A new user without any Agent key can start the core path via baseline analysis."""

from pathlib import Path

import pytest

from tests.unit.keyless_confirmation import confirm_inputs

pytest.importorskip("streamlit")

from tests.unit import test_data_intake_ui as intake_ui
from tests.unit.keyless_confirmation import state_moment

data_page = intake_ui.data_page
button = intake_ui.button


TEMPORAL_CSV = (
    "编号,描述,类别,记录时间,决策时间,窗口结束\n"
    "A1,训练样本一的描述,质量,2026-01-01T00:00:00Z,2026-01-01T00:00:00Z,2026-01-02T00:00:00Z\n"
    "A2,训练样本二的描述,物流,2026-01-05T00:00:00Z,2026-01-05T00:00:00Z,2026-01-06T00:00:00Z\n"
    "A3,验证样本一的描述,质量,2026-02-01T00:00:00Z,2026-02-01T00:00:00Z,2026-02-02T00:00:00Z\n"
    "A4,测试样本一的描述,物流,2026-03-01T00:00:00Z,2026-03-01T00:00:00Z,2026-03-02T00:00:00Z\n"
).encode()


@pytest.fixture()
def temporal_page(tmp_path, monkeypatch):
    """带真实时间字段的零密钥任务页面：时间分区路径的端到端测试底座。"""
    from streamlit.testing.v1 import AppTest

    import ui.config
    from src.workbench.intake_service import IntakeService

    for name in ("PROVIDER", "BASE_URL", "MODEL", "API_KEY"):
        monkeypatch.delenv(f"TUNESMITH_AGENT_{name}", raising=False)
    monkeypatch.setattr(ui.config, "PROJECT_ROOT", tmp_path)
    service = IntakeService(tmp_path / "outputs/workbench/intake")
    session = service.create("根据描述判断售后类别", "工单.csv", TEMPORAL_CSV)
    return service, session, AppTest.from_file(str(intake_ui.PAGE), default_timeout=20)


def test_baseline_analysis_entry_needs_no_agent_client(data_page):
    service, session, page = data_page
    page.run()
    page.selectbox(key="intake_select").select(session.session_id).run()
    assert not page.exception
    assert any(e.label.startswith("没有 Agent 服务") for e in page.expander)
    target = next(s for s in page.selectbox if s.label.startswith("答案列"))
    target.select("类别").run()
    groups = next(m for m in page.multiselect if m.label.startswith("业务分组字段"))
    groups.set_value(["编号"]).run()
    apply = state_moment(page)
    assert not apply.disabled
    apply.click().run()
    assert not page.exception
    current = service.load(session.session_id)
    assert current.analysis is not None
    assert current.preview is not None
    assert current.analysis.task.goal == session.goal
    roles = {role.column: role.role for role in current.analysis.task.field_roles}
    assert roles["类别"] == "target" and roles["编号"] == "group"
    assert any("客户描述" in row.input for row in current.preview.rows)
    # 无 Agent 参与的确定性方案也如实声明边界。
    assert any("不判断业务含义" in finding.message for finding in current.analysis.findings)


def test_baseline_next_steps_bullet_avoids_cli_command_tokens(data_page):
    """页面零密钥路径的「下一步：」bullet 受众中立(R92→R183/R184):基础分析后页面渲
    染 analysis.next_steps(07_Data_Intake.py),这句同一来源的话也进 CLI stderr——页面
    用户跑不了命令,句中不得出现命令 token;动作本身(提供全量文件完成全量验证)与
    CLI 状态尾行的命令措辞单源于 next_action_phrase,序列一致、词汇分渠道。"""
    from src.workbench.intake_service import next_action_phrase

    service, session, page = data_page
    page.run()
    page.selectbox(key="intake_select").select(session.session_id).run()
    target = next(s for s in page.selectbox if s.label.startswith("答案列"))
    target.select("类别").run()
    state_moment(page).click().run()
    assert not page.exception
    text = "\n".join(m.value for m in page.markdown)
    assert "**下一步：**" in text
    assert "提供全量文件完成全量验证" in text
    for token in ("full-validate", "full-sources", "--input"):
        assert token not in text
    # CLI 命令词汇的单源仍在短语表(等值细节由 test_baseline_analysis 的钉子锁定)
    assert "运行 full-validate" in next_action_phrase("awaiting_full_data")


def test_baseline_analysis_supports_temporal_partition_fields(temporal_page):
    """基础分析可选择时间分区字段与边界；不完整或格式错误就地报错，不悄悄退回随机切分。"""
    service, session, page = temporal_page
    page.run()
    page.selectbox(key="intake_select").select(session.session_id).run()
    assert not page.exception
    target = next(s for s in page.selectbox if s.label.startswith("答案列"))
    target.select("类别").run()
    checkbox = next(c for c in page.checkbox if c.label.startswith("按时间分区切分"))
    checkbox.check().run()
    assert not page.exception
    next(s for s in page.selectbox if s.label.startswith("信息实际可获得时间字段")).select(
        "记录时间"
    ).run()
    next(s for s in page.selectbox if s.label.startswith("作出预测时间字段")).select(
        "决策时间"
    ).run()
    next(s for s in page.selectbox if s.label.startswith("标签窗口结束时间字段")).select(
        "窗口结束"
    ).run()
    apply = state_moment(page)
    # 边界未填：必须报错，不能退回随机切分。
    apply.click().run()
    assert not page.exception
    assert any("时间分区" in error.value for error in page.error)
    # 边界缺时区：不待点击，就地显示在输入框下方。
    next(t for t in page.text_input if t.label.startswith("验证起点")).input("2026-02-01").run()
    assert not page.exception
    assert any("必须明确时区" in error.value for error in page.error)
    next(t for t in page.text_input if t.label.startswith("验证起点")).input(
        "2026-02-01T00:00:00Z"
    ).run()
    next(t for t in page.text_input if t.label.startswith("测试起点")).input(
        "2026-03-01T00:00:00Z"
    ).run()
    next(t for t in page.text_input if t.label.startswith("观察截止")).input(
        "2026-04-01T00:00:00Z"
    ).run()
    # The completed temporal mapping excludes the label-window end and needs
    # a new explicit availability choice.
    state_moment(page).click().run()
    assert not page.exception
    current = service.load(session.session_id)
    policy = current.analysis.recipe.temporal_split
    assert policy is not None
    assert policy.available_at_column == "记录时间"
    assert policy.prediction_at_column == "决策时间"
    assert policy.label_end_at_column == "窗口结束"
    assert policy.validation_start == "2026-02-01T00:00:00Z"
    assert any("时间分区方案由用户指定" in f.message for f in current.analysis.findings)


def test_baseline_temporal_wrong_time_column_errors_in_place(temporal_page):
    """把编号当时间字段：服务校验的错误就地显示，方案不落地。"""
    service, session, page = temporal_page
    page.run()
    page.selectbox(key="intake_select").select(session.session_id).run()
    target = next(s for s in page.selectbox if s.label.startswith("答案列"))
    target.select("类别").run()
    next(c for c in page.checkbox if c.label.startswith("按时间分区切分")).check().run()
    next(s for s in page.selectbox if s.label.startswith("信息实际可获得时间字段")).select(
        "编号"
    ).run()
    next(s for s in page.selectbox if s.label.startswith("作出预测时间字段")).select(
        "决策时间"
    ).run()
    next(s for s in page.selectbox if s.label.startswith("标签窗口结束时间字段")).select(
        "窗口结束"
    ).run()
    for label, value in (
        ("验证起点", "2026-02-01T00:00:00Z"),
        ("测试起点", "2026-03-01T00:00:00Z"),
        ("观察截止", "2026-04-01T00:00:00Z"),
    ):
        next(t for t in page.text_input if t.label.startswith(label)).input(value).run()
    state_moment(page).click().run()
    assert not page.exception
    assert any("编号不是有效ISO时间" in error.value for error in page.error)
    assert service.load(session.session_id).analysis is None


def test_materialized_temporal_dataset_card_restates_policy_and_plain_summary(temporal_page):
    """零密钥时间方案物化后：版本卡回显实际边界与字段，并用大白话重述分区统计。"""
    service, session, page = temporal_page
    from src.workbench.baseline_analysis import propose_baseline_analysis

    session = confirm_inputs(
        service,
        session,
        propose_baseline_analysis(
            session,
            target_column="类别",
            excluded_columns=["编号"],
            temporal_policy={
                "available_at_column": "记录时间",
                "prediction_at_column": "决策时间",
                "label_end_at_column": "窗口结束",
                "validation_start": "2026-02-01T00:00:00Z",
                "test_start": "2026-03-01T00:00:00Z",
                "observation_end": "2026-04-01T00:00:00Z",
            },
        ),
    )
    session = service.apply_analysis(
        session,
        propose_baseline_analysis(
            session,
            target_column="类别",
            excluded_columns=["编号"],
            temporal_policy={
                "available_at_column": "记录时间",
                "prediction_at_column": "决策时间",
                "label_end_at_column": "窗口结束",
                "validation_start": "2026-02-01T00:00:00Z",
                "test_start": "2026-03-01T00:00:00Z",
                "observation_end": "2026-04-01T00:00:00Z",
            },
        ),
        model="baseline-deterministic",
    )
    session = service.confirm(session.session_id, session.revision)
    full = (
        TEMPORAL_CSV
        + (
            "A5,尚未成熟的描述,质量,2026-03-31T00:00:00Z,2026-03-31T00:00:00Z,2026-04-02T00:00:00Z\n"
        ).encode()
    )
    session = service.validate_full_data(session.session_id, session.revision, "full.csv", full)
    session = service.confirm_full_data(session.session_id, session.revision)
    session = service.materialize_dataset(
        session.session_id, session.revision, independent_rows_confirmed=True
    )
    assert session.dataset.statistics["row_counts"] == {
        "train": 2,
        "validation": 1,
        "test": 1,
    }
    page.run()
    page.selectbox(key="intake_select").select(session.session_id).run()
    assert not page.exception
    markdown = [item.value for item in page.markdown]
    # 版本卡回显本版本实际使用的时间边界，核对不必解析 manifest JSON。
    assert any("本数据集版本实际使用的时间分区方案" in value for value in markdown)
    assert any(
        "2026-03-01T00:00:00Z" in value and "2026-04-01T00:00:00Z" in value for value in markdown
    )
    # 分区统计以大白话重述：纳入/排除与「不随机补数」如实可读。
    assert any("按已确认的时间边界划分" in value for value in markdown)
    assert any("共纳入 4 条（全量 5 条）" in value for value in markdown)
    assert any("另有 1 条" in value and "没有随机补数" in value for value in markdown)
    assert any("分区就绪只说明数据已按规则隔离" in value for value in markdown)


def test_zero_state_names_keyless_path_before_any_task(tmp_path, monkeypatch):
    """零态零密钥路牌钉（R130）：基础分析入口在任务创建后才渲染（st.stop 之下），
    此前无任务首屏只有 Agent 配置面板——北极星契约「无密钥可走通基础路径」必须
    在第一屏可见，不能等用户碰壁后才发现。"""
    from streamlit.testing.v1 import AppTest

    import ui.config

    for name in ("PROVIDER", "BASE_URL", "MODEL", "API_KEY"):
        monkeypatch.delenv(f"TUNESMITH_AGENT_{name}", raising=False)
    monkeypatch.setattr(ui.config, "PROJECT_ROOT", tmp_path)
    page = AppTest.from_file(str(intake_ui.PAGE), default_timeout=20)
    page.run()
    assert not page.exception
    captions = " ".join(c.value for c in page.caption)
    assert "没有 Agent 服务" in captions, "路牌必须点名真实折叠器标签（指真实控件）"
    assert "不需要任何密钥" in captions
    assert "创建任务后" in captions, "指路必须如实：入口在创建任务之后才出现"


def test_primary_analyze_error_without_model_points_to_baseline(data_page):
    """主 CTA 无模型报错指路钉（R130）：点「联合分析目标与数据」未配置模型时，
    报错必须就地提到零密钥基础分析入口，而非只令「去填模型名称」。"""
    service, session, page = data_page
    page.run()
    page.selectbox(key="intake_select").select(session.session_id).run()
    assert not page.exception
    next(b for b in page.button if b.label == "联合分析目标与数据").click().run()
    assert not page.exception
    errors = " ".join(e.value for e in page.error)
    assert "请填写支持工具调用的模型名称" in errors
    assert "基础分析" in errors, "无模型报错必须就地指路零密钥替代入口"
    # 主 CTA 正下方的指路句同屏在场（不必滚动发现折叠器标签才发现这条路）
    captions = " ".join(c.value for c in page.caption)
    assert "零密钥入口" in captions


def test_agent_settings_panel_demoted_to_optional_and_collapsed():
    """Agent 设置面板降位钉（R130，源码钉——AppTest 不暴露 expander 的展开态）：
    面板必须默认折叠且标签自陈可选，无配置新用户第一屏不再直面供应商/URL/Key
    表单（agent-first 框定与北极星门面承诺相悖）。"""
    source = (Path(intake_ui.PAGE).parents[1] / "components" / "agent_settings.py").read_text(
        encoding="utf-8"
    )
    label_pos = source.find("分析模型设置（Agent 服务")
    assert label_pos != -1, "设置面板标签必须在场（R136 起含「Agent 服务」桥接词）"
    before = source[max(0, label_pos - 60) : label_pos]
    assert "st.expander(" in before, "标签必须是 st.expander 的标题"
    block = source[label_pos : label_pos + 200]
    assert "可选" in block, "面板标签必须自陈可选"
    assert "expanded=False" in block, "面板必须默认折叠（不再 agent-first 展开）"
    assert "expanded=not " not in block, "不得回归「无配置即展开」的旧逻辑"


def test_agent_only_features_point_to_settings_panel_when_unconfigured():
    """Agent-only 功能未配置指路钉（R137，源码钉；R140 扩至第三处）：主分析路径
    有 R130 就地零密钥指路，Agent-only 功能现场——业务评分/训练方案/数据方案修订
    （r137-audit 补充的漏点）——报错只说「缺模型」不说在哪配。未配置时按钮旁必须
    指路侧栏「分析模型设置（Agent 服务）」面板（R136 桥接名），三处同文案（一个
    词表，不是两套指路话术）。"""
    source = Path(intake_ui.PAGE).read_text(encoding="utf-8")
    assert source.count("此功能需要 Agent 服务，尚未配置模型") == 3, (
        "业务评分/训练方案/数据方案修订三处按钮旁必须各有未配置指路 caption"
    )
    assert source.count("在左侧边栏「分析模型设置（Agent 服务）」") >= 3, (
        "指路必须落到 R136 桥接名的面板全名（≥三处未配置指路 + R141 面板级授权"
        "指路等同词表；不得再出现「上方」等陈旧方位词）"
    )
    assert "上方「分析模型设置」" not in source, "R141：面板在侧栏，不得残留「上方」方位词"


def test_inference_panel_shows_archetype_and_editable_instruction_takes_effect(data_page):
    """推断亮出来:任务形态/依据可见,指令草稿可编辑且编辑生效。"""
    service, session, page = data_page
    page.run()
    page.selectbox(key="intake_select").select(session.session_id).run()
    target = next(s for s in page.selectbox if s.label.startswith("答案列"))
    target.select("类别").run()
    # 推断面板可见:分类形态+实测依据+指令草稿(含数据观测到的类别值)
    assert any(e.label.startswith("数据推断的任务形态：分类") for e in page.expander)
    assert any("不同取值" in c.value and "唯一率" in c.value for c in page.caption)
    instruction_box = next(t for t in page.text_area if t.label.startswith("任务指令（由推断组装"))
    assert "答案必须且只能是以下之一" in instruction_box.value
    assert "质量" in instruction_box.value

    # 编辑指令 → 应用后生效
    instruction_box.set_value("判断售后类别，答案只给一个词。").run()
    state_moment(page).click().run()
    assert not page.exception
    current = service.load(session.session_id)
    assert current.analysis.recipe.instruction == "判断售后类别，答案只给一个词。"


def test_cleared_instruction_falls_back_to_auto_composed(data_page):
    """清空指令 → 按最新推断自动组装(不把空串当指令)。"""
    service, session, page = data_page
    page.run()
    page.selectbox(key="intake_select").select(session.session_id).run()
    next(s for s in page.selectbox if s.label.startswith("答案列")).select("类别").run()
    instruction_box = next(t for t in page.text_area if t.label.startswith("任务指令（由推断组装"))
    instruction_box.set_value("   ").run()
    state_moment(page).click().run()
    assert not page.exception
    current = service.load(session.session_id)
    assert "答案必须且只能是以下之一" in current.analysis.recipe.instruction
    # 推断依据随分析存档(业务理解区刷新后仍可见)
    assert any("任务形态推断：分类" in f.message for f in current.analysis.findings)


def test_archetype_badge_shown_in_business_understanding(data_page, monkeypatch):
    """分析应用后,业务理解区顶部显示任务形态徽标(来自存档 findings)。"""

    service, session, page = data_page
    page.run()
    page.selectbox(key="intake_select").select(session.session_id).run()
    next(s for s in page.selectbox if s.label.startswith("答案列")).select("类别").run()
    state_moment(page).click().run()
    assert not page.exception
    assert any("任务形态推断：分类" in message.value for message in page.success), (
        "业务理解顶部应显示分类徽标"
    )
    # 依据详情仍在 findings 列表(数据判断区),不因徽标丢失
    assert any("唯一率" in c.value for c in page.caption)
