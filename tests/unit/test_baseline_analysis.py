"""Baseline analysis gives a zero-Agent entry that still tells the truth."""

import pytest

from src.workbench.baseline_analysis import propose_baseline_analysis
from src.workbench.intake_models import IntakeAnalysis
from src.workbench.intake_service import IntakeService, next_action_phrase
from tests.unit.keyless_confirmation import confirm_inputs
from tests.unit.test_data_intake import CSV


@pytest.fixture()
def store(tmp_path):
    service = IntakeService(tmp_path / "intake")
    session = service.create("根据客户描述判断售后类别", "工单.csv", CSV)
    return service, session


def test_baseline_requires_target_and_covers_all_columns(store):
    _, session = store
    with pytest.raises(ValueError, match="答案列"):
        propose_baseline_analysis(session, target_column="不存在")
    analysis = propose_baseline_analysis(session, target_column="类别")
    assert isinstance(analysis, IntakeAnalysis)
    roles = {role.column: role.role for role in analysis.task.field_roles}
    assert set(roles) == {"编号", "客户描述", "类别", "处理结果"}
    assert roles["类别"] == "target"
    assert "复述题目" in analysis.recipe.instruction
    assert analysis.recipe.group_columns == []
    assert analysis.recipe.targets[0].value_kind == "categorical"
    assert not analysis.questions
    assert any("不判断业务含义" in finding.message for finding in analysis.findings)


def test_baseline_respects_groups_and_exclusions(store):
    _, session = store
    analysis = propose_baseline_analysis(
        session,
        target_column="类别",
        group_columns=["编号"],
        excluded_columns=["处理结果"],
    )
    roles = {role.column: role.role for role in analysis.task.field_roles}
    assert roles["编号"] == "group"
    assert roles["处理结果"] == "metadata"
    assert analysis.recipe.group_columns == ["编号"]
    inputs = {field.column for field in analysis.recipe.inputs}
    assert inputs == {"客户描述"}


def test_baseline_applies_through_the_real_preview_pipeline(store):
    service, session = store
    session = confirm_inputs(
        service,
        session,
        propose_baseline_analysis(session, target_column="类别", group_columns=["编号"]),
    )
    session = confirm_inputs(
        service,
        session,
        propose_baseline_analysis(session, target_column="类别", group_columns=["编号"]),
    )
    updated = service.apply_analysis(
        session,
        propose_baseline_analysis(session, target_column="类别", group_columns=["编号"]),
        model="baseline-deterministic",
    )
    assert updated.preview is not None
    rows = updated.preview.rows
    assert rows
    assert "客户描述" in rows[0].input
    assert rows[0].target in {"质量", "物流"}
    assert any(finding.kind == "needs_business_input" for finding in updated.analysis.findings)


def test_baseline_next_steps_are_audience_neutral_command_free(store):
    """零密钥路径 next_steps 手写句改受众中立(R92→R183/R184 词汇契约演进):这同一句
    话被 CLI stderr「下一步：」行(report_summary)与页面 bullet(07_Data_Intake.py)双渠
    道渲染,任何渠道词汇都会对另一渠道成噪音——页面用户跑不了命令,终端用户点不了区
    块。手写句只描述动作(提供全量文件完成全量验证),不含命令 token;命令措辞仍单源
    于 next_action_phrase,由 CLI 状态尾行在命令可执行的时机(确认后 awaiting_full_data)
    给出,两渠道动作序列一致、各自可执行。"""
    _, session = store
    step = propose_baseline_analysis(session, target_column="类别").next_steps[0]
    assert "核对真实转换预览并确认业务含义" in step
    assert "提供全量文件" in step and "完成全量验证" in step
    for token in ("full-validate", "full-sources", "--input"):
        assert token not in step
    # CLI 命令词汇的单源仍在短语表,awaiting_full_data 短语照常点名工具
    phrase = next_action_phrase("awaiting_full_data")
    assert "提供全量文件并运行 full-validate 验证" in phrase
    assert "（多资料任务用 full-sources）" in phrase


def test_baseline_cli_prints_canonical_tail_and_next_steps_line(tmp_path):
    """CLI 零密钥路径用户可见双行(R92/R184):baseline-analyze 跑完 stderr 同时有公共
    尾行(next_action_phrase 单一来源,跑完态为 review_preview)与「下一步：」行
    (report_summary 渲染 analysis.next_steps)。R184 起「下一步：」行受众中立、不含
    命令 token——命令措辞由状态尾行在可执行时机给出(review_preview 先拿到确认指引,
    确认后 awaiting_full_data 尾行才点名 full-validate),预告粒度由「随后提供全量文
    件」保留。页面 bullet 的同句钉在 test_baseline_analysis_ui。"""
    from tests.unit.test_full_data_cli import invoke

    service = IntakeService(tmp_path / "intake")
    session = service.create("根据客户描述判断售后类别", "工单.csv", CSV)
    result = invoke(
        service,
        "baseline-analyze",
        session.session_id,
        "--target",
        "类别",
        "--prediction-moment",
        "工单结案后复盘（此时处理结果已存在）",
        "--available",
        "编号,客户描述,处理结果",
    )
    assert result.returncode == 0, result.stderr
    assert next_action_phrase("review_preview") in result.stderr
    assert "下一步：" in result.stderr
    assert "提供全量文件完成全量验证" in result.stderr
    assert "full-validate" not in result.stderr


def test_forecast_shaped_goal_gets_leakage_warning(store):
    """预测型目标在零密钥路径得到泄漏预警:不做时间分区=假效果,如实告知。"""
    _, original = store
    forecast = original.model_copy(deep=True)
    object.__setattr__(forecast, "goal", "根据披露文本预测未来20个交易日是否上涨")
    analysis = propose_baseline_analysis(forecast, target_column="类别")
    warnings = [f for f in analysis.findings if "泄漏" in f.message]
    assert warnings, "预测型目标必须有泄漏预警"
    assert "泄漏" in warnings[0].message
    plain = propose_baseline_analysis(original, target_column="类别")
    assert not any("泄漏" in f.message for f in plain.findings)


def test_high_cardinality_target_gets_wrong_column_warning(tmp_path):
    """近乎全唯一的答案列得到「可能选错答案列」预警;抽取类任务不阻断。"""
    service = IntakeService(tmp_path / "intake")
    rows = "描述,工单编号\n" + "".join(f"问题{i},GD-{i:03d}\n" for i in range(1, 11))
    session = service.create("根据描述生成工单编号", "tickets.csv", rows.encode())
    analysis = propose_baseline_analysis(session, target_column="工单编号")
    warnings = [f for f in analysis.findings if "选错" in f.message or "唯一" in f.message]
    assert warnings and "编号/ID" in warnings[0].message
    # 正常分类目标不触发
    normal = IntakeService(tmp_path / "intake2")
    normal_rows = "描述,类别\n" + "".join(
        f"问题{i},{'质量' if i % 2 else '物流'}\n" for i in range(1, 11)
    )
    session2 = normal.create("判断类别", "t.csv", normal_rows.encode())
    analysis2 = propose_baseline_analysis(session2, target_column="类别")
    # 判别词用预警专属短语「选错」:任务形态推断 finding 也含「唯一率」字样,不冲突
    assert not any("选错" in f.message for f in analysis2.findings)


def test_label_variants_are_flagged_for_cleanup(tmp_path):
    """同一业务含义的多种写法被检出并建议归一;干净标签不触发。"""
    service = IntakeService(tmp_path / "intake")
    rows = "描述,类别\n" + "".join(
        f"问题{i},{'质量。' if i % 3 == 0 else '质量' if i % 3 == 1 else '物流'}\n"
        for i in range(1, 10)
    )
    session = service.create("判断类别", "t.csv", rows.encode())
    analysis = propose_baseline_analysis(session, target_column="类别")
    warnings = [f for f in analysis.findings if "多种写法" in f.message]
    assert warnings and "质量" in warnings[0].message and "map_values" in warnings[0].message

    clean = IntakeService(tmp_path / "intake2")
    rows2 = "描述,类别\n" + "".join(
        f"问题{i},{'质量' if i % 2 else '物流'}\n" for i in range(1, 10)
    )
    session2 = clean.create("判断类别", "t.csv", rows2.encode())
    assert not any(
        "多种写法" in f.message
        for f in propose_baseline_analysis(session2, target_column="类别").findings
    )


def test_label_variants_get_map_values_draft_in_recipe(tmp_path):
    """变体检出后自动生成归一草案:map_values 预置进答案列转换,finding 附可直接采用的规则。"""
    service = IntakeService(tmp_path / "intake")
    labels = ["质量", "质量。", "质量", "物流", "质量", "物流", "质量", "质量", "物流", "质量"]
    rows = "描述,类别\n" + "".join(f"问题{i},{label}\n" for i, label in enumerate(labels, 1))
    session = service.create("判断类别", "t.csv", rows.encode())
    analysis = propose_baseline_analysis(session, target_column="类别")
    messages = [finding.message for finding in analysis.findings]
    assert any("已生成归一规则草案" in message and "质量。→质量" in message for message in messages)
    target = analysis.recipe.targets[0]
    assert len(target.transforms) == 1
    draft = target.transforms[0]
    assert draft.operation == "map_values"
    # 草案覆盖答案列全部已见取值:变体映射到多数写法,非变体原样保留(严格映射不报错)。
    assert draft.mapping == {"质量": "质量", "质量。": "质量", "物流": "物流"}
    # 草案走真实链路:预览里变体已归一,答案只剩规范写法。
    session = confirm_inputs(service, session, analysis)
    session = confirm_inputs(service, session, analysis)
    updated = service.apply_analysis(session, analysis, model="baseline-deterministic")
    targets = {row.target for row in updated.preview.rows}
    assert targets == {"质量", "物流"}
    assert updated.preview.counts["ready"] == 10
    assert not any(row.issues for row in updated.preview.rows)


def test_clean_labels_get_no_normalization_draft(tmp_path):
    """干净标签不生成归一草案:答案列转换保持为空,finding 不提草案。"""
    service = IntakeService(tmp_path / "intake")
    rows = "描述,类别\n" + "".join(f"问题{i},{'质量' if i % 2 else '物流'}\n" for i in range(1, 11))
    session = service.create("判断类别", "t.csv", rows.encode())
    analysis = propose_baseline_analysis(session, target_column="类别")
    assert analysis.recipe.targets[0].transforms == []
    assert not any("归一规则草案" in finding.message for finding in analysis.findings)
    assert not any("多种写法" in finding.message for finding in analysis.findings)


def test_variant_tie_picks_first_seen_and_says_so(tmp_path):
    """平票时的确定性决策:草案取数据中先出现的写法,finding 明说依据,重复生成结果一致。"""
    service = IntakeService(tmp_path / "intake")
    labels = [
        "质量。",
        "物流",
        "质量",
        "物流。",
        "质量。",
        "质量",
        "物流",
        "物流。",
        "质量",
        "质量。",
    ]
    rows = "描述,类别\n" + "".join(f"问题{i},{label}\n" for i, label in enumerate(labels, 1))
    session = service.create("判断类别", "t.csv", rows.encode())
    analysis = propose_baseline_analysis(session, target_column="类别")
    draft_finding = next(f for f in analysis.findings if "归一规则草案" in f.message)
    # 两组都平票(质量。/质量 各 3 行;物流/物流。 各 2 行),草案取数据中先出现的写法,
    # 并在消息里明说依据——用户知道草案不是拍脑袋,也知道去哪里改。
    assert "出现次数相同" in draft_finding.message
    assert "暂取数据中先出现的" in draft_finding.message
    assert "「质量。」" in draft_finding.message
    draft = analysis.recipe.targets[0].transforms[0]
    assert draft.mapping == {
        "质量。": "质量。",
        "质量": "质量。",
        "物流": "物流",
        "物流。": "物流",
    }
    # 确定性:同一数据重新生成,草案完全一致(不因集合迭代顺序漂移)。
    session2 = IntakeService(tmp_path / "intake2").create("判断类别", "t.csv", rows.encode())
    analysis2 = propose_baseline_analysis(session2, target_column="类别")
    assert analysis2.recipe.targets[0].transforms[0].mapping == draft.mapping
    # 平票草案同样可执行:预览全部按先出现写法归一,无问题行。
    session = confirm_inputs(service, session, analysis)
    session = confirm_inputs(service, session, analysis)
    updated = service.apply_analysis(session, analysis, model="baseline-deterministic")
    assert {row.target for row in updated.preview.rows} == {"质量。", "物流"}
    assert updated.preview.counts["ready"] == 10


def test_variant_draft_cites_evidence_rows(tmp_path):
    """归一草案的 finding 引用证据行:变体组内每种写法都能跳到首条真实样例核对。"""
    service = IntakeService(tmp_path / "intake")
    labels = [
        "质量",
        "质量。",
        "质量",
        "物流",
        "质量",
        "物流",
        "质量",
        "质量",
        "物流。",
        "质量",
    ]
    rows = "描述,类别\n" + "".join(f"问题{i},{label}\n" for i, label in enumerate(labels, 1))
    session = service.create("判断类别", "t.csv", rows.encode())
    analysis = propose_baseline_analysis(session, target_column="类别")
    draft_finding = next(f for f in analysis.findings if "归一规则草案" in f.message)
    variant_forms = {"质量", "质量。", "物流", "物流。"}
    # 每种变体写法各引用一条首次出现的行;引用的都是真实样例行,行上的值就是变体写法。
    assert len(draft_finding.evidence_row_ids) == len(variant_forms)
    rows_by_id = {row.row_id: row for row in session.source.rows}
    cited_values = set()
    for row_id in draft_finding.evidence_row_ids:
        assert row_id in rows_by_id
        cited_values.add(rows_by_id[row_id].values["类别"])
    assert cited_values == variant_forms
    # 证据行引用走真实校验:apply_analysis 的证据行核对不报错。
    session = confirm_inputs(service, session, analysis)
    session = confirm_inputs(service, session, analysis)
    service.apply_analysis(session, analysis, model="baseline-deterministic")


def test_open_text_target_gets_honest_expectation_statement(tmp_path):
    """开放文本答案在旅程开始就被告知:无自动评分,输出靠人工核对。"""
    service = IntakeService(tmp_path / "intake")
    long = "根据您的反馈我们已安排专员跟进处理并将持续关注解决进度。" * 3
    rows = "描述,答复\n" + "".join(f"问题{i},{long}（变体{i}）\n" for i in range(1, 10))
    session = service.create("根据客户问题生成标准答复", "replies.csv", rows.encode())
    analysis = propose_baseline_analysis(session, target_column="答复")
    statements = [f for f in analysis.findings if "没有可执行的自动评分规则" in f.message]
    assert statements and "人工核对" in statements[0].message
    assert "业务评分规则" in statements[0].message


def test_duplicate_inputs_are_flagged(tmp_path):
    """输入完全重复的行被检出(样本量虚高+训练重复);干净数据不触发。"""
    service = IntakeService(tmp_path / "intake")
    rows = "描述,类别\n" + "".join(
        f"{'杯子破损' if i % 2 else '屏幕碎裂'},{'质量' if i % 2 else '物流'}\n" for i in range(10)
    )
    session = service.create("判断类别", "t.csv", rows.encode())
    analysis = propose_baseline_analysis(session, target_column="类别")
    warnings = [f for f in analysis.findings if "完全重复" in f.message]
    assert warnings and "样本量虚高" in warnings[0].message

    clean = IntakeService(tmp_path / "intake2")
    rows2 = "描述,类别\n" + "".join(
        f"不同的问题描述第{i}条,{'质量' if i % 2 else '物流'}\n" for i in range(10)
    )
    session2 = clean.create("判断类别", "t.csv", rows2.encode())
    assert not any(
        "完全重复" in f.message
        for f in propose_baseline_analysis(session2, target_column="类别").findings
    )


def test_severe_class_imbalance_is_flagged(tmp_path):
    """多数类占比≥80%时警告「准确率会骗人」;均衡数据不触发。"""
    service = IntakeService(tmp_path / "intake")
    rows = "描述,类别\n" + "".join(
        f"问题{i},{'质量' if i <= 9 else '物流'}\n" for i in range(1, 11)
    )
    session = service.create("判断类别", "t.csv", rows.encode())
    analysis = propose_baseline_analysis(session, target_column="类别")
    warnings = [f for f in analysis.findings if "不均衡" in f.message]
    assert warnings and "准确率会骗人" in warnings[0].message and "90%" in warnings[0].message

    balanced = IntakeService(tmp_path / "intake2")
    rows2 = "描述,类别\n" + "".join(
        f"问题{i},{'质量' if i % 2 else '物流'}\n" for i in range(1, 11)
    )
    session2 = balanced.create("判断类别", "t.csv", rows2.encode())
    assert not any(
        "不均衡" in f.message
        for f in propose_baseline_analysis(session2, target_column="类别").findings
    )


BASELINE_TEMPORAL = {
    "available_at_column": "记录时间",
    "prediction_at_column": "决策时间",
    "label_end_at_column": "窗口结束",
    "validation_start": "2026-02-01T00:00:00Z",
    "test_start": "2026-03-01T00:00:00Z",
    "observation_end": "2026-04-01T00:00:00Z",
}

TEMPORAL_ROWS = [
    (
        "A1",
        "训练样本一的描述",
        "质量",
        "2026-01-01T00:00:00Z",
        "2026-01-01T00:00:00Z",
        "2026-01-02T00:00:00Z",
    ),
    (
        "A2",
        "训练样本二的描述",
        "物流",
        "2026-01-05T00:00:00Z",
        "2026-01-05T00:00:00Z",
        "2026-01-06T00:00:00Z",
    ),
    (
        "A3",
        "验证样本一的描述",
        "质量",
        "2026-02-01T00:00:00Z",
        "2026-02-01T00:00:00Z",
        "2026-02-02T00:00:00Z",
    ),
    (
        "A4",
        "测试样本一的描述",
        "物流",
        "2026-03-01T00:00:00Z",
        "2026-03-01T00:00:00Z",
        "2026-03-02T00:00:00Z",
    ),
]


def temporal_store(tmp_path):
    service = IntakeService(tmp_path / "intake")
    header = "编号,描述,类别,记录时间,决策时间,窗口结束\n"
    body = "".join(
        f"{num},{desc},{label},{available},{prediction},{end}\n"
        for num, desc, label, available, prediction, end in TEMPORAL_ROWS
    )
    session = service.create("根据描述判断售后类别", "工单.csv", (header + body).encode())
    return service, session


def test_baseline_temporal_policy_builds_point_in_time_recipe(tmp_path):
    """零密钥路径支持用户指定时间分区字段：方案走真实时间分区,边界如实声明。"""
    _, session = temporal_store(tmp_path)
    analysis = propose_baseline_analysis(
        session,
        target_column="类别",
        excluded_columns=["编号"],
        temporal_policy=BASELINE_TEMPORAL,
    )
    policy = analysis.recipe.temporal_split
    assert policy is not None
    assert policy.available_at_column == "记录时间"
    assert policy.prediction_at_column == "决策时间"
    assert policy.label_end_at_column == "窗口结束"
    inputs = {field.column for field in analysis.recipe.inputs}
    assert "窗口结束" not in inputs and "描述" in inputs
    roles = {role.column: role.role for role in analysis.task.field_roles}
    assert roles["窗口结束"] == "metadata"
    reasons = {role.column: role.reason for role in analysis.task.field_roles}
    assert "不得作为模型输入" in reasons["窗口结束"]
    assert "时间分区引用" in reasons["决策时间"]
    assert "时间分区" in analysis.recipe.split_rationale
    joined = "\n".join(finding.message for finding in analysis.findings)
    assert "时间分区方案由用户指定" in joined
    assert "时间分区按用户指定的字段与边界执行" in joined
    # 有时间方案时不再给「请配置 Agent」的泄漏预警。
    assert not any("泄漏" in finding.message for finding in analysis.findings)


def test_baseline_forecast_goal_with_temporal_policy_no_longer_demands_agent(tmp_path):
    """预测型目标配上用户指定的时间方案后,原泄漏预警不再出现。"""
    _, session = temporal_store(tmp_path)
    forecast = session.model_copy(deep=True)
    object.__setattr__(forecast, "goal", "根据描述预测未来20个交易日是否上涨")
    analysis = propose_baseline_analysis(
        forecast, target_column="类别", temporal_policy=BASELINE_TEMPORAL
    )
    assert analysis.recipe.temporal_split is not None
    assert not any("泄漏" in f.message for f in analysis.findings)
    without = propose_baseline_analysis(forecast, target_column="类别")
    assert any("泄漏" in f.message for f in without.findings)


def test_baseline_temporal_unknown_columns_rejected(tmp_path):
    _, session = temporal_store(tmp_path)
    with pytest.raises(ValueError, match="时间分区字段不在数据字段中"):
        propose_baseline_analysis(
            session,
            target_column="类别",
            temporal_policy=BASELINE_TEMPORAL | {"label_end_at_column": "不存在"},
        )


def test_baseline_temporal_rejects_non_time_sample_columns(tmp_path):
    """把非时间列选成时间字段：生成基础分析时就地报错，不留到全量验证或物化才失败。"""
    _, session = temporal_store(tmp_path)
    with pytest.raises(ValueError, match="编号不是有效ISO时间"):
        propose_baseline_analysis(
            session,
            target_column="类别",
            temporal_policy=BASELINE_TEMPORAL | {"available_at_column": "编号"},
        )


def test_baseline_temporal_rejects_row_time_order_violation(tmp_path):
    """样例行违反 可得时间 ≤ 预测时间 < 标签窗口结束：生成即报错并点名行号。"""
    service = IntakeService(tmp_path / "intake")
    csv = (
        "编号,描述,类别,记录时间,决策时间,窗口结束\n"
        "A1,描述一,质量,2026-01-05T00:00:00Z,2026-01-01T00:00:00Z,2026-01-02T00:00:00Z\n"
    ).encode()
    session = service.create("根据描述判断售后类别", "工单.csv", csv)
    with pytest.raises(ValueError, match="第r000001行需满足 信息可得时间 ≤ 预测时间"):
        propose_baseline_analysis(session, target_column="类别", temporal_policy=BASELINE_TEMPORAL)


def test_baseline_temporal_applies_and_materializes_point_in_time(tmp_path):
    """基础分析 + 用户时间方案走完整真实链路:预览可确认,物化按时间分区并保留排除。"""
    service, session = temporal_store(tmp_path)
    session = confirm_inputs(
        service,
        session,
        propose_baseline_analysis(
            session,
            target_column="类别",
            excluded_columns=["编号"],
            temporal_policy=BASELINE_TEMPORAL,
        ),
    )
    session = confirm_inputs(
        service,
        session,
        propose_baseline_analysis(
            session,
            target_column="类别",
            excluded_columns=["编号"],
            temporal_policy=BASELINE_TEMPORAL,
        ),
    )
    session = service.apply_analysis(
        session,
        propose_baseline_analysis(
            session,
            target_column="类别",
            excluded_columns=["编号"],
            temporal_policy=BASELINE_TEMPORAL,
        ),
        model="baseline-deterministic",
    )
    assert session.preview is not None
    assert not any("尚未成熟" in row.issues[0] for row in session.preview.rows if row.issues)
    session = service.confirm(session.session_id, session.revision)
    full_header = "编号,描述,类别,记录时间,决策时间,窗口结束\n"
    full_body = (
        "".join(
            f"{num},{desc},{label},{available},{prediction},{end}\n"
            for num, desc, label, available, prediction, end in TEMPORAL_ROWS
        )
        + "A5,尚未成熟的描述,质量,2026-03-31T00:00:00Z,2026-03-31T00:00:00Z,2026-04-02T00:00:00Z\n"
    )
    session = service.validate_full_data(
        session.session_id, session.revision, "full.csv", (full_header + full_body).encode()
    )
    session = service.confirm_full_data(session.session_id, session.revision)
    session = service.materialize_dataset(
        session.session_id,
        session.revision,
        registry_root=tmp_path / "registry",
        validation_fraction=0.9,
        test_fraction=0.9,
        seed=999,
        independent_rows_confirmed=True,
    )
    assert session.dataset.statistics["split_method"] == "temporal"
    assert session.dataset.statistics["row_counts"] == {"train": 2, "validation": 1, "test": 1}
    assert session.dataset.statistics["excluded_rows"] == 1
    import json

    with open(session.dataset.paths["manifest"]) as handle:
        manifest = json.load(handle)
    assert manifest["metadata"]["seed"] is None
    assert manifest["metadata"]["excluded_rows"][0]["row_id"] == "r000005"
    assert manifest["metadata"]["temporal_policy"]["prediction_at_column"] == "决策时间"


def _make(tmp_path, rows: bytes, goal: str, target: str):
    service = IntakeService(tmp_path / "intake")
    session = service.create(goal, "t.csv", rows)
    return service, session


def test_classification_instruction_lists_observed_values(tmp_path):
    """分类:指令列出真实观测到的类别值——契约由数据参数化。"""
    _, session = _make(
        tmp_path,
        "描述,类别\n杯子破损,质量\n物流未更新,物流\n屏幕碎裂,质量\n".encode(),
        "根据描述判断售后类别",
        "类别",
    )
    analysis = propose_baseline_analysis(session, target_column="类别")
    instruction = analysis.recipe.instruction
    assert "答案必须且只能是以下之一" in instruction
    assert "质量、物流" in instruction  # 值来自数据实测,非预设
    assert "不要复述题目" in instruction
    assert analysis.recipe.input_render == "labeled"


def test_generation_instruction_uses_text_contract_and_plain_render(tmp_path):
    """开放生成:文本契约(不列值集),单一长文本输入改纯文本渲染。"""
    long_answer = "根据您的反馈我们已安排专员跟进处理并将持续关注解决进度直到问题闭环。" * 3
    long_question = (
        "客户在收货后发现商品存在质量问题并且多次联系客服没有得到满意答复情绪激动要求立即处理。" * 2
    )
    rows = "描述,答复\n" + "".join(
        f"{long_question}（情形{i}）,{long_answer}（变体{i}）\n" for i in range(1, 10)
    )
    service, session = _make(tmp_path, rows.encode(), "根据客户问题生成标准答复", "答复")
    analysis = propose_baseline_analysis(session, target_column="答复")
    instruction = analysis.recipe.instruction
    assert "完整答复内容" in instruction and "自然文本" in instruction
    assert "以下之一" not in instruction  # 生成任务不列值集
    assert "不要复述题目" in instruction
    # 渲染推理:单一长文本输入 → plain(预览无「字段: 」前缀)
    assert analysis.recipe.input_render == "plain"
    updated = service.apply_analysis(session, analysis, model="t")
    assert updated.preview.rows
    assert "答复" not in updated.preview.rows[0].input.split("\n")[0][:4]


def test_extraction_instruction_uses_short_value_contract(tmp_path):
    """抽取/归一(近全唯一短值):短值契约,不列值集也不称类别。"""
    rows = "描述,编号\n" + "".join(f"问题{i},GD-{i:03d}\n" for i in range(1, 10))
    _, session = _make(tmp_path, rows.encode(), "根据描述对应工单编号", "编号")
    analysis = propose_baseline_analysis(session, target_column="编号")
    instruction = analysis.recipe.instruction
    assert "具体值" in instruction and ("名称或编号" in instruction)
    assert "以下之一" not in instruction and "类别" not in instruction
    assert "不要复述题目" in instruction
