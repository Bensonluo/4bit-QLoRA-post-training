#!/usr/bin/env python3
"""CLI for the same business-first data intake service used by the workbench."""

from __future__ import annotations

import argparse
import json
import os
import sys
from contextlib import redirect_stdout
from dataclasses import asdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.agent.intake import CompatibleChatClient
from src.agent.providers import PROVIDERS, AgentSettings, check_connection, load_settings
from src.workbench.intake_service import (
    IntakeService,
    contrast_question_note,
    contrast_streak_banner,
    next_action,
    next_action_phrase,
)
from src.workbench.pilot_milestones import EVENTS, STAGES
from src.workbench.pretraining_decision import OUTCOMES
from src.workbench.training_guidance import SFT_PROTOCOL_LABELS
from src.workbench.workload_cost import PERIODS

# (CLI option suffix, CostOption field, help); a missing flag means "not given".
COST_INPUTS = (
    ("seconds-per-item", "seconds_per_item", "每条处理用时（秒）"),
    ("tokens-per-item", "tokens_per_item", "每条 token 数"),
    ("price", "price_per_million_tokens", "每百万 token 单价（元）"),
    ("review-rate", "review_rate", "需要人工复核的比例（0-1）"),
    ("seconds-per-review", "seconds_per_review", "每次复核用时（秒）"),
    ("rework-rate", "rework_rate", "需要返工的比例（0-1）"),
    ("seconds-per-rework", "seconds_per_rework", "每次返工用时（秒）"),
    ("setup-minutes", "setup_minutes", "一次性准备时间（分钟）"),
)

PROJECT_ROOT = Path(__file__).resolve().parent.parent


def _suite_reference(root: Path, suite_id: str) -> dict:
    from src.workbench.evaluation_suites import EvalSuiteService

    suites = EvalSuiteService(root)
    reference = suites.get(suite_id)
    suites.verify(reference)
    return reference


def _scoring_reference(root: Path, scoring_id: str, session_id: str) -> dict:
    from src.workbench.business_scoring import ScoringService

    record = ScoringService(root).get(scoring_id)
    if record["session_id"] != session_id or record["status"] != "confirmed":
        raise ValueError("请选择当前业务任务已明确确认的评分规则。")
    return {
        "root": str(Path(root).resolve()),
        "scoring_id": scoring_id,
        "spec_digest": record["spec_digest"],
    }


def _client(args: argparse.Namespace, *, probe: bool = False) -> CompatibleChatClient:
    settings = load_settings(args.agent_config_path)
    base_url = (
        (args.base_url if args.base_url is not None else settings.base_url).strip().rstrip("/")
    )
    key = os.environ.get("TUNESMITH_AGENT_API_KEY", "")
    if key and base_url != settings.base_url:
        raise ValueError(
            "临时 API 地址与当前密钥配置的地址不同。请配套设置 "
            "TUNESMITH_AGENT_BASE_URL、TUNESMITH_AGENT_MODEL 和 TUNESMITH_AGENT_API_KEY 后重试，"
            "避免把原服务密钥发送到另一个地址。"
        )
    return CompatibleChatClient(
        base_url,
        args.model if args.model is not None else settings.model,
        key,
        allow_remote=probe or args.allow_remote_data,
    )


def _save_config(args: argparse.Namespace) -> None:
    # Saving public settings must not persist environment overrides accidentally.
    saved = load_settings(args.agent_config_path, environ={})
    provider = args.provider if args.provider is not None else saved.provider
    defaults = PROVIDERS[provider] if provider != saved.provider else saved
    settings = AgentSettings(
        provider=provider,
        base_url=(args.base_url if args.base_url is not None else defaults.base_url)
        .strip()
        .rstrip("/"),
        model=(args.model if args.model is not None else defaults.model).strip(),
    )
    settings.save(args.agent_config_path)
    print(json.dumps(asdict(settings), ensure_ascii=False, indent=2))
    print("已保存公共配置；密钥仅从环境变量读取。环境配置优先于此文件。", file=sys.stderr)


def _verification_questions_to_csv(items: list[dict], *, mode: str = "reproduce") -> bytes:
    """Export the actual verification task without leaking labels in reproduce mode."""
    from src.workbench.label_sheet import verification_questions_to_csv

    return verification_questions_to_csv(items, mode=mode)


def _check_export_paths(csv_path: Path | None, xlsx_path: Path | None) -> None:
    if csv_path is not None and xlsx_path is not None and csv_path.resolve() == xlsx_path.resolve():
        raise ValueError("CSV 和 Excel 导出路径不能相同。")


def _export_candidates(args: argparse.Namespace, candidates: list[dict]) -> None:
    from src.workbench.learnability_probe import candidates_to_csv, candidates_to_xlsx

    if not candidates:
        if args.export_csv is not None:
            print("没有候选，未生成核对清单 CSV。", file=sys.stderr)
        if args.export_xlsx is not None:
            print("没有候选，未生成核对清单 Excel。", file=sys.stderr)
        return
    exports = []
    if args.export_csv is not None:
        exports.append((args.export_csv, candidates_to_csv(candidates)))
    if args.export_xlsx is not None:
        exports.append((args.export_xlsx, candidates_to_xlsx(candidates)))
    for path, content in exports:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(content)
        print(f"候选核对清单已导出：{path}", file=sys.stderr)
    if args.export_csv is not None:
        print("原始 CSV 供程序读取，表格软件可能将其中内容解释为公式。", file=sys.stderr)


def _print_listing(label: str, items: list, first_step: str) -> None:
    """*-list 尾行:空清单点名下一步入口,非空给计数(summarize_listing 单一来源)。"""
    from src.workbench.report_summary import summarize_listing

    for line in summarize_listing(label, items, first_step):
        print(line, file=sys.stderr)


def main() -> int:
    parser = argparse.ArgumentParser(description="业务目标＋样例 → 数据诊断与真实预览")
    parser.add_argument("--store", default="outputs/workbench/intake")
    parser.add_argument(
        "--scoring-root",
        type=Path,
        default=PROJECT_ROOT / "outputs/workbench/business-scoring",
        help="自定义业务评分规则目录",
    )
    parser.add_argument(
        "--acceptance-root",
        type=Path,
        default=PROJECT_ROOT / "outputs/workbench/acceptance",
        help="独立业务验收记录目录",
    )
    parser.add_argument(
        "--plan-root",
        type=Path,
        default=PROJECT_ROOT / "outputs/workbench/training-plans",
        help="Agent 推荐训练方案目录",
    )
    parser.add_argument(
        "--iteration-root",
        type=Path,
        default=PROJECT_ROOT / "outputs/workbench/iterations",
        help="改进轮次与决策记录目录",
    )
    parser.add_argument(
        "--suite-root",
        type=Path,
        default=PROJECT_ROOT / "outputs/workbench/evaluation-suites",
        help="固定开发集和测试题集保存目录",
    )
    parser.add_argument(
        "--export-root",
        type=Path,
        default=PROJECT_ROOT / "outputs/workbench/baseline-exports",
        help="开发题输入导出目录（现有流程对照用）",
    )
    parser.add_argument(
        "--import-root",
        type=Path,
        default=PROJECT_ROOT / "outputs/workbench/baseline-imports",
        help="现有流程作答结果的保存目录",
    )
    parser.add_argument(
        "--decision-root",
        type=Path,
        default=PROJECT_ROOT / "outputs/workbench/pretraining-decisions",
        help="训练前决定的保存目录",
    )
    parser.add_argument(
        "--baseline-score-root",
        type=Path,
        default=PROJECT_ROOT / "outputs/workbench/baseline-scores",
        help="现有流程作答结果的评分目录",
    )
    parser.add_argument(
        "--training-root",
        type=Path,
        default=PROJECT_ROOT / "outputs/workbench/training",
        help="工作台训练记录目录，与页面默认共享",
    )
    parser.add_argument(
        "--evaluation-root",
        type=Path,
        default=PROJECT_ROOT / "outputs/workbench/evaluations",
        help="工作台业务对照报告目录",
    )
    parser.add_argument(
        "--agent-config-path",
        type=Path,
        default=PROJECT_ROOT / "outputs/workbench/agent-settings.json",
        help="与页面共享的供应商公共配置文件（不保存密钥）",
    )
    sub = parser.add_subparsers(dest="command", required=True)
    config = sub.add_parser("agent-config", help="保存供应商、API 地址和模型名称，不调用网络")
    config.add_argument("--provider", choices=list(PROVIDERS))
    config.add_argument("--base-url")
    config.add_argument("--model")
    check = sub.add_parser("agent-check", help="仅发送合成工具调用探针，不读取业务数据")
    check.add_argument("--base-url")
    check.add_argument("--model")
    create = sub.add_parser("create", help="本地读取文件并保存任务，不调用模型")
    create.add_argument("--input", type=Path, help="样例文件路径（与 --demo 互斥）")
    create.add_argument("--goal", help="业务目标一句话（与 --demo 互斥）")
    create.add_argument(
        "--demo",
        action="store_true",
        help="用仓库自带的虚构售后工单样例创建任务，与页面「第一次使用？用内置演示任务开始」"
        "同一来源（src/workbench/demo_task.py）；演示文件不在场时如实报错，不编造演示数据",
    )
    create.add_argument(
        "--demo-variant",
        choices=["generation", "extraction"],
        help="演示原型变体（与 --demo 同用）：generation=客服答复生成,extraction=工单编号对应",
    )
    create.add_argument("--description", default="")
    create.add_argument("--scope", choices=["sample", "full"], default="sample")
    create.add_argument("--encoding")
    create.add_argument("--delimiter")
    create.add_argument(
        "--sheet", help="读取 Excel 的指定 sheet（名称或序号，1 表示第一个；默认第一个）"
    )
    add_source = sub.add_parser("add-source", help="增加或替换具名原始资料，重新分析业务方案")
    add_source.add_argument("session_id")
    add_source.add_argument("--revision", type=int, required=True)
    add_source.add_argument(
        "--alias", required=True, help="资料名称；同名替换，main 为首次上传的资料"
    )
    add_source.add_argument("--input", type=Path, required=True)
    add_source.add_argument(
        "--description", default="", help="这份资料的业务含义及与其他资料的关系"
    )
    add_source.add_argument("--scope", choices=["sample", "full"], default="sample")
    add_source.add_argument("--encoding")
    add_source.add_argument("--delimiter")
    add_source.add_argument(
        "--sheet", help="读取 Excel 的指定 sheet（名称或序号，1 表示第一个；默认第一个）"
    )
    analyze = sub.add_parser("analyze", help="使用配置的模型检查数据、澄清或生成方案")
    analyze.add_argument("session_id")
    analyze.add_argument("--answer", default="")
    analyze.add_argument("--base-url")
    analyze.add_argument("--model")
    analyze.add_argument(
        "--allow-remote-data",
        action="store_true",
        help="允许向所选远程模型服务发送本次业务说明、画像和选取的证据行",
    )
    baseline = sub.add_parser(
        "baseline-analyze",
        help="不配置模型的基础分析：按字段选择生成确定性方案，零密钥（与页面"
        "「没有 Agent 服务？用基础分析开始」同一来源）；已有基础分析时可调整字段重新生成"
        "（替换旧方案），已有 Agent 分析时拒绝",
        description="不配置模型的基础分析：按字段选择生成确定性方案，零密钥（与页面"
        "「没有 Agent 服务？用基础分析开始」同一来源）；已有基础分析时可调整字段重新生成"
        "（替换旧方案，预览与确认状态随之失效），已有 Agent 分析时拒绝",
    )
    baseline.add_argument("session_id")
    baseline.add_argument("--target", required=True, help="答案列（模型要预测的字段）")
    baseline.add_argument(
        "--group",
        action="append",
        default=[],
        help="业务分组字段（可重复；同一客户/会话/对象多行时选择，防泄漏）",
    )
    baseline.add_argument(
        "--exclude", action="append", default=[], help="排除字段（可重复；不作为模型输入）"
    )
    baseline.add_argument("--instruction", help="覆盖任务指令（缺省按业务目标与字段自动生成）")
    baseline.add_argument(
        "--prediction-moment",
        help="预测时刻（例如「客户第一次留言时」）。自有数据必填：产品不推断字段的可得时间",
    )
    baseline.add_argument(
        "--available",
        help="预测时已经存在的输入字段（逗号分隔）。自有数据必填；草案的每个输入都须在其中，"
        "其余字段请用 --exclude 排除",
    )
    baseline.add_argument(
        "--expected-revision",
        type=int,
        help="输入确认所依据的任务版本（show 给出）；任务已被其他页面改动时拒绝",
    )
    baseline.add_argument(
        "--temporal", action="store_true", help="按时间分区切分（需三个时间字段与三个边界）"
    )
    baseline.add_argument("--available-at-column", help="信息实际可获得时间字段")
    baseline.add_argument("--prediction-at-column", help="作出预测时间字段")
    baseline.add_argument(
        "--label-end-column", help="标签窗口结束时间字段（仅用于分区，不作为模型输入）"
    )
    baseline.add_argument("--validation-start", help="验证起点（含时区 ISO 时间）")
    baseline.add_argument("--test-start", help="测试起点（含时区 ISO 时间）")
    baseline.add_argument("--observation-end", help="观察截止（含时区 ISO 时间）")
    show = sub.add_parser("show")
    show.add_argument("session_id")
    confirm = sub.add_parser("confirm", help="确认已查看的转换输入与答案符合业务含义")
    confirm.add_argument("session_id")
    confirm.add_argument("--revision", type=int, required=True)
    full_validate = sub.add_parser("full-validate", help="沿已确认方案本地验证全量文件")
    full_validate.add_argument("session_id")
    full_validate.add_argument("--revision", type=int, required=True)
    full_validate.add_argument("--input", type=Path, help="首次已声明全量时可省略并复用原文件")
    full_validate.add_argument("--encoding")
    full_validate.add_argument("--delimiter")
    full_validate.add_argument(
        "--sheet", help="读取 Excel 的指定 sheet（名称或序号，1 表示第一个；默认第一个）"
    )
    full_sources = sub.add_parser(
        "full-sources", help="按已确认组合方案验证每份全量原始资料，无需自行拼表"
    )
    full_sources.add_argument("session_id")
    full_sources.add_argument("--revision", type=int, required=True)
    full_sources.add_argument(
        "--source",
        action="append",
        default=[],
        metavar="ALIAS=PATH",
        help="每份资料使用一个参数；不提供时复用已存全量来源，不会升级样例",
    )
    full_sources.add_argument(
        "--sheet",
        action="append",
        default=[],
        metavar="ALIAS=名称或序号",
        help="每份 Excel 资料一个参数，指定读取的 sheet（名称或 1 起始序号，1 表示第一个）；默认第一个",
    )
    full_confirm = sub.add_parser("full-confirm", help="确认已核对全量报告，继续独立分区准备")
    full_confirm.add_argument("session_id")
    full_confirm.add_argument("--revision", type=int, required=True)
    materialize = sub.add_parser("materialize", help="生成固定版本的独立训练、验证与测试分区")
    materialize.add_argument("session_id")
    materialize.add_argument("--revision", type=int, required=True)
    materialize.add_argument("--name")
    materialize.add_argument("--registry-root", type=Path)
    materialize.add_argument(
        "--validation-fraction",
        type=float,
        default=0.1,
        help="普通分组分区的验证比例；时间方案与固定题集不使用；"
        "记录只有几百条时可提到 0.15–0.2，代价是训练数据变少",
    )
    materialize.add_argument(
        "--test-fraction",
        type=float,
        default=0.1,
        help="普通分组分区的测试比例；时间方案与固定题集不使用；"
        "记录只有几百条时可提到 0.15–0.2，代价是训练数据变少",
    )
    materialize.add_argument(
        "--seed",
        type=int,
        default=42,
        help="普通分组分区种子；时间方案不随机划分；只想换一种切分时才改",
    )
    materialize.add_argument("--suite-id", help="继承已冻结开发/测试题集，新增独立资料进入训练集")
    materialize.add_argument("--iteration-id", help="自动使用已确认改进轮次的固定题集")
    materialize.add_argument(
        "--independent-rows-confirmed",
        action="store_true",
        help="仅在未声明分组字段且已确认每行属于独立业务对象时使用",
    )
    preflight = sub.add_parser(
        "preflight", help="用本地 tokenizer 检查实际 token 与答案保留，不启动训练"
    )
    preflight.add_argument("session_id")
    preflight.add_argument("--revision", type=int, required=True)
    preflight.add_argument("--tokenizer", required=True, help="本地 tokenizer 目录或已缓存标识")
    preflight.add_argument("--max-length", type=int, required=True)
    preflight.add_argument(
        "--sft-protocol",
        choices=list(SFT_PROTOCOL_LABELS),
        default="alpaca_full_prompt_v1",
        help="监督范围：现有全提示监督，或 alpaca_answer_only_v1 仅学习完整答案与结束标记",
    )
    label_verify = sub.add_parser(
        "label-verify",
        help="盲标核验：抽样已标注行并隐藏答案，由业务用户独立作答（训练准备的前置门禁）",
    )
    label_verify.add_argument("session_id")
    label_verify.add_argument("--revision", type=int, required=True)
    label_verify.add_argument("--size", type=int, default=5, help="抽样条数（默认 5，上限 50）")
    label_verify.add_argument(
        "--export-csv",
        type=Path,
        help="导出原始 CSV：复现式核验隐藏数据答案；开放文本审阅包含待审答复。电子表格可能将原始内容解释为公式。",
    )
    label_verify.add_argument("--export-xlsx", type=Path, help="导出文本单元格 Excel 题目清单")
    verify_submit = sub.add_parser("label-verify-submit", help="提交盲标核验答案并得到一致性判定")
    verify_submit.add_argument("session_id")
    verify_submit.add_argument("--verification-id", required=True)
    verify_submit.add_argument(
        "--answer",
        action="append",
        required=True,
        help="行ID=你的答案，每条抽样行一个 --answer",
    )
    contrast_check = sub.add_parser(
        "contrast-check",
        help="对比核验：两条输入配打乱后的两个答案，配对正确才说明真正看清转换含义（样例确认时）",
    )
    contrast_check.add_argument("session_id")
    contrast_check.add_argument("--revision", type=int, required=True)
    contrast_submit = sub.add_parser(
        "contrast-check-submit", help="提交配对答案并得到判定；配错留档并提示重新查看预览"
    )
    contrast_submit.add_argument("session_id")
    contrast_submit.add_argument("--check-id", required=True)
    contrast_submit.add_argument(
        "--answer",
        action="append",
        required=True,
        help="行ID=候选答案，每条输入一个 --answer",
    )
    answer_sheet_cmd = sub.add_parser(
        "answer-sheet",
        help="导出当前缺答案行的待补清单（交给了解业务的人填写），不调用网络",
    )
    answer_sheet_cmd.add_argument("session_id")
    answer_sheet_cmd.add_argument(
        "--export-csv",
        type=Path,
        help="把原始填写表导出为 CSV，供程序读取；没有缺答案行或答案列待业务确认时不写文件",
    )
    answer_sheet_cmd.add_argument(
        "--export-xlsx",
        type=Path,
        help="把填写表导出为文本单元格的 Excel 文件，供人工填写",
    )
    probe = sub.add_parser(
        "learnability-probe",
        help="可学性探针：基座模型对开发集抽样零样本探测，与多数类基线如实对比（证据，不是判决）",
    )
    probe.add_argument("session_id")
    probe.add_argument("--revision", type=int, required=True)
    probe.add_argument("--model-path", required=True, help="已准备好的本地基础模型目录")
    probe.add_argument("--size", type=int, default=8)
    probe.add_argument("--max-new-tokens", type=int, default=32)
    probe.add_argument(
        "--export-csv",
        type=Path,
        help="导出原始候选 CSV，供程序读取；没有候选则不写文件",
    )
    probe.add_argument("--export-xlsx", type=Path, help="导出文本单元格的人工核对清单")
    probe_show = sub.add_parser(
        "learnability-probe-show",
        help="回读当前数据版本最近一次已保存的探针结果，不重新加载模型",
    )
    probe_show.add_argument("session_id")
    probe_show.add_argument(
        "--export-csv",
        type=Path,
        help="导出原始候选 CSV，供程序读取；没有候选则不写文件",
    )
    probe_show.add_argument("--export-xlsx", type=Path, help="导出文本单元格的人工核对清单")
    train_prepare = sub.add_parser(
        "train-prepare", help="用本地基础模型准备真实训练配置并重做匹配 tokenizer 预检"
    )
    train_prepare.add_argument("session_id")
    train_prepare.add_argument("--revision", type=int, required=True)
    train_prepare.add_argument("--model-path", type=Path, required=True)
    train_prepare.add_argument(
        "--sft-protocol",
        choices=list(SFT_PROTOCOL_LABELS),
        default="alpaca_full_prompt_v1",
        help="监督范围；仅答案监督会严格检查训练/生成边界且不允许截断",
    )
    train_prepare.add_argument(
        "--max-length",
        type=int,
        default=1024,
        help="每条样本最多装多少内容，按训练前检查的建议填",
    )
    train_prepare.add_argument(
        "--epochs",
        type=int,
        default=1,
        help="全部数据过几遍，少了学不会、多了把题背死；小数据 1–2 起步",
    )
    train_prepare.add_argument(
        "--batch-size", type=int, default=1, help="每一步一起看几条数据，显存不够就保持 1"
    )
    train_prepare.add_argument(
        "--learning-rate",
        type=float,
        default=2e-4,
        help="每一步改动多大，太大训练发飘、太小学得慢；默认 2e-4",
    )
    train_prepare.add_argument(
        "--gradient-accumulation",
        type=int,
        default=4,
        help="攒几步再更新一次，相当于变相加大 batch",
    )
    train_prepare.add_argument(
        "--lora-rank",
        type=int,
        default=8,
        help="适配器记多大本事的容量，小任务 8 够用，越大越占显存",
    )
    train_prepare.add_argument(
        "--load-in-4bit", action="store_true", help="只在兼容的 NVIDIA CUDA 环境启用"
    )
    train_start = sub.add_parser("train-start", help="启动已经准备且未失效的训练方案")
    train_start.add_argument("session_id")
    train_start.add_argument("run_id")
    train_start.add_argument("--revision", type=int, required=True)
    train_start.add_argument("--acknowledge-warnings", action="store_true")
    train_start.add_argument(
        "--recover-technical-failures",
        action="store_true",
        help="允许显存不足后一次保持业务目标和有效 batch 的技术重试",
    )
    for name, help_text in (
        ("train-status", "查看训练状态与产物"),
        ("train-stop", "停止当前训练进程"),
        ("train-logs", "读取最近训练日志"),
        ("train-lineage", "查看训练运行在模型库的注册状态（正向血缘）"),
    ):
        # help 进父命令清单,description 让子命令自己的 --help 也说明用途
        # (argparse 默认不在子命令 --help 里复述 help 文本)。
        command = sub.add_parser(name, help=help_text, description=help_text)
        command.add_argument("run_id")
        if name == "train-logs":
            command.add_argument("--tail", type=int, default=100)
    _train_export_help = "核验训练来源并合并导出为 Hugging Face 或 GGUF 模型与证据链"
    train_export = sub.add_parser(
        "train-export", help=_train_export_help, description=_train_export_help
    )
    train_export.add_argument("run_id")
    train_export.add_argument(
        "--format", choices=("hf", "gguf"), default="hf", help="导出格式（默认 hf）"
    )
    train_export.add_argument(
        "--llama-cpp-dir", type=Path, help="GGUF 转换使用的本地 llama.cpp 目录"
    )
    from src.utils.gguf_export import GGUF_QUANTIZATIONS

    train_export.add_argument(
        "--quantization",
        choices=GGUF_QUANTIZATIONS,
        default="q4_k_m",
        help="GGUF 精度（默认 q4_k_m；f16 保留半精度，其余执行量化）",
    )
    train_export.add_argument(
        "--output-dir",
        type=Path,
        help="覆盖默认目录（hf: outputs/workbench/merged/RUN_ID；gguf: outputs/workbench/gguf/RUN_ID-精度）",
    )
    train_export.add_argument(
        "--trial-export",
        action="store_true",
        help="把本次导出明确标记为试用导出（尚未替换最终验收）",
    )
    _train_cost_help = "查看这次训练的成本账（时长实测、功耗电价估计、可选 API 对比）"
    train_cost = sub.add_parser("train-cost", help=_train_cost_help, description=_train_cost_help)
    train_cost.add_argument("run_id")
    train_cost.add_argument(
        "--api-price", type=float, default=0.0, help="对比用 API 单价（元/百万 token，0 不对比）"
    )
    train_cost.add_argument(
        "--monthly-queries", type=int, default=0, help="预计月调用量（次，0 不对比）"
    )
    train_cost.add_argument("--device", help="设备类别（cuda/mps/cpu，默认自动检测本机设备）")
    train_list = sub.add_parser("train-list", help="列出数据任务的训练版本")
    train_list.add_argument("session_id")
    _funnel_help = "全部任务在闭环各环节的当前停点计数（只读快照，不发起计算）"
    sub.add_parser("funnel-report", help=_funnel_help, description=_funnel_help)
    _pilot_status_help = "查看本机试点里程碑记录的状态（不写入）"
    sub.add_parser("pilot-status", help=_pilot_status_help, description=_pilot_status_help)
    _pilot_export_help = "导出本机试点里程碑记录为 CSV（仅允许的字段，stdout 纯文本）"
    sub.add_parser("pilot-export", help=_pilot_export_help, description=_pilot_export_help)
    _pilot_record_help = "手动记一个试点里程碑（需设置 TUNESMITH_PILOT_MILESTONES=1）"
    pilot_record = sub.add_parser(
        "pilot-record", help=_pilot_record_help, description=_pilot_record_help
    )
    pilot_record.add_argument("--scope", required=True, help="里程碑所属任务的本地标识")
    pilot_record.add_argument(
        "--stage",
        required=True,
        choices=list(STAGES),
    )
    pilot_record.add_argument("--event", required=True, choices=list(EVENTS))
    _task_spec_help = (
        "汇编既有确认记录生成任务规约只读投影（业务目标/答案语义/评分口径/验收标准/时间约束），"
        "不写任何状态"
    )
    task_spec_show = sub.add_parser(
        "task-spec-show", help=_task_spec_help, description=_task_spec_help
    )
    task_spec_show.add_argument("session_id")
    eval_compare = sub.add_parser(
        "eval-compare", help="在同一固定开发集上顺序比较基座与已完成微调版本"
    )
    eval_compare.add_argument("--scoring-id", help="使用当前任务已确认的自定义业务评分")
    eval_compare.add_argument("session_id")
    eval_compare.add_argument("run_id")
    eval_compare.add_argument(
        "--parent-run-id", help="使用同一固定题集，同时比较上一轮已成功训练的模型"
    )
    eval_compare.add_argument(
        "--iteration-id", help="自动使用已确认父轮，并将三模型结果绑定到改进轮次"
    )
    eval_compare.add_argument("--revision", type=int, required=True)
    eval_compare.add_argument("--max-new-tokens", type=int, default=256)
    eval_compare.add_argument(
        "--gguf-export-dir", type=Path, help="将本次训练已导出的 GGUF 加入同一开发集报告"
    )
    eval_compare.add_argument(
        "--gguf-runtime", type=Path, help="与 --gguf-export-dir 配套使用的本地 GGUF 评测运行器"
    )
    eval_compare.add_argument(
        "--keep-whitespace", action="store_true", help="精确评分保留首尾空白差异"
    )
    artifact_recheck = sub.add_parser(
        "artifact-recheck",
        help="检查精确导出产物与本地运行器就绪，并在固定开发集上重跑同题开发核验",
    )
    artifact_recheck.add_argument("session_id")
    artifact_recheck.add_argument("run_id")
    artifact_recheck.add_argument("--revision", type=int, required=True)
    artifact_recheck.add_argument("--artifact-dir", type=Path, required=True)
    artifact_recheck.add_argument("--runtime", type=Path)
    artifact_recheck.add_argument("--scoring-id", help="使用当前任务已确认的自定义业务评分")
    artifact_recheck.add_argument("--max-new-tokens", type=int, default=256)
    artifact_recheck.add_argument(
        "--keep-whitespace", action="store_true", help="精确评分保留首尾空白差异"
    )
    artifact_recheck.add_argument(
        "--readiness-only", action="store_true", help="只读检查就绪状态，不生成答案或写回执"
    )
    artifact_recheck.add_argument(
        "--check-root", type=Path, help="核验回执目录（默认项目 outputs/workbench/handoff-checks）"
    )
    from src.workbench.iterations import ITERATION_DECISIONS

    eval_decide = sub.add_parser("eval-decide", help="记录当前成功模型的独立开发决定")
    eval_decide.add_argument("session_id")
    eval_decide.add_argument("run_id")
    eval_decide.add_argument("evaluation_id")
    eval_decide.add_argument("--revision", type=int, required=True)
    eval_decide.add_argument("--decision", choices=ITERATION_DECISIONS, required=True)
    eval_decide.add_argument("--reason", required=True)
    eval_decide.add_argument("--expected-decision-id", help="更新已有决定时提供最新决定 ID")
    eval_decisions = sub.add_parser("eval-decisions", help="读取任务已保存的独立开发决定")
    eval_decisions.add_argument("session_id")
    eval_show = sub.add_parser("eval-show", help="读取已保存的开发集对照报告")
    eval_show.add_argument("evaluation_id")
    eval_analyze = sub.add_parser(
        "eval-analyze", help="让已配置 Agent 核查实际评测坏例，给出事实、待验证原因和下一步"
    )
    eval_analyze.add_argument("session_id")
    eval_analyze.add_argument("evaluation_id")
    eval_analyze.add_argument("--revision", type=int, required=True)
    eval_analyze.add_argument("--base-url")
    eval_analyze.add_argument("--model")
    eval_analyze.add_argument(
        "--allow-remote-data",
        action="store_true",
        help="允许向已选 Agent 服务发送业务目标、方案、训练配置与检查摘要及实际评测输出与坏例",
    )
    model_list = sub.add_parser("model-list", help="发现本机已有模型文件，不下载或加载模型")
    model_list.add_argument(
        "--root",
        action="append",
        type=Path,
        help="仅检查指定目录，可重复；省略时检查已知本机缓存和 models 目录",
    )
    plan_recommend = sub.add_parser(
        "plan-recommend", help="Agent 基于已确认数据、本机条件和本地候选模型推荐训练方案"
    )
    plan_recommend.add_argument("session_id")
    plan_recommend.add_argument("--revision", type=int, required=True)
    plan_recommend.add_argument(
        "--model-path",
        action="append",
        help="已准备好的本地候选模型目录，可重复；省略时自动发现完整候选",
    )
    plan_recommend.add_argument("--base-url")
    plan_recommend.add_argument("--model")
    plan_recommend.add_argument(
        "--allow-remote-data",
        action="store_true",
        help="允许发送任务、处理方案、数据统计、模型配置和本机硬件摘要，不含数据原文",
    )
    plan_list = sub.add_parser("plan-list", help="列出当前任务已保存的 Agent 训练方案")
    plan_list.add_argument("session_id")
    plan_show = sub.add_parser("plan-show", help="查看已保存的方案、理由与真实预检证据")
    plan_show.add_argument("plan_id")
    plan_prepare = sub.add_parser("plan-prepare", help="确认已审阅的推荐方案并准备训练，不启动训练")
    plan_prepare.add_argument("session_id")
    plan_prepare.add_argument("plan_id")
    plan_prepare.add_argument("--revision", type=int, required=True)
    suite_freeze = sub.add_parser(
        "suite-freeze", help="冻结当前版本的开发和测试题目，供后续轮次固定比较"
    )
    suite_freeze.add_argument("session_id")
    suite_freeze.add_argument("--revision", type=int, required=True)
    suite_show = sub.add_parser("suite-show", help="查看固定题集的来源、题数与摘要")
    suite_show.add_argument("suite_id")
    baseline_export = sub.add_parser(
        "baseline-export", help="导出固定开发题的输入，供现有流程或表格作答后对照"
    )
    baseline_export.add_argument("suite_id")
    baseline_export.add_argument("--session-id", help="同时核对任务仍与这套题集一致")
    baseline_export.add_argument("--revision", type=int)
    baseline_export.add_argument(
        "--scorer",
        choices=["classification_exact", "json_fields_exact", "open_review"],
        default=None,
        help="对照时使用的评分规则；默认采用当前任务的业务规则",
    )
    baseline_export.add_argument("--max-new-tokens", type=int, default=256)
    baseline_export.add_argument(
        "--keep-whitespace", action="store_true", help="评分前不去掉答案两端空白"
    )
    baseline_show = sub.add_parser("baseline-show", help="核对一份开发题导出是否仍有效")
    baseline_show.add_argument("export_id")
    baseline_import = sub.add_parser(
        "baseline-import", help="导入对某份开发题导出的作答结果（case_id,prediction）"
    )
    baseline_import.add_argument("export_id")
    baseline_import.add_argument("path", type=Path)
    baseline_import.add_argument("--label", default="", help="说明这份结果来自哪里")
    baseline_import.add_argument(
        "--allow-incomplete",
        action="store_true",
        help="明确接受缺题或空答案的结果，仍按全部题目计算",
    )
    sub.add_parser("baseline-list", help="列出已保存的现有流程作答结果")
    baseline_score = sub.add_parser(
        "baseline-score", help="按工作台评分规则给一份已导入的现有流程结果评分"
    )
    baseline_score.add_argument("import_id")
    sub.add_parser("baseline-scores", help="列出已保存的现有流程评分")
    decision_save = sub.add_parser("decision-save", help="记下训练前的一次决定及理由和依据")
    decision_save.add_argument("--session-id", required=True)
    decision_save.add_argument("--revision", type=int, required=True)
    decision_save.add_argument("--outcome", required=True, choices=list(OUTCOMES), help="决定")
    decision_save.add_argument("--reason", required=True, help="理由")
    decision_save.add_argument("--score-id", help="作为依据的现有流程评分")
    decision_save.add_argument("--intended", help="试验想验证什么")
    decision_save.add_argument("--target", help="成功标准的目标，由使用者写明")
    decision_save.add_argument("--missing-item", help="证据不足时：缺什么")
    decision_save.add_argument("--next-check", help="证据不足时：下一步核查")
    decision_save.add_argument("--regression", help="不能接受的退步")
    decision_save.add_argument("--candidate-minutes", type=float, help="成本假设：候选每条分钟")
    decision_save.add_argument(
        "--candidate-review-rate", type=float, help="成本假设：候选每条需人工复核的比例"
    )
    sub.add_parser("decision-show", help="查看一个任务最近一次训练前决定")
    decision_show = sub.add_parser("decision-latest", help="查看一个任务最近一次训练前决定")
    decision_show.add_argument("--session-id", required=True)
    decision_show.add_argument("--revision", type=int, required=True)
    decision_list = sub.add_parser("decision-list", help="列出一个任务的全部训练前决定")
    decision_list.add_argument("--session-id", required=True)
    decision_list.add_argument("--revision", type=int, required=True)
    baseline_rule = sub.add_parser(
        "baseline-rule", help="不装模型：用一条规则作答开发题，并按同一规则评分"
    )
    baseline_rule.add_argument("export_id")
    baseline_rule.add_argument("pattern", help="正则表达式，例如 GD-[0-9]{3}")
    baseline_compare = sub.add_parser(
        "baseline-compare", help="把现有流程结果与同题、同评分规则的模型评测报告并列"
    )
    baseline_compare.add_argument("score_id")
    baseline_compare.add_argument("--evaluation-id", help="开发对照用的模型评测报告")
    baseline_compare.add_argument("--model-label", help="报告中的候选模型名称，默认末位模型")
    baseline_cost = sub.add_parser(
        "baseline-cost", help="按同一工作量和周期折算现有流程与候选做法的成本"
    )
    baseline_cost.add_argument("--items", type=int, required=True, help="周期内处理条数")
    baseline_cost.add_argument("--period", default="月", choices=list(PERIODS))
    for side, title in (("current", "现有流程"), ("candidate", "候选做法")):
        for flag, _, help_text in COST_INPUTS:
            baseline_cost.add_argument(
                f"--{side}-{flag}",
                type=float,
                default=None,
                help=f"{title}：{help_text}（不填表示未提供）",
            )
    iteration_propose = sub.add_parser(
        "iteration-propose", help="根据父轮评测提出待确认的改进假设和变更"
    )
    iteration_propose.add_argument("session_id")
    iteration_propose.add_argument("--revision", type=int, required=True)
    iteration_propose.add_argument("--parent-run-id", required=True)
    iteration_propose.add_argument("--evaluation-id", required=True)
    iteration_propose.add_argument("--hypothesis", required=True)
    iteration_propose.add_argument("--expected-outcome", required=True)
    iteration_propose.add_argument("--change", action="append", required=True)
    iteration_propose.add_argument("--data-change", action="store_true")
    iteration_propose.add_argument("--epochs", type=int)
    iteration_propose.add_argument("--learning-rate", type=float)
    iteration_propose.add_argument("--max-length", type=int)
    iteration_propose.add_argument(
        "--sft-protocol",
        choices=list(SFT_PROTOCOL_LABELS),
        help="本轮监督范围；未指定时继承父轮，可同题比较监督范围变更的效果",
    )
    for name in (
        "iteration-confirm",
        "iteration-prepare",
        "iteration-start",
        "iteration-bind",
        "iteration-revise",
    ):
        command = sub.add_parser(name)
        command.add_argument("session_id")
        command.add_argument("iteration_id")
        command.add_argument("--revision", type=int, required=True)
        if name == "iteration-start":
            command.add_argument("--acknowledge-warnings", action="store_true")
            command.add_argument(
                "--recover-technical-failures",
                action="store_true",
                help="允许显存不足后一次技术重试",
            )
        if name == "iteration-bind":
            command.add_argument("--evaluation-id", required=True)
        if name == "iteration-revise":
            command.add_argument("--base-url")
            command.add_argument("--model")
            command.add_argument(
                "--allow-remote-data",
                action="store_true",
                help="允许发送业务资料、已确认改进方向及父轮实际评测输出与坏例",
            )
    iteration_decide = sub.add_parser(
        "iteration-decide", help="记录采用、继续、停止或证据不足及理由"
    )
    iteration_decide.add_argument("iteration_id")
    iteration_decide.add_argument("--decision", choices=list(ITERATION_DECISIONS), required=True)
    iteration_decide.add_argument("--reason", required=True)
    iteration_list = sub.add_parser("iteration-list")
    iteration_list.add_argument("session_id")
    iteration_execute = sub.add_parser(
        "iteration-execute", help="按已确认范围自动物化、训练并完成固定开发集对照"
    )
    iteration_execute.add_argument("session_id")
    iteration_execute.add_argument("iteration_id")
    iteration_execute.add_argument("--revision", type=int, required=True)
    iteration_execute.add_argument("--independent-rows-confirmed", action="store_true")
    iteration_execute.add_argument(
        "--acknowledge-warnings",
        action="store_true",
        help="仅在已查看本次执行暂停的预检提示后继续",
    )
    for name, help_text in (
        ("iteration-execution-status", "查看自动执行状态，不推进执行"),
        ("iteration-execution-stop", "停止自动执行及其关联训练"),
    ):
        execution_command = sub.add_parser(name, help=help_text)
        execution_command.add_argument("iteration_id")
    acceptance_prepare = sub.add_parser(
        "acceptance-prepare", help="冻结单个成功模型的独立业务验收标准与测试题集"
    )
    acceptance_prepare.add_argument(
        "--scoring-id", help="以已确认业务规则的单题通过标准计算最终通过率"
    )
    acceptance_prepare.add_argument("session_id")
    acceptance_prepare.add_argument("run_id")
    acceptance_prepare.add_argument("--revision", type=int, required=True)
    acceptance_prepare.add_argument("--business-standard", required=True)
    acceptance_prepare.add_argument(
        "--minimum-score", type=float, required=True, help="用户确认的最低通过率，0 到 1"
    )
    acceptance_prepare.add_argument(
        "--minimum-cases", type=int, required=True, help="用户确认的最低测试题数"
    )
    acceptance_prepare.add_argument(
        "--minimum-groups",
        type=int,
        default=None,
        help="可选：用户确认的最低独立业务分组数，必须为正整数",
    )
    acceptance_prepare.add_argument("--max-new-tokens", type=int, default=256)
    acceptance_prepare.add_argument("--keep-whitespace", action="store_true")
    for name in ("acceptance-run", "acceptance-review"):
        command = sub.add_parser(name)
        command.add_argument("session_id")
        command.add_argument("acceptance_id")
        command.add_argument("--revision", type=int, required=True)
        if name == "acceptance-review":
            command.add_argument(
                "--row-index", type=int, required=True, help="报告中的零起始 index"
            )
            command.add_argument("--decision", choices=["accepted", "rejected"], required=True)
            command.add_argument("--reason", required=True)
    acceptance_show = sub.add_parser("acceptance-show", help="查看冻结标准、实际输出与验收结果")
    acceptance_show.add_argument("acceptance_id")
    acceptance_list = sub.add_parser("acceptance-list", help="列出任务的独立业务验收记录")
    acceptance_list.add_argument("session_id")
    scoring_propose = sub.add_parser(
        "scoring-propose", help="Agent 根据业务要求拟定规则，并真实隔离验证开发样例正反例"
    )
    scoring_propose.add_argument("session_id")
    scoring_propose.add_argument("--revision", type=int, required=True)
    scoring_propose.add_argument("--business-standard", required=True)
    scoring_propose.add_argument("--base-url")
    scoring_propose.add_argument("--model")
    scoring_propose.add_argument(
        "--allow-remote-data",
        action="store_true",
        help="允许发送业务要求、处理方案及所需开发样例，不含最终测试题",
    )
    scoring_confirm = sub.add_parser(
        "scoring-confirm", help="确认已查看真实正反例评分及规则符合业务要求"
    )
    scoring_confirm.add_argument("session_id")
    scoring_confirm.add_argument("scoring_id")
    scoring_confirm.add_argument("--revision", type=int, required=True)
    scoring_show = sub.add_parser("scoring-show")
    scoring_show.add_argument("scoring_id")
    scoring_list = sub.add_parser("scoring-list")
    scoring_list.add_argument("session_id")
    args = parser.parse_args()
    try:
        if args.command == "eval-compare" and bool(args.gguf_export_dir) != bool(args.gguf_runtime):
            raise ValueError("--gguf-export-dir 与 --gguf-runtime 必须成对提供。")
        if args.command == "eval-compare" and args.gguf_export_dir and args.iteration_id:
            raise ValueError(
                "GGUF 导出开发对照不能绑定为本轮 HF 改进决策；请去掉 --iteration-id 单独复测导出产物。"
            )
        if args.command == "agent-config":
            _save_config(args)
            return 0
        if args.command == "agent-check":
            print(check_connection(_client(args, probe=True)))
            return 0
        if args.command == "model-list":
            from src.workbench.local_models import discover_local_models

            result = discover_local_models(roots=args.root)
            print(json.dumps(result, ensure_ascii=False, indent=2))
            # 与其他清单命令同口径:stdout 纯 JSON,stderr 追加发现尾行
            # (空态点名准备入口/分档计数+文件完整边界,与页面候选模型区同词汇)。
            from src.workbench.report_summary import summarize_model_discovery

            for line in summarize_model_discovery(result):
                print(line, file=sys.stderr)
            return 0
        artifact_read_only = args.command == "artifact-recheck" and args.readiness_only
        service = IntakeService(
            args.store, read_only=artifact_read_only or args.command == "eval-decisions"
        )
        if args.command.startswith("scoring-"):
            from src.workbench.business_scoring import ScoringService

            scoring = ScoringService(args.scoring_root)
            if args.command == "scoring-show":
                result = scoring.get(args.scoring_id)
            elif args.command == "scoring-list":
                result = scoring.list_specs(session_id=args.session_id)
            else:
                session = service.load(args.session_id)
                if session.revision != args.revision:
                    raise ValueError("任务已更新，请读取最新 revision 后重试。")
                if args.command == "scoring-confirm":
                    result = scoring.confirm(args.scoring_id, session)
                else:
                    from src.agent.scoring import recommend_scoring

                    result = recommend_scoring(
                        session,
                        args.business_standard,
                        _client(args),
                        output_root=args.scoring_root,
                    )
            print(json.dumps(result, ensure_ascii=False, indent=2))
            # scoring-* 与其他业务子命令同口径：stdout 纯 JSON，stderr 追加人话。
            # scoring-list 只追加一行清单尾行(空态点名入口/计数);confirm 只返回
            # 引用，人话从记录本身读取。
            if args.command == "scoring-list":
                _print_listing(
                    "已保存的业务评分规则",
                    result,
                    "先运行 scoring-propose 让 Agent 拟定并真实验证评分规则。",
                )
            if args.command != "scoring-list":
                from src.workbench.report_summary import summarize_scoring

                if args.command == "scoring-confirm":
                    source = scoring.get(args.scoring_id)
                else:
                    source = result
                for line in summarize_scoring(source):
                    print(line, file=sys.stderr)
            return 0
        if args.command.startswith("acceptance-"):
            from src.workbench.acceptance import AcceptanceService
            from src.workbench.business_evaluation import EvaluationModel, EvaluationProtocol

            acceptance = AcceptanceService(args.acceptance_root, args.evaluation_root)
            if args.command == "acceptance-show":
                result = acceptance.get(args.acceptance_id)
            elif args.command == "acceptance-list":
                result = acceptance.list_acceptances(session_id=args.session_id)
            else:
                session = service.load(args.session_id)
                if session.revision != args.revision:
                    raise ValueError("任务已更新，请读取最新 revision 后重试。")
                if args.command == "acceptance-prepare":
                    from src.workbench.training_runs import TrainingRunService

                    run = TrainingRunService(
                        args.training_root, project_root=PROJECT_ROOT
                    ).get_status(args.run_id)
                    if (
                        run["status"] != "succeeded"
                        or run["session_id"] != session.session_id
                        or session.dataset is None
                        or run["dataset_version"] != session.dataset.version
                    ):
                        raise ValueError("请选择当前任务与数据版本对应的成功模型进行最终验收。")
                    recipe = session.analysis.recipe
                    from src.workbench.business_evaluation import default_evaluation_protocol

                    default_rule = default_evaluation_protocol(session)
                    if default_rule is None:
                        raise ValueError("请先确认任务的答案方案。")
                    scorer = default_rule.scorer
                    custom_scoring = (
                        _scoring_reference(args.scoring_root, args.scoring_id, session.session_id)
                        if args.scoring_id
                        else None
                    )
                    if custom_scoring:
                        scorer = "custom_rules"
                    # 任务规约投影(ADR-1 只读投影):冻结验收条款前先对齐「我们在教
                    # 模型什么、按什么口径验收」。规约人话先于冻结动作进 stderr,
                    # 冻结时快照四要素;与 task-spec-show、页面规约卡同源
                    # (summarize_task_spec 单一来源)。
                    from src.workbench.task_spec_projection import (
                        collect_task_spec,
                        summarize_task_spec,
                    )

                    spec = collect_task_spec(
                        args.session_id,
                        args.store,
                        args.scoring_root,
                        args.acceptance_root,
                        args.evaluation_root,
                        args.iteration_root,
                        args.training_root,
                    )
                    for line in summarize_task_spec(spec):
                        print(line, file=sys.stderr)
                    result = acceptance.prepare(
                        session,
                        EvaluationModel(
                            "待验收模型", run["model_path"], adapter_path=run["output_dir"]
                        ),
                        EvaluationProtocol(
                            scorer=scorer,
                            **({"custom_scoring": custom_scoring} if custom_scoring else {}),
                            fields=tuple(target.label for target in recipe.targets)
                            if scorer == "json_fields_exact"
                            else (),
                            max_new_tokens=args.max_new_tokens,
                            strip_whitespace=not args.keep_whitespace,
                        ),
                        {
                            "metric": "pass_rate"
                            if scorer == "custom_rules"
                            else "manual_acceptance_rate"
                            if scorer == "open_review"
                            else "exact_match",
                            "minimum_score": args.minimum_score,
                            "minimum_cases": args.minimum_cases,
                            "business_standard": args.business_standard,
                            **(
                                {"minimum_groups": args.minimum_groups}
                                if args.minimum_groups is not None
                                else {}
                            ),
                        },
                        task_spec=spec,
                    )
                else:
                    record = acceptance.get(args.acceptance_id)
                    if record["session_id"] != session.session_id:
                        raise ValueError("验收记录与当前业务任务不匹配。")
                    if args.command == "acceptance-run":
                        result = acceptance.run(args.acceptance_id, session)
                    else:
                        result = acceptance.review(
                            args.acceptance_id,
                            [
                                {
                                    "index": args.row_index,
                                    "decision": args.decision,
                                    "reason": args.reason,
                                }
                            ],
                        )
            print(json.dumps(result, ensure_ascii=False, indent=2))
            if args.command == "acceptance-list":
                _print_listing(
                    "已保存的业务验收记录",
                    result,
                    "先运行 acceptance-prepare 冻结验收标准与独立测试题集。",
                )
            if isinstance(result, dict):
                from src.workbench.report_summary import summarize_acceptance

                for line in summarize_acceptance(result):
                    print(line, file=sys.stderr)
            return 0
        if args.command.startswith("plan-"):
            from src.workbench.training_plans import TrainingPlanService

            plans = TrainingPlanService(args.plan_root, args.training_root)
            if args.command == "plan-list":
                result = plans.list_plans(session_id=args.session_id)
            elif args.command == "plan-show":
                result = plans.get(args.plan_id)
            else:
                session = service.load(args.session_id)
                if session.revision != args.revision:
                    raise ValueError("任务已更新，请读取最新 revision 后重试。")
                if args.command == "plan-prepare":
                    result = plans.prepare(args.plan_id, session)
                else:
                    from src.agent.training import recommend_training

                    candidates = args.model_path
                    if candidates is None:
                        from src.workbench.local_models import discover_local_models

                        candidates = [
                            item["model_path"]
                            for item in discover_local_models()
                            if item["status"] == "available" and item.get("kind_reason") is None
                        ]
                    if not candidates:
                        raise ValueError(
                            "未发现完整本地模型。可运行 model-list 查看缺少的文件，或用 --model-path 指定已准备好的目录。"
                        )
                    result = recommend_training(
                        session,
                        candidates,
                        _client(args),
                        output_root=args.plan_root,
                        training_root=args.training_root,
                    )
            print(json.dumps(result, ensure_ascii=False, indent=2))
            if args.command == "plan-list":
                _print_listing(
                    "已保存的训练方案",
                    result,
                    "先运行 plan-recommend 让 Agent 基于本机条件与候选模型推荐。",
                )
            if isinstance(result, dict):
                # 方案域两层人话:第一层翻译方案本身(模型/参数/状态/理由),第二层在
                # 方案带真实预检证据时翻译预检;plan-prepare 结果复用训练记录摘要。
                # 真实 save() 记录的预检在 probe.preflight,顶层 preflight 键为兼容
                # 既有形状保留;plan-list 返回 list,自然跳过。
                from src.workbench.report_summary import (
                    summarize_plan,
                    summarize_preflight,
                    summarize_training_run,
                )

                if result.get("training_run"):
                    for line in summarize_training_run(result["training_run"]):
                        print(line, file=sys.stderr)
                else:
                    for line in summarize_plan(result):
                        print(line, file=sys.stderr)
                preflight = (result.get("probe") or {}).get("preflight") or result.get("preflight")
                if preflight:
                    for line in summarize_preflight(preflight):
                        print(line, file=sys.stderr)
            return 0
        if args.command in {
            "iteration-execute",
            "iteration-execution-status",
            "iteration-execution-stop",
        }:
            from src.workbench.iteration_execution import IterationExecutionService

            execution = IterationExecutionService(
                Path(args.iteration_root) / "executions",
                args.store,
                args.iteration_root,
                args.training_root,
                args.evaluation_root,
            )
            if args.command == "iteration-execution-status":
                result = execution.get(args.iteration_id)
                if result is None:
                    raise ValueError("这轮尚未提交自动执行。")
            elif args.command == "iteration-execution-stop":
                result = execution.stop(args.iteration_id)
            else:
                session = service.load(args.session_id)
                if session.revision != args.revision:
                    raise ValueError("任务已更新，请读取当前版本后再提交自动执行。")
                result = execution.start(
                    args.iteration_id,
                    session,
                    acknowledge_warnings=args.acknowledge_warnings,
                    independent_rows_confirmed=args.independent_rows_confirmed,
                )
            print(json.dumps(result, ensure_ascii=False, indent=2))
            if isinstance(result, dict):
                from src.workbench.report_summary import summarize_execution

                for line in summarize_execution(result):
                    print(line, file=sys.stderr)
            return 0
        if args.command.startswith("iteration-"):
            from src.workbench.iterations import IterationService

            iterations = IterationService(
                args.iteration_root, args.training_root, args.evaluation_root
            )
            if args.command == "iteration-decide":
                result = iterations.decide(args.iteration_id, args.decision, args.reason)
            elif args.command == "iteration-list":
                result = iterations.list_iterations(session_id=args.session_id)
            else:
                session = service.load(args.session_id)
                if session.revision != args.revision:
                    raise ValueError("任务已更新，请读取最新 revision 后重试。")
                if args.command == "iteration-propose":
                    options = {}
                    if args.epochs is not None:
                        options["num_epochs"] = args.epochs
                    if args.learning_rate is not None:
                        options["learning_rate"] = args.learning_rate
                    result = iterations.propose(
                        session,
                        parent_run_id=args.parent_run_id,
                        evaluation_id=args.evaluation_id,
                        hypothesis=args.hypothesis,
                        expected_outcome=args.expected_outcome,
                        changes="\n".join(args.change),
                        data_change=args.data_change,
                        training_options=options or None,
                        max_length=args.max_length,
                        sft_protocol=args.sft_protocol,
                    )
                elif args.command == "iteration-revise":
                    from src.agent.revisions import revise_data_for_iteration

                    record = iterations.get(args.iteration_id)
                    if record["session_id"] != session.session_id:
                        raise ValueError("改进轮次与当前任务不匹配。")
                    result = revise_data_for_iteration(
                        service,
                        iterations,
                        args.iteration_id,
                        _client(args),
                        expected_revision=args.revision,
                    ).model_dump(mode="json")
                elif args.command == "iteration-confirm":
                    result = iterations.confirm(args.iteration_id, session)
                elif args.command == "iteration-prepare":
                    result = iterations.prepare(args.iteration_id, session)
                elif args.command == "iteration-start":
                    result = iterations.start(
                        args.iteration_id,
                        session,
                        acknowledge_warnings=args.acknowledge_warnings,
                        **(
                            {
                                "recover_technical_failures": True,
                                "recovery_intake_root": service.root,
                            }
                            if args.recover_technical_failures
                            else (
                                {"recovery_intake_root": service.root}
                                if session.agent_model == "baseline-deterministic"
                                else {}
                            )
                        ),
                    )
                else:
                    result = iterations.bind_evaluation(
                        args.iteration_id, session, args.evaluation_id
                    )
            print(json.dumps(result, ensure_ascii=False, indent=2))
            if args.command == "iteration-list":
                _print_listing(
                    "已保存的改进轮次",
                    result,
                    "先在父轮对照评测后运行 iteration-propose 提出改进假设。",
                )
            if isinstance(result, dict):
                from src.workbench.report_summary import summarize_iteration

                for line in summarize_iteration(result):
                    print(line, file=sys.stderr)
            return 0
        if args.command in {"suite-freeze", "suite-show"}:
            from src.workbench.evaluation_suites import EvalSuiteService

            suites = EvalSuiteService(args.suite_root)
            if args.command == "suite-freeze":
                session = service.load(args.session_id)
                if session.revision != args.revision:
                    raise ValueError("任务已更新，请读取最新 revision 后重试。")
                result = suites.freeze(session)
            else:
                result = suites.load(_suite_reference(args.suite_root, args.suite_id))
            print(json.dumps(result, ensure_ascii=False, indent=2))
            # 与其他业务子命令同口径：stdout 纯 JSON，stderr 追加人话。
            # suite-freeze 返回引用、suite-show 读出完整清单，摘要函数两种形态都兼容。
            from src.workbench.report_summary import summarize_suite

            for line in summarize_suite(result):
                print(line, file=sys.stderr)
            return 0
        if args.command in {"baseline-score", "baseline-scores", "baseline-rule"}:
            from src.workbench.baseline_import import BaselineImportService
            from src.workbench.baseline_scoring import BaselineScoringService, score_lines

            imports = BaselineImportService(
                args.import_root, args.suite_root, exports_root=args.export_root
            )
            scoring = BaselineScoringService(args.baseline_score_root)
            if args.command == "baseline-scores":
                result = scoring.list_scores()
            elif args.command == "baseline-rule":
                from src.workbench.rule_baseline import answer_with_rule, rule_summary

                outcome = answer_with_rule(imports, scoring, args.export_id, args.pattern)
                print(rule_summary(outcome), file=sys.stderr)
                for problem in outcome["problems"]:
                    print(f"  {problem}", file=sys.stderr)
                result = {
                    key: outcome[key] for key in ("pattern", "expected_count", "counts", "problems")
                }
                result["import_id"] = outcome["import"]["import_id"]
                result["score"] = outcome["score"]
            else:
                result = scoring.score(imports, args.import_id)
            if args.command != "baseline-scores":
                for line in score_lines(result.get("score", result)):
                    print(line, file=sys.stderr)
            print(json.dumps(result, ensure_ascii=False, indent=2))
            return 0
        if args.command in {"decision-save", "decision-latest", "decision-list"}:
            # 训练前的决定：本机记录，启动不了任何任务；stdout 为 JSON，stderr 人话行。
            from src.workbench.pretraining_decision import (
                PretrainingDecisionService,
                decision_lines,
            )

            service = IntakeService(args.store)
            session = service.load(args.session_id)
            if session.revision != args.revision:
                raise ValueError(f"任务已更新到 revision {session.revision}，请刷新后重试。")
            decisions = PretrainingDecisionService(
                args.decision_root,
                scoring_root=args.scoring_root,
                scores_root=args.baseline_score_root,
                suites_root=args.suite_root,
                imports_root=args.import_root,
                exports_root=args.export_root,
            )
            if args.command == "decision-save":
                assumptions = {
                    key: value
                    for key, value in (
                        ("candidate_minutes_per_item", args.candidate_minutes),
                        ("candidate_review_rate", args.candidate_review_rate),
                    )
                    if value is not None
                }
                result = decisions.save(
                    session,
                    {
                        "outcome": args.outcome,
                        "reason": args.reason,
                        "evidence": {"score_id": args.score_id} if args.score_id else None,
                        "intended_improvement": args.intended,
                        "target": args.target,
                        "missing_item": args.missing_item,
                        "next_check": args.next_check,
                        "unacceptable_regression": args.regression,
                        "cost_assumptions": assumptions or None,
                    },
                )
            elif args.command == "decision-latest":
                result = decisions.latest(session)
                if result is None:
                    raise ValueError("这个任务还没有训练前的决定。")
            else:
                result = decisions.list_decisions(session)
            for record in result if isinstance(result, list) else [result]:
                for line in decision_lines(record):
                    print(line, file=sys.stderr)
            print(json.dumps(result, ensure_ascii=False, indent=2))
            return 0
        if args.command == "baseline-compare":
            from src.workbench.baseline_import import BaselineImportService
            from src.workbench.baseline_scoring import (
                BaselineScoringService,
                comparison_lines,
            )
            from src.workbench.business_evaluation import BusinessEvaluationService

            imports = BaselineImportService(
                args.import_root, args.suite_root, exports_root=args.export_root, read_only=True
            )
            scoring = BaselineScoringService(args.baseline_score_root, read_only=True)
            score = scoring.load(args.score_id)
            imported = imports.load(score["import_id"], verify_source=True)
            if any(
                imported[key] != score[key] for key in ("suite_id", "export_id", "task", "protocol")
            ):
                raise ValueError("对照评分与原始作答不一致。")
            report = None
            if args.evaluation_id:
                report = BusinessEvaluationService(args.evaluation_root).get_report(
                    args.evaluation_id
                )
            result = scoring.compare(args.score_id, report, model_label=args.model_label)
            for line in comparison_lines(result):
                print(line, file=sys.stderr)
            print(json.dumps(result, ensure_ascii=False, indent=2))
            return 0
        if args.command == "baseline-cost":
            from src.workbench.workload_cost import CostOption, compare_workload_cost, cost_lines

            def option(side: str, label: str) -> CostOption:
                values = {
                    field: getattr(args, f"{side}_{flag}".replace("-", "_"))
                    for flag, field, _ in COST_INPUTS
                }
                return CostOption(side, label, **values)

            result = compare_workload_cost(
                args.items,
                args.period,
                [option("current", "现有流程"), option("candidate", "候选做法")],
                current="current",
                candidate="candidate",
            )
            for line in cost_lines(result):
                print(line, file=sys.stderr)
            print(json.dumps(result, ensure_ascii=False, indent=2))
            return 0
        if args.command in {"baseline-import", "baseline-list"}:
            from src.workbench.baseline_import import BaselineImportService

            imports = BaselineImportService(
                args.import_root, args.suite_root, exports_root=args.export_root
            )
            if args.command == "baseline-list":
                result = imports.list_imports()
            else:
                data = args.path.read_bytes()
                preview = imports.preview(args.export_id, args.path.name, data)
                summary = (
                    f"共 {preview['expected_count']} 道开发题："
                    f"已对齐 {preview['aligned_count']}，空答案 {preview['blank_count']}，"
                    f"缺 {preview['missing_count']}。"
                )
                print(summary, file=sys.stderr)
                for line in preview["problems"]:
                    print(line, file=sys.stderr)
                print("只保存逐题预测，不改动训练记录，也不作为模型来源证明。", file=sys.stderr)
                result = imports.save(
                    args.export_id,
                    args.path.name,
                    data,
                    allow_incomplete=args.allow_incomplete,
                    label=args.label,
                )
            print(json.dumps(result, ensure_ascii=False, indent=2))
            return 0
        if args.command in {"baseline-export", "baseline-show"}:
            from src.workbench.baseline_export import BaselineExportService
            from src.workbench.business_evaluation import (
                EvaluationProtocol,
                default_evaluation_protocol,
            )
            from src.workbench.evaluation_suites import verify_suite

            exports = BaselineExportService(args.export_root)
            if args.command == "baseline-show":
                result = exports.load(args.export_id, args.suite_root)
            else:
                reference = {"root": str(args.suite_root), "suite_id": args.suite_id}
                try:
                    suite = verify_suite(reference)
                except OSError as exc:
                    raise ValueError("找不到这套固定评测题，请先冻结开发与最终测试题。") from exc
                session = None
                if args.session_id:
                    session = service.load(args.session_id)
                    if args.revision is None or session.revision != args.revision:
                        raise ValueError("任务已更新，请读取最新 revision 后重试。")
                else:
                    name = suite["anchor_dataset"]["name"]
                    if name.startswith("intake-"):
                        session = service.load(name.removeprefix("intake-"))
                default = default_evaluation_protocol(session) if session else None
                scorer = args.scorer or (default.scorer if default else None)
                if scorer is None:
                    raise ValueError("请通过 --session-id 指定当前任务或明确填写 --scorer。")
                fields: tuple[str, ...] = ()
                if scorer == "json_fields_exact":
                    recipe = session.analysis.recipe if session and session.analysis else None
                    fields = tuple(target.label for target in recipe.targets) if recipe else ()
                    if not fields:
                        raise ValueError("结构化评分需要当前任务的业务字段。")
                result = exports.export(
                    reference,
                    EvaluationProtocol(
                        scorer=scorer,
                        fields=fields,
                        max_new_tokens=args.max_new_tokens,
                        strip_whitespace=not args.keep_whitespace,
                    ),
                    session=session,
                )
                for note in result["notes"]:
                    print(note, file=sys.stderr)
                print(
                    f"导出 {result['expected_count']} 道开发题的输入，只含 case_id、instruction、input 三列；参考答案与最终测试题不导出。",
                    file=sys.stderr,
                )
                if result.get("spreadsheet_note"):
                    print(result["spreadsheet_note"], file=sys.stderr)
            print(json.dumps(result, ensure_ascii=False, indent=2))
            return 0
        if args.command == "eval-analyze":
            from src.agent.evaluation import assess_evaluation
            from src.workbench.business_evaluation import BusinessEvaluationService

            session = service.load(args.session_id)
            if session.revision != args.revision:
                raise ValueError("任务已更新，请读取最新 revision 后重试。")
            report = BusinessEvaluationService(args.evaluation_root).get_report(args.evaluation_id)
            if (
                report.dataset.get("purpose") == "final_acceptance"
                or report.dataset.get("split") == "test"
            ):
                raise ValueError(
                    "最终独立测试题与坏例不能发送给 Agent 用于优化。请使用开发集报告分析。"
                )
            if session.dataset is None or report.dataset["version"] != session.dataset.version:
                raise ValueError("当前任务数据与评测版本不匹配，不能混用业务解释。")
            result = assess_evaluation(
                report, session, _client(args), output_root=args.evaluation_root
            )
            print(json.dumps(result, ensure_ascii=False, indent=2))
            # 与其他业务子命令同口径：stdout 纯 JSON，stderr 追加人话。
            from src.workbench.report_summary import summarize_assessment

            for line in summarize_assessment(result):
                print(line, file=sys.stderr)
            return 0
        if args.command in {"eval-decide", "eval-decisions"}:
            from src.workbench.iterations import IterationService
            from src.workbench.report_summary import ITERATION_DECISION_NAMES

            session = service.load(args.session_id)
            decisions = IterationService(
                args.iteration_root,
                args.training_root,
                args.evaluation_root,
                read_only=args.command == "eval-decisions",
            )
            if args.command == "eval-decisions":
                records, unreadable = decisions.list_development_decisions_tolerant(
                    session.session_id
                )
                result = {"records": records, "unreadable": unreadable}
            else:
                if session.revision != args.revision:
                    raise ValueError("任务已更新，请读取最新 revision 后重试。")
                result = decisions.record_development_decision(
                    session,
                    args.run_id,
                    args.evaluation_id,
                    args.decision,
                    args.reason,
                    expected_id=args.expected_decision_id,
                )
                print(
                    f"已记录开发决定：{ITERATION_DECISION_NAMES[result['decision']]}。",
                    file=sys.stderr,
                )
            print(json.dumps(result, ensure_ascii=False, indent=2))
            return 0
        if args.command == "artifact-recheck":
            from src.workbench.artifact_recheck import (
                ArtifactRecheckService,
                readiness_lines,
                recheck_lines,
            )
            from src.workbench.business_evaluation import EvaluationProtocol
            from src.workbench.training_runs import TrainingRunService

            session = service.load(args.session_id)
            if session.revision != args.revision:
                raise ValueError("任务已更新，请读取最新 revision 后重试。")
            training = TrainingRunService(
                args.training_root, project_root=PROJECT_ROOT, read_only=args.readiness_only
            )
            run = training.get_status(args.run_id)
            if (
                run["status"] != "succeeded"
                or run["session_id"] != session.session_id
                or session.dataset is None
                or run["dataset_version"] != session.dataset.version
            ):
                raise ValueError("仅可核验当前任务、当前数据版本对应的成功训练。")
            recheck = ArtifactRecheckService(
                PROJECT_ROOT,
                intake_root=Path(args.store),
                evaluation_root=args.evaluation_root,
                check_root=args.check_root,
                suites_root=args.suite_root,
            )
            if args.readiness_only:
                readiness = recheck.readiness(
                    run,
                    artifact_dir=args.artifact_dir,
                    runtime_path=args.runtime,
                    session=session,
                )
                print(json.dumps(readiness, ensure_ascii=False, indent=2))
                for line in readiness_lines(readiness):
                    print(line, file=sys.stderr)
                return 0 if readiness["ready"] else 2
            recipe = session.analysis.recipe
            from src.workbench.business_evaluation import default_evaluation_protocol

            default_rule = default_evaluation_protocol(session)
            if default_rule is None:
                raise ValueError("请先确认任务的答案方案。")
            scorer = default_rule.scorer
            custom_scoring = (
                _scoring_reference(args.scoring_root, args.scoring_id, session.session_id)
                if args.scoring_id
                else None
            )
            if custom_scoring:
                scorer = "custom_rules"
            with redirect_stdout(sys.stderr):
                result = recheck.recheck(
                    run,
                    artifact_dir=args.artifact_dir,
                    runtime_path=args.runtime,
                    protocol=EvaluationProtocol(
                        scorer=scorer,
                        **({"custom_scoring": custom_scoring} if custom_scoring else {}),
                        fields=tuple(target.label for target in recipe.targets)
                        if scorer == "json_fields_exact"
                        else (),
                        max_new_tokens=args.max_new_tokens,
                        strip_whitespace=not args.keep_whitespace,
                    ),
                    session=session,
                )
            print(json.dumps(result, ensure_ascii=False, indent=2))
            for line in recheck_lines(result):
                print(line, file=sys.stderr)
            return 0 if result["status"] == "completed" else 2
        if args.command in {"eval-compare", "eval-show"}:
            from src.workbench.business_evaluation import (
                BusinessEvaluationService,
                EvaluationModel,
                EvaluationProtocol,
            )

            evaluation = BusinessEvaluationService(args.evaluation_root)
            if args.command == "eval-show":
                result = evaluation.get_report(args.evaluation_id)
            else:
                from src.workbench.training_runs import TrainingRunService

                session = service.load(args.session_id)
                if session.revision != args.revision:
                    raise ValueError("任务已更新，请读取最新 revision 后重试。")
                training = TrainingRunService(args.training_root, project_root=PROJECT_ROOT)
                run = training.get_status(args.run_id)
                if (
                    run["status"] != "succeeded"
                    or run["session_id"] != session.session_id
                    or session.dataset is None
                    or run["dataset_version"] != session.dataset.version
                ):
                    raise ValueError("仅可比较当前任务、当前数据版本对应的成功训练。")
                recipe = session.analysis.recipe
                from src.workbench.business_evaluation import default_evaluation_protocol

                default_rule = default_evaluation_protocol(session)
                if default_rule is None:
                    raise ValueError("请先确认任务的答案方案。")
                scorer = default_rule.scorer
                iteration = None
                if args.iteration_id:
                    from src.workbench.iterations import IterationService

                    iterations = IterationService(
                        args.iteration_root, args.training_root, args.evaluation_root
                    )
                    iteration = iterations.get(args.iteration_id)
                    expected_run = iteration.get("new_run_id")
                    if iteration["session_id"] != session.session_id:
                        raise ValueError("改进轮次与当前任务或训练版本不匹配。")
                    if expected_run != args.run_id:
                        original_run = training.get_status(expected_run) if expected_run else {}
                        if (
                            run.get("recovery_parent_run_id") != expected_run
                            or (original_run.get("recovery") or {}).get("child_run_id")
                            != args.run_id
                            or not original_run.get("recover_technical_failures")
                        ):
                            raise ValueError("当前模型不是本轮获准的技术恢复产物。")
                    if args.parent_run_id and args.parent_run_id != iteration["parent_run_id"]:
                        raise ValueError("父轮与已确认改进方案不一致。")
                    args.parent_run_id = iteration["parent_run_id"]
                custom_scoring = (
                    _scoring_reference(args.scoring_root, args.scoring_id, session.session_id)
                    if args.scoring_id
                    else None
                )
                if custom_scoring:
                    scorer = "custom_rules"
                models = [EvaluationModel("基座", run["model_path"])]
                if args.parent_run_id:
                    if not getattr(session.dataset, "evaluation_suite", None):
                        raise ValueError("跨轮次比较需先将本轮数据绑定固定题集。")
                    parent_run = training.get_status(args.parent_run_id)
                    from src.workbench.training_runs import verify_comparison_parent

                    verify_comparison_parent(
                        session, run, parent_run, training_root=args.training_root
                    )
                    models.append(
                        EvaluationModel(
                            "父轮模型",
                            parent_run["model_path"],
                            adapter_path=parent_run["output_dir"],
                        )
                    )
                models.append(
                    EvaluationModel("本轮微调", run["model_path"], adapter_path=run["output_dir"])
                )
                if args.gguf_export_dir:
                    from src.workbench.gguf_evaluation import gguf_evaluation_model

                    with redirect_stdout(sys.stderr):
                        models.append(
                            gguf_evaluation_model(run, args.gguf_export_dir, args.gguf_runtime)
                        )
                with redirect_stdout(sys.stderr):
                    result = evaluation.compare(
                        session,
                        models,
                        EvaluationProtocol(
                            scorer=scorer,
                            **({"custom_scoring": custom_scoring} if custom_scoring else {}),
                            fields=tuple(target.label for target in recipe.targets)
                            if scorer == "json_fields_exact"
                            else (),
                            max_new_tokens=args.max_new_tokens,
                            strip_whitespace=not args.keep_whitespace,
                        ),
                    )
                if iteration:
                    iterations.bind_evaluation(
                        iteration["iteration_id"], session, result.evaluation_id
                    )
            print(json.dumps(asdict(result), ensure_ascii=False, indent=2))
            from src.workbench.report_summary import summarize_comparison

            for line in summarize_comparison(result):
                print(line, file=sys.stderr)
            return 0
        if args.command in {"pilot-status", "pilot-export", "pilot-record"}:
            # 试点里程碑：可选的本机记录。stdout 为状态 JSON 或 CSV 文本；
            # 写入失败只体现在返回码，不抛到调用方。
            from src.workbench.pilot_milestones import PilotMilestones, summarize_milestone

            # Loading reads only; nothing is written unless a record succeeds.
            milestones = PilotMilestones(Path(args.store).parent / "pilot")
            if args.command == "pilot-export":
                print(milestones.export_csv(), end="")
                return 0
            if args.command == "pilot-record":
                outcome = milestones.record(args.scope, args.stage, args.event)
                print(json.dumps(outcome, ensure_ascii=False, indent=2))
                for line in summarize_milestone(outcome):
                    print(line, file=sys.stderr)
                return 0 if outcome["status"] in {"recorded", "duplicate"} else 2
            status = milestones.status()
            print(json.dumps(status, ensure_ascii=False, indent=2))
            return 0
        if args.command == "funnel-report":
            # 过程漏斗快照:北极星「度量体系」的停点计数。stdout 纯 JSON,
            # stderr 人话摘要(summarize_funnel 单一来源,与页面同源同词汇)。
            from src.workbench.funnel_report import collect_funnel, summarize_funnel

            result = collect_funnel(
                args.store,
                args.training_root,
                args.evaluation_root,
                args.acceptance_root,
                args.iteration_root,
            )
            print(json.dumps(result, ensure_ascii=False, indent=2))
            for line in summarize_funnel(result):
                print(line, file=sys.stderr)
            return 0
        if args.command == "task-spec-show":
            # 任务规约投影(ADR-1 只读投影):训练启动前对齐「我们在教模型什么、
            # 按什么口径验收」。stdout 纯 JSON,stderr 人话摘要(单一来源,与页面规约卡同源)。
            from src.workbench.task_spec_projection import collect_task_spec, summarize_task_spec

            spec = collect_task_spec(
                args.session_id,
                args.store,
                args.scoring_root,
                args.acceptance_root,
                args.evaluation_root,
                args.iteration_root,
                args.training_root,
            )
            print(json.dumps(spec, ensure_ascii=False, indent=2))
            for line in summarize_task_spec(spec):
                print(line, file=sys.stderr)
            return 0
        if args.command.startswith("train-"):
            from src.workbench.training_runs import TrainingRunService

            training = TrainingRunService(args.training_root, project_root=PROJECT_ROOT)
            if args.command in {"train-prepare", "train-start"}:
                session = service.load(args.session_id)
                if session.revision != args.revision:
                    raise ValueError("任务已更新，请读取最新 revision 后重试。")
                if args.command == "train-prepare":
                    # 手工训练参数大白话（CLI 平权）：与页面高级配置同源同词汇
                    # （training_guidance 单一来源），落配置前先看口径；stdout 仍是纯 JSON。
                    from src.workbench.training_guidance import (
                        LR_TIER_DISCLAIMER,
                        learning_rate_from_statistics,
                        manual_training_parameter_lines,
                    )

                    for line in manual_training_parameter_lines():
                        print(line, file=sys.stderr)
                    # 已有分区时补学习率分档建议；dataset 缺失时如实不打这一行。
                    if session.dataset is not None:
                        suggested, reason = learning_rate_from_statistics(
                            session.dataset.statistics
                        )
                        disclaimer = LR_TIER_DISCLAIMER if suggested is not None else ""
                        print(f"学习率分档建议：{reason}{disclaimer}", file=sys.stderr)
                    result = training.prepare(
                        session,
                        str(args.model_path),
                        max_length=args.max_length,
                        sft_protocol=args.sft_protocol,
                        training_options={
                            "num_epochs": args.epochs,
                            "batch_size": args.batch_size,
                            "learning_rate": args.learning_rate,
                            "gradient_accumulation_steps": args.gradient_accumulation,
                        },
                        lora_options={"r": args.lora_rank, "lora_alpha": args.lora_rank * 2},
                        model_options={"quantization_bits": 4 if args.load_in_4bit else None},
                    )
                else:
                    # 任务规约投影(ADR-1 只读投影):启动前先对齐「我们在教模型什么、
                    # 按什么口径验收」。规约人话先于运行摘要进 stderr,与
                    # task-spec-show、页面规约卡同源(summarize_task_spec 单一来源)。
                    from src.workbench.task_spec_projection import (
                        collect_task_spec,
                        summarize_task_spec,
                    )

                    spec = collect_task_spec(
                        args.session_id,
                        args.store,
                        args.scoring_root,
                        args.acceptance_root,
                        args.evaluation_root,
                        args.iteration_root,
                        args.training_root,
                    )
                    for line in summarize_task_spec(spec):
                        print(line, file=sys.stderr)
                    result = training.start(
                        args.run_id,
                        session,
                        acknowledge_warnings=args.acknowledge_warnings,
                        **(
                            {
                                "recover_technical_failures": True,
                                "recovery_intake_root": service.root,
                            }
                            if args.recover_technical_failures
                            else (
                                {"recovery_intake_root": service.root}
                                if session.agent_model == "baseline-deterministic"
                                else {}
                            )
                        ),
                    )
            elif args.command == "train-status":
                result = training.get_status(args.run_id)
            elif args.command == "train-stop":
                result = training.stop(args.run_id)
            elif args.command == "train-list":
                result = training.list_runs(session_id=args.session_id)
            elif args.command == "train-lineage":
                from src.workbench.registry_link import run_registration_status

                result = run_registration_status(
                    args.run_id, f"sqlite:///{training.root / 'mlflow.db'}"
                )
                print(json.dumps(result, ensure_ascii=False, indent=2))
                from src.workbench.report_summary import summarize_registration

                for line in summarize_registration(result):
                    print(line, file=sys.stderr)
                return 0
            elif args.command == "train-export":
                # 环节⑨交接:合并导出是写操作,盘点不过关直接报错退出(exit 2),
                # 不像只读的 train-lineage 返回状态 JSON。
                from src.workbench.model_export import (
                    default_export_dir,
                    export_model,
                    plan_model_export,
                )

                run = training.get_status(args.run_id)
                target = (
                    args.output_dir
                    if args.output_dir is not None
                    else default_export_dir(
                        args.training_root,
                        args.run_id,
                        export_format=args.format,
                        quantization=args.quantization,
                    )
                )
                plan = plan_model_export(
                    run,
                    target,
                    export_format=args.format,
                    llama_cpp_dir=args.llama_cpp_dir,
                    quantization=args.quantization,
                    trial_export=args.trial_export,
                )
                # Model mergers/converters may print progress; stdout remains one JSON record.
                with redirect_stdout(sys.stderr):
                    result = export_model(plan)
                result["training_root"] = str(args.training_root)
                if args.llama_cpp_dir is not None:
                    result["llama_cpp_dir"] = str(args.llama_cpp_dir)
                print(json.dumps(result, ensure_ascii=False, indent=2))
                from src.workbench.report_summary import summarize_export

                for line in summarize_export(result):
                    print(line, file=sys.stderr)
                return 0
            elif args.command == "train-cost":
                # 成本账 CLI 平权:与页面同一来源(summarize_run_cost/cost_lines),
                # 只读查询;页面在成功训练记录下渲染同一份成本账。
                from src.utils.platform_utils import get_platform
                from src.workbench.cost_summary import cost_lines, summarize_run_cost

                run = training.get_status(args.run_id)
                account = summarize_run_cost(
                    run,
                    device=args.device or get_platform().device,
                    api_price_per_million_tokens=args.api_price or None,
                    expected_monthly_queries=args.monthly_queries or None,
                )
                print(json.dumps(account, ensure_ascii=False, indent=2))
                for line in cost_lines(account):
                    print(line, file=sys.stderr)
                return 0
            else:
                print(training.read_logs(args.run_id, tail=args.tail))
                return 0
            print(json.dumps(result, ensure_ascii=False, indent=2))
            if args.command == "train-list":
                _print_listing(
                    "已保存的训练版本",
                    result,
                    "先运行 plan-recommend 获得推荐方案并确认，或直接 train-prepare 准备。",
                )
            if isinstance(result, dict):
                from src.workbench.report_summary import summarize_training_run

                for line in summarize_training_run(result):
                    print(line, file=sys.stderr)
                if result.get("metrics") or result.get("status") in {
                    "running",
                    "stopping",
                    "failed",
                    "stopped",
                }:
                    # 训练带指标时补逐条 loss 趋势人话：与页面曲线同一来源
                    # (loss_trend_lines 单一来源)，旧产物没有序列时如实说没有；
                    # 未完成态有序列时给训练中/中断口径的同一来源人话
                    # (训练中不做三态判定，等训练完成后再看)。
                    from src.workbench.training_progress import (
                        load_loss_history_with_health,
                        loss_history_warning,
                        loss_trend_lines,
                    )

                    history, damaged = load_loss_history_with_health(result.get("output_dir"))
                    if damaged:
                        print(loss_history_warning(len(history)), file=sys.stderr)
                    elif history or result.get("metrics"):
                        for line in loss_trend_lines(
                            history,
                            in_progress=result.get("status") in {"running", "stopping"},
                        ):
                            print(line, file=sys.stderr)
                if result.get("preflight"):
                    from src.workbench.report_summary import summarize_preflight

                    for line in summarize_preflight(result["preflight"]):
                        print(line, file=sys.stderr)
            return 0
        if args.command == "create":
            if args.demo:
                # 演示冷启动与页面入口同一来源：入口只代劳找文件与填表，
                # 目标/样例/数据说明全部来自 src/workbench/demo_task.py，不收自定义值。
                demo_conflicts = [
                    flag
                    for flag, given in (
                        ("--input", args.input is not None),
                        ("--goal", bool((args.goal or "").strip())),
                        ("--description", bool(args.description.strip())),
                        ("--encoding", args.encoding is not None),
                        ("--delimiter", args.delimiter is not None),
                        ("--sheet", args.sheet is not None),
                        ("--scope full", args.scope == "full"),
                    )
                    if given
                ]
                if demo_conflicts:
                    raise ValueError(
                        f"create --demo 不收 {'、'.join(demo_conflicts)}：演示任务的目标、样例"
                        "与数据说明来自仓库单一来源（src/workbench/demo_task.py），"
                        "自定义值不会被采用，逐一点名并直接报错，不静默忽略。"
                    )
                from src.workbench import demo_task
                from src.workbench.demo_task import (
                    DEMO_SAMPLE_NAME,
                    DEMO_VARIANTS,
                    demo_create_payload,
                )

                if args.demo_variant and not args.demo:
                    raise ValueError("--demo-variant 需要与 --demo 同用。")
                payload = demo_create_payload(PROJECT_ROOT, args.demo_variant)
                if payload is None:
                    name = (
                        DEMO_VARIANTS[args.demo_variant]["sample"]
                        if args.demo_variant
                        else DEMO_SAMPLE_NAME
                    )
                    missing = f"data/custom/examples/{name}"
                    raise ValueError(f"演示文件不在场（{missing}）；如实报错，不编造演示数据。")
                demo_goal, demo_content, demo_name, demo_description = payload
                session = service.create(
                    demo_goal,
                    demo_name,
                    demo_content,
                    data_description=demo_description,
                    scope="sample",
                )
                print(
                    "已用内置演示任务创建（虚构数据，与页面入口同一来源）。",
                    file=sys.stderr,
                )
                # The follow-up command is derived from the same single source the page
                # prefill reads (demo_baseline_fields), so the demo's column meanings
                # cannot drift between the two surfaces.
                demo_fields = demo_task.demo_baseline_fields(
                    session.source.digest, list(session.source.columns), PROJECT_ROOT
                )
                if demo_fields is not None:
                    demo_argv = [f"baseline-analyze SESSION_ID --target {demo_fields['target']}"]
                    demo_argv += [f"--group {group}" for group in demo_fields["groups"]]
                    demo_argv += [f"--exclude {column}" for column in demo_fields["excluded"]]
                    print(f"零密钥继续：{' '.join(demo_argv)}", file=sys.stderr)
            else:
                if args.input is None or not (args.goal or "").strip():
                    raise ValueError("create 需要 --input 与 --goal；零密钥冷启动可改用 --demo。")
                session = service.create(
                    args.goal,
                    args.input.name,
                    args.input.read_bytes(),
                    data_description=args.description,
                    scope=args.scope,
                    encoding=args.encoding,
                    delimiter=args.delimiter,
                    sheet=args.sheet,
                )
        elif args.command == "add-source":
            session = service.add_source(
                args.session_id,
                args.revision,
                args.alias,
                args.input.name,
                args.input.read_bytes(),
                scope=args.scope,
                encoding=args.encoding,
                delimiter=args.delimiter,
                sheet=args.sheet,
            )
            if args.description.strip():
                session = service.answer(
                    session.session_id, f"资料 {args.alias}：{args.description}"
                )
        elif args.command == "analyze":
            client = _client(args)
            if args.answer:
                service.answer(args.session_id, args.answer)
            session = service.analyze(args.session_id, client)
            if session.analysis:
                from src.workbench.report_summary import summarize_analysis

                for line in summarize_analysis(session.analysis.model_dump(), session.tool_trace):
                    print(line, file=sys.stderr)
        elif args.command == "baseline-analyze":
            # 页面的基础分析入口在尚无分析、或已有分析也是基础分析（可调整字段重跑）时出现；
            # CLI 同口径：不悄悄覆盖 Agent 分析——把 Agent 方案换成确定性方案是质量降级。
            session = service.load(args.session_id)
            if session.analysis is not None and session.agent_model != "baseline-deterministic":
                raise ValueError(
                    "该任务已有 Agent 分析结果；页面在已有 Agent 分析时不再显示基础分析入口，"
                    "CLI 同口径。补充说明后重新分析请用 analyze（需配置 Agent 服务）。"
                )
            replacing_baseline = session.analysis is not None
            temporal_policy = None
            if args.temporal:
                missing = [
                    name
                    for name, value in (
                        ("--available-at-column", args.available_at_column),
                        ("--prediction-at-column", args.prediction_at_column),
                        ("--label-end-column", args.label_end_column),
                        ("--validation-start", args.validation_start),
                        ("--test-start", args.test_start),
                        ("--observation-end", args.observation_end),
                    )
                    if not (value or "").strip()
                ]
                if missing:
                    raise ValueError(f"--temporal 需要同时提供：{'、'.join(missing)}。")
                temporal_policy = {
                    "available_at_column": args.available_at_column,
                    "prediction_at_column": args.prediction_at_column,
                    "label_end_at_column": args.label_end_column,
                    "validation_start": args.validation_start.strip(),
                    "test_start": args.test_start.strip(),
                    "observation_end": args.observation_end.strip(),
                }
            from src.workbench.baseline_analysis import propose_baseline_analysis
            from src.workbench.input_confirmation import known_demo_mapping

            analysis = propose_baseline_analysis(
                session,
                target_column=args.target,
                group_columns=args.group,
                excluded_columns=args.exclude,
                instruction=(args.instruction or "").strip() or None,
                temporal_policy=temporal_policy,
            )
            if args.expected_revision is not None and args.expected_revision != session.revision:
                raise ValueError("任务已更新，请先查看最新内容，再确认预测时刻与可用输入。")
            if not known_demo_mapping(
                session,
                args.target,
                list(analysis.recipe.group_columns),
                [field.column for field in analysis.recipe.inputs],
                service.project_root,
            ):
                # The page asks for the same statement before it generates; a script is
                # given it explicitly and nothing about availability is inferred.
                draft_inputs = [field.column for field in analysis.recipe.inputs]
                available = [
                    name.strip() for name in (args.available or "").split(",") if name.strip()
                ]
                unlisted = [name for name in draft_inputs if name not in available]
                if not (args.prediction_moment or "").strip() or not args.available:
                    raise ValueError(
                        "自有数据做基础分析需要先确认预测时刻与可用输入"
                        "（产品不推断字段在业务上的可得时间）："
                        f"请提供 --prediction-moment 和 --available。本次草案的输入字段："
                        f"{'、'.join(draft_inputs)}；不作为输入的字段请用 --exclude 排除。"
                    )
                if unlisted:
                    raise ValueError(
                        f"「{'」「'.join(unlisted)}」没有确认为预测时可用的输入。"
                        "请加入 --available，或用 --exclude 排除后再生成。"
                    )
                session = service.confirm_inputs(
                    args.session_id,
                    session.revision if args.expected_revision is None else args.expected_revision,
                    prediction_moment=args.prediction_moment,
                    available_columns=available,
                    target_column=args.target,
                    group_columns=args.group,
                )
            session = service.apply_analysis(session, analysis, model="baseline-deterministic")
            if replacing_baseline:
                print(
                    "已替换此前的基础分析：预览与确认状态随之失效，请重新核对。",
                    file=sys.stderr,
                )
            if session.analysis:
                from src.workbench.report_summary import summarize_analysis

                for line in summarize_analysis(session.analysis.model_dump(), session.tool_trace):
                    print(line, file=sys.stderr)
        elif args.command == "confirm":
            session = service.confirm(args.session_id, args.revision)
            # 对比核验是软门禁：确认不因未核验而阻断（区别于盲标的硬门禁），但
            # stderr 必须如实报告当前配对状态——尚未核验、连胜不足二连对、
            # 达标、最近配错四种状态都不静默，CLI 用户与页面用户读到同一事实。
            status = service.contrast_check_status(session.session_id)
            if status is None:
                print(
                    "对比核验：当前方案尚未做过配对核验；建议先运行 contrast-check "
                    "核对业务含义后再确认。",
                    file=sys.stderr,
                )
            elif status["verdict"] == "verified" and status["needs_second_round"]:
                # 样例的题已用尽时,补上「下一轮只能重复旧题」的说明(contrast_question_note)。
                print(
                    f"对比核验：已连续 {status['streak']} 轮配对正确；"
                    "还需再连续配对正确一轮（二连对）才算真正看清。"
                    + contrast_question_note(status),
                    file=sys.stderr,
                )
            elif status["verdict"] == "verified":
                # 三档连胜与页面同源:三轮及以上、或连胜各轮同题时,在达标句后追加连胜句
                # (contrast_streak_banner)——同题的连胜不写成「多组不同题目」。
                line = f"对比核验：已连续 {status['streak']} 轮配对正确（二连对达标）。"
                if status["streak"] >= 3 or status.get("distinct_questions") == 1:
                    line += contrast_streak_banner(status)
                print(line, file=sys.stderr)
            else:
                # The mismatch line carries the repeated-question note as the page banner
                # does: whether the next round can change is a property of the sample.
                print(
                    "对比核验：最近一次配对错误——此前的确认可能是盲点头；请重新查看预览后再确认。"
                    + contrast_question_note(status),
                    file=sys.stderr,
                )
        elif args.command == "full-validate":
            session = service.validate_full_data(
                args.session_id,
                args.revision,
                args.input.name if args.input else None,
                args.input.read_bytes() if args.input else None,
                encoding=args.encoding,
                delimiter=args.delimiter,
                sheet=args.sheet,
            )
        elif args.command == "full-sources":
            files = {}
            for item in args.source:
                alias, separator, filename = item.partition("=")
                if not separator or not alias.strip() or not filename.strip():
                    raise ValueError(
                        "--source 格式应为资料别名=文件路径，例如 main=./tickets.csv。"
                    )
                if alias in files:
                    raise ValueError(f"资料别名重复：{alias}。每份来源只提供一次。")
                path = Path(filename)
                files[alias] = (path.name, path.read_bytes())
            sheets: dict[str, str] = {}
            for item in args.sheet:
                alias, separator, value = item.partition("=")
                if not separator or not alias.strip() or not value:
                    raise ValueError(
                        "--sheet 格式应为资料别名=sheet名称或序号，例如 main=工单表、labels=2。"
                    )
                if alias in sheets:
                    raise ValueError(f"资料别名重复：{alias}。每份来源的 sheet 只指定一次。")
                sheets[alias] = value
            session = service.validate_full_sources(
                args.session_id, args.revision, files or None, sheets=sheets or None
            )
        elif args.command == "full-confirm":
            session = service.confirm_full_data(args.session_id, args.revision)
        elif args.command == "materialize":
            current_session = service.load(args.session_id)
            if (
                current_session.analysis
                and current_session.analysis.recipe
                and current_session.analysis.recipe.temporal_split
            ):
                print(
                    "按已确认时间边界生成分区；随机比例与种子不生效，跨窗口及未成熟行明确保留排除。",
                    file=sys.stderr,
                )
            suite_options = (
                {"evaluation_suite": _suite_reference(args.suite_root, args.suite_id)}
                if args.suite_id
                else {}
            )
            if args.iteration_id:
                from src.workbench.iterations import IterationService

                iteration = IterationService(
                    args.iteration_root, args.training_root, args.evaluation_root
                ).get(args.iteration_id)
                if iteration["session_id"] != args.session_id or iteration["status"] != "confirmed":
                    raise ValueError("请先确认当前任务的改进轮次，再准备其固定题集数据。")
                if args.suite_id and args.suite_id != iteration["evaluation_suite"]["suite_id"]:
                    raise ValueError("指定题集与已确认轮次不一致。")
                suite_options = {"evaluation_suite": iteration["evaluation_suite"]}
            # 分区设置「何时该改」引导（CLI 平权）：与页面分区设置区同源同词汇
            # （training_guidance 单一来源），落分区前先看口径；stdout 仍是纯 JSON。
            from src.workbench.training_guidance import split_settings_guidance_lines

            for line in split_settings_guidance_lines():
                print(line, file=sys.stderr)
            session = service.materialize_dataset(
                args.session_id,
                args.revision,
                name=args.name,
                registry_root=args.registry_root,
                validation_fraction=args.validation_fraction,
                test_fraction=args.test_fraction,
                seed=args.seed,
                independent_rows_confirmed=args.independent_rows_confirmed,
                **suite_options,
            )
            # 分区人话摘要与页面数据集版本区同一口径(summarize_dataset):分法句、各分区
            # 计数、答案覆盖与重复例题披露、边界句,三种切分方式统一;stdout 仍由共享
            # 尾部输出纯 JSON。时间方案在摘要之外只补逐原因排除计数与原行入口——
            # 摘要句只说总数与成因,不逐条列原因计数。
            from src.workbench.report_summary import summarize_dataset

            statistics = session.dataset.statistics
            for line in summarize_dataset(statistics):
                print(line, file=sys.stderr)
            if statistics.get("split_method", "").startswith("temporal") and statistics.get(
                "excluded_rows", 0
            ):
                reasons = json.dumps(statistics.get("exclusion_counts") or {}, ensure_ascii=False)
                print(
                    f"排除原因计数：{reasons}；原行明细见 dataset.paths.manifest 的 metadata.excluded_rows。",
                    file=sys.stderr,
                )
        elif args.command == "preflight":
            from src.workbench.training_preflight import load_local_tokenizer

            if args.max_length <= 0:
                raise ValueError("max-length 必须为正整数。")
            tokenizer = load_local_tokenizer(args.tokenizer, local_files_only=True)
            session = service.preflight_training(
                args.session_id,
                args.revision,
                tokenizer,
                args.max_length,
                sft_protocol=args.sft_protocol,
            )
            print(
                f"训练前检查：{session.training_preflight['status']}（未启动训练）", file=sys.stderr
            )
            from src.workbench.report_summary import summarize_preflight

            for line in summarize_preflight(session.training_preflight):
                print(line, file=sys.stderr)
        elif args.command == "learnability-probe-show":
            from src.workbench.learnability_probe import (
                describe_candidates,
                describe_probe_verdict,
                load_latest_probe_record,
                low_baseline_triage_lines,
            )

            _check_export_paths(args.export_csv, args.export_xlsx)
            session = service.load(args.session_id)
            if session.dataset is None:
                raise ValueError("当前任务还没有数据集版本，先物化分区再运行探针。")
            record = load_latest_probe_record(
                Path(args.evaluation_root).parent / "probes", session.dataset.version
            )
            if record is None:
                print(
                    f"当前数据版本（{session.dataset.version}）没有已保存的探针记录；"
                    "先运行 learnability-probe。",
                    file=sys.stderr,
                )
                return 2
            record_path, saved = record
            print(json.dumps(saved, ensure_ascii=False, indent=2))
            # 证据溯源:回看结论要能对上是哪个记录文件、什么时候跑出来的。
            saved_at = saved.get("saved_at")
            provenance = f"（记录文件：{record_path.name}" + (
                f"，生成于 {saved_at}" if saved_at else ""
            )
            print(
                f"以上是数据版本 {session.dataset.version} 最近一次已保存的探针结果"
                f"{provenance}）；重新探测请运行 learnability-probe。",
                file=sys.stderr,
            )
            # 回读同样先给判定行:结论先于清单,词汇与页面 render_probe_result 同源。
            for line in describe_probe_verdict(saved):
                print(line, file=sys.stderr)
            # 回读同样给低于基线时的核查方向分辨(单一来源):与 learnability-probe、
            # 页面探针区渲染同一份行,重看结论不丢方向引导。
            for triage_line in low_baseline_triage_lines(saved):
                print(triage_line, file=sys.stderr)
            # 回读同样逐行列出候选:重看结论不应重新加载模型,也不该丢掉核对清单。
            for line in describe_candidates(saved.get("label_error_candidates") or []):
                print(line, file=sys.stderr)
            # 回读的存盘候选同样可导出 CSV,与 learnability-probe 同一份清单逻辑,
            # 重看证据时不必为了拿核对清单而重新加载模型。
            if args.export_csv is not None or args.export_xlsx is not None:
                _export_candidates(args, saved.get("label_error_candidates") or [])
            return 0
        elif args.command == "learnability-probe":
            from src.workbench.learnability_probe import (
                describe_candidates,
                describe_probe_verdict,
                low_baseline_triage_lines,
                probe_learnability,
                save_probe,
            )

            _check_export_paths(args.export_csv, args.export_xlsx)
            session = service.load(args.session_id)
            if session.revision != args.revision:
                raise ValueError("任务已更新，请读取最新 revision 后重试。")
            result = probe_learnability(
                session,
                args.model_path,
                sample_size=args.size,
                max_new_tokens=args.max_new_tokens,
            )
            path = save_probe(Path(args.evaluation_root).parent / "probes", result)
            print(json.dumps(result, ensure_ascii=False, indent=2))
            print(f"\n探针记录已保存：{path}", file=sys.stderr)
            # 判定行先于候选清单:先说结论(带三组数字与三态词汇),再给核对清单。
            for line in describe_probe_verdict(result):
                print(line, file=sys.stderr)
            # 低于瞎猜基线时按记录内事实逐行给出核查方向分辨(单一来源):「模板问题
            # 还是任务定义问题」由截断/输出词汇/是否同答等可观察事实分流,页面探针
            # 区与回读命令渲染同一份行,不认定原因、不替用户决定。
            for triage_line in low_baseline_triage_lines(result):
                print(triage_line, file=sys.stderr)
            for line in describe_candidates(result.get("label_error_candidates") or []):
                print(line, file=sys.stderr)
            if args.export_csv is not None or args.export_xlsx is not None:
                _export_candidates(args, result.get("label_error_candidates") or [])
            return 0
        elif args.command == "label-verify":
            _check_export_paths(args.export_csv, args.export_xlsx)
            pending = service.start_label_verification(
                args.session_id, args.revision, sample_size=args.size
            )
            if pending.get("mode") == "review":
                print(
                    "开放文本答案无法逐字复现，本任务采用逐条审阅："
                    "题目连同数据中的答复一起出示，由你逐条裁决「是/否」。",
                    file=sys.stderr,
                )
            else:
                print("请仅根据输入作答，不要查看数据中的现有答案。", file=sys.stderr)
            # 抽题时如实预告本轮样本量最多能提供的证据强度：
            # 小样本下即使全部一致，真实一致率的置信下界也远低于 100%。
            print(pending["evidence_note"], file=sys.stderr)
            # 已标注行不足所选条数时不静默缩水：CLI 人读输出同样如实说明。
            if pending.get("shortfall_note"):
                print(pending["shortfall_note"], file=sys.stderr)
            for item in pending["items"]:
                print(f"\n[{item['row_id']}] {item['input']}", file=sys.stderr)
                if pending.get("mode") == "review":
                    print(f"  数据中的答复：{item.get('answer', '')}", file=sys.stderr)
            # 复现式核验不泄露答案；开放文本审阅则必须显示数据中的待审答复。
            if args.export_csv is not None or args.export_xlsx is not None:
                from src.workbench.label_sheet import verification_questions_to_xlsx

                exports = []
                if args.export_csv is not None:
                    exports.append(
                        (
                            args.export_csv,
                            _verification_questions_to_csv(pending["items"], mode=pending["mode"]),
                        )
                    )
                if args.export_xlsx is not None:
                    try:
                        workbook = verification_questions_to_xlsx(
                            pending["items"], mode=pending["mode"]
                        )
                    except (ValueError, ImportError) as exc:
                        raise ValueError(
                            f"Excel 清单未生成：{exc}；核验题目已保存，可重试或导出原始 CSV。"
                        ) from exc
                    exports.append((args.export_xlsx, workbook))
                for path, content in exports:
                    path.parent.mkdir(parents=True, exist_ok=True)
                    path.write_bytes(content)
                    print(f"题目清单已导出：{path}", file=sys.stderr)
            if args.export_csv is not None:
                print(
                    "原始 CSV 不屏蔽电子表格公式，请勿直接在电子表格中打开不可信内容。",
                    file=sys.stderr,
                )
            result = {
                "verification_id": pending["verification_id"],
                "mode": pending["mode"],
                "sample_size": pending["sample_size"],
                "items": pending["items"],
                "row_ids": [item["row_id"] for item in pending["items"]],
                "submit_hint": (
                    # 与 label-verify-submit 解析器严格一致：提交路径不收 --revision，
                    # 核验结论由来源与处理方案摘要绑定（数据或方案变化自动失效）。
                    "data_intake.py label-verify-submit SESSION "
                    "--verification-id VERIFICATION_ID --answer 行ID=你的答案（每行一个 --answer）"
                ),
            }
            print(json.dumps(result, ensure_ascii=False, indent=2))
            return 0
        elif args.command == "label-verify-submit":
            answers: dict[str, str] = {}
            for item in args.answer:
                row_id, separator, value = item.partition("=")
                if not separator or not row_id.strip() or not value.strip():
                    raise ValueError("--answer 格式应为 行ID=你的答案，例如 r000001=硬件。")
                if row_id in answers:
                    raise ValueError(f"行 {row_id} 重复作答。")
                answers[row_id] = value
            result = service.submit_label_verification(
                args.session_id, args.verification_id, answers
            )
            print(json.dumps(result, ensure_ascii=False, indent=2))
            verdict_note = (
                "盲标核验通过：监督信号的业务含义经独立复现。"
                if result["verdict"] == "verified"
                else "存在不一致，训练不会开始；请核对数据标签或业务定义后重新核验。"
            )
            print(
                f"\n判定：{result['verdict']}（{result['matched']}/{result['sample_size']} 一致，"
                f"95% 置信下界约 {result['agreement_lower_bound']:.0%}）",
                file=sys.stderr,
            )
            print(verdict_note, file=sys.stderr)
            # 未通过时按记录内事实逐行输出三因分辨(单一来源);通过态记录没有该键。
            for triage_line in result.get("mismatch_triage", []):
                print(triage_line, file=sys.stderr)
            return 0
        elif args.command == "contrast-check":
            pending = service.start_contrast_check(args.session_id, args.revision)
            print(pending["note"], file=sys.stderr)
            for item in pending["items"]:
                print(f"\n[{item['row_id']}] {item['input']}", file=sys.stderr)
            options = "、".join(f"「{option}」" for option in pending["options"])
            print(f"\n两个候选答案（已打乱）：{options}", file=sys.stderr)
            result = {
                "check_id": pending["check_id"],
                "items": pending["items"],
                "options": pending["options"],
                "submit_hint": (
                    # 与解析器严格一致：提交不收 --revision，核验与预览及方案绑定，
                    # 变化自动失效（contrast_check_status 按当前绑定读取连胜）。
                    "data_intake.py contrast-check-submit SESSION --check-id CHECK_ID "
                    "--answer 行ID=候选答案（每条输入一个 --answer，答案从候选中选）"
                ),
            }
            print(json.dumps(result, ensure_ascii=False, indent=2))
            return 0
        elif args.command == "contrast-check-submit":
            mapping: dict[str, str] = {}
            for item in args.answer:
                row_id, separator, value = item.partition("=")
                if not separator or not row_id.strip() or not value.strip():
                    raise ValueError("--answer 格式应为 行ID=候选答案，例如 r000001=硬件。")
                if row_id in mapping:
                    raise ValueError(f"行 {row_id} 重复作答。")
                mapping[row_id] = value
            submitted = service.submit_contrast_check(args.session_id, args.check_id, mapping)
            print(json.dumps(submitted, ensure_ascii=False, indent=2))
            # 连胜口径如实亮出：二连对才算真正看清，只对一轮时点名还差一轮。
            status = service.contrast_check_status(args.session_id) or {}
            if submitted["verdict"] == "verified":
                if status.get("needs_second_round"):
                    # 样例的题已用尽时,补上「下一轮只能重复旧题」的说明(contrast_question_note)。
                    print(
                        f"\n判定：verified（{submitted['matched']}/{submitted['total']} 配对正确）；"
                        f"已连续 {status.get('streak', 1)} 轮，"
                        "还需再连续配对正确一轮（二连对）才算真正看清。"
                        + contrast_question_note(status),
                        file=sys.stderr,
                    )
                else:
                    # 三档连胜与页面同源:三轮及以上、或连胜各轮同题时,在达标句后追加连胜句
                    # (contrast_streak_banner)——同题的连胜不写成「多组不同题目」。
                    line = (
                        f"\n判定：verified（{submitted['matched']}/{submitted['total']} 配对正确）；"
                        f"已连续 {status.get('streak', 2)} 轮配对正确（二连对达标）。"
                    )
                    if status.get("streak", 2) >= 3 or status.get("distinct_questions") == 1:
                        line += contrast_streak_banner(status)
                    print(line, file=sys.stderr)
            else:
                print(
                    f"\n判定：mismatch（{submitted['matched']}/{submitted['total']} 配对正确）。",
                    file=sys.stderr,
                )
            note = contrast_question_note(status) if submitted["verdict"] != "verified" else ""
            print(submitted["verdict_note"] + note, file=sys.stderr)
            return 0
        elif args.command == "answer-sheet":
            # 介入点 10 编码:把「由了解业务的人填写」变成可交接的文件。行筛选、
            # 填写表与三条规则与页面下载按钮同一来源(answer_sheet 单一来源)。
            from src.workbench.answer_sheet import (
                answer_sheet_csv,
                answer_sheet_lineage,
                answer_sheet_lines,
                answer_sheet_source,
                answer_sheet_xlsx,
                missing_answer_rows,
            )
            from src.workbench.full_data import full_data_is_current

            session = service.load(args.session_id)
            if session.preview is None:
                raise ValueError(
                    "当前任务还没有真实转换预览，先运行 analyze（或零密钥的 baseline-analyze）生成方案。"
                )
            recipe = session.analysis.recipe if session.analysis else None
            policy = recipe.temporal_split if recipe else None
            # 清单口径与页面提示一致:全量预览存在且未失效时按全量清单,否则按样例
            # 清单——样例有缺答案会拦确认,全量仍存在即说明样例当时是干净的。
            use_full = (
                session.full_data is not None
                and session.full_data.preview is not None
                and full_data_is_current(session)
            )
            scope = "full" if use_full else "sample"
            preview = session.full_data.preview if use_full else session.preview
            missing = missing_answer_rows(preview.rows, policy)
            field_names = (
                [field.column for field in recipe.targets] if recipe and recipe.targets else []
            )
            scope_label = "全量真实转换预览" if scope == "full" else "样例转换预览"
            print(f"清单口径：{scope_label}，待补 {len(missing)} 行。", file=sys.stderr)
            if missing:
                for line in answer_sheet_lines(len(missing)):
                    print(line, file=sys.stderr)
            else:
                print("当前没有缺答案的行，无需导出清单。", file=sys.stderr)
            if args.export_csv is not None or args.export_xlsx is not None:
                if missing and field_names:
                    _check_export_paths(args.export_csv, args.export_xlsx)
                    source = answer_sheet_source(session, full=use_full)
                    lineage = answer_sheet_lineage(session, full=use_full, rows=missing)
                    exports = []
                    if args.export_csv is not None:
                        exports.append(
                            (
                                args.export_csv,
                                answer_sheet_csv(
                                    missing, field_names, source=source, lineage=lineage
                                ),
                            )
                        )
                    if args.export_xlsx is not None:
                        exports.append(
                            (
                                args.export_xlsx,
                                answer_sheet_xlsx(
                                    missing, field_names, source=source, lineage=lineage
                                ),
                            )
                        )
                    for target, content in exports:
                        target.parent.mkdir(parents=True, exist_ok=True)
                        target.write_bytes(content)
                        print(f"待补答案清单已导出：{target}", file=sys.stderr)
                else:
                    print("没有待补行或答案列待业务确认，未生成清单文件。", file=sys.stderr)
            result = {
                "scope": scope,
                "missing_count": len(missing),
                "row_ids": [row.row_id for row in missing],
                "answer_fields": field_names,
            }
            print(json.dumps(result, ensure_ascii=False, indent=2))
            return 0
        else:
            session = service.load(args.session_id)
        print(session.model_dump_json(indent=2))
        # 尾行人话:枚举保留(脚本可解析),人话对照紧跟其后(next_action_phrase 单一来源),
        # CLI 用户不必反查文档才知道每个英文枚举是什么意思。
        status = next_action(session)
        phrase = next_action_phrase(status)
        tail = f"\n下一步状态: {status}" + (f"（{phrase}）" if phrase else "")
        print(tail, file=sys.stderr)
        if session.full_data is not None:
            # 全量验证报告的人话摘要与页面全量验证区同词汇：结论四态、逐条问题
            # 原文（阻断在前，附证据行条数）、真实转换四态计数；full-* 三命令与
            # show 等返回任务记录的命令同享，方案变化后如实渲染失效态。
            from src.workbench.report_summary import summarize_full_report

            for line in summarize_full_report(session.full_data.model_dump()):
                print(line, file=sys.stderr)
        return 0
    except (ValueError, RuntimeError, OSError, ImportError) as exc:
        print(str(exc), file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
