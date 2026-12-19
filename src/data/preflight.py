"""数据集预检：训练启动前的轻量格式体检（Training Lab 提交时调用）。

行业惯例（LLaMA-Factory WebUI 的 dataset preview 步骤、「上传前先验证训练数据」
的平台实践）：错误的数据集如果到训练脚本里才失败，浪费的是一次完整启动
（下载模型 → 加载数据 → 报错）。本模块在提交时同步完成本地文件体检：

- 纯标准库（json 解析），不触碰 torch/transformers，UI 进程零额外开销；
- 识别 Alpaca（instruction/output）与 messages（role/content 列表）两种格式；
- Training Lab 的 SFT 启动器只消费 Alpaca 格式 —— messages 格式（如
  master_data 向导输出）给出明确修法，而不是让训练脚本晚几分钟才失败。
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

_JSON_SUFFIXES = (".json", ".jsonl")
_MAX_BAD_RECORDS_SHOWN = 3


@dataclass(frozen=True)
class DatasetInspection:
    """一次数据集体检的结果：格式、规模与问题清单。"""

    fmt: str  # "alpaca" | "messages" | "unknown" | ""（文件级失败）
    n_records: int
    errors: tuple[str, ...]
    warnings: tuple[str, ...]

    @property
    def ok(self) -> bool:
        return not self.errors


def looks_like_local_path(dataset_name: str) -> bool:
    """区分本地文件与 HF 数据集名。

    HF 名只能是 ``名`` 或 ``组织/名``（huggingface_hub ``validate_repo_id`` 对
    ``a/b/c`` 直接判非法），所以含两个及以上斜杠的名字一定是本地路径。其余判据：
    以 .json/.jsonl 结尾，或以 /、./、../、~ 开头。单段的本地目录路径
    （无扩展名）仍会被当成 HF 名跳过检查——向导导出的训练集恒为 .json，不受影响。
    """
    segments = max(dataset_name.count("/"), dataset_name.count("\\"))
    return (
        dataset_name.endswith(_JSON_SUFFIXES)
        or dataset_name.startswith(("/", "./", "../", "~"))
        or segments >= 2
        or "\\" in dataset_name
    )


def _load_records(path: Path) -> tuple[list[dict], list[str]]:
    """读取 JSON/JSONL 为记录列表；返回 (records, errors)。"""
    try:
        if path.suffix == ".jsonl":
            records: list[dict] = []
            errors: list[str] = []
            with open(path, encoding="utf-8") as f:
                for lineno, line in enumerate(f, 1):
                    stripped = line.strip()
                    if not stripped:
                        continue
                    try:
                        records.append(json.loads(stripped))
                    except json.JSONDecodeError:
                        errors.append(f"第 {lineno} 行不是合法 JSON")
            return records, errors
        with open(path, encoding="utf-8") as f:
            data = json.load(f)
    except json.JSONDecodeError as exc:
        return [], [f"JSON 解析失败：{exc}"]
    except OSError as exc:
        return [], [f"无法读取文件：{exc}"]
    if not isinstance(data, list):
        return [], ["顶层不是 JSON 数组（应为 [{...}, ...] 的训练样本列表）"]
    bad = [i for i, rec in enumerate(data, 1) if not isinstance(rec, dict)]
    if bad:
        shown = "、".join(str(i) for i in bad[:_MAX_BAD_RECORDS_SHOWN])
        more = f" 等 {len(bad)} 条" if len(bad) > _MAX_BAD_RECORDS_SHOWN else ""
        return [], [f"第 {shown} 条记录不是 JSON 对象{more}"]
    return data, []


def _detect_format(records: list[dict]) -> str:
    """按首条记录判定格式：alpaca（instruction+output）/ messages / unknown。"""
    keys = set(records[0])
    if {"instruction", "output"} <= keys:
        return "alpaca"
    if isinstance(records[0].get("messages"), list):
        return "messages"
    return "unknown"


def inspect_dataset_file(path: Path) -> DatasetInspection:
    """体检单个本地数据集文件，返回格式、规模与问题清单。"""
    if not path.exists():
        return DatasetInspection(
            fmt="",
            n_records=0,
            errors=(
                f"数据集文件不存在：{path}。请确认路径无误；"
                f"向导导出的训练集在 outputs/wizard/<名称>/train.json。",
            ),
            warnings=(),
        )
    if path.is_dir():
        return DatasetInspection(
            fmt="",
            n_records=0,
            errors=(
                f"{path} 是文件夹，不是数据文件，这里体检不了。训练时会照常尝试读取；"
                f"想先检查格式，请指向导出的 .json / .jsonl 文件"
                f"（向导导出的训练集在 outputs/wizard/<名称>/train.json）。",
            ),
            warnings=(),
        )
    records, errors = _load_records(path)
    if errors:
        return DatasetInspection(fmt="", n_records=len(records), errors=tuple(errors), warnings=())
    if not records:
        return DatasetInspection(
            fmt="",
            n_records=0,
            errors=("数据集为空（0 条样本），训练无从进行。请检查导出或换一个文件。",),
            warnings=(),
        )
    if len(records) == 1:
        return DatasetInspection(
            fmt="",
            n_records=1,
            errors=(
                "数据集只有 1 条样本，划不出训练集和验证集（验证集至少占 5%），"
                "训练会在加载完模型后才报错。至少放 2 条样本；想先试跑流程，"
                "可以用几百条的小样本集，再把「最大样本数」调小。",
            ),
            warnings=(),
        )

    fmt = _detect_format(records)
    warnings: list[str] = []
    if fmt == "alpaca":
        missing = [
            i for i, rec in enumerate(records, 1) if not ({"instruction", "output"} <= set(rec))
        ]
        if missing:
            shown = "、".join(str(i) for i in missing[:_MAX_BAD_RECORDS_SHOWN])
            more = f" 等 {len(missing)} 条" if len(missing) > _MAX_BAD_RECORDS_SHOWN else ""
            warnings.append(
                f"第 {shown} 条记录缺 instruction/output{more}——训练时读取这些字段会直接报错，建议修复。"
            )
    return DatasetInspection(fmt=fmt, n_records=len(records), errors=(), warnings=tuple(warnings))


# 低于这个条数只够试跑流程；取项目自己的快速验证脚本所用的 100 条。
# 表单「快速」预设用的就是 100 条（1 轮、0.5B），这个量级及以下都算试跑。
_SMALL_DATASET_SAMPLES = 100


def small_sample_note(
    n_records: int | None = None, threshold: int = _SMALL_DATASET_SAMPLES, limit: int | None = None
) -> str | None:
    """样本很少时的说明（不拦）：返回一句提示，样本够多或已由阻断信息覆盖时返回 None。

    n_records 是文件里的条数（在线数据集本地不知道，传 None）；limit 是表单的
    「最大样本数」。实际用到的条数取两者中较小的那个，说明按它来写。
    """
    used = limit if n_records is None else (min(n_records, limit) if limit else n_records)
    if used is None or not 2 <= used <= threshold:
        return None
    return (
        f"这次训练只用到 {used} 条样本：够用来试跑流程；要让模型学会风格或格式，"
        f"通常需要几百条以上。"
    )


def load_preview_records(path: Path, limit: int = 3) -> tuple[list[dict], str | None]:
    """读取前 limit 条记录供 UI 预览；返回 (records, error)。文件级失败返回 ([], 原因)。"""
    if not path.exists():
        return [], f"数据集文件不存在：{path}"
    records, errors = _load_records(path)
    if errors:
        return [], errors[0]
    return records[:limit], None


def check_dataset_for_sft(dataset_name: str) -> tuple[list[str], DatasetInspection | None]:
    """Training Lab（SFT）提交时的预检入口。

    返回 (errors, inspection)。HF 数据集名（不含路径分隔符）不做本地检查，
    返回 ([], None)；本地文件返回体检结果与按 SFT 消费方解释后的问题清单：
    messages 格式会挡下并给出正确去向，unknown 格式会挡下并列出首条字段。
    """
    if not looks_like_local_path(dataset_name):
        return [], None
    insp = inspect_dataset_file(Path(dataset_name))
    errors = list(insp.errors)
    if insp.fmt == "messages":
        errors.append(
            f"该文件是 messages 对话格式（{insp.n_records} 条），Training Lab 的 SFT 启动器"
            f"只消费 Alpaca 格式（instruction/output）。请改用域训练脚本："
            f"python domains/master_data/scripts/train.py --train-file {dataset_name}"
        )
    elif insp.fmt == "unknown":
        # 首条字段在 inspect 结果里未带回；重新读一次首条以给出可操作的修法
        records, _ = _load_records(Path(dataset_name))
        first_keys = "、".join(sorted(records[0].keys())) if records else ""
        errors.append(
            f"未识别的数据格式：首条记录字段为 [{first_keys}]，"
            f"SFT 训练需要 instruction/output 字段（Alpaca 格式）。"
            f"可用 Data Wizard 从原始表格生成合规训练集。"
        )
    elif insp.warnings:
        errors.extend(insp.warnings)  # 缺字段的记录训练时必然报错 → 按阻断处理
    return errors, insp


# 各技术的数据契约（首条字段）。SFT 走 check_dataset_for_sft。
_TECHNIQUE_FIELDS: dict[str, tuple[str, ...]] = {
    "dpo": ("prompt", "chosen", "rejected"),
    "grpo": ("prompt",),
}
_TECHNIQUE_NAMES = {"dpo": "DPO", "grpo": "GRPO"}
# 表单的默认数据集：指令 + 标准答案格式，只适用于 SFT。
_SFT_DEFAULT_DATASET = "yahma/alpaca-cleaned"
_MAX_MISSING_FIELD_RECORDS_SHOWN = 3


def check_dataset_for_technique(
    dataset_name: str, technique: str, extra_fields: tuple[str, ...] = ()
) -> list[str]:
    """DPO/GRPO 提交前的数据契约体检，返回阻断原因（空 = 可以往下走）。

    DPO 需要偏好对（prompt/chosen/rejected），GRPO 需要 prompt 字段；表单默认的
    指令数据集两者都用不了，以前要等模型下载完、加载数据时才报错。其它在线数据集名
    本地不做检查（无法离线确认字段）。
    """
    base_fields = _TECHNIQUE_FIELDS.get(technique)
    if base_fields is None:
        return []
    # extra_fields：所选奖励函数额外依赖的字段（如 accuracy → answer）。
    fields = tuple(dict.fromkeys(base_fields + extra_fields))
    name = _TECHNIQUE_NAMES[technique]
    if not looks_like_local_path(dataset_name):
        if dataset_name.strip() == _SFT_DEFAULT_DATASET:
            shown = "、".join(base_fields)  # 只说该技术的基础字段；奖励字段此时无关
            return [
                f"默认数据集 {_SFT_DEFAULT_DATASET} 是「指令 + 标准答案」格式，只能用于 SFT；"
                f"{name} 需要带 {shown} 字段的数据。换一个符合要求的数据集，"
                f"或把训练后技术改回 SFT。"
            ]
        # 其它在线数据集：缺字段只会让该奖励恒为 0，已在选择框里说明。
        return []
    shown = "、".join(fields)
    insp = inspect_dataset_file(Path(dataset_name))
    if insp.errors:
        return list(insp.errors)
    records, _ = _load_records(Path(dataset_name))
    missing = [i for i, rec in enumerate(records, 1) if not set(fields) <= set(rec)]
    if not missing:
        return []
    head = "、".join(str(i) for i in missing[:_MAX_MISSING_FIELD_RECORDS_SHOWN])
    more = f" 等 {len(missing)} 条" if len(missing) > _MAX_MISSING_FIELD_RECORDS_SHOWN else ""
    return [
        f"{name} 需要每条记录都有 {shown} 字段，第 {head} 条记录缺字段{more}。"
        f"这份文件按「{insp.fmt or '未知'}」格式读取；数据向导导出的是 SFT 用的指令数据。"
    ]
