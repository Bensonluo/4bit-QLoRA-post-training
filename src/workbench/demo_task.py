"""内置演示任务:真实试用者的冷启动入口(单一来源)。

演示数据是虚构的售后工单,与 docs/validation/user-trial-log.md 的试点任务
同一份文件。入口只代替「找文件 + 填表」这一步;任务创建后的每一道关卡
(基础分析、预览核对、对比核验、盲标核验……)都与真实任务完全相同——没有
预设结论,也不跳过任何门禁。配套的演示全量文件只对「来源就是演示样例」的
任务开放(按文件内容摘要比对,同名不同内容不算),不会混进任何真实任务。
"""

from __future__ import annotations

import csv
import hashlib
import io
from pathlib import Path
from typing import TypedDict

DEMO_GOAL = "根据客户首次咨询判断售后问题类型"
DEMO_DESCRIPTION = (
    "演示数据（虚构）：一行一张售后工单，客户描述来自客户首次咨询，"
    "类别是人工审核的问题类型，处理结果是事后信息；"
    "首次咨询时间/受理时间/结案时间是虚构的业务时间，用于体验按时间分区切分。"
)
DEMO_SAMPLE_NAME = "aftercare_tickets_sample.csv"
DEMO_FULL_NAME = "aftercare_tickets_full.csv"

DEMO_SAMPLE_ENTRY_LABEL = "第一次使用？用内置演示任务开始"
DEMO_SAMPLE_BUTTON = "创建演示任务（售后工单分类）"
DEMO_FULL_BUTTON = "使用配套演示全量数据（虚构，10 条）"

_EXAMPLES_DIR = Path("data") / "custom" / "examples"
_SAMPLE_FIELDS = {
    None: (("客户描述",), "类别"),
    "extraction": (("客户描述",), "工单号"),
    "generation": (("客户问题",), "标准答复"),
}


def parse_demo_sample(raw: bytes, variant: str | None = None) -> list[dict[str, str]]:
    """Validate sample CSV for every creation entrypoint without changing its bytes."""
    if variant not in _SAMPLE_FIELDS:
        raise ValueError("未知演示样例类型。")
    inputs, target = _SAMPLE_FIELDS[variant]
    try:
        reader = csv.reader(io.StringIO(raw.decode("utf-8-sig"), newline=""), strict=True)
        headers = next(reader, [])
        if (
            not headers
            or any(not header.strip() for header in headers)
            or len({header.strip() for header in headers}) != len(headers)
            or target not in headers
            or any(key not in headers for key in inputs)
        ):
            raise ValueError("示例字段缺失、空白或重复。")
        rows = []
        for values in reader:
            if not values:
                continue
            if len(values) != len(headers):
                raise ValueError("示例 CSV 记录的列数与表头不一致。")
            row = dict(zip(headers, values, strict=True))
            if any(not row[key].strip() for key in (*inputs, target)):
                raise ValueError("示例输入或期望答案为空。")
            rows.append(row)
        if not rows:
            raise ValueError("示例 CSV 没有数据记录。")
        return rows
    except (UnicodeError, csv.Error) as exc:
        raise ValueError("示例 CSV 编码或格式无效。") from exc


def _demo_bytes(project_root: Path, name: str) -> bytes | None:
    """读内置演示文件;不在场时返回 None(如实降级,不编造演示数据)。"""
    try:
        return (project_root / _EXAMPLES_DIR / name).read_bytes()
    except OSError:
        return None


def demo_sample(project_root: Path) -> tuple[str, bytes] | None:
    """演示样例的(文件名, 内容);文件不在场时返回 None,页面据此隐藏入口。"""
    data = _demo_bytes(project_root, DEMO_SAMPLE_NAME)
    return None if data is None else (DEMO_SAMPLE_NAME, data)


def demo_full(project_root: Path) -> tuple[str, bytes] | None:
    """演示全量文件的(文件名, 内容);文件不在场时返回 None。"""
    data = _demo_bytes(project_root, DEMO_FULL_NAME)
    return None if data is None else (DEMO_FULL_NAME, data)


def is_demo_session(source_digest: str, project_root: Path) -> bool:
    """任务来源是否就是演示样例(按内容摘要比对,同名不同内容不算)。"""
    sample = demo_sample(project_root)
    return sample is not None and source_digest == hashlib.sha256(sample[1]).hexdigest()


def is_builtin_example(source_digest: str, project_root: Path) -> bool:
    """Whether a source is one of the built-in examples, by content digest only.

    Their column meanings are product facts, so a keyless analysis of them does not
    need the operator's input confirmation. A file that only shares a demo file name
    is not a built-in example.
    """
    if is_demo_session(source_digest, project_root):
        return True
    for spec in DEMO_VARIANTS.values():
        data = _demo_bytes(project_root, spec["sample"])
        if data is not None and source_digest == hashlib.sha256(data).hexdigest():
            return True
    return False


# 泛化演示:三大任务原型各有内置演示数据,新用户零寻找成本体验不同形态。
DEMO_VARIANTS = {
    "generation": {
        "goal": "根据客户问题生成标准答复",
        "description": "演示数据（虚构）：不同售后咨询对应完整客服答复，用于体验开放生成；答复为虚构示范口径，不是实际服务承诺。",
        "sample": "generation_qa_sample.csv",
        "button": "创建演示任务（客服答复生成·开放生成）",
    },
    "extraction": {
        "goal": "从客户留言中提取工单编号",
        "description": "演示数据（虚构）：留言内已包含工单号，模型只输出原文中的编号，用于体验信息抽取。",
        "sample": "extraction_id_sample.csv",
        "button": "创建演示任务（工单编号对应·抽取）",
    },
}


def demo_variant_sample(project_root: Path, variant: str) -> tuple[str, bytes, dict] | None:
    """指定原型演示的(文件名, 内容, 元信息);文件不在场返回 None。"""
    spec = DEMO_VARIANTS.get(variant)
    if spec is None:
        return None
    data = _demo_bytes(project_root, spec["sample"])
    if data is None:
        return None
    return (spec["sample"], data, spec)


def demo_variant_full(project_root: Path, variant: str) -> tuple[str, bytes] | None:
    """指定原型演示的全量配套文件;不在场返回 None。"""
    spec = DEMO_VARIANTS.get(variant)
    if spec is None:
        return None
    full_name = spec["sample"].replace("_sample", "_full")
    data = _demo_bytes(project_root, full_name)
    if data is None:
        return None
    return (full_name, data)


def variant_of_sample_source(source_digest: str, project_root: Path) -> str | None:
    """来源若为某原型演示样例,返回该原型 key;否则 None(内容摘要比对)。"""
    for variant, spec in DEMO_VARIANTS.items():
        sample = _demo_bytes(project_root, spec["sample"])
        if sample is not None and source_digest == hashlib.sha256(sample).hexdigest():
            return variant
    return None


class DemoBaselineFields(TypedDict):
    """Column mapping the keyless basic-analysis form is prefilled with for a demo task."""

    target: str
    inputs: list[str]
    groups: list[str]
    excluded: list[str]


# The demo samples ship with the product, so their column meanings are known facts
# rather than guesses (DEMO_DESCRIPTION and the variant descriptions state them to
# the user): 编号 is a row number, 处理结果 is a post-hoc outcome, and the three time
# columns are partition machinery — a timestamp is not a feature for this task, and
# the label-end time as an input would leak the future the partition exists to keep
# out. This is the mapping the CLI prints as the keyless follow-up command after
# `create --demo`.
_DEMO_BASELINE_GROUP = "编号"
_DEMO_BASELINE_EXCLUDED: dict[str | None, tuple[str, ...]] = {
    None: ("首次咨询时间", "受理时间", "处理结果", "结案时间")
}


def demo_baseline_fields(
    source_digest: str, columns: list[str] | tuple[str, ...], project_root: Path
) -> DemoBaselineFields | None:
    """Prefill for the keyless basic-analysis form; None unless the source is a demo sample.

    Like `is_demo_session`, the match is by content digest: a file that merely shares
    the demo file name is not a demo. Only columns present in the data are returned,
    and nothing is returned when the answer column or every input column is missing.
    """
    present = set(columns)
    for variant, (inputs, target) in _SAMPLE_FIELDS.items():
        name = DEMO_SAMPLE_NAME if variant is None else DEMO_VARIANTS[variant]["sample"]
        data = _demo_bytes(project_root, name)
        if data is None or target not in present:
            continue
        if source_digest != hashlib.sha256(data).hexdigest():
            continue
        if not any(column in present for column in inputs):
            return None
        fields: DemoBaselineFields = {
            "target": target,
            "inputs": [column for column in inputs if column in present],
            "groups": [_DEMO_BASELINE_GROUP] if _DEMO_BASELINE_GROUP in present else [],
            "excluded": [
                column for column in _DEMO_BASELINE_EXCLUDED.get(variant, ()) if column in present
            ],
        }
        return fields
    return None


def demo_create_payload(
    project_root: Path, variant: str | None = None
) -> tuple[str, bytes, str, str] | None:
    """CLI create --demo 的数据源:默认分类演示,可指定原型变体。

    返回 (goal, 样例内容, 文件名, 描述);文件不在场返回 None。
    """
    if variant is None:
        sample = demo_sample(project_root)
        if sample is None:
            return None
        parse_demo_sample(sample[1])
        return (DEMO_GOAL, sample[1], sample[0], DEMO_DESCRIPTION)
    spec = DEMO_VARIANTS.get(variant)
    if spec is None:
        return None
    data = _demo_bytes(project_root, spec["sample"])
    if data is None:
        return None
    parse_demo_sample(data, variant)
    return (spec["goal"], data, spec["sample"], spec["description"])
