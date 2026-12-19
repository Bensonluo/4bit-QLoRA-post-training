"""模型试用页的起步问题:从模型训练用的数据里取真实输入当示例。

纯文件系统、不加载模型:产物目录 → 运行记录 → 训练配置里的数据集 → 前几条
记录的用户侧文本。任何一环拿不到都返回空,页面照旧不出提示。
"""

from __future__ import annotations

import json
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path

import yaml

from src.data.preflight import looks_like_local_path
from src.data.sft_protocol import LEGACY_PROTOCOL, SFT_PROTOCOLS
from src.tracking.next_steps import RunArtifacts, summarize_run_artifacts

MAX_SUGGESTIONS = 3
_MAX_CHARS = 120
_SCAN_LINES = 40
_MAX_BYTES = 20 * 1024 * 1024


@dataclass(frozen=True)
class Suggestion:
    """一条起步问题:`text` 是原样发送的完整输入,`label` 是按钮上显示的短标签。"""

    text: str
    label: str
    instruction: str = ""
    input: str = ""


def _prompt_of(record: object) -> str:
    """一条训练记录里「用户会输入的那段」;认不出返回空串。"""
    if not isinstance(record, Mapping):
        return ""
    messages = record.get("messages")
    if isinstance(messages, list):
        for turn in messages:
            if isinstance(turn, Mapping) and turn.get("role") == "user":
                content = turn.get("content")
                return content.strip() if isinstance(content, str) else ""
        return ""
    instruction = record.get("instruction")
    if not isinstance(instruction, str) or not instruction.strip():
        return ""
    extra = record.get("input")
    if isinstance(extra, str) and extra.strip():
        # 与训练侧 native 协议的用户消息拼法一致(instruction + 空行 + input)
        return f"{instruction.strip()}\n\n{extra.strip()}"
    return instruction.strip()


_LABEL_CHARS = 60


def _shorten(text: str, chars: int = _LABEL_CHARS) -> str:
    """按钮标签:折成一行;超过 chars 时在前半段内的最后一个句读处收尾并加省略号。"""
    flat = " ".join(text.split())
    if len(flat) <= chars:
        return flat
    cut = flat[:chars]
    boundary = max(
        cut.rfind("。"), cut.rfind("；"), cut.rfind(";"), cut.rfind(" "), cut.rfind("\n")
    )
    return f"{flat[: boundary + 1].rstrip()}…" if boundary >= chars // 3 else f"{cut.rstrip()}…"


def _labels_for(texts: list[str], shared_instruction: str) -> list[str]:
    """每条输入的按钮标签。

    多条共用同一条长指令时,只看各自不同的输入段:输入段首行互不相同就用首行
    (如「signal: amber」),否则用缩短后的输入段。没有共用指令时用缩短后的全文。
    """
    tails = [
        text.removeprefix(shared_instruction).strip() if shared_instruction else text
        for text in texts
    ]
    if shared_instruction:
        first_lines = [tail.splitlines()[0].strip() if tail.strip() else "" for tail in tails]
        if len(set(first_lines)) == len(first_lines) and all(first_lines):
            return first_lines
    return [_shorten(tail) for tail in tails]


def _leading_records(path: Path) -> list[object]:
    """数据文件的前几条记录。JSONL 只读开头若干行;过大或不合法时返回空。"""
    try:
        if not path.is_file() or path.stat().st_size > _MAX_BYTES:
            return []
        if path.suffix == ".jsonl":
            records: list[object] = []
            with open(path, encoding="utf-8") as handle:
                for lineno, line in enumerate(handle, 1):
                    if lineno > _SCAN_LINES or len(records) >= _SCAN_LINES:
                        break
                    if not line.strip():
                        continue
                    try:
                        records.append(json.loads(line))
                    except json.JSONDecodeError:
                        continue
            return records
        if path.suffix == ".json":
            with open(path, encoding="utf-8") as handle:
                data = json.load(handle)
            return data if isinstance(data, list) else []
    except (OSError, UnicodeError, json.JSONDecodeError):
        return []
    return []


def _run_meta(project_root: Path) -> Mapping:
    try:
        meta = json.loads((project_root / "outputs" / ".run_meta.json").read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return {}
    return meta if isinstance(meta, Mapping) else {}


def _matching_run(model_path: Path, project_root: Path) -> tuple[RunArtifacts | None, str]:
    """找到产出这个模型的训练运行,返回 (产物清单, run_id);找不到返回 (None, "")。"""
    meta_path = project_root / "outputs" / ".run_meta.json"
    try:
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None, ""
    if not isinstance(meta, Mapping):
        return None, ""
    source_adapter = _source_adapter(model_path)
    for run_id, info in meta.items():
        if not isinstance(info, Mapping) or not info.get("config_path"):
            continue
        arts = summarize_run_artifacts(Path(str(info["config_path"])), project_root)
        out_dir = arts.output_dir
        merged = (project_root / "outputs" / "merged" / str(run_id)).resolve()
        belongs = out_dir is not None and (model_path == out_dir or out_dir in model_path.parents)
        from_note = source_adapter is not None and (
            source_adapter == out_dir or out_dir in source_adapter.parents
        )
        if belongs or model_path == merged or from_note:
            return arts, str(run_id)
    return None, ""


def _source_adapter(model_path: Path) -> Path | None:
    """合并产物旁的来源记录(merge_source.json)指向的 adapter 目录;没有或不成话时为 None。"""
    try:
        note = json.loads((model_path / "merge_source.json").read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None
    if not isinstance(note, Mapping) or not isinstance(note.get("adapter_dir"), str):
        return None
    return Path(note["adapter_dir"]).resolve()


def _dataset_for(model_path: Path, project_root: Path) -> tuple[Path | None, str]:
    """这个模型的训练数据集文件;没有本地数据集时返回 (None, "")。"""
    arts, _ = _matching_run(model_path, project_root)
    if arts is None or not arts.dataset_name or not looks_like_local_path(arts.dataset_name):
        return None, ""
    dataset = Path(arts.dataset_name)
    if not dataset.is_absolute():
        dataset = project_root / dataset
    return dataset.resolve(), dataset.name


def training_protocol_for(model_path: Path, project_root: Path) -> str | None:
    """这个模型训练时的输入格式协议;不是本机训练产物(如自定义底座)时返回 None。

    配置没写时按 `DataConfig` 的默认值(Alpaca 完整提示)算。
    """
    arts, run_id = _matching_run(model_path.resolve(), project_root)
    if arts is None:
        return None
    _config_path = str(_run_meta(project_root).get(run_id, {}).get("config_path", ""))
    try:
        cfg = yaml.safe_load(Path(_config_path).read_text(encoding="utf-8")) or {}
    except (OSError, yaml.YAMLError):
        return LEGACY_PROTOCOL
    data = cfg.get("data", {}) if isinstance(cfg, dict) else {}
    protocol = data.get("sft_protocol") if isinstance(data, dict) else None
    if isinstance(protocol, str) and protocol in SFT_PROTOCOLS:
        return protocol
    return LEGACY_PROTOCOL


def suggest_prompts(
    model_path: Path, project_root: Path, limit: int = MAX_SUGGESTIONS
) -> tuple[list[Suggestion], str]:
    """这个模型训练时见过的前几条输入(去重、保持数据顺序、最多 limit 条)。

    返回 (问题列表, 数据集文件名)。列表为空时页面不出提示。
    """
    dataset, source = _dataset_for(model_path.resolve(), project_root)
    if dataset is None:
        return [], ""
    texts: list[str] = []
    instructions: list[str] = []
    for record in _leading_records(dataset):
        text = _prompt_of(record)
        if text and text not in texts:
            texts.append(text)
        if isinstance(record, Mapping) and isinstance(record.get("instruction"), str):
            instructions.append(record["instruction"].strip())
        if len(texts) >= limit:
            break
    if not texts:
        return [], ""
    shared = instructions[0] if len(instructions) == len(texts) > 1 else ""
    if len(set(instructions)) != 1:
        shared = ""
    suggestions: list[Suggestion] = []
    rows = [r for r in _leading_records(dataset) if isinstance(r, Mapping)][: len(texts)]
    for text, label in zip(texts, _labels_for(texts, shared), strict=True):
        suggestion = Suggestion(
            text=text,
            label=label,
            instruction=str(rows[len(suggestions)].get("instruction") or "") if rows else "",
            input=str(rows[len(suggestions)].get("input") or "") if rows else "",
        )
        if suggestion.label and suggestion.label not in {s.label for s in suggestions}:
            suggestions.append(suggestion)
    return suggestions, source


def _answer_of(record: object) -> str:
    """一条训练记录的标准答案,压成一行;没有返回空串。"""
    if not isinstance(record, Mapping) or not isinstance(record.get("output"), str):
        return ""
    return " ".join(record["output"].split())


def _shared_instruction(records: list[object]) -> str:
    """训练记录里每条都相同、且各自带小输入的那段任务说明;不是这种情况返回空串。"""
    pairs = [
        (r.get("instruction"), r.get("input"))
        for r in records
        if isinstance(r, Mapping) and isinstance(r.get("instruction"), str)
    ]
    if not pairs:
        return ""
    instructions = {str(i).strip() for i, _ in pairs if i and str(i).strip()}
    if len(instructions) != 1 or len(pairs) != len(records):
        return ""
    shared = next(iter(instructions))
    # 说明相同但没有小输入:说明本身就是题目,不算「共用说明」
    if not any(isinstance(x, str) and x.strip() for _, x in pairs):
        return ""
    return shared


def expected_rows(
    model_path: Path, project_root: Path, limit: int = 5
) -> tuple[list[str], str, str]:
    """批量试用的预填内容:训练数据里带答案的前几条,每行「输入 | 期望答案」。

    每条都是「同一段任务说明 + 不同的小输入」时,说明单独返回(第三项),每行只放小输入。
    输入里带竖线(半角或全角)的记录会被竖线拆坏,跳过。
    返回 (行列表, 数据集文件名, 共用任务说明)。
    """
    dataset, source = _dataset_for(model_path.resolve(), project_root)
    if dataset is None:
        return [], "", ""
    records = _leading_records(dataset)
    shared = _shared_instruction(records)
    lines: list[str] = []
    for record in records:
        text = _prompt_of(record)
        _answer = _answer_of(record)
        if not text or not _answer or "|" in text or "｜" in text:
            continue
        ask = str(record["input"]) if shared and isinstance(record, Mapping) else text
        line = f"{' '.join(str(ask).split())} | {_answer}"
        if line not in lines:
            lines.append(line)
        if len(lines) >= max(limit, 0):
            break
    return (lines, source, shared) if lines else ([], "", "")
