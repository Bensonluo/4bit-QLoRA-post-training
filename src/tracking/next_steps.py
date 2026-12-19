"""训练完成后的「下一步」引导：从 run 配置定位产物与评测集，给出可执行动作。

行业惯例（LlamaBoard 的 Chat/Evaluate/Export 收尾、H2O 实验完成后的
chat/export）：训练结束不应该是死胡同。本模块做纯文件系统的事实收集——
adapter 在哪、向导是否备好了评测集、是否已配置自动注册——UI 据此渲染
下一步动作（评测命令 / 合并导出 / 注册 / 对比）。不加载任何模型。
"""

from __future__ import annotations

import re
from collections.abc import Mapping
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path

import yaml

from src.data.preflight import looks_like_local_path
from src.workbench.task_ids import short_task_id


@dataclass(frozen=True)
class RunArtifacts:
    """一次已完成训练的产物清单（全部来自文件系统事实，无猜测）。"""

    output_dir: Path | None
    has_adapter: bool
    dataset_name: str
    model_name: str
    eval_sets: dict[str, Path] = field(default_factory=dict)  # {"test": ..., "val": ...}
    registered_name: str | None = None  # config 里 register_model=True 时非空


def _has_adapter(out_dir: Path) -> bool:
    """HF/PEFT adapter 的标志文件：adapter_config.json 或 adapter_model.* 权重。"""
    return (out_dir / "adapter_config.json").exists() or any(out_dir.glob("adapter_model*"))


def summarize_run_artifacts(config_path: Path, project_root: Path) -> RunArtifacts:
    """读取 run 的 config YAML，定位训练产物。配置缺失/损坏时返回安全空值。"""
    try:
        cfg = yaml.safe_load(config_path.read_text(encoding="utf-8")) or {}
    except OSError:
        cfg = {}
    except yaml.YAMLError:
        cfg = {}
    if not isinstance(cfg, dict):
        cfg = {}

    training = cfg.get("training", {}) or {}
    data = cfg.get("data", {}) or {}
    logging_cfg = cfg.get("logging", {}) or {}

    out_raw = str(training.get("output_dir", "") or "")
    output_dir: Path | None = None
    if out_raw:
        p = Path(out_raw)
        output_dir = p if p.is_absolute() else (project_root / p)
        output_dir = output_dir.resolve()

    dataset_name = str(data.get("dataset_name", "") or "")

    eval_sets: dict[str, Path] = {}
    if looks_like_local_path(dataset_name):
        ds_path = Path(dataset_name)
        if not ds_path.is_absolute():
            ds_path = (project_root / ds_path).resolve()
        for split in ("test", "val"):
            sibling = ds_path.parent / f"{split}.json"
            if sibling.exists():
                eval_sets[split] = sibling

    registered_name: str | None = None
    if logging_cfg.get("register_model"):
        registered_name = str(logging_cfg.get("registry_model_name", "") or "") or None

    return RunArtifacts(
        output_dir=output_dir,
        has_adapter=bool(output_dir and output_dir.is_dir() and _has_adapter(output_dir)),
        dataset_name=dataset_name,
        model_name=str((cfg.get("model", {}) or {}).get("name", "") or ""),
        eval_sets=eval_sets,
        registered_name=registered_name,
    )


TECHNIQUE_LABELS = {
    "workbench_sft": "SFT 微调",
    "sft": "SFT",
    "domain": "领域微调",
    "dpo": "DPO",
    "grpo": "GRPO",
    "medical_eval": "领域评测",
    "entity_eval": "领域评测",
}


@dataclass(frozen=True)
class RunHeading:
    """A run as a person reads it: what was run, on which model and data.

    `title` is empty only for a record that says nothing; the page then shows
    the run id. `caption` is the line under the title without the start time.
    """

    title: str
    caption: str
    started: datetime | None = None


_DIGEST = re.compile(r"[0-9a-f]{16,64}")
_FOLDER_NOISE = {"snapshots", "blobs", "hub", "cache", "models", "home", "merged"}


def _model_short_name(model_name: str) -> str:
    """A hub cache path (`…/hub/Qwen/Qwen3-1___7B`) is shown as `org/name`; a
    hub id or a plain directory name is kept as it is."""
    if not looks_like_local_path(model_name):
        return model_name
    path = Path(model_name)
    if path.name:
        parts = path.parts
        if any(part.startswith("models--") for part in parts):
            folder = next(part for part in parts if part.startswith("models--"))
            return "/".join(folder.removeprefix("models--").split("--"))
        if len(parts) > 1 and parts[-2] not in _FOLDER_NOISE:
            return f"{parts[-2]}/{parts[-1]}"
    return path.name


def _dataset_short_name(dataset_name: str) -> str:
    """A local file split (`…/tickets/train.json`) is named by its dataset
    folder; a hub name (`org/dataset`) is kept whole. The workbench stores a
    split under `…/datasets/intake-<id>/splits/<digest>/train.jsonl`, where both
    ids are digests: the task id is the part a person can still match."""
    if not looks_like_local_path(dataset_name):
        return dataset_name
    path = Path(dataset_name)
    parts = path.parts
    if "splits" in parts:
        folder = parts[parts.index("splits") - 1] if parts.index("splits") else ""
        if folder.startswith("intake-"):
            # The intake page's task list ends each row with the start of the same
            # id: the two pages can be matched by eye.
            return f"目标与数据任务 {short_task_id(folder.removeprefix('intake-'))}"
        # A wizard-style folder name is readable; a digest folder is cut to 8.
        return folder if not _DIGEST.fullmatch(folder) else folder[:8]
    if path.stem in {"train", "val", "test", "valid", "validation"}:
        return path.parent.name
    return path.name


def describe_run(info: Mapping, project_root: Path) -> RunHeading:
    """Name a run from its record: technique label, base model, dataset, start.

    Reads the run's config for the model and dataset. A config that is missing
    or unreadable leaves those parts out rather than failing the row.
    """
    technique = str(info.get("technique", "") or "")
    label = TECHNIQUE_LABELS.get(technique, technique)
    parts = [label] if label else []
    if technique in ("medical_eval", "entity_eval"):
        model_path = str(info.get("model_path", "") or "")
        if model_path:
            parts.append(Path(model_path).name)
    else:
        config_path = str(info.get("config_path", "") or "")
        if config_path:
            artifacts = summarize_run_artifacts(Path(config_path), project_root)
            if artifacts.model_name:
                parts.append(_model_short_name(artifacts.model_name))
            if artifacts.dataset_name:
                parts.append(_dataset_short_name(artifacts.dataset_name))
    caption = f"技术：{label}" if label else ""
    started = None
    raw_start = info.get("start_time")
    if isinstance(raw_start, (int, float)) and not isinstance(raw_start, bool) and raw_start > 0:
        started = datetime.fromtimestamp(raw_start).astimezone()
    return RunHeading(title=" · ".join(parts), caption=caption, started=started)
