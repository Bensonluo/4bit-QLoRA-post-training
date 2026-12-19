"""发现本机可对话的模型：outputs/ 下的 LoRA adapter 与已合并模型。

LlamaBoard 式 Chat 收尾（对齐 LLaMA-Factory WebUI chatter 的 checkpoint
选择器）：训练产物不该只躺在磁盘里。本模块只做文件系统事实收集——
纯标准库、不拉 torch——UI 据此填充「和哪个模型对话」下拉框：

- adapter：``adapter_config.json`` 所在目录，底座名从该配置的
  ``base_model_name_or_path`` 读出（含 run 根目录与 checkpoint-* 子目录）
- merged：``outputs/merged/<name>/`` 含 config.json + 权重文件、
  且无 adapter 标志的独立模型目录
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

_MAX_SCAN = 500  # rglob 上限，防病态目录拖垮页面渲染


@dataclass(frozen=True)
class ChatModelOption:
    """一个可加载对话的本地模型（全部来自文件系统事实，无猜测）。"""

    kind: str  # "adapter" | "merged"
    path: Path
    base_model: str | None  # adapter 的底座名；merged 为 None（自带全部权重）

    @property
    def label(self) -> str:
        icon = "🔧" if self.kind == "adapter" else "📦"
        base = f"（底座 {self.base_model}）" if self.base_model else ""
        return f"{icon} {self.path.name}{base}"


def _read_adapter_base(cfg_path: Path) -> str | None:
    """从 adapter_config.json 读底座名；损坏/缺失字段时返回 None（条目仍列出）。"""
    try:
        cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None
    if not isinstance(cfg, dict):
        return None
    base = cfg.get("base_model_name_or_path")
    return str(base) if base else None


def read_adapter_base(adapter_dir: Path) -> str:
    """公开版:adapter 目录里 adapter_config.json 记的底座名;读不到、损坏、没写时为空串。"""
    return _read_adapter_base(Path(adapter_dir) / "adapter_config.json") or ""


def load_merge_source(model_path: Path) -> dict[str, str] | None:
    """合并产物旁的来源记录 ``merge_source.json``(adapter_dir / base_model);没有或坏了时为 None。"""
    try:
        note = json.loads((Path(model_path) / "merge_source.json").read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    if not isinstance(note, dict):
        return None
    return {
        key: str(note[key])
        for key in ("adapter_dir", "base_model")
        if isinstance(note.get(key), str) and note[key]
    }


def looks_merged(d: Path) -> bool:
    """目录是否是一个自包含的已合并模型（config + 权重、无 adapter 标志）。

    Chat 页发现与 Training Lab 的「合并导出」幂等检测共用这一判定。
    """
    if not (d / "config.json").exists():
        return False
    has_weights = any(d.glob("*.safetensors")) or (d / "pytorch_model.bin").exists()
    return has_weights and not (d / "adapter_config.json").exists()


def has_more_chat_models(project_root: Path, limit: int = 100) -> bool:
    """本地的可对话模型是否比清单显示的 limit 个还多。

    与 discover_chat_models 同一套扫描上限;数到 limit+1 个就停,不为一句提示多扫。
    """
    outputs = project_root / "outputs"
    if not outputs.is_dir():
        return False
    count = 0
    for _ in outputs.rglob("adapter_config.json"):
        count += 1
        if count > limit:
            return True
        if count >= _MAX_SCAN:
            break
    for _ in discover_merged_models(project_root, limit=limit):
        count += 1
        if count > limit:
            return True
    return False


def _is_merged_dir(path: Path) -> bool:
    try:
        return path.is_dir() and looks_merged(path)
    except OSError:
        return False


def discover_merged_models(project_root: Path, limit: int = 30) -> list[ChatModelOption]:
    """合并产物,目录 mtime 新→旧,最多 limit 条。与 adapter 分开计数。

    两处会出合并产物:outputs/merged/<run>(「下一步」面板或 merge 脚本)和
    outputs/merged_<名字>(训练后自动登记)。后者放在 adapter 旁边,跟着 adapter 找。
    """
    outputs = project_root / "outputs"
    candidates: set[Path] = set()
    merged_root = outputs / "merged"
    if merged_root.is_dir():
        candidates.update(merged_root.iterdir())
    if outputs.is_dir():
        for n_scanned, cfg_path in enumerate(outputs.rglob("adapter_config.json")):
            if n_scanned >= _MAX_SCAN:  # 与对话清单同一个上限
                break
            try:
                candidates.update(cfg_path.parent.parent.glob("merged_*"))
            except OSError:
                continue
    found = [
        ChatModelOption(kind="merged", path=d.resolve(), base_model=None)
        for d in candidates
        if _is_merged_dir(d)
    ]
    found.sort(key=lambda o: o.path.stat().st_mtime, reverse=True)
    return found[:limit]


def discover_chat_models(project_root: Path, limit: int = 100) -> list[ChatModelOption]:
    """扫描 outputs/ 找可对话模型，按目录 mtime 新→旧排序，最多 limit 条。"""
    outputs = project_root / "outputs"
    options: list[ChatModelOption] = []
    if not outputs.is_dir():
        return options

    seen: set[Path] = set()
    n_scanned = 0
    for cfg_path in outputs.rglob("adapter_config.json"):
        n_scanned += 1
        if n_scanned > _MAX_SCAN:
            break
        adapter_dir = cfg_path.parent.resolve()
        if adapter_dir in seen:
            continue
        seen.add(adapter_dir)
        options.append(
            ChatModelOption(
                kind="adapter", path=adapter_dir, base_model=_read_adapter_base(cfg_path)
            )
        )

    for resolved in (o.path for o in discover_merged_models(project_root, limit=_MAX_SCAN)):
        if resolved not in seen:
            seen.add(resolved)
            options.append(ChatModelOption(kind="merged", path=resolved, base_model=None))

    def newest(option: ChatModelOption) -> float:
        return option.path.stat().st_mtime

    options.sort(key=newest, reverse=True)
    return _reserve_for_merged(options, limit, newest)


def _reserve_for_merged(
    options: list[ChatModelOption], limit: int, key: Any
) -> list[ChatModelOption]:
    """合并产物保底 limit//6 个名额(至少 1 个):否则只要 limit 个更新的 adapter 在,
    刚合并好的模型在清单里一个都看不到。其余名额仍按新旧排。"""
    floor = min(sum(o.kind == "merged" for o in options), max(1, limit // 6))
    top = options[:limit]
    missing = [o for o in options if o.kind == "merged"][:floor]
    missing = [o for o in missing if o not in top]
    kept = sorted(top + missing, key=key, reverse=True)
    return sorted(kept[: limit - len(missing)] + missing, key=key, reverse=True)
