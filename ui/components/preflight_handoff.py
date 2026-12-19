"""预检 → 训练表单继承（R185）：数据入口通过的预检结论带进训练表单。

用户在数据入口按某个最大长度确认过「答案不被截断」，训练台此前恒按 512 起步——
同一份数据换了长度，而页面上没有任何一句话提到这件事。本模块只读地取出当前
任务的预检结论；是否带入由调用页决定并在页面上说明。

停点判定复用 intake_service.next_action（preflight_passed）：数据一旦变更，
training_preflight 即被清除，这里就不会再给出结论。
"""

from __future__ import annotations

import logging
import sqlite3
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from src.workbench.intake_service import IntakeService

logger = logging.getLogger("qlora")

DEFAULT_MAX_LENGTH = 512
LENGTH_INPUT_KEY = "lab_max_length"
TOKEN_KEY = "preflight_handoff_token"

_LOAD_FAILURES = (OSError, sqlite3.Error, ValueError, KeyError, TypeError, AttributeError)


@dataclass(frozen=True)
class PreflightHandoff:
    """一次可带入训练表单的预检结论。token 标识「哪一份预检」，变化时长度换新值。"""

    dataset_path: str
    max_length: int
    model_name: str
    token: str


def resolve_preflight_handoff(
    session_id: str | None,
    store_root: str | Path,
    *,
    service_factory: Callable[..., Any] | None = None,
    **service_options: Any,
) -> PreflightHandoff | None:
    """读取当前任务的预检结论；没有通过的预检或存储读不到时返回 None。

    这是一次被动的预填，读不到不该拦住训练台：失败记入日志，页面照常渲染。
    """
    if not session_id:
        return None
    if service_factory is None:
        service_factory = IntakeService
    try:
        session = service_factory(store_root, **service_options).load(session_id)
        preflight = session.training_preflight or {}
        if preflight.get("status") != "passed":
            return None
        artifact = session.dataset
        max_length = preflight.get("max_length")
        if artifact is None or type(max_length) is not int or max_length <= 0:
            return None
        dataset_path = artifact.paths.get("train")
        if not dataset_path:
            return None
        model_name = (preflight.get("tokenizer") or {}).get("name_or_path")
        return PreflightHandoff(
            dataset_path=dataset_path,
            max_length=max_length,
            model_name=model_name if isinstance(model_name, str) else "",
            token=f"{session_id}|{artifact.version}|{max_length}",
        )
    except _LOAD_FAILURES as exc:
        logger.debug("preflight handoff unavailable for %s: %s", session_id, exc)
        return None


def apply_handoff_length(handoff: PreflightHandoff, state: dict, *, writable: bool) -> None:
    """让长度控件读到的默认值跟随预检；同一份预检下用户手改的值保留。"""
    if not writable:
        return
    if state.get(TOKEN_KEY) != handoff.token:
        state[TOKEN_KEY] = handoff.token
        state[LENGTH_INPUT_KEY] = handoff.max_length


def intake_form_inheritance(preflight: dict[str, Any] | None) -> tuple[int | None, str | None]:
    """Length and base-model directory the intake page's training form takes from a preflight.

    The length is what the preflight measured, wherever its tokenizer came from. The
    directory is prefilled only when the tokenizer was read from a directory that
    exists on this machine: a cached repository id proves the tokenizer loads, not
    that the weights do.
    """
    if not preflight or preflight.get("status") != "passed":
        return None, None
    max_length = preflight.get("max_length")
    length = max_length if type(max_length) is int and max_length > 0 else None
    name = (preflight.get("tokenizer") or {}).get("name_or_path")
    directory = None
    if isinstance(name, str) and name and Path(name).expanduser().is_dir():
        directory = str(Path(name).expanduser().resolve())
    return length, directory
