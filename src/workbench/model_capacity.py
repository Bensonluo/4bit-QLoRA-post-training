"""The context length a local model declares, checked before a run is launched.

The token preflight counts tokens of the real rows. It cannot know the model's
limit: a run whose every row is short still fails in the position embedding
when the training length exceeds it, because both data paths pad every sequence
to the requested length (`DataCollator` and the answer-only SFT protocol). The
limit therefore applies to the requested training length itself.

Only what the model's own `config.json` states is used. Nothing is downloaded,
no universal limit is assumed and a request is never shortened silently.
"""

from __future__ import annotations

import json
from pathlib import Path

# The configuration keys of causal language models that state the learned
# position count. Each is the count of positions, not a token budget of text.
CAPACITY_KEYS = ("max_position_embeddings", "n_positions")
EXCEEDED = "context_capacity_exceeded"
UNKNOWN = "context_capacity_unknown"

_MISSING = (
    "无法确定该模型的上下文长度：config.json 没有 max_position_embeddings 或 n_positions。"
    "预检只统计了 token，未核对模型上限；训练仍可能在位置编码处失败。"
    "请查阅模型说明确认上限，或选择声明了上下文长度的底座。"
)


def model_context_capacity(model_path: str | Path) -> dict:
    """The declared context length of a local model directory.

    Returns `{"capacity": int | None, "source": str | None, "note": str | None}`.
    The capacity is None when the configuration does not state one: models whose
    positions are not a learned count (for example those using ALiBi) or whose
    key is not one of the two known names.
    """
    path = Path(model_path).expanduser().resolve()
    raw = json.loads((path / "config.json").read_text(encoding="utf-8"))
    if not isinstance(raw, dict):
        raise ValueError("本地模型 config.json 必须是 JSON 对象。")
    for key in CAPACITY_KEYS:
        value = raw.get(key)
        if type(value) is int and value > 0:
            # RoPE scaling is architecture-dependent. The position count may
            # already include the extension, or the architecture may ignore
            # scaling entirely. A factor alone cannot establish a larger limit.
            return {"capacity": value, "source": f"config.json 的 {key}", "note": None}
    return {"capacity": None, "source": None, "note": _MISSING}


def capacity_issue(model_path: str | Path, max_length: int) -> dict | None:
    """The problem with training at `max_length` on this model, or None.

    A declared limit that the request exceeds is blocking. A model that
    declares no limit is reported as a warning: the token preflight is not a
    verified model limit.
    """
    facts = model_context_capacity(model_path)
    capacity = facts["capacity"]
    if capacity is None:
        return {"code": UNKNOWN, "severity": "warning", "message": facts["note"]}
    if max_length <= capacity:
        return None
    return {
        "code": EXCEEDED,
        "severity": "blocking",
        "message": (
            f"请求的训练长度 {max_length} 超过本地模型的上下文长度 {capacity}"
            f"（来源：{facts['source']}）。训练会把每条序列补齐到这个长度，"
            f"会在位置编码处失败。请把训练长度改为不超过 {capacity}，"
            "或选择上下文长度足够的底座后重新准备。"
        ),
    }


def require_within_capacity(model_path: str | Path, max_length: int) -> dict | None:
    """Raise for a request the model cannot serve; return the unknown-limit warning otherwise."""
    issue = capacity_issue(model_path, max_length)
    if issue is not None and issue["severity"] == "blocking":
        raise ValueError(issue["message"])
    return issue
