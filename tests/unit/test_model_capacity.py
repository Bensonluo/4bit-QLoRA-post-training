"""A4 · A known model length conflict is caught before a worker starts."""

import json
from pathlib import Path

import pytest

from src.workbench.model_capacity import (
    EXCEEDED,
    UNKNOWN,
    capacity_issue,
    model_context_capacity,
    require_within_capacity,
)


def model(tmp_path: Path, name: str, **config) -> Path:
    path = tmp_path / name
    path.mkdir()
    (path / "config.json").write_text(json.dumps(config), encoding="utf-8")
    return path


def test_exceeded_request_is_blocking_and_names_limit_source_and_repair(tmp_path):
    path = model(tmp_path, "gpt2", n_positions=64)
    issue = capacity_issue(path, 256)
    assert issue["code"] == EXCEEDED and issue["severity"] == "blocking"
    assert "训练长度 256" in issue["message"] and "上下文长度 64" in issue["message"]
    assert "n_positions" in issue["message"] and "不超过 64" in issue["message"]
    with pytest.raises(ValueError, match="上下文长度 64"):
        require_within_capacity(path, 256)


@pytest.mark.parametrize("key", ["max_position_embeddings", "n_positions"])
def test_request_at_or_below_the_declared_limit_passes(tmp_path, key):
    path = model(tmp_path, "m", **{key: 64})
    assert capacity_issue(path, 64) is None
    assert capacity_issue(path, 32) is None
    assert require_within_capacity(path, 64) is None


def test_declared_positions_are_not_multiplied_by_rope_scaling(tmp_path):
    path = model(
        tmp_path,
        "yarn",
        max_position_embeddings=4096,
        rope_scaling={"type": "yarn", "factor": 4.0},
    )
    facts = model_context_capacity(path)
    assert facts["capacity"] == 4096
    assert "max_position_embeddings" in facts["source"]
    assert capacity_issue(path, 8192)["code"] == EXCEEDED
    # A scheme without a stated factor leaves the learned count as declared.
    path = model(tmp_path, "ntk", max_position_embeddings=4096, rope_scaling={"type": "ntk"})
    assert model_context_capacity(path)["capacity"] == 4096


def test_missing_metadata_is_identified_as_unverified_not_blocked(tmp_path):
    path = model(tmp_path, "alibi", hidden_size=8)
    facts = model_context_capacity(path)
    assert facts["capacity"] is None and facts["source"] is None
    issue = capacity_issue(path, 256)
    assert issue["code"] == UNKNOWN and issue["severity"] == "warning"
    assert "无法确定" in issue["message"] and "未核对模型上限" in issue["message"]
    assert require_within_capacity(path, 256) == issue


def test_zero_or_malformed_declared_length_is_not_a_limit(tmp_path):
    path = model(tmp_path, "odd", n_positions=0, max_position_embeddings=True)
    assert model_context_capacity(path)["capacity"] is None


def test_non_object_config_is_refused(tmp_path):
    path = tmp_path / "bad"
    path.mkdir()
    (path / "config.json").write_text("[1]", encoding="utf-8")
    with pytest.raises(ValueError, match="JSON 对象"):
        model_context_capacity(path)
