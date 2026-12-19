"""训练页「下一步」面板里已合并的状态要写出合并来源(R247)。

合并产物自带全部权重,面板此前只说「已合并」——是哪个 adapter、哪个底座合出来的
看不出来;较早合并的目录没有来源记录,这时要如实说没有,而不是不提。
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

pytest.importorskip("streamlit")

ROOT = Path(__file__).resolve().parents[2]
PAGE_LAB = ROOT / "ui" / "views" / "00_Training_Lab.py"


def _page_with_a_merged_run(tmp_path: Path, *, with_note: bool, with_registry_note: bool = False):
    from streamlit.testing.v1 import AppTest

    import ui.config

    out = tmp_path / "outputs" / "run-x"
    out.mkdir(parents=True)
    (out / "adapter_config.json").write_text("{}", encoding="utf-8")
    (out / "adapter_model.safetensors").write_bytes(b"x")
    cfg = tmp_path / "outputs" / "configs" / "run-x.yaml"
    cfg.parent.mkdir(parents=True)
    cfg.write_text(
        "model:\n"
        "  name: Qwen/Qwen2.5-1.5B-Instruct\n"
        f"training:\n  output_dir: {out}\n"
        "data:\n  dataset_name: yahma/alpaca-cleaned\n"
        "logging:\n  use_mlflow: true\n",
        encoding="utf-8",
    )
    (tmp_path / "outputs" / ".run_meta.json").write_text(
        json.dumps(
            {
                "run-x": {
                    "technique": "sft",
                    "config_path": str(cfg),
                    "log_path": str(tmp_path / "outputs" / "logs" / "run-x.log"),
                    "pid": 123,
                    "start_time": 0.0,
                    "returncode": 0,
                }
            }
        ),
        encoding="utf-8",
    )
    merged = tmp_path / "outputs" / "merged" / "run-x"
    merged.mkdir(parents=True)
    (merged / "config.json").write_text("{}", encoding="utf-8")
    (merged / "model.safetensors").write_bytes(b"x")
    if with_note:
        (merged / "merge_source.json").write_text(
            json.dumps({"adapter_dir": str(out), "base_model": "Qwen/Qwen2.5-1.5B-Instruct"}),
            encoding="utf-8",
        )
    if with_registry_note:
        (merged / "registry_note.json").write_text(
            json.dumps({"name": "MyModel", "version": 7, "registered_at": "2026-12-19 18:00"}),
            encoding="utf-8",
        )
    page = AppTest.from_file(str(PAGE_LAB), default_timeout=30)
    old_root, ui.config.PROJECT_ROOT = ui.config.PROJECT_ROOT, tmp_path
    try:
        page.run()
    finally:
        ui.config.PROJECT_ROOT = old_root
    return page


def test_merged_state_names_the_adapter_and_base_it_came_from(tmp_path: Path) -> None:
    page = _page_with_a_merged_run(tmp_path, with_note=True)
    assert not page.exception, [e.message for e in page.exception]
    note = next(c.value for c in page.caption if "合并来源" in c.value)
    assert "run-x" in note and "Qwen/Qwen2.5-1.5B-Instruct" in note


def test_merged_state_without_a_note_says_so(tmp_path: Path) -> None:
    page = _page_with_a_merged_run(tmp_path, with_note=False)
    assert not page.exception, [e.message for e in page.exception]
    assert any("没有来源记录" in c.value for c in page.caption)
    assert not any("合并来源" in c.value for c in page.caption)


def test_a_registered_merged_model_says_which_version(tmp_path: Path) -> None:
    page = _page_with_a_merged_run(tmp_path, with_note=True, with_registry_note=True)
    assert not page.exception, [e.message for e in page.exception]
    note = next(c.value for c in page.caption if "登记过" in c.value)
    assert "MyModel" in note and "v7" in note
