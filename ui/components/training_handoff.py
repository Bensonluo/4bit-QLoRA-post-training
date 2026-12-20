"""对话页「已补的训练数据」→ 训练表单的页内交接内容（R241）。

沿用 Data Wizard → Training Lab 的先例（session_state + switch_page）：发送端写一个
字典，接收端 pop 出来画横幅并说明数据集字段已经预填。这里只负责字典的形状，
页面不直接手拼，免得两边字段名对不上。
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

SOURCE_CHAT_CORRECTIONS = "chat_corrections"


def adapter_base(adapter_dir: Path | None) -> str:
    """adapter 目录里记的底座名;读不到时为空串(与合并导出用同一个读取器)。"""
    if not adapter_dir:
        return ""
    from src.inference.discovery import read_adapter_base

    return read_adapter_base(Path(adapter_dir))


def corrections_base(loaded_adapter: str | None, loaded_base: str | None) -> str:
    """被纠正的模型的底座:adapter 看它的配置;合并模型看来源记录;都读不到时为空串。

    合并模型的目录名不当底座——它不在训练表单的可选项里,带过去也选不中。
    """
    if loaded_adapter:
        return adapter_base(Path(loaded_adapter))
    if not loaded_base:
        return ""
    from src.inference.discovery import load_merge_source

    return (load_merge_source(Path(loaded_base)) or {}).get("base_model", "")


# 少于这么多行时,交接说明里另加一句提醒(数值是经验线,不是算出来的)
FEW_ROWS = 20

_FRESH_RUN_NOTE = "注意：训练页会从底座模型新训一个 LoRA，不是在当前这个模型上接着练；这些是旧的独立补充数据，未验证任务归属。"


def corrections_handoff_note(rows: int) -> str:
    """交接说明里关于「这是什么样的训练」的一句话。行数很少时另加一句。"""
    if rows < FEW_ROWS:
        return f"{_FRESH_RUN_NOTE} 行数很少（{rows} 行）：单靠它训练，效果通常有限。"
    return _FRESH_RUN_NOTE


def corrections_handoff(path: Path, rows: int, model: str, base_model: str = "") -> dict[str, Any]:
    """补充数据文件的交接内容：文件、行数、来源、被纠正的模型的底座（可能是空串）。"""
    return {
        "path": str(path),
        "rows": int(rows),
        "source": SOURCE_CHAT_CORRECTIONS,
        "model": model,
        "base_model": base_model,
    }
