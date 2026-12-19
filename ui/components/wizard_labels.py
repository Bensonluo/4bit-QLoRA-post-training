"""数据向导里给人看的名字（R298）。

下拉框的选项值仍是模板的内部名（会话状态里存的也是它，改值会让进行中的会话失效），
只把显示出来的文字换成中文。
"""

from __future__ import annotations

_TEMPLATE_LABELS = {
    "entity_matching": "实体匹配（通用，默认）",
    "medical_entity": "医疗实体（药品名案例）",
    "master_data": "主数据（机构与产品案例）",
}


def template_label(name: str) -> str:
    """模板内部名 → 下拉框里显示的名字；没登记过的原样返回。"""
    return _TEMPLATE_LABELS.get(name, name)
