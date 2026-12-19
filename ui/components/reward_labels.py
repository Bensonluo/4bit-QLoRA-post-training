"""奖励函数给人看的名字（R305）。

选项值仍是奖励引擎里的内部名（配置里的 `reward_funcs` 存的是它），只把显示出来的
文字换成中文。括号里保留内部名，方便和配置预览对上。
"""

from __future__ import annotations

_REWARD_LABELS = {
    "format": "格式合规（format）",
    "accuracy": "答案匹配（accuracy）",
    "length": "长度适中（length）",
    "cosine": "与参考答案相近（cosine）",
    "llm_judge": "大模型打分（llm_judge）",
}


def reward_label(name: str) -> str:
    """奖励函数内部名 → 下拉框里显示的名字；没登记过的原样返回。"""
    return _REWARD_LABELS.get(name, name)
