"""训练实验室默认打开哪个页签。

放在单独的小模块里，是为了能直接测：Streamlit 的测试框架读不到页签控件本身。
"""

from collections.abc import Mapping

CONFIGURE_TAB = "⚙️ 配置"
ACTIVITY_TAB = "📋 训练动态"


def default_lab_tab(query_params: Mapping[str, str]) -> str:
    """带 `tab=activity` 进来开「训练动态」，其余情况照旧开「配置」。"""
    if query_params.get("tab") == "activity":
        return ACTIVITY_TAB
    return CONFIGURE_TAB
