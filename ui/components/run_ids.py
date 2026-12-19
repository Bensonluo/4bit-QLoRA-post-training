"""运行 ID 的短显示（R274）。

完整运行 ID 是 32–33 个字符的哈希，在卡片小字里会折行。任务总览页和训练实验室的
运行卡片都显示「够区分的短前缀」：至少若干个字符，且在给定的一组 ID 里不与其他 ID 撞。
"""

from __future__ import annotations

MIN_PREFIX = 8
TRAINING_MIN_PREFIX = 12  # 训练运行的 ID 带 `wb-` 前缀,8 个字符只剩 5 位有效哈希

# MLflow 的 RUNNING 只表示记录没有结束标记：进程被杀的旧运行也一直是这个状态（R283）。
# 首页和实验页都不查进程，所以统一叫「未结束」。KILLED 由实验页「标记为已中断」写入（R293）。
RUN_STATUS_ZH = {"FINISHED": "已完成", "RUNNING": "未结束", "FAILED": "失败", "KILLED": "已中断"}


def distinct_run_id_prefixes(ids: set[str], min_prefix: int = MIN_PREFIX) -> dict[str, str]:
    """每个 ID → 至少 min_prefix 个字符、且在给定集合里唯一的前缀。

    ID 本身比下限短时原样返回。
    """
    clean = {value.strip() for value in ids if isinstance(value, str) and value.strip()}
    return {
        identity: next(
            (
                identity[:size]
                for size in range(min_prefix, len(identity) + 1)
                if all(
                    other == identity or not other.startswith(identity[:size]) for other in clean
                )
            ),
            identity,
        )
        for identity in clean
    }
