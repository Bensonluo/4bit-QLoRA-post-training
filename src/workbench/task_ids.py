"""How a data-intake task is named where a person sees it."""

from __future__ import annotations

# A task id is shown by this many characters everywhere it is listed — the intake
# sidebar, the task heading, the workspace recent list, the training run title —
# so the same task can be matched across pages by eye.
SHORT_TASK_ID = 6


def short_task_id(session_id: str) -> str:
    return session_id[:SHORT_TASK_ID]
