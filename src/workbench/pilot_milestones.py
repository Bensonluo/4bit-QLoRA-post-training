"""Optional local record of pilot milestones: stage, help and exit only.

Off unless ``TUNESMITH_PILOT_MILESTONES`` asks for it. When on, the workbench
appends one small record each time a task reaches a workflow stage, and the
observer can mark a request for help or an exit. The stored and exported
fields are a fixed allowlist (``EXPORT_FIELDS``): a random pilot id, the pass
number, stage, event kind, elapsed seconds since the pilot began, the
assistance category and the workflow version. No goal, column name, file name,
row, model output or free text is accepted.

Records describe where a task stopped and what help it had. They say nothing
about whether a result was correct, and a stage reached is read from saved
task state, never from a click.

Writing can never disrupt task execution: a failed write is reported in the
result and the in-memory state is left as it was. Nothing is sent anywhere.
"""

from __future__ import annotations

import csv
import io
import json
import math
import os
import re
import secrets
import time
from collections.abc import Callable
from pathlib import Path

from src.workbench.intake_models import IntakeSession

FORMAT_VERSION = 1
STAGES = (
    "installation",
    "first_upload",
    "field_choice",
    "data_verification",
    "initial_decision",
    "comparison",
    "final_acceptance",
    "handoff",
)
EVENTS = ("reached", "help", "exit")
ASSISTANCE = ("independent", "assisted", "abandoned", "pending", "inapplicable")
# The only fields that leave the store. Task identity (``scope``) stays inside
# the local file's private section and is never exported.
EXPORT_FIELDS = (
    "pilot_id",
    "pass",
    "stage",
    "event",
    "elapsed_seconds",
    "assistance",
    "workflow_version",
)
MAX_EVENTS = 2000
MAX_SCOPES = 500
MAX_SCOPE_LENGTH = 80
WORKFLOW_VERSION = "0.1.0"
ENV_FLAG = "TUNESMITH_PILOT_MILESTONES"
FILE_NAME = "pilot_milestones.json"

_VERSION_PATTERN = re.compile(r"^[0-9]{1,4}\.[0-9]{1,4}\.[0-9]{1,4}(?:[-+][A-Za-z0-9.]{1,20})?$")
_PILOT_ID = re.compile(r"[0-9a-f]{16}")

# Stages the saved state of a data task already establishes. The later stages
# (decision, comparison, acceptance, handoff) are recorded by the actions that
# produce their verified results, not inferred from data preparation.
_SESSION_STAGES = {
    "awaiting_analysis": "first_upload",
    "needs_business_answers": "first_upload",
    "needs_capability": "first_upload",
    "needs_recipe": "field_choice",
    "needs_data_revision": "field_choice",
    "review_preview": "field_choice",
    "needs_labels": "data_verification",
    "awaiting_full_data": "data_verification",
    "awaiting_full_validation": "data_verification",
    "needs_full_data_revision": "data_verification",
    "review_full_data": "data_verification",
    "awaiting_dataset_split": "data_verification",
    "ready_for_training_preflight": "data_verification",
    "preflight_passed": "data_verification",
}


def recording_enabled() -> bool:
    """Recording is opt-in per environment; the default is off."""
    return os.environ.get(ENV_FLAG, "").strip().lower() in {"1", "true", "on", "yes"}


def stage_for_session(session: IntakeSession) -> str | None:
    """The data-preparation stage a task's saved state places it in, if any."""
    from src.workbench.intake_service import next_action

    return _SESSION_STAGES.get(next_action(session))


def summarize_milestone(outcome: dict) -> list[str]:
    """Plain-language result of one record call, shared by the CLI."""
    status = outcome.get("status")
    if status == "recorded":
        milestone = outcome["milestone"]
        return [
            f"已记录里程碑：{STAGES.index(milestone['stage']) + 1}. {milestone['stage']} · "
            f"{milestone['event']}（{milestone['assistance']}，第 {milestone['pass'] + 1} 遍，"
            f"开始后第 {milestone['elapsed_seconds']} 秒）。"
        ]
    if status == "duplicate":
        return ["这个里程碑已经记过，没有重复写入。"]
    if status == "disabled":
        return [f"试点记录未开启：设置 {ENV_FLAG}=1 后再试。"]
    if status == "read_only":
        return ["当前是只读模式，没有记录。"]
    if status == "full":
        return ["试点记录已达上限，没有写入；请先导出并新建记录。"]
    return [f"里程碑没有写入（{outcome.get('reason', '未知原因')}）；任务功能不受影响。"]


def _empty(token: Callable[[int], str], workflow_version: str) -> dict:
    return {
        "version": FORMAT_VERSION,
        "pilot_id": token(8),
        "workflow_version": workflow_version,
        "started_at": None,
        "events": [],
        # Private: which pass each task is on and how far it got.
        "scopes": {},
    }


def _valid(state: object) -> bool:
    if not isinstance(state, dict):
        return False
    version, pilot_id = state.get("workflow_version"), state.get("pilot_id")
    events, scopes, started = state.get("events"), state.get("scopes"), state.get("started_at")
    if (
        state.get("version") != FORMAT_VERSION
        or not isinstance(pilot_id, str)
        or not _PILOT_ID.fullmatch(pilot_id)
        or not isinstance(version, str)
        or not _VERSION_PATTERN.fullmatch(version)
        or not isinstance(events, list)
        or len(events) > MAX_EVENTS
        or not isinstance(scopes, dict)
        or len(scopes) > MAX_SCOPES
        or (started is None and events)
        or (
            started is not None
            and (type(started) not in (int, float) or not math.isfinite(started))
        )
    ):
        return False
    for event in events:
        if (
            not isinstance(event, dict)
            or set(event) != set(EXPORT_FIELDS)
            or event["pilot_id"] != pilot_id
            or event["workflow_version"] != version
            or event["stage"] not in STAGES
            or event["event"] not in EVENTS
            or event["assistance"] not in ASSISTANCE
            or type(event["pass"]) is not int
            or not 0 <= event["pass"] <= MAX_EVENTS
            or type(event["elapsed_seconds"]) is not int
            or event["elapsed_seconds"] < 0
        ):
            return False
    for scope, progress in scopes.items():
        if (
            not isinstance(scope, str)
            or not 0 < len(scope) <= MAX_SCOPE_LENGTH
            or not isinstance(progress, dict)
            or type(progress.get("pass")) is not int
            or not 0 <= progress["pass"] <= MAX_EVENTS
            or type(progress.get("stage")) is not int
            or not -1 <= progress["stage"] < len(STAGES)
            or type(progress.get("help")) is not bool
            or type(progress.get("exited", False)) is not bool
            or (progress.get("revision") is not None and type(progress["revision"]) is not int)
        ):
            return False
    return True


class PilotMilestones:
    """Append-only milestone store under one local JSON file."""

    def __init__(
        self,
        root: str | Path,
        *,
        enabled: bool | None = None,
        read_only: bool = False,
        workflow_version: str = WORKFLOW_VERSION,
        clock: Callable[[], float] = time.time,
        token: Callable[[int], str] | None = None,
    ) -> None:
        if not _VERSION_PATTERN.fullmatch(workflow_version):
            raise ValueError("workflow_version 必须是数字版本号，例如 0.1.0。")
        self.root = Path(root)
        self.path = self.root / FILE_NAME
        self.is_enabled = recording_enabled() if enabled is None else enabled
        self.read_only = read_only
        self.workflow_version = workflow_version
        self._clock = clock
        self._token = token or secrets.token_hex
        self.state: dict | None = None
        self.unreadable = False
        self.last_error: str | None = None
        # Reading never writes, so every mode loads what an earlier session left.
        self._load()

    def _load(self) -> None:
        """Read the existing file, or prepare an empty store. Never writes here."""
        self.unreadable = False
        if not self.path.exists():
            if self.state is None:
                self.state = _empty(self._token, self.workflow_version)
            return
        try:
            state = json.loads(self.path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            state = None
        if not _valid(state):
            # An unreadable file is evidence; it is reported and left untouched.
            self.state, self.unreadable = None, True
            return
        self.state = state

    def status(self) -> dict:
        state = (
            "read_only"
            if self.read_only
            else "unreadable"
            if self.unreadable
            else "recording"
            if self.is_enabled
            else "disabled"
        )
        events = self.state["events"] if self.state else []
        return {
            "state": state,
            "events": len(events),
            "pilot_id": self.state["pilot_id"] if self.state else None,
            "last_error": self.last_error,
        }

    def _write(self, state: dict) -> bool:
        self.root.mkdir(parents=True, exist_ok=True)
        temporary = self.path.with_name(f".{FILE_NAME}.{self._token(6)}.tmp")
        try:
            temporary.write_text(json.dumps(state, ensure_ascii=False, indent=2), encoding="utf-8")
            temporary.replace(self.path)
        finally:
            temporary.unlink(missing_ok=True)
        return True

    def record(
        self,
        scope: str,
        stage: str,
        event: str,
        *,
        assistance: str | None = None,
        revision: int | None = None,
        resume: bool = False,
    ) -> dict:
        """Append one milestone, or explain why nothing was written.

        ``scope`` is the task the milestone belongs to; it stays local and is
        never exported. A repeated call for the same pass is a ``duplicate``.
        """
        if stage not in STAGES:
            raise ValueError(f"未知的试点阶段：{stage}")
        if event not in EVENTS:
            raise ValueError(f"未知的试点事件：{event}")
        if assistance is not None and assistance not in ASSISTANCE:
            raise ValueError(f"未知的协助类别：{assistance}")
        if not self.is_enabled:
            return {"status": "disabled", "milestone": None}
        if self.read_only:
            return {"status": "read_only", "milestone": None}
        if not isinstance(scope, str) or not 0 < len(scope) <= MAX_SCOPE_LENGTH:
            return {"status": "failed", "milestone": None, "reason": "任务标识无效"}
        from src.tracking.runner import _metadata_lock

        try:
            self.root.mkdir(parents=True, exist_ok=True)
            with _metadata_lock(self.root / ".pilot.lock"):
                self._load()
                if self.unreadable or self.state is None:
                    return {"status": "failed", "milestone": None, "reason": "记录文件无法读取"}
                return self._record(scope, stage, event, assistance, revision, resume)
        except OSError as exc:
            self.last_error = f"写入失败：{exc.__class__.__name__}"
            return {"status": "failed", "milestone": None, "reason": self.last_error}

    def exited(self, scope: str) -> bool:
        return bool(self.state and self.state["scopes"].get(scope, {}).get("exited"))

    def _record(
        self,
        scope: str,
        stage: str,
        event: str,
        assistance: str | None,
        revision: int | None,
        resume: bool,
    ) -> dict:
        assert self.state is not None
        state = self.state
        events = state["events"]
        if len(events) >= MAX_EVENTS:
            return {"status": "full", "milestone": None}

        progress = dict(state["scopes"].get(scope) or {"pass": 0, "stage": -1, "help": False})
        if scope not in state["scopes"] and len(state["scopes"]) >= MAX_SCOPES:
            return {"status": "full", "milestone": None}
        index = STAGES.index(stage)
        now = self._clock()
        started = state["started_at"]
        if started is None:
            started = now
        elapsed = max(0, int(now - started))

        previous_revision = progress.get("revision")
        if progress.get("exited"):
            changed = (
                revision is not None
                and previous_revision is not None
                and revision > previous_revision
            )
            if event != "reached" or (revision is not None and not (resume or changed)):
                return {"status": "duplicate", "milestone": None}
            progress = {
                **progress,
                "pass": progress["pass"] + 1,
                "stage": -1,
                "help": False,
                "exited": False,
            }
        if event == "reached":
            if index == progress["stage"]:
                return {"status": "duplicate", "milestone": None}
            if index < progress["stage"]:
                if (
                    revision is not None
                    and previous_revision is not None
                    and revision <= previous_revision
                ):
                    return {"status": "duplicate", "milestone": None}
                # A deliberate revision took the task back to an earlier stage.
                progress = {**progress, "pass": progress["pass"] + 1, "help": False}
            progress = {**progress, "stage": index, "revision": revision}
            category = "assisted" if progress["help"] else "independent"
        elif event == "help":
            if progress["help"]:
                return {"status": "duplicate", "milestone": None}
            # Only the first request for help in a pass is a milestone.
            progress = {**progress, "help": True, "stage": max(progress["stage"], 0)}
            category = "assisted"
        else:
            # The exit belongs to the current pass. A subsequent actual return starts another.
            progress = {**progress, "exited": True, "revision": revision}
            category = "abandoned"

        milestone = {
            "pilot_id": state["pilot_id"],
            "pass": progress["pass"],
            "stage": stage,
            "event": event,
            "elapsed_seconds": elapsed,
            "assistance": assistance or category,
            "workflow_version": state["workflow_version"],
        }
        updated = {
            **state,
            "started_at": started,
            "events": [*events, milestone],
            "scopes": {**state["scopes"], scope: progress},
        }
        try:
            self._write(updated)
        except OSError as exc:
            # The task continues; only this record is lost and that is reported.
            self.last_error = f"写入失败：{exc.__class__.__name__}"
            return {"status": "failed", "milestone": None, "reason": self.last_error}
        self.last_error = None
        self.state = updated
        return {"status": "recorded", "milestone": milestone}

    def export_rows(self) -> list[dict]:
        """The allowlisted fields of every milestone, in recorded order."""
        events = self.state["events"] if self.state else []
        return [{field: event[field] for field in EXPORT_FIELDS} for event in events]

    def export_csv(self) -> str:
        """Milestone rows as CSV text (UTF-8 with BOM) for a manual export."""
        buffer = io.StringIO()
        writer = csv.DictWriter(
            buffer, fieldnames=EXPORT_FIELDS, lineterminator="\n", extrasaction="raise"
        )
        writer.writeheader()
        writer.writerows(self.export_rows())
        return "\ufeff" + buffer.getvalue()
