"""Shared UI/CLI service for sample analysis and business-confirmed previews."""

from __future__ import annotations

import hashlib
import json
import random
import re
import sqlite3
import zlib
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Literal
from uuid import uuid4

from src.agent.intake import ChatClient, analyze_intake
from src.workbench.answer_sheet import missing_answer_rows
from src.workbench.full_data import full_data_is_current, validate_full_source
from src.workbench.input_confirmation import (
    KEYLESS_MODEL,
    confirmation_binding,
    require_input_confirmation,
)
from src.workbench.intake_models import (
    BusinessExample,
    Finding,
    FullDataValidation,
    InputConfirmation,
    IntakeAnalysis,
    IntakeSession,
    PreviewRow,
)
from src.workbench.materialize import dataset_is_current, materialize_dataset
from src.workbench.readonly import open_database, require_writable
from src.workbench.recipes import check_examples, preview_recipe, validate_analysis
from src.workbench.sources import content_digest, profile_source, read_source, source_view_digest
from src.workbench.temporal_split import parse_timestamp, temporal_row_times


def _label_source_view_digest(report: FullDataValidation) -> str:
    """Bind label checks to the actual parsed rows and rendered supervision.

    A raw-file digest alone cannot distinguish two worksheets or parsing choices
    for the same bytes. The version prefix prevents legacy raw-only checks from
    silently authorizing a potentially different source view.
    """
    return "view-v2:" + content_digest(
        {
            "source_digest": report.source.digest,
            "columns": report.source.columns,
            "rows": [row.model_dump(mode="json") for row in report.source.rows],
            "preview": report.preview.model_dump(mode="json") if report.preview else None,
        }
    )


def _label_binding(session: IntakeSession, report: FullDataValidation) -> str:
    source = _label_source_view_digest(report)
    if session.agent_model == KEYLESS_MODEL and session.input_confirmation is not None:
        return "input-confirmed:" + content_digest(
            {"source": source, "confirmation": session.input_confirmation.model_dump(mode="json")}
        )
    return source


def _contrast_binding(session: IntakeSession) -> str | None:
    """Bind contrast checks to the actual parsed source and displayed preview.

    Raw workbook bytes alone cannot identify a worksheet or another parsed
    view. Legacy bindings are deliberately not treated as current evidence.
    """
    if session.preview is None or session.analysis is None or session.analysis.recipe is None:
        return None
    payload = {
        "source_view": source_view_digest(session.source),
        "recipe": session.analysis.recipe.model_dump(mode="json"),
        "preview": session.preview.model_dump(mode="json"),
    }
    if session.agent_model == KEYLESS_MODEL and session.input_confirmation is not None:
        payload["input_confirmation"] = session.input_confirmation.model_dump(mode="json")
    return "view-v2:" + content_digest(payload)


def _contrast_question_pool(labelled: list[PreviewRow]) -> int:
    """How many pairing questions (pairs of rows with different answers) a sample holds."""
    counts = Counter(row.target for row in labelled)
    rows = len(labelled)
    return rows * (rows - 1) // 2 - sum(count * (count - 1) // 2 for count in counts.values())


# A sample of up to this many labelled rows has its unused questions listed. A larger
# sample picks a row that still has an unused partner instead of listing every question.
_CONTRAST_LISTED_ROWS = 64


def _contrast_pair_is_fresh(
    labelled: list[PreviewRow], pair: tuple[int, int], used: set[frozenset[str]]
) -> bool:
    """Whether two rows have different answers and no completed round paired them."""
    first, second = pair
    return labelled[first].target != labelled[second].target and (
        frozenset((labelled[first].row_id, labelled[second].row_id)) not in used
    )


def _unused_contrast_pairs(
    labelled: list[PreviewRow], used: set[frozenset[str]]
) -> list[tuple[int, int]]:
    """Every question no completed round used, as a sorted index pair; empty if too many."""
    if len(labelled) > _CONTRAST_LISTED_ROWS:
        return []
    by_target: dict[str | None, list[int]] = {}
    for index, row in enumerate(labelled):
        by_target.setdefault(row.target, []).append(index)
    groups = list(by_target.values())
    pairs = [
        (min(left, right), max(left, right))
        for position, first in enumerate(groups)
        for second in groups[position + 1 :]
        for left in first
        for right in second
    ]
    return [pair for pair in sorted(pairs) if _contrast_pair_is_fresh(labelled, pair, used)]


def _seeded_pair(rng: random.Random, size: int) -> tuple[int, int]:
    """Two distinct positions drawn in ascending order."""
    first, second = sorted(rng.sample(range(size), 2))
    return first, second


def _open_rows(labelled: list[PreviewRow], used: set[frozenset[str]]) -> list[int]:
    """The rows that still form an unused question with another row.

    A row has as many possible partners as there are rows with another answer, and each
    question in `used` pairs it with one of them, so counting decides without listing
    the questions. Every question pairs two rows with different answers, so no open row
    means every question is used. Row ids are positions within one preview, so each row
    is counted once.
    """
    counts = Counter(row.target for row in labelled)
    positions = {row.row_id: index for index, row in enumerate(labelled)}
    paired = [0] * len(labelled)
    for question in used:
        for row_id in question:
            if row_id in positions:
                paired[positions[row_id]] += 1
    return [
        index
        for index, row in enumerate(labelled)
        if len(labelled) - counts[row.target] - paired[index] > 0
    ]


def _draw_contrast_pair(
    labelled: list[PreviewRow], used: set[frozenset[str]], seed: int
) -> tuple[int, int]:
    """The two rows of one pairing round, as indices into `labelled`.

    A second verified round rules out a lucky first one only when it asks a different
    question: the verdict of the first round already told the user the right pairing.
    So a question no completed round used always wins, and a question repeats only
    once every question is used. Preference order: the round's own seeded draw when it
    is fresh; otherwise a seeded pick among the unused questions, listed for a small
    sample and built from a row with a free partner for a large one; once every
    question is used, the seeded draw made answer-distinct.
    """
    rng = random.Random(seed)
    drawn = _seeded_pair(rng, len(labelled))
    if _contrast_pair_is_fresh(labelled, drawn, used):
        return drawn
    if len(labelled) > _CONTRAST_LISTED_ROWS:
        open_rows = _open_rows(labelled, used)
        if open_rows:
            first = rng.choice(open_rows)
            # The shuffled order draws the partner by seed among the rows that still form
            # an unused question with `first`; the row order would always take the first.
            order = list(range(len(labelled)))
            rng.shuffle(order)
            partner = next(
                (
                    index
                    for index in order
                    if _contrast_pair_is_fresh(labelled, (first, index), used)
                ),
                None,
            )
            # Every listed row has such a partner; should that ever fail, the round takes
            # the last resort below instead of raising.
            if partner is not None:
                return min(first, partner), max(first, partner)
    else:
        unused = _unused_contrast_pairs(labelled, used)
        if unused:
            return random.Random(seed).choice(unused)
    first, second = drawn
    if labelled[first].target == labelled[second].target:
        second = next(
            index for index, row in enumerate(labelled) if row.target != labelled[first].target
        )
    return first, second


def _mature_ready_ids(preview, recipe) -> set[str]:
    policy = recipe.temporal_split if recipe else None
    eligible = set()
    for row in preview.rows:
        if row.status != "ready" or row.target is None:
            continue
        if policy:
            try:
                if temporal_row_times(row, policy)["label_end_at"] > parse_timestamp(
                    policy.observation_end
                ):
                    continue
            except ValueError:
                continue
        eligible.add(row.row_id)
    return eligible


def next_action(session: IntakeSession) -> str:
    if session.analysis is None:
        return "awaiting_analysis"
    if any(q.blocks_confirmation for q in session.analysis.questions):
        return "needs_business_answers"
    if session.analysis.capability_gaps:
        return "needs_capability"
    if session.preview is None:
        return "needs_recipe"
    if session.preview.counts["invalid"] or session.preview.counts["conflict"]:
        return "needs_data_revision"
    recipe = session.analysis.recipe
    policy = recipe.temporal_split if recipe else None
    if policy:
        try:
            for row in session.preview.rows:
                temporal_row_times(row, policy)
        except ValueError:
            return "needs_data_revision"
    # 缺答案行筛选与页面提示、CLI 待补清单共用单一来源(missing_answer_rows):
    # needs_labels 判定与「交给填写人的清单」必须是同一份行,不能两处各算各的。
    if missing_answer_rows(session.preview.rows, policy) or not _mature_ready_ids(
        session.preview, recipe
    ):
        return "needs_labels"
    if session.confirmed_revision is None:
        return "review_preview"
    if full_data_is_current(session):
        if session.full_data.preview and not _mature_ready_ids(session.full_data.preview, recipe):
            return "needs_full_data_revision"
        if session.full_data.status == "needs_revision":
            return "needs_full_data_revision"
        if session.full_data.status == "review":
            return "review_full_data"
        if session.full_data.status == "confirmed":
            if dataset_is_current(session):
                # 预检通过是独立停点(R94):dataset_is_current 成立时 training_preflight
                # 未被任何数据变更入口清除即为当前结果;warnings/blocked 仍回预检态——
                # 修参数或换 tokenizer 后重跑预检就是下一步,不换停点、不假装已通过。
                if (session.training_preflight or {}).get("status") == "passed":
                    return "preflight_passed"
                return "ready_for_training_preflight"
            return "awaiting_dataset_split"
    return "awaiting_full_data" if session.source.scope == "sample" else "awaiting_full_validation"


_NEXT_ACTION_PHRASES: dict[str, str] = {
    "awaiting_analysis": "尚未分析：配置了 Agent 运行 analyze；没有 Agent 服务用 baseline-analyze 零密钥开始。",
    "needs_business_answers": "Agent 有业务问题待回答：运行 analyze --answer '你的回答'，"
    "一次命令完成回答与重新分析；阻断确认的问题全部解除后才能确认方案。",
    "needs_capability": "Agent 记录了能力缺口，当前资料做不了这个任务：调整目标或用 "
    "add-source 补充资料后运行 analyze 重新分析；重跑同一命令不能消除缺口。",
    "needs_recipe": "还没有转换方案：运行 analyze 重新分析生成处理规则；"
    "Agent 再提出业务问题时用 --answer 回答。",
    "needs_data_revision": "转换存在异常或同输入答案冲突：查看问题行后重新分析——配置了 Agent 运行 analyze；此前的基础分析可调整字段重跑 baseline-analyze（零密钥）。",
    "needs_labels": "样例缺少可学习的答案：先用 answer-sheet 导出待补清单（零密钥）交填写人补齐，替换原文件后重新分析——配置了 Agent 运行 analyze；基础分析可调整字段重跑 baseline-analyze。",
    "review_preview": "样例转换含义待确认：核对预览，用 contrast-check 配对、contrast-check-submit 提交（二连对），之后运行 confirm 确认。",
    "review_full_data": "全量报告待核对：核对覆盖与问题处理后运行 full-confirm 确认。",
    "needs_full_data_revision": "全量报告仍有阻断问题，修正资料或规则后重跑 full-validate（多资料任务用 full-sources）。",
    "ready_for_training_preflight": "数据已就绪，可运行 preflight 做训练前检查（尚未开始训练）。",
    "preflight_passed": "训练前检查已通过：可运行 plan-recommend 获得推荐方案，"
    "或直接 train-prepare 准备训练（尚未启动训练）。",
    "awaiting_dataset_split": "可以准备独立训练与评测分区（运行 materialize；尚未认定可以正式训练）。",
    "awaiting_full_data": "样例转换含义已确认，提供全量文件并运行 full-validate 验证覆盖、冲突与独立分组（多资料任务用 full-sources）。",
    "awaiting_full_validation": "转换含义已确认，运行 full-validate 完成全量业务质量、分区与训练消费检查（已声明全量可省略 --input；多资料任务用 full-sources）。",
}


def next_action_phrase(status: str) -> str:
    """下一步状态的人话对照:CLI stderr 尾行与页面提示同源同词汇的唯一出处。

    next_action 返回机器枚举(页面/脚本按枚举分支渲染),人读面由这里统一翻译;
    未知状态返回空串由调用方只显枚举,不编造人话。
    """
    return _NEXT_ACTION_PHRASES.get(status, "")


def _blind_verification_mode(session) -> str:
    """盲标核验模式由任务原型推导:开放文本答案无法逐字复现,改逐条审阅。

    reproduce(默认):隐藏答案,用户复现——适用于类别/短值目标。
    review:出示输入与数据中的答复,用户逐条裁决「是否符合业务」——
    适用于开放生成目标。审阅过的行同样计入已揭示,不能复用作复现证据。
    """
    recipe = session.analysis.recipe if session.analysis else None
    if recipe and recipe.targets and recipe.targets[0].value_kind == "open_text":
        return "review"
    return "reproduce"


def _stratified_sample(rows: list, size: int, seed: int) -> list[int]:
    """分层抽样:样本少于类别数时,按标签轮转保证每个类别至少一条被抽到。

    稀有类恰恰是核验最关键的——随机抽样可能整轮都抽不到它们。
    """
    if size >= len(rows):
        return list(range(len(rows)))
    generator = random.Random(seed)
    by_label: dict[str, list[int]] = {}
    for index, row in enumerate(rows):
        by_label.setdefault(row.target, []).append(index)
    for members in by_label.values():
        generator.shuffle(members)
    labels = sorted(by_label, key=lambda label: (len(by_label[label]), label))
    picked: list[int] = []
    cursor = 0
    while len(picked) < size:
        label = labels[cursor % len(labels)]
        members = by_label[label]
        slot = len(picked) // len(labels)
        if slot < len(members):
            picked.append(members[slot])
        if all(
            len(by_label[other])
            <= len(picked) // len(labels) + (0 if i >= cursor % len(labels) else 1)
            for i, other in enumerate(labels)
        ) and slot >= min(len(by_label[other]) for other in labels):
            # 轮转一圈都取满时退回纯随机补足,避免死循环
            remaining = [i for i in range(len(rows)) if i not in set(picked)]
            picked.extend(generator.sample(remaining, size - len(picked)))
            break
        cursor += 1
    return sorted(set(picked))


def wilson_lower_bound(matched: int, total: int, *, z: float = 1.96) -> float:
    """观测一致率的 95% Wilson 得分区间下界（纯 Python 实现，不引第三方依赖）。

    样本量小时观测一致率会高估真实一致率：5/5 全对的 95% 下界只有约 57%。
    盲标核验的结论必须附上下界——小样本下，下界才是能依赖的数。
    """
    if total <= 0:
        return 0.0
    proportion = matched / total
    z_squared = z * z
    denominator = 1 + z_squared / total
    center = (proportion + z_squared / (2 * total)) / denominator
    spread = (proportion * (1 - proportion) / total + z_squared / (4 * total * total)) ** 0.5
    return max(0.0, min(1.0, center - z / denominator * spread))


def agreement_evidence_note(matched: int, total: int) -> str:
    """如实说明一致率结论的统计强度：小样本看下界，样本充足时下界接近观测值。"""
    lower = f"{wilson_lower_bound(matched, total):.0%}"
    observed = f"{matched}/{total}"
    if total < 30:
        return (
            f"样本量小（{total} 条）：{observed} 一致在 95% 置信下真实一致率下界约 {lower}。"
            "样本量小，下界才是你能依赖的数，不要把观测一致率当作真实水平；"
            "高风险业务建议加大样本量后再下结论。"
        )
    return (
        f"样本量 {total} 条：{observed} 一致在 95% 置信下真实一致率下界约 {lower}，"
        "下界接近观测值，结论相对可靠。"
    )


def sample_evidence_note(sample_size: int) -> str:
    """抽取前如实说明本轮样本量最多能提供的证据强度（即使全部一致）。"""
    lower = f"{wilson_lower_bound(sample_size, sample_size):.0%}"
    if sample_size < 30:
        return (
            f"本轮 {sample_size} 条即使全部一致，95% 置信下真实一致率下界也只约 {lower}；"
            "样本量小，下界才是你能依赖的数。"
        )
    return (
        f"本轮 {sample_size} 条：即使全部一致，95% 置信下真实一致率下界约 {lower}，"
        "下界接近观测值，证据相对充分。"
    )


def mismatch_triage_lines(items: list[dict], known_labels: set[str] | None = None) -> list[str]:
    """盲标不一致三因分辨（单一来源）：按记录内事实给出核查方向，不认定原因。

    可编码的确定性分辨只有三种：答案词汇不在数据标签全集（两套类别词汇——任务定义
    不清的典型形态）、同向错位（同一对「数据标签→你的答案」重复，或都答了同一个
    答案——更像两个类别的口径或边界没对齐）、分散错位（更像逐条的问题）。末行给
    对号修正映射（改数据 or 改方案），不替用户决定哪边该改。
    """
    # 审阅模式的条目键不同(stored_answer/judgment);复现模式为 data_label/submitted_answer。
    mismatches = [
        (
            item.get("data_label", item.get("stored_answer", "")),
            item.get("submitted_answer", item.get("judgment", "")),
        )
        for item in items
        if not item["match"]
    ]
    if not mismatches:
        return []
    lines: list[str] = []
    if known_labels is not None:
        unknown_answers = [answer for _, answer in mismatches if answer not in known_labels]
        if unknown_answers:
            vocabulary = "、".join(f"「{answer}」" for answer in dict.fromkeys(unknown_answers))
            lines.append(
                f"你的答案 {vocabulary} 在这份数据的全部标签里没有出现过——"
                "先核对双方是否在用同一套类别词汇（任务定义不清的典型形态），"
                "对齐类别清单后再判断哪边该改。"
            )
    distinct_pairs = set(mismatches)
    distinct_answers = {answer for _, answer in mismatches}
    if len(distinct_pairs) == 1:
        label, answer = next(iter(distinct_pairs))
        if len(mismatches) >= 2:
            lines.append(
                f"{len(mismatches)} 处不一致方向相同（数据标签「{label}」→ 你的答案「{answer}」）——"
                "同一方向的错位不像随机记错，更像这两个类别的口径或边界没对齐："
                "先核对这两个类别的业务定义。"
            )
        else:
            lines.append(
                f"仅 1 处不一致（数据标签「{label}」→ 你的答案「{answer}」）——"
                "先展开这条记录核对输入信息是否足以判断，再核对这两个类别的边界。"
            )
    elif len(distinct_answers) == 1:
        answer = next(iter(distinct_answers))
        labels = "、".join(
            f"「{label}」" for label in dict.fromkeys(label for label, _ in mismatches)
        )
        lines.append(
            f"{len(mismatches)} 处不一致都给了同一个答案「{answer}」（数据标签分别是 {labels}）——"
            "同一个答案方向不像随机记错，更像这个答案与这些类别的口径或边界没对齐："
            "先核对这个答案与这些类别的业务定义。"
        )
    else:
        lines.append(
            f"{len(mismatches)} 处不一致分散在不同类别之间、没有共同方向——"
            "更像逐条的问题（个别标签错或个别输入信息不足以判断），逐条展开核对。"
        )
    lines.append(
        "对号修正：核对后你的答案对就修正数据标签（改数据）；"
        "数据标签对就把类别边界或输入信息补清（改方案）；"
        "修正后重新抽题核验——重新核验会换一组题，照抄上一轮公布的答案无效。"
    )
    return lines


class IntakeService:
    def __init__(self, root: str | Path, *, read_only: bool = False):
        self.root = Path(root)
        self.read_only = read_only
        self.database = self.root / "intake.sqlite"
        # Where the built-in examples are read from when deciding whether a task is one.
        self.project_root = Path(__file__).resolve().parents[2]
        if read_only:
            return
        self.root.mkdir(parents=True, exist_ok=True)
        with self._connect() as connection:
            connection.execute(
                "CREATE TABLE IF NOT EXISTS sessions (id TEXT PRIMARY KEY, revision INTEGER NOT NULL, snapshot TEXT NOT NULL)"
            )
            connection.execute(
                "CREATE TABLE IF NOT EXISTS revisions (id TEXT NOT NULL, revision INTEGER NOT NULL, snapshot TEXT NOT NULL, PRIMARY KEY(id, revision))"
            )
            connection.execute(
                "CREATE TABLE IF NOT EXISTS label_verifications ("
                "verification_id TEXT PRIMARY KEY, session_id TEXT NOT NULL, "
                "full_source_digest TEXT NOT NULL, recipe_digest TEXT NOT NULL, "
                "sample_size INTEGER NOT NULL, seed INTEGER NOT NULL, row_ids TEXT NOT NULL, "
                "status TEXT NOT NULL, verdict TEXT, result TEXT, created_at TEXT NOT NULL)"
            )
            connection.execute(
                "CREATE TABLE IF NOT EXISTS contrast_checks ("
                "check_id TEXT PRIMARY KEY, session_id TEXT NOT NULL, "
                "binding TEXT NOT NULL, row_ids TEXT NOT NULL, options TEXT NOT NULL, "
                "status TEXT NOT NULL, verdict TEXT, result TEXT, created_at TEXT NOT NULL)"
            )

    def _connect(self) -> sqlite3.Connection:
        return open_database(self.database, read_only=self.read_only)

    def _require_writable(self) -> None:
        require_writable(self.read_only)

    @staticmethod
    def _validated_snapshot(row_id: str, revision: int, payload: str) -> IntakeSession:
        """Bind a decoded snapshot to the identity and revision of its SQLite row."""
        if (
            not isinstance(row_id, str)
            or not re.fullmatch(r"[0-9a-f]{32}", row_id)
            or type(revision) is not int
            or revision < 0
        ):
            raise ValueError("任务存储记录的身份或版本无效。")
        session = IntakeSession.model_validate_json(payload)
        if session.session_id != row_id or session.revision != revision:
            raise ValueError("任务快照身份或版本与存储记录不一致。")
        return session

    def _save(self, session: IntakeSession, expected_revision: int | None) -> IntakeSession:
        self._require_writable()
        updated = session.model_copy(deep=True)
        updated.revision = 0 if expected_revision is None else expected_revision + 1
        updated.updated_at = datetime.now(timezone.utc).isoformat()
        payload = updated.model_dump_json()
        with self._connect() as connection:
            if expected_revision is None:
                connection.execute(
                    "INSERT INTO sessions VALUES (?, ?, ?)",
                    (updated.session_id, updated.revision, payload),
                )
            else:
                result = connection.execute(
                    "UPDATE sessions SET revision=?, snapshot=? WHERE id=? AND revision=?",
                    (updated.revision, payload, updated.session_id, expected_revision),
                )
                if result.rowcount != 1:
                    raise ValueError("任务已更新，请重新读取后继续；没有覆盖其他修改。")
            connection.execute(
                "INSERT INTO revisions VALUES (?, ?, ?)",
                (updated.session_id, updated.revision, payload),
            )
        return updated

    def correction_application_records(self, proposal_id: str | None = None) -> list[dict]:
        """Read committed correction receipts, including on pre-correction stores."""
        if not self.database.exists():
            return []
        with self._connect() as connection:
            if (
                connection.execute(
                    "SELECT 1 FROM sqlite_master WHERE type='table' AND name='correction_applications'"
                ).fetchone()
                is None
            ):
                return []
            query = "SELECT proposal_id,snapshot FROM correction_applications"
            rows = (
                connection.execute(query).fetchall()
                if proposal_id is None
                else connection.execute(query + " WHERE proposal_id=?", (proposal_id,)).fetchall()
            )
        records = []
        for identity, payload in rows:
            try:
                record = json.loads(payload)
                if not isinstance(record, dict) or record.get("proposal_id") != identity:
                    raise ValueError("纠正应用记录与存储身份不一致。")
                records.append(record)
            except (TypeError, ValueError) as exc:
                raise ValueError("纠正应用记录无法核验。") from exc
        return records

    def publish_correction_application(
        self,
        expected_revision: int,
        revisions: list[IntakeSession],
        application: dict,
    ) -> None:
        """Publish the validated, confirmed and materialized revision history atomically.

        The caller has prepared the immutable files and explicit review. No live
        data state or durable application receipt changes unless the entire
        compare-and-swap succeeds. This also makes a lost response replayable.
        """
        self._require_writable()
        session_id = application["session_id"]
        if len(revisions) != 3 or any(
            value.session_id != session_id or value.revision != expected_revision + index
            for index, value in enumerate(revisions, start=1)
        ):
            raise ValueError("纠正应用的新修订身份不一致。")
        if (
            revisions[0].dataset is not None
            or revisions[0].full_data is None
            or revisions[0].full_data.status != "review"
            or revisions[1].dataset is not None
            or revisions[1].full_data is None
            or revisions[1].full_data.status != "confirmed"
            or not dataset_is_current(revisions[2])
        ):
            raise ValueError("纠正应用缺少完整验证、确认与物化证据。")
        rows = []
        for value in revisions:
            snapshot = value.model_copy(deep=True)
            snapshot.updated_at = datetime.now(timezone.utc).isoformat()
            snapshot.label_verification = None
            rows.append((session_id, snapshot.revision, snapshot.model_dump_json()))
        with self._connect() as connection:
            connection.execute("BEGIN IMMEDIATE")
            _, revision, payload = rows[-1]
            result = connection.execute(
                "UPDATE sessions SET revision=?, snapshot=? WHERE id=? AND revision=?",
                (revision, payload, session_id, expected_revision),
            )
            if result.rowcount != 1:
                raise ValueError("任务已更新，请重新读取后继续；没有覆盖其他修改。")
            connection.executemany("INSERT INTO revisions VALUES (?, ?, ?)", rows)
            connection.execute(
                "CREATE TABLE IF NOT EXISTS correction_applications "
                "(proposal_id TEXT PRIMARY KEY, snapshot TEXT NOT NULL)"
            )
            connection.execute(
                "INSERT INTO correction_applications VALUES (?, ?)",
                (application["proposal_id"], json.dumps(application, ensure_ascii=False)),
            )

    def create(
        self,
        goal: str,
        name: str,
        data: bytes,
        *,
        data_description: str = "",
        scope: Literal["sample", "full"] = "sample",
        encoding: str | None = None,
        delimiter: str | None = None,
        sheet: str | int | None = None,
    ) -> IntakeSession:
        self._require_writable()
        if not goal.strip():
            raise ValueError("请先描述希望模型完成的业务任务。")
        source = read_source(
            name, data, scope=scope, encoding=encoding, delimiter=delimiter, sheet=sheet
        )
        session = IntakeSession(
            session_id=uuid4().hex,
            goal=goal.strip(),
            data_description=data_description,
            source=source,
            sources={"main": source},
            profile=profile_source(source),
        )
        directory = self.root / session.session_id
        directory.mkdir()
        (directory / f"source.{source.format}").write_bytes(data)
        return self._save(session, None)

    def load(self, session_id: str) -> IntakeSession:
        if not re.fullmatch(r"[0-9a-f]{32}", session_id):
            raise ValueError("无效任务 ID。")
        if self.read_only and not self.database.exists():
            raise ValueError("找不到这个任务。")
        with self._connect() as connection:
            row = connection.execute(
                "SELECT id, revision, snapshot FROM sessions WHERE id=?", (session_id,)
            ).fetchone()
        if row is None:
            raise ValueError("找不到这个任务。")
        session = self._validated_snapshot(*row)
        return self._attach_label_verification(session)

    def _attach_label_verification(self, session: IntakeSession) -> IntakeSession:
        """Attach the latest verified-or-not blind check matching current supervision digests.

        数据或方案修订后,旧核验不再匹配当前摘要;此时附加 ``stale`` 标记而非静默清空,
        让页面能明确告知「此前的核验已失效,需重新完成」。
        """
        report = session.full_data
        recipe = session.analysis.recipe if session.analysis else None
        if report is None or recipe is None:
            session.label_verification = None
            return session
        # A check belongs to the full-data report and recipe it was run against. Once
        # the analysis no longer matches that report, no stored check speaks for the
        # current inputs, whatever digest the superseded report still carries.
        report_is_current = full_data_is_current(session)
        with self._connect() as connection:
            if (
                connection.execute(
                    "SELECT 1 FROM label_verifications WHERE session_id=? LIMIT 1",
                    (session.session_id,),
                ).fetchone()
                is None
            ):
                session.label_verification = None
                return session
            row = (
                connection.execute(
                    "SELECT verification_id, status, verdict, result, created_at FROM label_verifications "
                    "WHERE session_id=? AND full_source_digest=? AND recipe_digest=? "
                    "ORDER BY created_at DESC, rowid DESC LIMIT 1",
                    (
                        session.session_id,
                        _label_binding(session, report),
                        report.approved_recipe_digest,
                    ),
                ).fetchone()
                if report_is_current
                else None
            )
            if row is None:
                stale = connection.execute(
                    "SELECT verdict, created_at FROM label_verifications "
                    "WHERE session_id=? AND status IN ('completed', 'pending', 'stale') "
                    "ORDER BY created_at DESC, rowid DESC LIMIT 1",
                    (session.session_id,),
                ).fetchone()
            else:
                stale = None
        if row is None:
            if stale is not None:
                session.label_verification = {
                    "stale": True,
                    "previous_verdict": stale[0] or "未完成",
                    "previous_created_at": stale[1],
                }
            else:
                session.label_verification = None
            return session
        verification_id, status, verdict, result, created_at = row
        if status == "stale":
            session.label_verification = {
                "stale": True,
                "previous_verdict": verdict or "未完成",
                "previous_created_at": created_at,
            }
            return session
        session.label_verification = {
            "verification_id": verification_id,
            "status": status,
            "verdict": verdict,
            "created_at": created_at,
            **(json.loads(result) if result else {}),
        }
        return session

    def list_sessions(self) -> list[IntakeSession]:
        if self.read_only and not self.database.exists():
            return []
        with self._connect() as connection:
            rows = connection.execute(
                "SELECT id, revision, snapshot FROM sessions ORDER BY rowid DESC"
            ).fetchall()
        return [self._validated_snapshot(*row) for row in rows]

    def list_sessions_tolerant(self) -> tuple[list[IntakeSession], int]:
        """List valid sessions and count corrupt rows instead of raising (R131).

        单行坏快照不再打崩整个任务列表；坏行计数交还调用方如实告知（读不到 ≠ 没有）。
        ``list_sessions`` 保持严格语义供 funnel 等 CLI 诊断使用。
        """
        if self.read_only and not self.database.exists():
            return [], 0
        with self._connect() as connection:
            rows = connection.execute(
                "SELECT id, revision, snapshot FROM sessions ORDER BY rowid DESC"
            ).fetchall()
        sessions: list[IntakeSession] = []
        corrupt = 0
        for row in rows:
            try:
                sessions.append(self._validated_snapshot(*row))
            except ValueError:  # 含 pydantic ValidationError 与 json 解析错
                corrupt += 1
        return sessions, corrupt

    def revision_snapshot(self, session_id: str, revision: int) -> IntakeSession:
        """Read the exact historical task state without relabelling it as current."""
        if not re.fullmatch(r"[0-9a-f]{32}", session_id) or type(revision) is not int:
            raise ValueError("无效任务修订身份。")
        if not self.database.is_file():
            raise ValueError("找不到历史任务修订。")
        with self._connect() as connection:
            row = connection.execute(
                "SELECT id, revision, snapshot FROM revisions WHERE id=? AND revision=?",
                (session_id, revision),
            ).fetchone()
        if row is None:
            raise ValueError("找不到历史任务修订。")
        return self._validated_snapshot(*row)

    def dataset_snapshot(self, session_id: str, dataset_version: str) -> IntakeSession:
        """Find the recorded context used by a historical report, never relabel current rows."""
        self.load(session_id)
        with self._connect() as connection:
            rows = connection.execute(
                "SELECT id, revision, snapshot FROM revisions WHERE id=? ORDER BY revision DESC",
                (session_id,),
            ).fetchall()
        for row in rows:
            snapshot = self._validated_snapshot(*row)
            if snapshot.dataset and snapshot.dataset.version == dataset_version:
                return snapshot
        raise ValueError("找不到评测对应的历史数据快照，不能用当前数据冒充旧证据。")

    def answer(self, session_id: str, feedback: str) -> IntakeSession:
        self._require_writable()
        session = self.load(session_id)
        if not feedback.strip():
            raise ValueError("请填写业务回答或修正说明。")
        pending = (
            "\n".join(q.question for q in session.analysis.questions)
            if session.analysis
            else "补充或修正业务理解"
        )
        session.answers.append({"question": pending, "answer": feedback.strip()})
        session.previous_analysis = session.analysis or session.previous_analysis
        session.analysis = None
        session.preview = None
        session.confirmed_revision = None
        session.dataset = None
        session.training_preflight = None
        if session.full_data:
            session.full_data.status = "stale"
            session.full_data.confirmed_revision = None
        return self._save(session, session.revision)

    def apply_analysis(
        self,
        session: IntakeSession,
        analysis: IntakeAnalysis,
        *,
        model: str = "",
        trace: list | None = None,
    ) -> IntakeSession:
        self._require_writable()
        raw_sources = session.sources or {"main": session.source}
        source = raw_sources["main"]
        composition_report = None
        if analysis.composition is not None:
            from src.workbench.composition import CompositionRecipe, compose_sources

            composition = CompositionRecipe.model_validate(analysis.composition)
            composed = compose_sources(raw_sources, composition)
            if not composed.can_confirm:
                raise ValueError("组合方案仍有阻断问题，请修正关联、展开或会话规则后重新预览。")
            source = composed.source
            composition_report = composed.model_dump(exclude={"source"})
        adapter_report = None
        if analysis.adapter is not None:
            from src.workbench.adapters import AdapterRecipe, apply_adapter

            adapted = apply_adapter(source, AdapterRecipe.model_validate(analysis.adapter))
            source = adapted.source
            adapter_report = adapted.model_dump(exclude={"source"})
        validate_analysis(
            source,
            analysis,
            full_source=session.full_data.source if session.full_data else None,
            other_sources=raw_sources,
        )
        if model == KEYLESS_MODEL:
            # A keyless analysis of custom data rests on the operator's statement of
            # the prediction moment and its inputs; nothing is inferred here.
            if analysis.composition is not None or analysis.adapter is not None:
                raise ValueError("基础分析仅支持直接使用单表字段，请先确认实际输入。")
            require_input_confirmation(session, analysis)
        session.sources = raw_sources
        session.source = source
        session.profile = profile_source(source)
        session.composition_report = composition_report
        session.adapter_report = adapter_report
        session.previous_analysis = session.analysis or session.previous_analysis
        session.analysis = analysis
        session.preview = (
            preview_recipe(session.source, analysis.recipe) if analysis.recipe else None
        )
        if session.preview and session.confirmed_examples:
            failures = check_examples(session.preview, session.confirmed_examples)
            if failures:
                # Revisions remain reviewable; old business confirmations are not silently reused.
                session.tool_trace = [
                    {"tool": "validate_business_examples", "ok": False, "errors": failures}
                ]
            else:
                session.tool_trace = []
        else:
            session.tool_trace = []
        session.tool_trace.extend(trace or [])
        session.confirmed_revision = None
        session.dataset = None
        session.training_preflight = None
        if session.full_data:
            session.full_data.status = "stale"
            session.full_data.confirmed_revision = None
        session.agent_model = model
        # The returned task states its supervision the same way a reload would:
        # a blind check bound to the previous recipe is reported as stale, not kept.
        return self._attach_label_verification(self._save(session, session.revision))

    def confirm_inputs(
        self,
        session_id: str,
        expected_revision: int,
        *,
        prediction_moment: str,
        available_columns: list[str],
        target_column: str,
        group_columns: list[str] | tuple[str, ...] = (),
    ) -> IntakeSession:
        """Record the operator's statement; nothing about availability is inferred.

        `available_columns` is the complete list of inputs that exist at
        `prediction_moment`. A later keyless analysis may use only these. The
        statement is bound to the task, sources, schema and answer column as they
        are now; a view of an older revision is rejected.
        """
        self._require_writable()
        session = self.load(session_id)
        if session.revision != expected_revision:
            raise ValueError("任务已更新，请先查看最新内容，再确认预测时刻与可用输入。")
        moment = prediction_moment.strip() if isinstance(prediction_moment, str) else ""
        if not moment:
            raise ValueError("请说明预测时刻（例如「客户第一次留言时」）。")
        if not isinstance(available_columns, list) or not all(
            isinstance(column, str) for column in available_columns
        ):
            raise ValueError("请逐个列出预测时可用的输入字段。")
        columns = [column.strip() for column in available_columns]
        if not columns:
            raise ValueError("请至少确认一个预测时可用的输入字段。")
        if len(set(columns)) != len(columns):
            raise ValueError("预测时可用的输入字段不能重复。")
        known = set(session.source.columns)
        unknown = [column for column in columns if column not in known]
        if unknown:
            raise ValueError(f"确认的字段不在数据中：{'、'.join(unknown)}。")
        if target_column in columns:
            raise ValueError("答案列是预测的结果，不能同时列为预测时的可用输入。")
        groups = list(dict.fromkeys(group_columns))
        if target_column not in known or set(groups) - known or target_column in groups:
            raise ValueError("答案列与分组字段必须是当前数据中的不同字段。")
        overlapping = [group for group in groups if group in columns]
        if overlapping:
            raise ValueError(f"分组字段用于隔离分区，不能同时列为输入：{'、'.join(overlapping)}。")
        confirmation = InputConfirmation(
            prediction_moment=moment,
            available_columns=columns,
            binding=confirmation_binding(
                session, target=target_column, groups=groups, revision=session.revision + 1
            ),
        )
        previous = session.input_confirmation
        if previous is not None:
            # Confirming precisely the same statement is idempotent. Ordinary
            # revisions (such as full-data review) do not reset that statement.
            previous_payload = previous.model_dump(exclude={"binding": {"revision"}})
            current_payload = confirmation.model_dump(exclude={"binding": {"revision"}})
            if previous_payload == current_payload:
                return session
        session.input_confirmation = confirmation
        if session.agent_model == KEYLESS_MODEL:
            # A new prediction moment or mapping can change the meaning of the
            # same rows. Old data approvals cannot authorize a new run.
            session.confirmed_revision = None
            session.dataset = None
            session.training_preflight = None
            if session.full_data:
                session.full_data.status = "stale"
                session.full_data.confirmed_revision = None
        return self._attach_label_verification(self._save(session, session.revision))

    def analyze(self, session_id: str, client: ChatClient) -> IntakeSession:
        self._require_writable()
        session = self.load(session_id)
        analysis, trace = analyze_intake(session, client)
        updated = self.apply_analysis(session, analysis, model=client.model, trace=trace)
        # Agent 路径同样存档任务形态徽标:零密钥与 Agent 两条路径的
        # 业务理解区呈现同一结论,依据文案区分来源(数据实测 vs Agent 判断)。
        if updated.analysis and updated.analysis.recipe and updated.analysis.recipe.targets:
            target_column = updated.analysis.recipe.targets[0].column
            input_columns = [b.column for b in updated.analysis.recipe.inputs]
            try:
                from src.workbench.baseline_analysis import infer_task_archetype

                inferred = infer_task_archetype(updated, target_column, input_columns)
                names = {
                    "classification": "分类",
                    "extraction": "抽取/归一",
                    "generation": "开放生成",
                }
                updated.analysis.findings.insert(
                    0,
                    Finding(
                        kind="observed",
                        message=(
                            f"任务形态推断（Agent 路径，同引擎）："
                            f"{names[inferred['archetype']]}。依据（数据实测）：答案列不同取值 "
                            f"{len(inferred['distinct_values'])} 个、唯一率 "
                            f"{inferred['unique_ratio']:.0%}、平均长度 "
                            f"{inferred['avg_target_len']:.0f} 字。"
                        ),
                        evidence_row_ids=[row.row_id for row in updated.source.rows[:2]],
                    ),
                )
                updated = self._save(updated, updated.revision)
            except ValueError:
                pass
        return self._attach_label_verification(updated)

    def start_contrast_check(self, session_id: str, expected_revision: int) -> dict:
        """配对对比:两行输入+打乱的两个答案,用户配对——确认不再是盲点头。"""
        self._require_writable()
        session = self.load(session_id)
        if session.revision != expected_revision:
            raise ValueError("任务已更新，请读取最新预览后再开始对比核验。")
        preview = session.preview
        if preview is None:
            raise ValueError("请先完成分析并生成真实预览，再进行对比核验。")
        labelled = [row for row in preview.rows if row.target is not None]
        distinct = {row.target for row in labelled}
        if len(labelled) < 2 or len(distinct) < 2:
            raise ValueError("对比核验需要至少两条答案不同的已标注行。")
        binding = _contrast_binding(session)
        if binding is None:
            raise ValueError("请先完成分析并生成真实预览，再进行对比核验。")
        # The round number feeds the seed (a new round is a new draw by default) and the
        # questions already asked steer the draw away from a repeat while any is left.
        with self._connect() as connection:
            completed = connection.execute(
                "SELECT row_ids FROM contrast_checks "
                "WHERE session_id=? AND binding=? AND status='completed'",
                (session.session_id, binding),
            ).fetchall()
        round_number = len(completed) + 1
        used = {frozenset(json.loads(row_ids)) for (row_ids,) in completed}
        seed = zlib.crc32(f"{binding}:{round_number}".encode())
        first, second = _draw_contrast_pair(labelled, used, seed)
        rows = [labelled[first], labelled[second]]
        options = [rows[0].target, rows[1].target]
        random.Random(seed + 1).shuffle(options)
        check_id = uuid4().hex
        with self._connect() as connection:
            connection.execute(
                "INSERT INTO contrast_checks VALUES (?,?,?,?,?,?,?,?,?)",
                (
                    check_id,
                    session.session_id,
                    binding,
                    json.dumps([row.row_id for row in rows]),
                    json.dumps(options),
                    "pending",
                    None,
                    None,
                    datetime.now(timezone.utc).isoformat(),
                ),
            )
        return {
            "check_id": check_id,
            "items": [{"row_id": row.row_id, "input": row.input} for row in rows],
            "options": options,
            "note": "请把每个答案配到正确的输入上；配对正确才说明已看清业务含义。",
        }

    def submit_contrast_check(
        self, session_id: str, check_id: str, mapping: dict[str, str]
    ) -> dict:
        """判定配对并留档;配错不会静默——确认前必须有人真正读懂了转换。"""
        self._require_writable()
        session = self.load(session_id)
        with self._connect() as connection:
            row = connection.execute(
                "SELECT session_id, binding, row_ids, options, status FROM contrast_checks "
                "WHERE check_id=?",
                (check_id,),
            ).fetchone()
        if row is None or row[0] != session.session_id:
            raise ValueError("找不到这个任务的对比核验。")
        stored_session, binding, row_ids_json, options_json, status = row
        if status != "pending":
            raise ValueError("该对比核验已提交过结论，请开始新的核验。")
        current_binding = _contrast_binding(session)
        if binding != current_binding:
            with self._connect() as connection:
                connection.execute(
                    "UPDATE contrast_checks SET status='stale' WHERE check_id=?", (check_id,)
                )
            raise ValueError("预览或方案已变化，本次对比核验失效；请重新开始。")
        row_ids = json.loads(row_ids_json)
        options = json.loads(options_json)
        if not isinstance(mapping, dict) or set(mapping) != set(row_ids):
            raise ValueError(f"请恰好为 {len(row_ids)} 条输入各选一个答案。")
        if any(value not in options for value in mapping.values()):
            raise ValueError("答案必须来自给出的选项。")
        by_id = {preview_row.row_id: preview_row for preview_row in session.preview.rows}
        items, matched = [], 0
        for row_id in row_ids:
            correct = by_id[row_id].target
            choice = mapping[row_id]
            ok = choice == correct
            matched += ok
            items.append(
                {
                    "row_id": row_id,
                    "chosen": choice,
                    "correct_answer": correct,
                    "match": ok,
                }
            )
        verdict = "verified" if matched == len(row_ids) else "mismatch"
        result = {
            "verdict": verdict,
            "matched": matched,
            "total": len(row_ids),
            "items": items,
            "verdict_note": (
                "配对正确：转换的业务含义已被真正核对。"
                if verdict == "verified"
                else "配对错误：此前的确认可能是盲点头；请重新查看预览后再确认。"
            ),
        }
        with self._connect() as connection:
            connection.execute(
                "UPDATE contrast_checks SET status='completed', verdict=?, result=? "
                "WHERE check_id=?",
                (verdict, json.dumps(result, ensure_ascii=False), check_id),
            )
        return result

    def contrast_check_status(self, session_id: str) -> dict | None:
        """当前绑定下最近结论、连胜轮数与逐轮历史(二连对才算真正看清,防瞎蒙)。

        连胜是真实的连续 verified 轮数:用户可选继续第三轮及以后,
        needs_second_round 语义不变(连胜不足两轮即需要再核验)。
        history 按轮次升序记录每一轮的题目、选择与对错——「二连对」不是
        口号,页面上每一轮都可回查核对。

        question_pool counts the pairing questions the sample holds (pairs of rows
        with different answers), unused_questions those no completed round asked yet,
        and distinct_questions how many different questions the current streak asked.
        """
        session = self.load(session_id)
        if session.preview is None:
            return None
        binding = _contrast_binding(session)
        if binding is None:
            return None
        with self._connect() as connection:
            rows = connection.execute(
                "SELECT verdict, result, row_ids FROM contrast_checks "
                "WHERE session_id=? AND binding=? AND status='completed' "
                "ORDER BY created_at DESC",
                (session.session_id, binding),
            ).fetchall()
        if not rows:
            return None
        streak = 0
        streak_questions = set()
        for verdict, _, row_ids in rows:
            if verdict != "verified":
                break
            streak += 1
            streak_questions.add(frozenset(json.loads(row_ids)))
        # How much of the sample the rounds covered. A streak that kept the same
        # question proves no more than its first round, whatever its length.
        questions = {frozenset(json.loads(row_ids)) for _, _, row_ids in rows}
        pool = _contrast_question_pool(
            [row for row in session.preview.rows if row.target is not None]
        )
        # 题目原文从当前预览行取:绑定一致说明预览行未变,按 row_id 回查;
        # 万一预览行已被替换,保留 row_id 本身,不编造题目。
        by_id = {row.row_id: row.input for row in session.preview.rows}
        history = []
        for round_number, (verdict, result_json, _) in enumerate(reversed(rows), start=1):
            parsed = json.loads(result_json) if result_json else {}
            history.append(
                {
                    "round": round_number,
                    "verdict": verdict,
                    "items": [
                        {
                            "row_id": item.get("row_id", ""),
                            "input": by_id.get(item.get("row_id"), item.get("row_id", "")),
                            "chosen": item.get("chosen"),
                            "correct_answer": item.get("correct_answer"),
                            "match": bool(item.get("match")),
                        }
                        for item in (parsed.get("items") or [])
                        if isinstance(item, dict)
                    ],
                }
            )
        return {
            "verdict": rows[0][0],
            "streak": streak,
            "needs_second_round": streak < 2,
            "question_pool": pool,
            "unused_questions": max(pool - len(questions), 0),
            "distinct_questions": len(streak_questions),
            "history": history,
            **(json.loads(rows[0][1]) if rows[0][1] else {}),
        }

    def confirm(
        self, session_id: str, expected_revision: int, row_ids: list[str] | None = None
    ) -> IntakeSession:
        self._require_writable()
        session = self.load(session_id)
        if session.revision != expected_revision:
            raise ValueError("方案已变化，请先查看最新预览。")
        if session.agent_model == KEYLESS_MODEL:
            require_input_confirmation(session)
        if next_action(session) != "review_preview" or session.preview is None:
            raise ValueError("当前方案仍有业务问题、缺标签或转换问题，不能确认数据就绪。")
        chosen = set(row_ids) if row_ids is not None else {r.row_id for r in session.preview.rows}
        if not chosen or chosen - {r.row_id for r in session.preview.rows}:
            raise ValueError("请指定已经查看的有效预览行。")
        mature_ids = _mature_ready_ids(session.preview, session.analysis.recipe)
        if not chosen & mature_ids:
            raise ValueError(
                "请至少核对一条已有真实答案且标签窗口成熟的样例；不能只确认尚未观察到答案的记录。"
            )
        session.confirmed_examples = [
            BusinessExample(row_id=r.row_id, expected_input=r.input, expected_target=r.target)
            for r in session.preview.rows
            if r.row_id in chosen & mature_ids
        ]
        session.confirmed_revision = session.revision
        return self._save(session, session.revision)

    def validate_full_data(
        self,
        session_id: str,
        expected_revision: int,
        name: str | None = None,
        data: bytes | None = None,
        *,
        encoding: str | None = None,
        delimiter: str | None = None,
        sheet: str | int | None = None,
    ) -> IntakeSession:
        """Validate an upload, or the original source when it was declared full data."""
        self._require_writable()
        session = self.load(session_id)
        if session.revision != expected_revision:
            raise ValueError("方案已变化，请先查看最新预览与全量报告。")
        if session.confirmed_revision is None:
            raise ValueError("请先确认样例的业务含义与转换预览，再验证全量数据。")
        if session.analysis and session.analysis.composition:
            if name is not None or data is not None:
                raise ValueError(
                    "当前方案使用组合步骤，请按资料别名提供全量来源，不能把组合结果当原始来源上传。"
                )
            return self.validate_full_sources(session_id, expected_revision)
        if name is None and data is None and session.source.scope == "full":
            raw_source = (session.sources or {"main": session.source})["main"]
            name = raw_source.name
            original = (
                self.root / session_id / "sources" / f"{raw_source.digest}.{raw_source.format}"
            )
            if not original.exists():
                original = self.root / session_id / f"source.{raw_source.format}"
            data = original.read_bytes()
            if hashlib.sha256(data).hexdigest() != raw_source.digest:
                raise ValueError("已保存的全量来源内容异常，请重新提供原始资料。")
            encoding = encoding or raw_source.encoding or None
            delimiter = delimiter or raw_source.delimiter or None
            # 原文件按 Excel 的某个 sheet 读入过:sheet 选择随来源持久化,复用时沿用,
            # 用户显式传入的 --sheet 优先。
            if sheet is None:
                sheet = raw_source.sheet or None
        if name is None or data is None:
            raise ValueError("请提供本次任务的全量文件；原文件只声明为样例，不能自动当作全量。")
        source = read_source(
            name, data, scope="full", encoding=encoding, delimiter=delimiter, sheet=sheet
        )
        original_source = source
        adapted = None
        adapter_error = None
        if session.analysis and session.analysis.adapter:
            from src.workbench.adapters import AdapterRecipe, apply_adapter

            try:
                adapted = apply_adapter(
                    source,
                    AdapterRecipe.model_validate(session.analysis.adapter),
                    require_source_example=False,
                )
                source = adapted.source
            except ValueError as exc:
                adapter_error = str(exc)
        session.full_data = validate_full_source(session, source)
        session.full_data.sources = {"main": original_source}
        if adapted:
            session.full_data.adapter_report = adapted.model_dump(exclude={"source"})
        if adapter_error:
            from src.workbench.intake_models import FullDataIssue

            session.full_data.adapter_report = {
                "validation": {"status": "failed", "error": adapter_error}
            }
            session.full_data.issues.append(
                FullDataIssue(code="adapter_failed", severity="blocking", message=adapter_error)
            )
            session.full_data.status = "needs_revision"
        session.dataset = None
        session.training_preflight = None
        directory = self.root / session_id / "full"
        directory.mkdir(exist_ok=True)
        path = directory / f"{original_source.digest}.{original_source.format}"
        try:
            with path.open("xb") as handle:
                handle.write(data)
        except FileExistsError:
            if path.read_bytes() != data:
                raise ValueError("已保存来源内容异常，未覆盖原始资料。") from None
        return self._save(session, session.revision)

    def confirm_full_data(
        self, session_id: str, expected_revision: int, row_ids: list[str] | None = None
    ) -> IntakeSession:
        """Record review of this full-data report; this does not authorize training."""
        self._require_writable()
        session = self.load(session_id)
        if session.revision != expected_revision:
            raise ValueError("全量报告或方案已变化，请先查看最新结果。")
        report = session.full_data
        if next_action(session) != "review_full_data" or report is None or report.preview is None:
            raise ValueError("全量方案仍有未解决的问题或已失效，不能确认；请先处理问题并重新验证。")
        known = {r.row_id for r in report.preview.rows}
        chosen = set(row_ids) if row_ids is not None else known
        if not chosen or chosen - known:
            raise ValueError("请指定已经查看的有效全量预览行。")
        mature_ids = _mature_ready_ids(report.preview, session.analysis.recipe)
        if not chosen & mature_ids:
            raise ValueError("请至少核对一条已有真实答案且标签窗口成熟的全量记录。")
        report.confirmed_examples = [
            BusinessExample(row_id=r.row_id, expected_input=r.input, expected_target=r.target)
            for r in report.preview.rows
            if r.row_id in chosen & mature_ids
        ]
        report.confirmed_revision = session.revision
        report.status = "confirmed"
        return self._save(session, session.revision)

    def materialize_dataset(
        self,
        session_id: str,
        expected_revision: int,
        *,
        name: str | None = None,
        registry_root: str | Path | None = None,
        validation_fraction: float = 0.1,
        test_fraction: float = 0.1,
        seed: int = 42,
        independent_rows_confirmed: bool = False,
        evaluation_suite: dict | None = None,
    ) -> IntakeSession:
        """Publish confirmed full data; the resulting config still needs preflight."""
        self._require_writable()
        session = self.load(session_id)
        if session.revision != expected_revision:
            raise ValueError("方案或全量报告已变化，请查看最新结果后再生成分区。")
        session.dataset = materialize_dataset(
            session,
            registry_root=registry_root if registry_root is not None else self.root / "datasets",
            name=name if name is not None else f"intake-{session_id}",
            validation_fraction=validation_fraction,
            test_fraction=test_fraction,
            seed=seed,
            independent_rows_confirmed=independent_rows_confirmed,
            evaluation_suite=evaluation_suite,
        )
        session.training_preflight = None
        saved = self._save(session, session.revision)
        return self._attach_label_verification(saved)

    def start_label_verification(
        self, session_id: str, expected_revision: int, *, sample_size: int = 5
    ) -> dict:
        """Sample labelled rows and hide their answers; the user must reproduce them."""
        self._require_writable()
        session = self.load(session_id)
        if session.revision != expected_revision:
            raise ValueError("任务已更新，请读取最新结果后再开始盲标核验。")
        report = session.full_data
        if report is None or report.status != "confirmed" or report.preview is None:
            raise ValueError("请先确认全量数据，再进行盲标核验。")
        if type(sample_size) is not int or sample_size < 1 or sample_size > 50:
            raise ValueError("抽样数量必须是 1 到 50 之间的整数。")
        labelled = [row for row in report.preview.rows if row.target is not None]
        if not labelled:
            raise ValueError("当前全量预览没有已标注的行，无法核验。")
        source_view_digest = _label_binding(session, report)
        binding = source_view_digest + report.approved_recipe_digest
        by_id = {row.row_id: row for row in labelled}
        with self._connect() as connection:
            # 抽题与待答复用共享写锁，刷新或并发调用不会发出多个同题挑战。
            connection.execute("BEGIN IMMEDIATE")
            exposed = self._revealed_label_inputs(
                connection, session, by_id, source_view_digest=source_view_digest
            )
            pending = connection.execute(
                "SELECT verification_id, sample_size, seed, row_ids, result FROM label_verifications "
                "WHERE session_id=? AND full_source_digest=? AND recipe_digest=? "
                "AND status='pending' ORDER BY created_at DESC, rowid DESC",
                (session.session_id, source_view_digest, report.approved_recipe_digest),
            ).fetchall()
            active = None
            for candidate in pending:
                ids = json.loads(candidate[3])
                inputs = [by_id[identity].input for identity in ids if identity in by_id]
                if (
                    active is None
                    and len(inputs) == len(ids)
                    and len(set(inputs)) == len(inputs)
                    and not exposed.intersection(inputs)
                ):
                    active = candidate
                else:
                    connection.execute(
                        "UPDATE label_verifications SET status='stale' WHERE verification_id=?",
                        (candidate[0],),
                    )
            # 重复输入只是一道题，不能靠重复行抬高独立核验题数。
            independent: dict[str, PreviewRow] = {}
            for labelled_row in labelled:
                if labelled_row.input not in exposed:
                    independent.setdefault(labelled_row.input, labelled_row)
            unseen = list(independent.values())
            if active is not None:
                verification_id, size, seed, ids_json, metadata = active
                rows = [by_id[identity] for identity in json.loads(ids_json)]
                metadata = json.loads(metadata) if metadata else {}
                requested = metadata.get("requested_sample_size", size)
                available = metadata.get("available_questions", len(unseen))
            else:
                if not unseen:
                    raise ValueError(
                        "没有尚未揭示答案的独立题目，盲标证据不足；不能照抄已公布答案重验。"
                        "请补充尚未公布答案的新输入；更换文件、行号、标签或配方不会恢复旧题的盲标资格。"
                        "标签修正可以交给未看过答案的业务人员独立复核，但本人的旧题不能当作新盲标证据。"
                    )
                completed = connection.execute(
                    "SELECT COUNT(*) FROM label_verifications "
                    "WHERE session_id=? AND full_source_digest=? AND recipe_digest=? "
                    "AND status='completed'",
                    (session.session_id, source_view_digest, report.approved_recipe_digest),
                ).fetchone()[0]
                seed = (
                    zlib.crc32(binding.encode("utf-8"))
                    if completed == 0
                    else zlib.crc32(f"{binding}:{completed + 1}".encode())
                )
                requested, available = sample_size, len(unseen)
                size = min(requested, available)
                rows = [unseen[index] for index in _stratified_sample(unseen, size, seed)]
                verification_id = uuid4().hex
                connection.execute(
                    "INSERT INTO label_verifications VALUES (?,?,?,?,?,?,?,?,?,?,?)",
                    (
                        verification_id,
                        session.session_id,
                        source_view_digest,
                        report.approved_recipe_digest,
                        size,
                        seed,
                        json.dumps([row.row_id for row in rows]),
                        "pending",
                        None,
                        json.dumps(
                            {"requested_sample_size": requested, "available_questions": available}
                        ),
                        datetime.now(timezone.utc).isoformat(),
                    ),
                )
        mode = _blind_verification_mode(session)
        if mode == "review":
            items = [
                {"row_id": row.row_id, "input": row.input, "answer": row.target} for row in rows
            ]
        else:
            items = [{"row_id": row.row_id, "input": row.input} for row in rows]
        return {
            "verification_id": verification_id,
            "mode": mode,
            "sample_size": size,
            "requested_sample_size": requested,
            "seed": seed,
            "items": items,
            "evidence_note": sample_evidence_note(size),
            # 选择的强度没有被满足时如实说明,不静默按更小的样本量缩水。
            **(
                {
                    "shortfall_note": (
                        f"尚未揭示答案的独立题目只有 {available} 条，不足你选择的 {requested} 条——"
                        "已排除公布过答案的题目，重复输入只算一道；本轮按剩余全部独立题目抽取。"
                    )
                }
                if size < requested
                else {}
            ),
            "note": (
                (
                    "开放文本答案无法逐字复现，本任务采用逐条审阅：题目连同数据中的答复一起出示，"
                    "由你逐条裁决「该答复是否符合业务」。审阅过的行计入已揭示，不能复用作复现式盲标。"
                )
                if mode == "review"
                else (
                    "请仅根据输入作答，不要查看数据中的现有答案；答案不会随题目显示。"
                    "重新核验会换一组题：排除此任务历史上公布过答案的输入，重复输入只算一道。"
                    "更换文件、行号、标签或配方不会恢复旧题的盲标资格。"
                )
            )
            + "尚未提交时再次抽题会复用当前题目和原抽样数量。",
        }

    @staticmethod
    def _revealed_label_inputs(
        connection: sqlite3.Connection,
        session: IntakeSession,
        by_id: dict[str, PreviewRow],
        *,
        source_view_digest: str | None = None,
    ) -> set[str]:
        """Keep exposure across task revisions; labels and row IDs are not question identities.

        Historical results contain the displayed input but not the instruction. Conservatively
        reserve that exact input throughout the session, including when instructions change.
        """
        report = session.full_data
        if report is None:
            raise ValueError("当前全量资料缺失，无法核验盲标题目的暴露历史。")
        current_view_digest = source_view_digest or _label_binding(session, report)
        completed = connection.execute(
            "SELECT row_ids,result,full_source_digest,recipe_digest FROM label_verifications "
            "WHERE session_id=? AND status='completed'",
            (session.session_id,),
        ).fetchall()
        exposed = set()
        for identities, result_json, source_digest, recipe_digest in completed:
            result = json.loads(result_json) if result_json else {}
            items = {item.get("row_id"): item for item in result.get("items", [])}
            for identity in json.loads(identities):
                displayed = items.get(identity, {}).get("input")
                if isinstance(displayed, str):
                    exposed.add(displayed)
                elif (
                    source_digest == current_view_digest
                    and recipe_digest == report.approved_recipe_digest
                    and identity in by_id
                ):
                    # Older records without input can only be reconstructed from their own binding.
                    exposed.add(by_id[identity].input)
                else:
                    raise ValueError(
                        "历史盲标记录缺少已揭示题目的输入，无法核验跨版本暴露；"
                        "不能把旧题重新认作独立盲题，请恢复完整核验记录。"
                    )
        return exposed

    def submit_label_verification(
        self, session_id: str, verification_id: str, answers: dict[str, str]
    ) -> dict:
        """Compare the user's blind answers with the data labels; verdict gates training."""
        self._require_writable()
        session = self.load(session_id)
        with self._connect() as connection:
            row = connection.execute(
                "SELECT session_id, full_source_digest, recipe_digest, row_ids, status "
                "FROM label_verifications WHERE verification_id=?",
                (verification_id,),
            ).fetchone()
        if row is None or row[0] != session.session_id:
            raise ValueError("找不到这个任务的盲标核验。")
        stored_session, full_digest, recipe_digest, row_ids_json, status = row
        if status != "pending":
            raise ValueError("该盲标核验已提交过结论，请开始新的核验。")
        report = session.full_data
        source_view_digest = _label_binding(session, report) if report else None
        if (
            report is None
            or not full_data_is_current(session)
            or source_view_digest != full_digest
            or report.approved_recipe_digest != recipe_digest
        ):
            with self._connect() as connection:
                connection.execute(
                    "UPDATE label_verifications SET status='stale' WHERE verification_id=?",
                    (verification_id,),
                )
            raise ValueError("资料或处理方案已变化，本次核验失效；请重新开始盲标核验。")
        row_ids = json.loads(row_ids_json)
        if not isinstance(answers, dict) or set(answers) != set(row_ids):
            raise ValueError(f"请恰好对抽样的 {len(row_ids)} 条作答，不能多答或漏答。")
        mode = _blind_verification_mode(session)
        if mode == "review":
            if any(answers[row_id].strip() not in {"是", "否"} for row_id in row_ids):
                raise ValueError(
                    "开放答复采用逐条审阅：每条请选择「是」或「否」，判断数据中的答复是否符合业务。"
                )
        elif any(not isinstance(value, str) or not value.strip() for value in answers.values()):
            raise ValueError("每条都需要作答；无法判断时请照实填写，不要留空。")
        by_id = {preview_row.row_id: preview_row for preview_row in report.preview.rows}
        items, matched = [], 0
        for row_id in row_ids:
            target = by_id[row_id].target
            submitted = answers[row_id].strip()
            if mode == "review":
                match = submitted == "是"
                matched += match
                items.append(
                    {
                        "row_id": row_id,
                        "input": by_id[row_id].input,
                        "stored_answer": target,
                        "judgment": submitted,
                        "match": match,
                    }
                )
                continue
            match = submitted == target
            matched += match
            items.append(
                {
                    "row_id": row_id,
                    "input": by_id[row_id].input,
                    "submitted_answer": submitted,
                    "data_label": target,
                    "match": match,
                }
            )
        verdict = "verified" if matched == len(row_ids) else "insufficient_agreement"
        result = {
            "mode": mode,
            "sample_size": len(row_ids),
            "matched": matched,
            "agreement": matched / len(row_ids),
            "agreement_lower_bound": wilson_lower_bound(matched, len(row_ids)),
            "evidence_note": agreement_evidence_note(matched, len(row_ids)),
            "items": items,
            "verdict_note": (
                (
                    "抽样行全部经业务审阅认可：开放答复的监督信号由你逐条确认符合业务。"
                    if mode == "review"
                    else "抽样行全部一致：监督信号的业务含义经用户独立复现。"
                )
                if verdict == "verified"
                else "存在不一致：数据标签与业务理解有分歧，请逐条核对原因（标签错误、歧义或任务定义不清），修正后重新核验。"
            ),
        }
        # 三因分辨行只在存在不一致时落进记录（通过态与早期存档没有该键,如实缺席）。
        known_labels = {preview_row.target for preview_row in report.preview.rows}
        triage = mismatch_triage_lines(items, known_labels=known_labels)
        if triage:
            result["mismatch_triage"] = triage
        with self._connect() as connection:
            # 暴露检查与写入同一事务：旧版或并发预发出的重叠挑战不能用公布答案通过。
            connection.execute("BEGIN IMMEDIATE")
            current_status = connection.execute(
                "SELECT status FROM label_verifications WHERE verification_id=?",
                (verification_id,),
            ).fetchone()[0]
            if current_status != "pending":
                raise ValueError("该盲标核验已提交过结论或失效，请读取最新核验。")
            exposed = self._revealed_label_inputs(
                connection, session, by_id, source_view_digest=source_view_digest
            )
            inputs = [by_id[identity].input for identity in row_ids]
            if len(set(inputs)) != len(inputs) or exposed.intersection(inputs):
                raise ValueError(
                    "本次题目包含已公布答案的输入或重复题目，不能作为独立盲标证据；"
                    "请重新抽取尚未揭示答案的题目，题库耗尽时补充资料或修正监督信号。"
                )
            connection.execute(
                "UPDATE label_verifications SET status='completed', verdict=?, result=? "
                "WHERE verification_id=?",
                (verdict, json.dumps(result, ensure_ascii=False), verification_id),
            )
        refreshed = self.load(session_id)
        return refreshed.label_verification

    def add_source(
        self,
        session_id: str,
        expected_revision: int,
        alias: str,
        name: str,
        data: bytes,
        *,
        scope: Literal["sample", "full"] = "sample",
        encoding: str | None = None,
        delimiter: str | None = None,
        sheet: str | int | None = None,
    ) -> IntakeSession:
        self._require_writable()
        session = self.load(session_id)
        if session.revision != expected_revision:
            raise ValueError("资料已更新，请读取最新任务后再添加。")
        if not re.fullmatch(r"[\w-]+", alias):
            raise ValueError("资料别名请使用文字、数字、下划线或短横线。")
        source = read_source(
            name, data, scope=scope, encoding=encoding, delimiter=delimiter, sheet=sheet
        )
        sources = session.sources or {"main": session.source}
        sources[alias] = source
        session.sources = sources
        if session.full_data is not None:
            stored = session.full_data.sources.get(alias)
            if source.scope == "full":
                # 用户已明确声明新视图为全量，保留此视图供重新验证；不覆盖其他来源。
                session.full_data.sources[alias] = source
            elif stored is not None and source_view_digest(stored) != source_view_digest(source):
                # 相同字节也可能因工作表、解码或分隔符不同而解析出不同数据。
                # 原视图不能继续冒充用户刚选择的样例；样例也不能自动作为全量。
                session.full_data.sources.pop(alias)
        session.source = sources["main"]
        session.profile = profile_source(session.source)
        session.composition_report = None
        session.adapter_report = None
        session.previous_analysis = session.analysis or session.previous_analysis
        session.analysis = None
        session.preview = None
        session.confirmed_revision = None
        session.dataset = None
        session.training_preflight = None
        if session.full_data:
            session.full_data.status = "stale"
            session.full_data.confirmed_revision = None
        directory = self.root / session_id / "sources"
        directory.mkdir(exist_ok=True)
        path = directory / f"{source.digest}.{source.format}"
        if path.exists():
            if path.read_bytes() != data:
                raise ValueError("已保存来源内容异常，未覆盖原始资料。")
        else:
            with path.open("xb") as handle:
                handle.write(data)
        return self._save(session, session.revision)

    def validate_full_sources(
        self,
        session_id: str,
        expected_revision: int,
        files: dict[str, tuple[str, bytes]] | None = None,
        *,
        sheets: dict[str, str | int | None] | None = None,
    ) -> IntakeSession:
        """Validate every composed full source; ``sheets`` names each Excel's worksheet.

        ``sheets`` 按资料别名指定各自 Excel 的 sheet（名称或 1 起始序号），与
        ``files`` 一一对应；不传时全部读第一个 sheet，行为与此前完全一致。
        """
        self._require_writable()
        from src.workbench.composition import CompositionRecipe, compose_sources, required_sources
        from src.workbench.intake_models import FullDataIssue

        session = self.load(session_id)
        if session.revision != expected_revision:
            raise ValueError("方案已更新，请查看最新方案后再验证全量来源。")
        if (
            not session.analysis
            or not session.analysis.composition
            or session.confirmed_revision is None
        ):
            raise ValueError("请先确认组合方案及真实样例预览。")
        recipe = CompositionRecipe.model_validate(session.analysis.composition)
        needed = required_sources(recipe)
        if files is not None:
            if needed - set(files):
                raise ValueError(f"缺少这些全量来源：{sorted(needed - set(files))}")
            if set(files) - needed:
                raise ValueError(
                    f"组合方案不需要这些资料：{sorted(set(files) - needed)}；"
                    "请只提供方案所需的每份全量资料。"
                )
            specified = sheets or {}
            if set(specified) - set(files):
                raise ValueError(
                    f"sheet 指定包含未提供的资料：{sorted(set(specified) - set(files))}"
                )
            sources = {
                alias: read_source(name, data, scope="full", sheet=specified.get(alias))
                for alias, (name, data) in files.items()
            }
        elif sheets:
            raise ValueError("sheet 指定需要同时提供各份资料文件；复用已存全量来源不会重新读取。")
        else:
            sources = (
                session.full_data.sources
                if session.full_data and session.full_data.sources
                else session.sources
            )
            unusable = sorted(
                alias for alias in needed if alias not in sources or sources[alias].scope != "full"
            )
            if unusable:
                raise ValueError(
                    f"缺少可复用的全量资料：{'、'.join(unusable)}。"
                    "请提供组合方案所需的每份全量资料，不能将样例自动当作全量。"
                )
        composed = compose_sources(sources, recipe)
        full_source = composed.source
        adapted = None
        adapter_error = None
        if composed.can_confirm and session.analysis.adapter:
            from src.workbench.adapters import AdapterRecipe, apply_adapter

            try:
                adapted = apply_adapter(
                    full_source,
                    AdapterRecipe.model_validate(session.analysis.adapter),
                    require_source_example=False,
                )
                full_source = adapted.source
            except ValueError as exc:
                adapter_error = str(exc)
        report = validate_full_source(session, full_source)
        if adapted:
            report.adapter_report = adapted.model_dump(exclude={"source"})
        if adapter_error:
            report.adapter_report = {"validation": {"status": "failed", "error": adapter_error}}
            report.issues.append(
                FullDataIssue(code="adapter_failed", severity="blocking", message=adapter_error)
            )
            report.status = "needs_revision"
        report.sources = sources
        report.composition_report = composed.model_dump(exclude={"source"})
        report.issues.extend(
            FullDataIssue(
                code=f"composition_{issue.code}",
                severity=issue.severity,
                message=issue.message,
                row_ids=getattr(issue, "row_ids", []),
            )
            for issue in composed.issues
        )
        if not composed.can_confirm:
            report.status = "needs_revision"
        if files:
            directory = self.root / session_id / "sources"
            directory.mkdir(exist_ok=True)
            for alias, (_, data) in files.items():
                path = directory / f"{sources[alias].digest}.{sources[alias].format}"
                if path.exists():
                    if path.read_bytes() != data:
                        raise ValueError("已保存来源内容异常，未覆盖原始资料。")
                else:
                    with path.open("xb") as handle:
                        handle.write(data)
        session.full_data = report
        session.dataset = None
        session.training_preflight = None
        return self._save(session, session.revision)

    def preflight_training(
        self,
        session_id: str,
        expected_revision: int,
        tokenizer: object,
        max_length: int,
        *,
        sft_protocol: str = "alpaca_full_prompt_v1",
    ) -> IntakeSession:
        self._require_writable()
        from src.workbench.training_preflight import preflight_dataset

        session = self.load(session_id)
        if session.revision != expected_revision:
            raise ValueError("数据或方案已更新，请读取最新版本后再检查。")
        session.training_preflight = preflight_dataset(
            session, tokenizer, max_length, sft_protocol=sft_protocol
        )
        return self._save(session, session.revision)


def contrast_streak_banner(status: dict | None) -> str:
    """对比核验连胜档位句:页面横幅与 CLI 提示同源同词汇的唯一出处。

    三档如实分述:一轮对还差一轮(二连对才算真正看清,防瞎蒙)、二连对达标、
    三轮及以上连胜(经多组不同题目反复配对核对);最近配错点名盲点头风险。
    尚未核验返回空串,由调用方给各自的入口语,不在此编造档位。
    While the sample has no unused question (contrast_question_note is not empty), 「不同的题」
    and 「多组不同题目」 do not hold: the one-round sentence carries the note inside it, a
    streak whose rounds all asked one question becomes one sentence saying so, and a streak
    that mixed new and repeated questions says how many rounds repeated one.
    """
    if status is None or status.get("verdict") not in ("verified", "mismatch"):
        return ""
    if status["verdict"] == "mismatch":
        return "上次配对有误——此前的确认可能是盲点头；请重新查看预览。" + contrast_question_note(
            status
        )
    streak = status.get("streak", 0)
    if streak < 1:
        return ""  # verified 但连胜计数缺失:不编造档位
    if streak >= 2 and status.get("distinct_questions") == 1:
        # "经多组不同题目" would be false: every round of the streak asked the same question.
        label = "二连对" if streak == 2 else f"{streak}轮连胜"
        scope = "样例中答案不同的输入只有两条，这" if status.get("question_pool") == 1 else "这"
        return f"对比核验{label}：{scope} {streak} 轮题目相同；不能排除第一次是碰巧蒙对。"
    if streak >= 3:
        distinct = status.get("distinct_questions")
        if isinstance(distinct, int) and distinct < streak:
            # Some rounds repeated a question: "repeatedly with different questions" overstates it.
            return (
                f"对比核验{streak}轮连胜：转换的业务含义经{distinct}组不同题目配对核对，"
                f"其中{streak - distinct}轮重复了旧题。"
            )
        return f"对比核验{streak}轮连胜：转换的业务含义经多组不同题目反复配对核对。"
    if streak == 2:
        return "对比核验二连对：转换的业务含义经两组不同题目配对核对。"
    note = contrast_question_note(status)
    if note:
        return f"第一轮配对正确。{note}再配对一次即完成对比核验。"
    return "第一轮配对正确。再配一组不同的题(二连对)完成对比核验——防止碰巧蒙对。"


def contrast_question_note(status: dict | None) -> str:
    """Why one more pairing round adds no evidence; "" while an unused question exists.

    Shared by the page banner, the optional-round caption and the CLI. That the next
    round repeats a question is a property of the sample and opens the note whatever the
    last verdict was. What the repeat is worth depends on it: after a correct round it
    cannot rule out a lucky first answer, and after a wrong one the correct pairing is
    already on record (the history table and the submit result list it). Status values
    without pool fields predate the count and stay unqualified.
    """
    if not status or status.get("unused_questions") != 0:
        return ""
    one_question = status.get("question_pool") == 1
    if status.get("verdict") == "mismatch":
        return (
            "样例中答案不同的输入只有两条，下一组题会与这一组相同（无法换题）；"
            if one_question
            else "样例能出的题都已配过，下一组题会与之前某一组相同（无法换题）；"
        ) + "刚配错的那一轮已显示正确答案，重复这道题配对正确不能说明已看清含义。"
    if one_question:
        return (
            "样例中答案不同的输入只有两条，下一组题会与这一组相同（无法换题）；"
            "重复同一组题不能排除之前答对是碰巧蒙对。"
        )
    return (
        "样例能出的题都已配过，下一组题会与之前某一组相同（无法换题）；"
        "重复旧题不能排除之前答对是碰巧蒙对。"
    )
