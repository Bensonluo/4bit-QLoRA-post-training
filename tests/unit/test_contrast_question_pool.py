"""The pairing check only claims what the sample let the user do.

"Two verified rounds in a row" rules out a lucky first guess only when the
second round is a different question. A two-row sample has exactly one
question, so every round is the same pair; the built-in demo sample is such a
case. The product used to draw later rounds by seed alone (repeating a question
even when unused ones existed) and to report "经两组不同题目配对核对"
regardless. Now a round prefers a question no completed round used, and the
page says when the next round can only repeat an old question. The CLI lines
are pinned in test_contrast_cli.py.
"""

import random
import zlib

import pytest

from src.workbench.intake_models import PreviewRow
from src.workbench.intake_service import (
    IntakeService,
    _draw_contrast_pair,
    _seeded_pair,
    _unused_contrast_pairs,
    contrast_question_note,
    contrast_streak_banner,
)
from tests.unit.test_data_intake import CSV, RICH_CSV, analysis

pytest.importorskip("streamlit")

from tests.unit import test_data_intake_ui as intake_ui  # noqa: E402

data_page = intake_ui.data_page

# Three rows, two answer-distinct pairs: (a1, b) and (a2, b).
TWO_QUESTIONS = (
    "编号,客户描述,类别,处理结果\n"
    "101,把手松动,质量,维修\n102,把手断裂,质量,换新\n103,配送延迟,物流,补偿\n"
).encode()


def _store(tmp_path, content, salt=""):
    """An analysed task; `salt` changes the content, hence the binding and the round seeds."""
    service = IntakeService(tmp_path / "intake")
    if salt:
        content = content.replace("松动".encode(), f"松动{salt}".encode(), 1)
    session = service.create("根据客户首次描述预测类别", "工单.csv", content)
    return service, service.apply_analysis(session, analysis())


def _round(service, session, verdict="verified"):
    """Play one round to the end; returns the question as the pair of row ids asked."""
    pending = service.start_contrast_check(session.session_id, session.revision)
    targets = {row.row_id: row.target for row in service.load(session.session_id).preview.rows}
    if verdict == "verified":
        mapping = {item["row_id"]: targets[item["row_id"]] for item in pending["items"]}
    else:
        first, second = (item["row_id"] for item in pending["items"])
        mapping = {first: targets[second], second: targets[first]}
    service.submit_contrast_check(session.session_id, pending["check_id"], mapping)
    return frozenset(item["row_id"] for item in pending["items"])


def test_rounds_use_every_unused_question_before_repeating(tmp_path):
    service, session = _store(tmp_path, TWO_QUESTIONS)
    assert service.contrast_check_status(session.session_id) is None, "no round yet"

    first = _round(service, session)
    status = service.contrast_check_status(session.session_id)
    assert status["question_pool"] == 2
    assert status["unused_questions"] == 1

    second = _round(service, session)
    assert second != first, "an unused question existed, so round two must be a new one"
    status = service.contrast_check_status(session.session_id)
    assert status["unused_questions"] == 0
    assert status["distinct_questions"] == 2
    assert (
        contrast_streak_banner(status) == "对比核验二连对：转换的业务含义经两组不同题目配对核对。"
    )

    third = _round(service, session)
    assert third in {first, second}, "both questions are used: a repeat is the only option left"
    status = service.contrast_check_status(session.session_id)
    assert status["streak"] == 3 and status["distinct_questions"] == 2
    assert contrast_streak_banner(status) == (
        "对比核验3轮连胜：转换的业务含义经2组不同题目配对核对，其中1轮重复了旧题。"
    ), "a round that repeated a question is not another different question"
    assert contrast_question_note(status) == (
        "样例能出的题都已配过，下一组题会与之前某一组相同（无法换题）；"
        "重复旧题不能排除之前答对是碰巧蒙对。"
    )


def test_an_unused_question_is_preferred_whatever_the_seed(tmp_path):
    """Two questions and a seeded draw: a repeat would be a coin flip per binding."""
    repeated = []
    for salt in range(12):
        service, session = _store(tmp_path / str(salt), TWO_QUESTIONS, salt=str(salt))
        first = _round(service, session)
        repeated.append(_round(service, session) == first)
    assert repeated == [False] * 12


def test_large_sample_does_not_list_every_question_and_still_avoids_a_repeat(tmp_path, monkeypatch):
    """Above the listing limit the round builds an unused question pair instead of listing them."""
    import src.workbench.intake_service as service_module

    monkeypatch.setattr(service_module, "_CONTRAST_LISTED_ROWS", 2)
    repeated = []
    for salt in range(12):
        service, session = _store(tmp_path / str(salt), TWO_QUESTIONS, salt=str(salt))
        first = _round(service, session)
        repeated.append(_round(service, session) == first)
    assert repeated == [False] * 12


def _rows(*targets: str) -> list[PreviewRow]:
    """One labelled row per target, in the given order."""
    return [
        PreviewRow(
            row_id=f"r{index:06d}",
            original={},
            input=f"描述 {index}",
            target=target,
            group={},
            status="ready",
        )
        for index, target in enumerate(targets)
    ]


def _skewed(rows: int) -> list[PreviewRow]:
    """`rows` labelled rows of which one carries the other answer: `rows - 1` questions."""
    return _rows(*(["质量"] * (rows - 1) + ["物流"]))


def test_large_skewed_sample_never_repeats_while_a_question_is_unused():
    """Nearly every seeded draw lands on a same-answer pair, so the draw alone would repeat."""
    labelled = _skewed(100)
    repeats = []
    for salt in range(300):
        used: set[frozenset[str]] = set()
        for round_number in (1, 2, 3):
            seed = zlib.crc32(f"{salt}:{round_number}".encode())
            first, second = _draw_contrast_pair(labelled, used, seed)
            assert labelled[first].target != labelled[second].target
            pair = frozenset((labelled[first].row_id, labelled[second].row_id))
            repeats.append(pair in used)
            used.add(pair)
    assert not any(repeats), f"{sum(repeats)} of {len(repeats)} rounds repeated a used question"


def test_large_sample_repeats_only_once_every_question_is_used():
    labelled = _skewed(65)  # 64 questions
    every = {frozenset((row.row_id, labelled[-1].row_id)) for row in labelled[:-1]}
    for salt in range(60):
        first, second = _draw_contrast_pair(labelled, every, salt)
        assert labelled[first].target != labelled[second].target
        assert frozenset((labelled[first].row_id, labelled[second].row_id)) in every


def test_large_sample_picks_the_partner_by_seed_not_by_position():
    """Every unused question contains the first row: the question must still follow the seed."""
    targets = ["质量", "物流"] * 50
    labelled = _rows(*targets)
    holder = labelled[0].row_id
    used = {
        frozenset((left.row_id, right.row_id))
        for left in labelled
        for right in labelled
        if left.target != right.target and holder not in (left.row_id, right.row_id)
    }
    asked = set()
    for salt in range(40):
        first, second = _draw_contrast_pair(labelled, used, salt)
        assert holder in {labelled[first].row_id, labelled[second].row_id}, (
            "every unused question contains the holder row"
        )
        asked.add((labelled[first].row_id, labelled[second].row_id))
    assert len(asked) >= 5, f"40 rounds asked only {len(asked)} different questions"


def test_a_fresh_seeded_draw_is_the_question_of_the_round():
    """A small sample, nothing used, and the round's own draw is a question: that pair is asked.

    The answers alternate, so a seeded pick among the unused questions is another
    pair for most seeds: the round asks the pair it drew, not any unused one.
    """
    labelled = _rows(*["质量", "物流"] * 4)  # eight rows, sixteen questions
    size = len(labelled)
    fresh: dict[int, tuple[int, int]] = {}
    for seed in range(90):
        first, second = random.Random(seed).sample(range(size), 2)
        if labelled[first].target != labelled[second].target:
            fresh[seed] = (first, second)
    assert len(fresh) >= 20, "the sample needs enough seeds whose draw is answer-distinct"
    assert any(first > second for first, second in fresh.values()), "the draw comes in either order"

    for seed, (first, second) in fresh.items():
        asked = _draw_contrast_pair(labelled, set(), seed)
        assert asked == (min(first, second), max(first, second)), (
            "the question of the seed, ascending"
        )
        assert asked == _seeded_pair(random.Random(seed), size)


def test_a_small_sample_draws_its_unused_question_by_seed():
    """The round's own draw is not an unused question: a seeded pick among the unused ones is asked."""
    labelled = _skewed(6)
    size = len(labelled)
    used = {frozenset((labelled[0].row_id, labelled[-1].row_id))}  # four questions left
    unused = _unused_contrast_pairs(labelled, used)
    assert len(unused) == 4
    redirected: set[tuple[int, int]] = set()
    for seed in range(60):
        first, second = _seeded_pair(random.Random(seed), size)
        if labelled[first].target != labelled[second].target and (
            frozenset((labelled[first].row_id, labelled[second].row_id)) not in used
        ):
            continue  # a fresh draw of its own: the case of the test above
        asked = _draw_contrast_pair(labelled, used, seed)
        assert asked == random.Random(seed).choice(unused), "the pick follows the round's seed"
        redirected.add(asked)
    assert len(redirected) >= 2, f"60 rounds asked only {len(redirected)} of the four questions"
    assert redirected <= set(unused), "a question that was already asked is not asked back"


def _holder_sample() -> list[PreviewRow]:
    """76 rows of three answers; the last row is the only one with several free questions."""
    targets = ["质量"] * 50 + ["物流"] * 25 + ["其他"]
    return _rows(*targets)


def test_large_sample_draws_the_partner_of_a_row_with_several_free_questions(monkeypatch):
    """Five unused questions share one row: its partner follows the seed, not the row order."""
    import src.workbench.intake_service as service_module

    labelled = _holder_sample()
    holder = labelled[-1].row_id
    used = {
        frozenset((left.row_id, right.row_id))
        for left in labelled
        for right in labelled
        if left.target != right.target and holder not in (left.row_id, right.row_id)
    }
    # The holder is already paired with every row of the second answer and with the first
    # 45 of the 50 rows of the first answer.
    used |= {frozenset((holder, row.row_id)) for row in labelled[50:75]}
    used |= {frozenset((holder, row.row_id)) for row in labelled[:45]}
    assert len(used) == 50 * 25 + 25 + 45
    # The holder is drawn as `first` in every round. Left to the seed, `first` varies too:
    # drawn as one of its five candidates, the holder is its only fresh partner, and the
    # questions would differ by seed even if the partner were taken in row order.
    monkeypatch.setattr(service_module, "_open_rows", lambda rows, questions: [len(labelled) - 1])

    partners = set()
    for salt in range(600):
        first, second = _draw_contrast_pair(labelled, used, salt)
        assert labelled[first].target != labelled[second].target
        question = frozenset((labelled[first].row_id, labelled[second].row_id))
        assert question not in used, "a round never repeats while a question is unused"
        if holder in question:
            partners.add(next(iter(question - {holder})))
    assert len(partners) >= 3, f"the holder met {len(partners)} different rows in 600 rounds"


def test_a_row_listed_open_without_a_free_partner_falls_back_instead_of_raising(monkeypatch):
    """`_open_rows` promises each row it lists a fresh partner; a broken promise must not crash."""
    import src.workbench.intake_service as service_module

    labelled = _skewed(100)
    every = {frozenset((row.row_id, labelled[-1].row_id)) for row in labelled[:-1]}
    monkeypatch.setattr(service_module, "_open_rows", lambda rows, questions: [0])
    for salt in range(5):
        first, second = _draw_contrast_pair(labelled, every, salt)
        assert labelled[first].target != labelled[second].target


def test_a_streak_that_mixed_new_and_repeated_questions_says_how_many_repeated():
    """Three correct rounds over two questions are not "different questions, repeatedly"."""
    mixed = {"verdict": "verified", "streak": 3, "distinct_questions": 2}
    assert contrast_streak_banner(mixed) == (
        "对比核验3轮连胜：转换的业务含义经2组不同题目配对核对，其中1轮重复了旧题。"
    )
    assert contrast_streak_banner(
        {"verdict": "verified", "streak": 4, "distinct_questions": 2}
    ) == ("对比核验4轮连胜：转换的业务含义经2组不同题目配对核对，其中2轮重复了旧题。")
    # A new question in every round keeps the tier copy.
    fresh = {"verdict": "verified", "streak": 3, "distinct_questions": 3}
    assert contrast_streak_banner(fresh) == (
        "对比核验3轮连胜：转换的业务含义经多组不同题目反复配对核对。"
    )
    # A status stored without the count keeps the tier copy instead of failing.
    assert contrast_streak_banner({"verdict": "verified", "streak": 3}) == (
        contrast_streak_banner(fresh)
    )


def test_two_row_sample_has_one_question_and_the_copy_says_so(tmp_path):
    service, session = _store(tmp_path, CSV)
    assert service.contrast_check_status(session.session_id) is None

    first = _round(service, session)
    status = service.contrast_check_status(session.session_id)
    assert status["question_pool"] == 1
    assert status["unused_questions"] == 0
    assert status["distinct_questions"] == 1
    assert contrast_streak_banner(status) == (
        "第一轮配对正确。样例中答案不同的输入只有两条，下一组题会与这一组相同（无法换题）；"
        "重复同一组题不能排除之前答对是碰巧蒙对。再配对一次即完成对比核验。"
    )

    assert _round(service, session) == first
    status = service.contrast_check_status(session.session_id)
    assert status["streak"] == 2 and status["needs_second_round"] is False
    assert status["distinct_questions"] == 1
    assert contrast_streak_banner(status) == (
        "对比核验二连对：样例中答案不同的输入只有两条，这 2 轮题目相同；不能排除第一次是碰巧蒙对。"
    )

    _round(service, session)
    final = service.contrast_check_status(session.session_id)
    assert final["streak"] == 3
    assert contrast_streak_banner(final) == (
        "对比核验3轮连胜：样例中答案不同的输入只有两条，这 3 轮题目相同；不能排除第一次是碰巧蒙对。"
    )


def test_a_mismatched_round_also_uses_up_its_question(tmp_path):
    service, session = _store(tmp_path, TWO_QUESTIONS)
    first = _round(service, session)
    second = _round(service, session, verdict="mismatch")
    assert second != first

    repeated = _round(service, session)
    status = service.contrast_check_status(session.session_id)
    assert status["streak"] == 1 and status["unused_questions"] == 0
    assert status["distinct_questions"] == 1
    assert repeated in {first, second}
    assert contrast_streak_banner(status) == (
        "第一轮配对正确。样例能出的题都已配过，下一组题会与之前某一组相同（无法换题）；"
        "重复旧题不能排除之前答对是碰巧蒙对。再配对一次即完成对比核验。"
    )


def test_rounds_with_questions_to_spare_keep_the_tier_copy(tmp_path):
    service, session = _store(tmp_path, RICH_CSV)
    assert service.contrast_check_status(session.session_id) is None

    questions = [_round(service, session) for _ in range(3)]
    assert len(set(questions)) == 3, "eight questions available: no round needs to repeat"
    status = service.contrast_check_status(session.session_id)
    assert status["question_pool"] == 8 and status["unused_questions"] == 5
    assert status["distinct_questions"] == 3
    assert contrast_streak_banner(status) == (
        "对比核验3轮连胜：转换的业务含义经多组不同题目反复配对核对。"
    )
    assert contrast_question_note(status) == ""


def test_banner_and_note_stay_quiet_without_pool_information():
    """Status dicts stored or built before the pool fields existed keep the tier copy."""
    assert contrast_streak_banner({"verdict": "verified", "streak": 1}) == (
        "第一轮配对正确。再配一组不同的题(二连对)完成对比核验——防止碰巧蒙对。"
    )
    assert contrast_streak_banner({"verdict": "verified", "streak": 2}) == (
        "对比核验二连对：转换的业务含义经两组不同题目配对核对。"
    )
    assert contrast_streak_banner({"verdict": "mismatch", "streak": 2}) == (
        "上次配对有误——此前的确认可能是盲点头；请重新查看预览。"
    )
    assert contrast_question_note({"verdict": "verified", "streak": 1}) == ""
    assert contrast_question_note(None) == ""


def test_the_repeat_is_a_fact_of_the_sample_but_what_it_proves_depends_on_the_verdict():
    """Whether the next round can change is a property of the sample; a repeat is worth less after a wrong round."""
    exhausted = {"question_pool": 1, "unused_questions": 0}
    fact = "样例中答案不同的输入只有两条，下一组题会与这一组相同（无法换题）；"
    verified = contrast_question_note({**exhausted, "verdict": "verified", "streak": 1})
    mismatch = contrast_question_note({**exhausted, "verdict": "mismatch", "streak": 0})
    assert verified.startswith(fact) and mismatch.startswith(fact)
    assert verified.endswith("重复同一组题不能排除之前答对是碰巧蒙对。")
    shown = "刚配错的那一轮已显示正确答案，重复这道题配对正确不能说明已看清含义。"
    assert mismatch.endswith(shown)
    assert "之前答对" not in mismatch, "a wrong round was not a correct answer"
    assert contrast_streak_banner({**exhausted, "verdict": "mismatch", "streak": 0}) == (
        "上次配对有误——此前的确认可能是盲点头；请重新查看预览。" + mismatch
    )
    # The same ending on a sample with more than one question.
    many = {"question_pool": 3, "unused_questions": 0, "verdict": "mismatch"}
    assert contrast_question_note(many).startswith(
        "样例能出的题都已配过，下一组题会与之前某一组相同（无法换题）；"
    ) and contrast_question_note(many).endswith(shown)


def _pairing_page(data_page, content):
    service, _, page = data_page
    session = service.create("根据客户首次描述预测类别", "工单.csv", content)
    service.apply_analysis(session, analysis())
    page.run()
    page.selectbox(key="intake_select").select(session.session_id).run()
    assert not page.exception
    return service, session, page


def _answer(page, targets, wrong=False):
    """Play the open round; `wrong` swaps the two answers of a two-row question."""
    next(b for b in page.button if b.label == "开始配对对比").click().run()
    assert not page.exception
    boxes = [s for s in page.selectbox if s.key and str(s.key).startswith("cc_")]
    answers = dict(targets)
    if wrong:
        row_ids = [str(box.key).rsplit("_", 1)[-1] for box in boxes]
        first, second = row_ids
        answers[first], answers[second] = targets[second], targets[first]
    for box in boxes:
        box.select(answers[str(box.key).rsplit("_", 1)[-1]]).run()
    next(b for b in page.button if b.label == "提交配对").click().run()
    assert not page.exception


def _optional_round(page):
    return next(e for e in page.expander if "可选" in e.label and "对比核验" in e.label)


def test_page_does_not_promise_a_new_question_when_none_is_left(data_page):
    """The demo sample path: one question, so no round "raises confidence"."""
    service, session, page = _pairing_page(data_page, CSV)
    targets = {row.row_id: row.target for row in service.load(session.session_id).preview.rows}

    _answer(page, targets)
    infos = [item.value for item in page.info]
    assert any("第一轮配对正确" in value and "答案不同的输入只有两条" in value for value in infos)
    assert not any("再配一组不同的题" in value for value in infos)

    _answer(page, targets)
    successes = [item.value for item in page.success]
    assert any(
        "对比核验二连对" in value
        and "2 轮题目相同" in value
        and "不能排除第一次是碰巧蒙对" in value
        for value in successes
    )
    assert not any("两组不同题目" in value for value in successes)
    optional = _optional_round(page)
    assert optional.label == "可选：继续第 3 轮对比核验（题目会重复，不强制）"
    assert "提高置信度" not in optional.label, "a repeated question cannot raise confidence"
    assert "需要" not in optional.label
    captions = [c.value for c in optional.caption]
    assert any(
        value.startswith("核验已达标，不需要再核验；")
        and "无法换题" in value
        and "碰巧蒙对" in value
        for value in captions
    )


def test_page_tells_a_user_who_answered_wrong_that_a_retry_proves_nothing_new(data_page):
    """The demo sample path after a wrong round: the correct pairing is in the history table."""
    service, session, page = _pairing_page(data_page, CSV)
    targets = {row.row_id: row.target for row in service.load(session.session_id).preview.rows}

    _answer(page, targets, wrong=True)
    errors = [item.value for item in page.error]
    assert any(
        "上次配对有误" in value and "刚配错的那一轮已显示正确答案" in value for value in errors
    )
    assert not any("之前答对是碰巧蒙对" in value for value in errors), "nothing was answered right"
    # The history table shows the correct answer of the wrong round.
    columns = ["轮次", "题目", "你的选择", "正确答案", "对错"]
    history = [item.value for item in page.dataframe if list(item.value.columns) == columns]
    assert len(history) == 1 and history[0].iat[0, 4] == "错"


def test_page_promises_a_new_question_while_the_sample_has_one(data_page):
    service, session, page = _pairing_page(data_page, RICH_CSV)
    targets = {row.row_id: row.target for row in service.load(session.session_id).preview.rows}

    _answer(page, targets)
    assert any("再配一组不同的题" in item.value for item in page.info)
    _answer(page, targets)
    assert any("两组不同题目" in item.value for item in page.success)
    optional = _optional_round(page)
    assert optional.label == "可选：继续第 3 轮对比核验提高置信度（不强制）"
    assert any("碰巧连续蒙对的概率会越来越低" in c.value for c in optional.caption)
