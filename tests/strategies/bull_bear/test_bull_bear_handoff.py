from __future__ import annotations

from typing import Any

import pytest

from trading_agent_framework.agents.submit import HandoffError
from trading_agent_strategies.bull_bear.handoff import BearCase, BullCase, HandoffRecorder, Note, Verdict, submit_tools, validate_verdicts
from trading_agent_strategies.bull_bear.parameters import BullBearParams

DEBATE = ["AAA", "BBB", "CCC", "DDD", "EEE", "FFF"]
P = BullBearParams()
NOTE_ASK, NOTE_HARD = P.note_max_chars, P.note_hard_max_chars
ARG, ARG_HARD = P.argument_max_chars, P.argument_hard_max_chars
REASON, REASON_HARD = P.reason_max_chars, P.reason_hard_max_chars
ARG_BETWEEN = (ARG + ARG_HARD) // 2  # over the ask, within the hard cap
REASON_BETWEEN = (REASON + REASON_HARD) // 2


def _tools() -> tuple[HandoffRecorder, dict[str, Any]]:
    recorder = HandoffRecorder(BullBearParams())
    return recorder, submit_tools(recorder, BullBearParams())


def _bull(symbols: list[str], conviction: str = "high") -> list[dict[str, Any]]:
    return [{"symbol": s, "conviction": conviction, "argument": "strong trend"} for s in symbols]


def _bear(symbols: list[str]) -> list[dict[str, Any]]:
    return [{"symbol": s, "risk": "low", "concern": "none", "argument": "no red flag"} for s in symbols]


def _verdicts(chosen: list[str], out: list[str] | None = None) -> list[dict[str, Any]]:
    ins = [{"symbol": s, "verdict": "in", "reason": "bull wins", "strength": "standard"} for s in chosen]
    return ins + [{"symbol": s, "verdict": "out", "reason": "bear wins", "strength": "weak"} for s in out or []]


# --- note ---------------------------------------------------------------------------------------


def test_a_note_up_to_the_hard_limit_is_recorded_though_the_researcher_is_asked_for_less() -> None:
    recorder, tools = _tools()
    recorder.expect_note("AAA")
    params = BullBearParams()

    assert params.note_max_chars < params.note_hard_max_chars == 900
    assert recorder.submit("note", "AAA", "x" * 900) == {"status": "recorded"}  # the validator checks the hard cap; the gate is bypassed


def test_the_validator_refuses_a_note_one_character_over_the_hard_limit() -> None:
    recorder, _ = _tools()
    recorder.expect_note("AAA")

    assert recorder.submit("note", "AAA", "x" * (NOTE_HARD + 1)) == {"error": f"the note for AAA is {NOTE_HARD + 1} characters; a note is at most {NOTE_HARD}"}


def test_a_note_for_the_armed_symbol_is_recorded_stripped() -> None:
    recorder, tools = _tools()
    recorder.expect_note("AAA")

    assert tools["submit_note"](" aaa ", "  2026-09-30: revenue up 12% y/y  ") == {"status": "recorded"}
    assert recorder.submitted and recorder.submission == Note("AAA", "2026-09-30: revenue up 12% y/y")


def test_a_note_for_another_symbol_is_refused_with_the_symbol_to_use() -> None:
    recorder, tools = _tools()
    recorder.expect_note("AAA")

    result = tools["submit_note"]("BBB", "facts")

    assert result == {"error": "this note is for AAA: submit it with symbol AAA"} and not recorder.submitted


def test_an_empty_note_is_refused() -> None:
    recorder, tools = _tools()
    recorder.expect_note("AAA")
    assert "empty" in tools["submit_note"]("AAA", "   ")["error"]


def test_an_over_long_note_is_refused_with_its_count_then_recorded_trimmed_at_the_hard_cap_on_the_third_attempt() -> None:
    recorder, tools = _tools()
    recorder.expect_note("AAA")
    note = ("Fact 2025-10-27: revenue $1.58B. " * 40)[: NOTE_HARD + 100]

    for _ in range(2):
        assert f"note for AAA has {NOTE_HARD + 100} characters (limit {NOTE_HARD})" in tools["submit_note"]("AAA", note)["error"]
    assert tools["submit_note"]("AAA", note) == {"status": "recorded"}

    assert 0 < len(recorder.submission.note) <= NOTE_HARD


def test_a_note_over_the_ask_but_within_the_hard_cap_is_recorded_at_once() -> None:
    # the 2026-11-16 backtest: refused above the 500 asked, 66% of first drafts were refused (median draft 528)
    recorder, tools = _tools()
    recorder.expect_note("AAA")

    assert tools["submit_note"]("AAA", "x" * NOTE_HARD) == {"status": "recorded"}
    assert len(recorder.submission.note) == NOTE_HARD


def test_arming_the_next_stock_gives_the_note_gate_its_attempts_back() -> None:
    recorder, tools = _tools()
    recorder.expect_note("AAA")
    for _ in range(2):
        tools["submit_note"]("AAA", "x" * (NOTE_HARD + 100))
    recorder.expect_note("BBB")

    assert f"note for BBB has {NOTE_HARD + 100} characters (limit {NOTE_HARD})" in tools["submit_note"]("BBB", "x" * (NOTE_HARD + 100))["error"]


def test_a_refusal_for_another_rule_spends_no_attempt() -> None:
    recorder, tools = _tools()
    recorder.expect_verdicts(DEBATE, max_in=6)
    weak_in = _verdicts(DEBATE)
    weak_in[0]["strength"] = "weak"
    long_reason = _verdicts(DEBATE)
    long_reason[0]["reason"] = "r" * (REASON + 10)

    # a weak "in" passes the length gate (a count, not a spent attempt) and is refused by the validator, twice
    assert "is weak" in tools["submit_verdicts"](weak_in)["error"]
    assert "is weak" in tools["submit_verdicts"](weak_in)["error"]

    assert f"reason for AAA has {REASON + 10} characters (limit {REASON})" in tools["submit_verdicts"](long_reason)["error"]
    assert f"reason for AAA has {REASON + 10} characters (limit {REASON})" in tools["submit_verdicts"](long_reason)["error"]


# --- bull and bear ------------------------------------------------------------------------------


def test_a_bull_case_covering_every_stock_once_is_recorded_with_normalised_values() -> None:
    recorder, tools = _tools()
    recorder.expect_bull(DEBATE)
    cases = _bull(DEBATE)
    cases[0] = {"symbol": " aaa ", "conviction": " HIGH ", "argument": " strong trend "}

    assert tools["submit_bull_case"](cases) == {"status": "recorded"}
    assert recorder.submission[0] == BullCase("AAA", "high", "strong trend")
    assert [case.symbol for case in recorder.submission] == DEBATE


@pytest.mark.parametrize(
    ("cases", "message"),
    [
        (_bull(DEBATE[:-1]), "no case for FFF"),
        (_bull([*DEBATE, "AAA"]), "AAA appears twice"),
        (_bull([*DEBATE, "ZZZ"]), "ZZZ is not in the debate"),
        (_bull(DEBATE, conviction="huge"), "conviction for AAA must be one of low, medium, high"),
        ([{"symbol": "AAA", "conviction": "high", "argument": "x" * (ARG + 1)}, *_bull(DEBATE[1:])], f"argument for AAA has {ARG + 1} characters (limit {ARG})"),
        ("not a list", "cases must be a list"),
    ],
)
def test_a_bad_bull_case_is_refused(cases: Any, message: str) -> None:
    recorder, tools = _tools()
    recorder.expect_bull(DEBATE)

    assert message in tools["submit_bull_case"](cases)["error"]
    assert recorder.last_error is not None and message in recorder.last_error


def test_a_bear_case_needs_a_known_concern() -> None:
    recorder, tools = _tools()
    recorder.expect_bear(DEBATE)
    cases = _bear(DEBATE)
    cases[1] = {"symbol": "BBB", "risk": "high", "concern": "weather", "argument": "storms"}

    assert "concern for BBB must be one of" in tools["submit_bear_case"](cases)["error"]

    cases[1]["concern"] = "Momentum_Exhaustion"
    assert tools["submit_bear_case"](cases) == {"status": "recorded"}
    assert recorder.submission[1] == BearCase("BBB", "high", "momentum_exhaustion", "storms")


# --- verdicts -----------------------------------------------------------------------------------


def test_the_judge_has_submit_verdicts_and_no_picker_tool_is_left() -> None:
    _, tools = _tools()

    assert set(tools) == {"submit_note", "submit_bull_case", "submit_bear_case", "submit_verdicts"}


def test_a_verdict_for_every_stock_is_recorded_with_the_stocks_put_in() -> None:
    recorder, tools = _tools()
    recorder.expect_verdicts(DEBATE, max_in=4)

    result = tools["submit_verdicts"](_verdicts(["AAA", "BBB", "CCC", "DDD"], ["EEE", "FFF"]))

    assert result == {"status": "recorded"}
    assert recorder.submission.verdicts[0] == Verdict("AAA", "in", "bull wins", None, "standard")
    assert recorder.submission.chosen == ["AAA", "BBB", "CCC", "DDD"]


def test_every_verdict_carries_a_strength() -> None:
    v = validate_verdicts(
        [{"symbol": "AAA", "verdict": "in", "reason": "r", "strength": " Strong "}, {"symbol": "BBB", "verdict": "out", "reason": "r", "strength": "weak"}],
        expected=["AAA", "BBB"],
        max_in=10,
        max_chars=300,
    )
    assert [x.strength for x in v.verdicts] == ["strong", "weak"]


@pytest.mark.parametrize(
    ("item", "message"),
    [
        ({"symbol": "AAA", "verdict": "in", "reason": "r"}, "the strength for AAA must be one of strong, standard, weak"),
        ({"symbol": "AAA", "verdict": "out", "reason": "r"}, "the strength for AAA must be one of strong, standard, weak"),
        ({"symbol": "AAA", "verdict": "in", "reason": "r", "strength": "high"}, "the strength for AAA must be one of strong, standard, weak"),
        ({"symbol": "AAA", "verdict": "in", "reason": "r", "strength": "weak"}, "AAA is weak: a weak stock goes out"),
    ],
)
def test_a_missing_unknown_or_weak_in_strength_is_refused(item: dict[str, Any], message: str) -> None:
    with pytest.raises(HandoffError, match=message):
        validate_verdicts([item], expected=["AAA"], max_in=10, max_chars=450)


def test_a_strong_or_standard_stock_may_still_be_out_and_a_changed_strength_needs_no_what_changed() -> None:
    v = validate_verdicts(
        [{"symbol": "AAA", "verdict": "out", "reason": "r", "strength": "strong"}, {"symbol": "BBB", "verdict": "in", "reason": "r", "strength": "standard"}],
        expected=["AAA", "BBB"],
        max_in=10,
        max_chars=300,
        previous={"BBB": "in"},
    )
    assert v.chosen == ["BBB"] and v.verdicts[1].what_changed is None


def test_putting_every_stock_out_is_valid() -> None:
    recorder, tools = _tools()
    recorder.expect_verdicts(DEBATE, max_in=4)

    assert tools["submit_verdicts"](_verdicts([], DEBATE)) == {"status": "recorded"}
    assert recorder.submission.chosen == []


def test_verdicts_and_symbols_are_normalised_like_the_debaters_cases() -> None:
    recorder, tools = _tools()
    recorder.expect_verdicts(DEBATE, max_in=6)

    raw = [{"symbol": " aaa ", "verdict": "Out ", "reason": "  lawsuit filed  ", "strength": " Weak"}, *_verdicts(DEBATE[1:])]

    assert tools["submit_verdicts"](raw) == {"status": "recorded"}
    assert recorder.submission.verdicts[0] == Verdict("AAA", "out", "lawsuit filed", None, "weak")


@pytest.mark.parametrize(
    ("verdicts", "message"),
    [
        ({"AAA": "in"}, "verdicts must be a list of objects"),
        (_verdicts(DEBATE[:5]), "no case for FFF"),
        (_verdicts([*DEBATE, "ZZZ"]), "ZZZ is not in the debate"),
        (_verdicts([*DEBATE, "AAA"]), "AAA appears twice"),
        ([{"symbol": "AAA", "verdict": "keep", "reason": "x", "strength": "standard"}, *_verdicts([], DEBATE[1:])], "the verdict for AAA must be one of in, out"),
        ([{"symbol": "AAA", "verdict": "in", "reason": " ", "strength": "standard"}, *_verdicts([], DEBATE[1:])], "AAA has no reason"),
        ([{"symbol": "AAA", "verdict": "in", "reason": "x" * (REASON + 1), "strength": "standard"}, *_verdicts([], DEBATE[1:])], f"reason for AAA has {REASON + 1} characters (limit {REASON})"),
        (_verdicts(DEBATE[:3], DEBATE[3:]), "3 stocks in: put at most 2 in and the others out"),
    ],
)
def test_bad_verdicts_are_refused(verdicts: Any, message: str) -> None:
    recorder, tools = _tools()
    recorder.expect_verdicts(DEBATE, max_in=2)

    result = tools["submit_verdicts"](verdicts)

    assert message in result["error"] and not recorder.submitted


# --- the recorder -------------------------------------------------------------------------------


def test_the_first_valid_submission_is_final() -> None:
    recorder, tools = _tools()
    recorder.expect_bull(DEBATE)
    tools["submit_bull_case"](_bull(DEBATE))

    assert tools["submit_bull_case"](_bull(DEBATE, conviction="low")) == {"error": "already recorded for this stage"}
    assert recorder.submission[0].conviction == "high"


def test_a_tool_called_at_the_wrong_stage_is_refused() -> None:
    recorder, tools = _tools()
    recorder.expect_bull(DEBATE)

    assert tools["submit_bear_case"](_bear(DEBATE)) == {"error": "submit_bear_case is not expected at this point of the review"}


def test_arming_a_stage_clears_the_previous_submission_and_error() -> None:
    recorder, tools = _tools()
    recorder.expect_note("AAA")
    tools["submit_note"]("BBB", "facts")
    recorder.expect_note("BBB")

    assert (recorder.submitted, recorder.submission, recorder.last_error) == (False, None, None)


def test_a_changed_verdict_needs_what_changed() -> None:
    recorder, tools = _tools()
    recorder.expect_verdicts(DEBATE, max_in=6, previous={"AAA": "in"})

    result = tools["submit_verdicts"](_verdicts(DEBATE[1:], ["AAA"]))

    assert "your previous verdict on AAA was in: to put it out, give what_changed" in result["error"]


def test_a_changed_verdict_with_what_changed_is_recorded_with_it() -> None:
    recorder, tools = _tools()
    recorder.expect_verdicts(DEBATE, max_in=6, previous={"AAA": "in", "BBB": "in"})
    raw = [{"symbol": "AAA", "verdict": "out", "reason": "bear wins", "strength": "weak", "what_changed": "8-K: guidance cut"}, *_verdicts(DEBATE[1:])]

    assert tools["submit_verdicts"](raw) == {"status": "recorded"}
    assert recorder.submission.verdicts[0] == Verdict("AAA", "out", "bear wins", "8-K: guidance cut", "weak")
    assert recorder.submission.verdicts[1].what_changed is None


def test_an_unchanged_verdict_or_a_first_verdict_needs_no_what_changed() -> None:
    recorder, tools = _tools()
    recorder.expect_verdicts(DEBATE, max_in=6, previous={"AAA": "in"})

    assert tools["submit_verdicts"](_verdicts(DEBATE)) == {"status": "recorded"}


def test_an_over_long_argument_names_the_stock_and_counts() -> None:
    recorder, tools = _tools()
    recorder.expect_bull(DEBATE)
    cases = _bull(DEBATE)
    cases[0]["argument"] = "a" * (ARG + 20)

    assert f"argument for AAA has {ARG + 20} characters (limit {ARG})" in tools["submit_bull_case"](cases)["error"]


def test_an_argument_between_stated_and_hard_is_recorded_on_the_last_attempt() -> None:
    recorder, tools = _tools()
    recorder.expect_bear(DEBATE)
    cases = _bear(DEBATE)
    cases[0]["argument"] = "a" * ARG_BETWEEN

    assert "error" in tools["submit_bear_case"](cases) and "error" in tools["submit_bear_case"](cases)
    assert tools["submit_bear_case"](cases) == {"status": "recorded"}
    assert recorder.submission[0].argument == "a" * ARG_BETWEEN


def test_a_reason_and_what_changed_between_stated_and_hard_are_recorded_on_the_last_attempt() -> None:
    recorder, tools = _tools()
    recorder.expect_verdicts(DEBATE[:2], max_in=6, previous={"AAA": "out"})
    raw = _verdicts(DEBATE[:2])
    for verdict in raw:
        verdict["reason"] = "r" * REASON_BETWEEN
    raw[0]["what_changed"] = "w" * REASON_BETWEEN

    for _ in range(2):
        assert f"reason for AAA has {REASON_BETWEEN} characters (limit {REASON})" in tools["submit_verdicts"](raw)["error"]
    assert tools["submit_verdicts"](raw) == {"status": "recorded"}
    assert [v.reason for v in recorder.submission.verdicts] == ["r" * REASON_BETWEEN] * 2
    assert recorder.submission.verdicts[0].what_changed == "w" * REASON_BETWEEN


def test_the_judge_gate_measures_reason_and_only_the_what_changed_given() -> None:
    recorder, tools = _tools()
    recorder.expect_verdicts(DEBATE, max_in=6, previous={"AAA": "in"})
    raw = [{"symbol": "AAA", "verdict": "out", "reason": "x", "strength": "weak", "what_changed": "y" * (REASON + 10)}, *_verdicts(DEBATE[1:])]

    error = tools["submit_verdicts"](raw)["error"]

    assert f"what_changed for AAA has {REASON + 10} characters (limit {REASON})" in error
    assert "BBB" not in error


def test_the_weak_in_refusal_tells_a_held_stock_to_give_what_changed() -> None:
    with pytest.raises(HandoffError, match="with what_changed if your previous verdict was in"):
        validate_verdicts([{"symbol": "AAA", "verdict": "in", "reason": "r", "strength": "weak"}], expected=["AAA"], max_in=10, max_chars=450)


def test_the_recorder_names_the_stock_whose_note_is_expected_only_during_the_note_stage() -> None:
    recorder = HandoffRecorder(BullBearParams())
    assert recorder.note_symbol is None

    recorder.expect_note("AAA")
    assert recorder.note_symbol == "AAA"

    recorder.expect_bull(["AAA", "BBB"])
    assert recorder.note_symbol is None


def test_guard_messages_unchanged() -> None:
    recorder, _ = _tools()
    for stage, tool in (("note", "submit_note"), ("bull", "submit_bull_case"), ("bear", "submit_bear_case"), ("verdict", "submit_verdicts")):
        assert recorder.submit(stage, "AAA", "x") == {"error": f"{tool} is not expected at this point of the review"}
    recorder.expect_verdicts([], max_in=1)
    assert recorder.submit("verdict", []) == {"status": "recorded"}
    assert recorder.submit("verdict", []) == {"error": "already recorded for this stage"}
