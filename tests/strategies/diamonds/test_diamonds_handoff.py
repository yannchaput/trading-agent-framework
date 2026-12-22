from __future__ import annotations

from collections.abc import Mapping
from datetime import date
from typing import Any

import pytest

from trading_agent_strategies.diamonds.handoff import Research, ResearchRecorder, research_tool
from trading_agent_strategies.diamonds.milestones import BookState, Holding
from trading_agent_strategies.diamonds.parameters import DiamondsParams

TODAY = date(2025, 5, 7)
SOURCES = {symbol: {"0001-25-000001": date(2025, 5, 6)} for symbol in ("NEW", *(f"N{i}" for i in range(12)))} | {"HELD": {"0002-25-000002": date(2025, 5, 6)}}


def _held(symbol: str) -> Holding:
    return Holding(symbol, date(2025, 4, 1), "Q2 results", date(2025, 7, 1), date(2025, 4, 1), "s", "cash runs out")


def _review(symbol: str = "HELD", **changes: Any) -> dict[str, Any]:
    return {"symbol": symbol, "verdict": "keep", "target_weight": 0.1, "reason": "on track", "state": "pending", "source": "", "next_milestone": "", "next_due": ""} | changes


def _pick(symbol: str = "NEW", **changes: Any) -> dict[str, Any]:
    return {
        "symbol": symbol,
        "target_weight": 0.1,
        "sector": "Retail",
        "why_fell": "lost a contract",
        "catalyst": "new contract",
        "source": "10-Q 0001-25-000001",
        "milestone": "Q2 results: sales grow",
        "due": "2025-07-30",
        "exit_trigger": "sales fall",
    } | changes


def _submit(reviews: list[Any], picks: list[Any], *, held: tuple[str, ...] = ("HELD",), sold: Mapping[str, date] | None = None) -> tuple[dict[str, Any], Research | None]:
    recorder = ResearchRecorder(DiamondsParams())
    state = BookState({symbol: _held(symbol) for symbol in held}, dict(sold or {}))
    recorder.arm(state=state, pool={"NEW", "SOLD", "HELD", *(f"N{i}" for i in range(12))}, sources=SOURCES, today=TODAY)
    return research_tool(recorder)(reviews, picks), recorder.submission


def test_a_valid_answer_gives_the_new_book() -> None:
    answer, research = _submit([_review()], [_pick("new")])

    assert answer == {"status": "recorded"}
    assert research is not None
    assert research.weights == {"HELD": 0.1, "NEW": 0.1}
    assert research.holdings["NEW"] == Holding("NEW", TODAY, "Q2 results: sales grow", date(2025, 7, 30), TODAY, "10-Q 0001-25-000001", "sales fall")
    assert research.holdings["HELD"] == _held("HELD")


def test_no_pick_is_a_valid_answer_and_a_sold_holding_has_no_target() -> None:
    answer, research = _submit([_review(verdict="sell", state="missed", target_weight=0)], [])

    assert answer == {"status": "recorded"}
    assert research is not None
    assert (research.weights, research.holdings) == ({}, {})
    assert research.reviews["HELD"]["reason"] == "on track"


@pytest.mark.parametrize(
    ("reviews", "picks", "message"),
    [
        pytest.param([], [], "HELD", id="a holding without review"),
        pytest.param([_review(), _review()], [], "twice", id="a holding reviewed twice"),
        pytest.param([_review(), _review("NEW")], [], "not held", id="a review of a stock not held"),
        pytest.param([_review()], [_pick("HELD")], "already held", id="a pick already held"),
        pytest.param([_review()], [_pick(source="0002-25-000002")], "about NEW", id="a pick based on another company's filing"),
        pytest.param([_review(state="met", source="0001-25-000001", next_milestone="Q3", next_due="2025-07-30")], [], "about HELD", id="a milestone met by another company's filing"),
        pytest.param([_review()], [_pick("AAPL")], "search_fallen_stocks", id="a pick outside the pool"),
        pytest.param([_review()], [_pick("SOLD")], "20 sessions", id="a pick in cooldown"),
        pytest.param([_review()], [_pick(), _pick()], "twice", id="a pick twice"),
        pytest.param([_review()], [_pick(target_weight=0.21)], "20%", id="too heavy"),
        pytest.param([_review()], [_pick(target_weight=0)], "above 0", id="no weight"),
        pytest.param([_review()], [_pick(target_weight="a lot")], "number", id="not a number"),
        pytest.param([_review(target_weight=0.05)], [_pick(f"N{i}", target_weight=0.05) for i in range(10)], "at most 10", id="too many positions"),
        pytest.param([_review(target_weight=0.2)], [_pick(f"N{i}", target_weight=0.2) for i in range(4)], "98%", id="too much money"),
        pytest.param([_review()], [_pick(due="2025-05-07")], "after today", id="due today"),
        pytest.param([_review()], [_pick(due="2025-07-31")], "60 sessions", id="due too late"),
        pytest.param([_review()], [_pick(source="a hunch")], "source", id="unknown source"),
        pytest.param([_review()], [_pick(exit_trigger=" ")], "exit_trigger", id="no exit trigger"),
        pytest.param([_review(verdict="hold")], [], "keep or sell", id="unknown verdict"),
        pytest.param([_review(state="missed")], [], "missed", id="the deadline rule applies"),
    ],
)
def test_an_answer_that_breaks_a_rule_is_refused_with_the_reason(reviews: list[Any], picks: list[Any], message: str) -> None:
    answer, research = _submit(reviews, picks, sold={"SOLD": date(2025, 5, 1)})

    assert message in answer["error"]
    assert research is None


def test_ten_positions_are_allowed_when_one_is_sold() -> None:
    answer, _ = _submit([_review(verdict="sell")], [_pick(f"N{i}", target_weight=0.098) for i in range(10)])

    assert answer == {"status": "recorded"}
