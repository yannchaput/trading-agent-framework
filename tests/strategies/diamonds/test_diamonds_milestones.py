from __future__ import annotations

import logging
from dataclasses import replace
from datetime import date
from pathlib import Path
from typing import Any

import pytest

from trading_agent_framework.agents.submit import HandoffError
from trading_agent_framework.utils.log import ColorLogger
from trading_agent_strategies.diamonds.milestones import BookState, Holding, apply_review, book_store, in_cooldown, overdue, sessions_between
from trading_agent_strategies.diamonds.parameters import DiamondsParams

PARAMS = DiamondsParams()
LOG = ColorLogger(logging.getLogger("diamonds-test"), "diamonds")
TODAY = date(2025, 5, 7)  # a Wednesday
HELD = Holding("AAA", bought_on=date(2025, 4, 1), milestone="Q1 results: positive cash flow", due=date(2025, 5, 6), set_on=date(2025, 4, 1), source="old 8-k", exit_trigger="cash under $10M")
SOURCES = {"AAA": {"0001-25-000001": date(2025, 5, 6), "aaa beats estimates": date(2025, 5, 7), "aaa hires a chief": date(2025, 4, 1)}}


def _review(state: str, *, source: str = "", next_milestone: str = "", next_due: str = "", verdict: str = "keep") -> dict[str, Any]:
    return {"symbol": "AAA", "verdict": verdict, "state": state, "source": source, "next_milestone": next_milestone, "next_due": next_due}


def _apply(review: dict[str, Any], holding: Holding = HELD) -> Holding:
    return apply_review(holding, review, SOURCES, TODAY, PARAMS)


def test_sessions_are_weekdays() -> None:
    assert sessions_between(date(2025, 5, 2), date(2025, 5, 5)) == 1  # Friday to Monday


def test_a_met_milestone_is_replaced_by_the_next_one() -> None:
    held = _apply(_review("met", source="8-K 0001-25-000001", next_milestone="Q2 results", next_due="2025-07-30"), replace(HELD, extended=True))

    assert (held.milestone, held.due, held.set_on, held.source, held.extended) == ("Q2 results", date(2025, 7, 30), TODAY, "8-K 0001-25-000001", False)


@pytest.mark.parametrize(
    ("review", "message"),
    [
        pytest.param(_review("met", source="AAA hires a chief", next_milestone="Q2", next_due="2025-07-30"), "after 2025-04-01", id="the source predates the milestone"),
        pytest.param(_review("met", source="a rumour", next_milestone="Q2", next_due="2025-07-30"), "source", id="a source no tool returned"),
        pytest.param(_review("met", source="AAA beats estimates"), "next_milestone", id="no next milestone"),
        pytest.param(_review("met", source="AAA beats estimates", next_milestone="Q2", next_due="2025-07-31"), "60 sessions", id="61 sessions away"),
        pytest.param(_review("met", source="AAA beats estimates", next_milestone="Q2", next_due="2025-05-07"), "after today", id="due today"),
        pytest.param(_review("met", source="AAA beats estimates", next_milestone="Q2", next_due="end of July"), "YYYY-MM-DD", id="not a date"),
        pytest.param(_review("missed"), "sell", id="missed but kept"),
        pytest.param(_review("pending", next_milestone="something easier"), "pending", id="a pending milestone replaced"),
        pytest.param(_review("pending", next_due="2025-07-01"), "pending", id="a pending date changed"),
        pytest.param(_review("moved", source="AAA beats estimates", next_due="2025-06-04"), "20 sessions", id="moved by 21 sessions"),
        pytest.param(_review("moved", source="a rumour", next_due="2025-05-20"), "source", id="moved without a source"),
        pytest.param(_review("moved", source="AAA hires a chief", next_due="2025-05-20"), "after 2025-04-01", id="moved with a source older than the milestone"),
        pytest.param(_review("moved", source="AAA beats estimates", next_due="2025-05-05"), "after today", id="moved to the past"),
        pytest.param(_review("unsure"), "pending, met, missed or moved", id="an unknown state"),
    ],
)
def test_a_review_that_breaks_the_deadline_rule_is_refused(review: dict[str, Any], message: str) -> None:
    with pytest.raises(HandoffError, match=message):
        _apply(review)


def test_a_milestone_moves_once_and_keeps_its_first_day() -> None:
    held = _apply(_review("moved", source="AAA beats estimates", next_due="2025-06-03"))

    assert held == replace(HELD, due=date(2025, 6, 3), extended=True)
    with pytest.raises(HandoffError, match="already moved"):
        _apply(_review("moved", source="AAA beats estimates", next_due="2025-06-05"), held)


def test_a_pending_milestone_stays_even_when_it_is_repeated() -> None:
    assert _apply(_review("pending")) == HELD
    assert _apply(_review("pending", next_milestone=HELD.milestone, next_due="2025-05-06")) == HELD


@pytest.mark.parametrize(("today", "late"), [(date(2025, 5, 6), False), (date(2025, 5, 9), False), (date(2025, 5, 12), True)])
def test_a_holding_is_overdue_after_the_third_session(today: date, late: bool) -> None:
    assert overdue(HELD, today, PARAMS) is late


@pytest.mark.parametrize(("sold", "waiting"), [(date(2025, 4, 9), True), (date(2025, 4, 8), False)])  # 20 and 21 sessions ago
def test_a_sold_stock_waits_twenty_sessions(sold: date, waiting: bool) -> None:
    assert in_cooldown(BookState(sold_on={"AAA": sold}), "AAA", TODAY, PARAMS) is waiting
    assert in_cooldown(BookState(), "AAA", TODAY, PARAMS) is False


def test_the_state_survives_a_restart(tmp_path: Path) -> None:
    state = BookState(holdings={"AAA": replace(HELD, thesis_id="t1", extended=True)}, sold_on={"BBB": date(2025, 5, 1)})
    book_store(tmp_path / "book.json", log=LOG, fresh=False).save(state)

    assert book_store(tmp_path / "book.json", log=LOG, fresh=False).load() == state
    assert book_store(tmp_path / "book.json", log=LOG, fresh=True).load() == BookState()


def test_an_unreadable_state_is_empty_with_a_warning(tmp_path: Path, caplog: pytest.LogCaptureFixture) -> None:
    (tmp_path / "book.json").write_text('{"version": 1, "holdings": [], "sold_on": {}}')

    assert book_store(tmp_path / "book.json", log=LOG, fresh=False).load() == BookState()
    assert "not a valid state" in caplog.text
