"""The deadline rule: every holding waits for a dated event, and is sold when that event does not come.

A purchase thesis can always be stretched; a date cannot. "Met" therefore needs a source that is newer than the milestone,
a pending milestone cannot be swapped for an easier one, and a date moves only once.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import asdict, dataclass, field, replace
from datetime import date
from pathlib import Path
from typing import Any

import numpy as np

from trading_agent_framework.agents.submit import HandoffError
from trading_agent_framework.utils.log import ColorLogger
from trading_agent_strategies.common.json_state import JsonStateStore
from trading_agent_strategies.diamonds.parameters import DiamondsParams


@dataclass(frozen=True, slots=True)
class Holding:
    """What code remembers about a position; the reasoning is in its thesis.

    Attributes:
        symbol: Ticker.
        bought_on: Day of the purchase order.
        milestone: The event it waits for.
        due: Date of that event.
        set_on: Day the milestone was set.
        source: Filing or news title behind the milestone.
        exit_trigger: What would make the thesis wrong.
        extended: Whether the date was already moved.
        thesis_id: Its open thesis in memory.
    """

    symbol: str
    bought_on: date
    milestone: str
    due: date
    set_on: date
    source: str
    exit_trigger: str
    extended: bool = False
    thesis_id: str | None = None


@dataclass
class BookState:
    """The holdings by ticker, and the day each stock was last sold."""

    holdings: dict[str, Holding] = field(default_factory=dict)
    sold_on: dict[str, date] = field(default_factory=dict)


def sessions_between(start: date, end: date) -> int:
    """Trading days from `start` to `end`, negative when `end` is earlier."""
    # shortcut: exchange holidays count as sessions (60 are really about 58); use the exchange calendar if a day matters.
    return int(np.busday_count(start, end))


def overdue(holding: Holding, today: date, params: DiamondsParams, results: date | None) -> bool:
    """Whether code sells a holding that still has no verdict.

    The date is the researcher's guess, so a holding first waits for the company's results.

    Args:
        holding: The holding.
        today: The session.
        params: The settings.
        results: Day the company published results since the milestone was set, None when it has not.
    """
    if results is None:
        return sessions_between(holding.due, today) > params.results_wait_sessions
    return sessions_between(max(holding.due, results), today) > params.grace_sessions


def in_cooldown(state: BookState, symbol: str, today: date, params: DiamondsParams) -> bool:
    """Whether the stock was sold too recently to be bought again."""
    sold = state.sold_on.get(symbol)
    return sold is not None and sessions_between(sold, today) <= params.cooldown_sessions


def source_key(text: str) -> str:
    """A filing number or news title in the form sources are compared in."""
    return " ".join(text.split()).casefold()


def source_day(text: Any, sources: Mapping[str, Mapping[str, date]], who: str) -> date:
    """Day of the source named in `text`, among those about this stock that the tools returned in this run.

    Args:
        text: What the agent wrote; it may add words around the filing number or title.
        sources: Day by ticker, then by `source_key`.
        who: Ticker.

    Raises:
        HandoffError: No tool returned it for this stock.
    """
    written = source_key(str(text or ""))
    days = [day for key, day in sources.get(who, {}).items() if key and key in written]
    if not days:
        raise HandoffError(f"{who}: the source must be the accession number of a filing or the exact title of an article about {who} that your tools returned in this run, got {text!r}")
    return max(days)


def due_date(value: Any, today: date, latest_sessions: int, who: str) -> date:
    """A milestone date after today and at most `latest_sessions` away.

    Raises:
        HandoffError: It is not such a date.
    """
    try:
        due = date.fromisoformat(str(value))
    except ValueError:
        raise HandoffError(f"{who}: a milestone date must be YYYY-MM-DD, got {value!r}") from None
    if due <= today:
        raise HandoffError(f"{who}: the milestone date must be after today, {today}")
    if sessions_between(today, due) > latest_sessions:
        raise HandoffError(f"{who}: the milestone date must be within {latest_sessions} sessions of today: choose an earlier event")
    return due


def apply_review(holding: Holding, review: Mapping[str, Any], sources: Mapping[str, Mapping[str, date]], today: date, params: DiamondsParams) -> Holding:
    """The holding after the researcher's review of its milestone.

    Args:
        holding: The holding as it is.
        review: `verdict`, `state`, `source`, `next_milestone`, `next_due`.
        sources: Day by ticker, then by `source_key`, of what the tools returned in this run.
        today: The session.
        params: The settings.

    Raises:
        HandoffError: The review breaks the deadline rule.
    """
    who, state = holding.symbol, review.get("state")
    next_milestone, next_due = str(review.get("next_milestone") or "").strip(), str(review.get("next_due") or "").strip()
    match state:
        case "pending":
            if (next_milestone and next_milestone != holding.milestone) or (next_due and next_due != holding.due.isoformat()):
                raise HandoffError(f"{who}: its milestone is still pending and cannot be replaced; leave next_milestone and next_due empty")
            return holding
        case "met":
            if source_day(review.get("source"), sources, who) <= holding.set_on:
                raise HandoffError(f"{who}: a met milestone needs a source dated after {holding.set_on}, the day it was set")
            if not next_milestone:
                raise HandoffError(f"{who}: its milestone is met, so give next_milestone and next_due, or sell")
            due = due_date(next_due, today, params.milestone_sessions, who)
            return replace(holding, milestone=next_milestone, due=due, set_on=today, source=str(review["source"]).strip(), extended=False)
        case "moved":
            if holding.extended:
                raise HandoffError(f"{who}: its milestone was already moved once; say met or sell")
            if source_day(review.get("source"), sources, who) <= holding.set_on:
                raise HandoffError(f"{who}: a moved milestone needs a source dated after {holding.set_on}, the day it was set")
            due = due_date(next_due, today, params.milestone_sessions, who)
            if not 0 < sessions_between(holding.due, due) <= params.extension_sessions:
                raise HandoffError(f"{who}: a milestone can move to at most {params.extension_sessions} sessions after {holding.due}")
            return replace(holding, due=due, extended=True)
        case "missed":
            raise HandoffError(f"{who}: its milestone was missed, so the verdict must be sell")
        case _:
            raise HandoffError(f"{who}: state must be pending, met, missed or moved, got {state!r}")


def _decode(raw: dict[str, Any]) -> BookState:
    days = ("bought_on", "due", "set_on")
    return BookState(
        holdings={symbol: Holding(**saved | {day: date.fromisoformat(saved[day]) for day in days}) for symbol, saved in raw["holdings"].items()},
        sold_on={symbol: date.fromisoformat(day) for symbol, day in raw["sold_on"].items()},
    )


def _encode(state: BookState) -> dict[str, Any]:
    return {"holdings": {symbol: asdict(holding) for symbol, holding in state.holdings.items()}, "sold_on": state.sold_on}


def book_store(path: Path, *, log: ColorLogger, fresh: bool) -> JsonStateStore[BookState]:
    """The state file; `fresh` deletes it first (a backtest starts empty)."""
    return JsonStateStore(path, version=1, empty=BookState, decode=_decode, encode=_encode, log=log, fresh=fresh)
