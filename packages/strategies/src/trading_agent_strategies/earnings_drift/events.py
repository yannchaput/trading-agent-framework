"""The session each earnings release moves the stock in (spec §3.1). Pure.

A release (`fundamentals.sec.EarningsEvent`) is timed by when the SEC accepted it. Its reaction session is the first
session whose close is strictly after that time. Sessions are given as trading dates (the benchmark's daily bars) and
every close is taken as 16:00 ET: early closes are a known limit (spec §11).
"""

from __future__ import annotations

from collections.abc import Iterable, Sequence
from datetime import date, datetime, time

from trading_agent_framework.fundamentals.sec import EarningsEvent
from trading_agent_framework.utils.clock import MARKET_TZ

SESSION_OPEN = time(9, 30)
SESSION_CLOSE = time(16, 0)


def session_close(day: date) -> datetime:
    """Build the close time of a session.

    Args:
        day: Session date.

    Returns:
        A timezone-aware datetime at the session close in the market timezone.
    """
    return datetime.combine(day, SESSION_CLOSE, tzinfo=MARKET_TZ)


def reaction_date(accepted_at: datetime, trading_dates: Sequence[date]) -> date | None:
    """The first trading date whose 16:00 ET close is strictly after `accepted_at`; None past the last date."""
    for day in sorted(trading_dates):
        if session_close(day) > accepted_at:
            return day
    return None


def events_reacting_on(events: Iterable[EarningsEvent], day: date, trading_dates: Sequence[date], now: datetime) -> list[EarningsEvent]:
    """The events whose reaction date is `day` and that were filed by `now`: one per symbol, its earliest, by symbol."""
    dates = sorted(trading_dates)
    if day not in dates or dates.index(day) == 0:
        return []
    lower, upper = session_close(dates[dates.index(day) - 1]), session_close(day)
    earliest: dict[str, EarningsEvent] = {}
    for event in events:
        if lower <= event.accepted_at < upper and event.accepted_at <= now:
            kept = earliest.get(event.symbol)
            if kept is None or event.accepted_at < kept.accepted_at:
                earliest[event.symbol] = event
    return [earliest[symbol] for symbol in sorted(earliest)]


def news_window(reaction_day: date, trading_dates: Sequence[date], now: datetime) -> tuple[datetime, datetime] | None:
    """Where an earnings headline for `reaction_day` can be: the previous session's close to this session's close, never past `now`.

    Anchored on the session, not on the 8-K: SEC's acceptance time can trail the real release by hours (about 4 h
    for JPM, UNH, AAPL, OMC), so a window built around it misses a wire that went out before it. Every wire that
    moves `reaction_day` falls after the previous close (an after-close release) or before this close (a pre-open
    or intraday one). Closes are taken as 16:00 ET (early closes are a known limit, spec §11). None when
    `reaction_day` is not a trading date, has no previous one, or `now` is before the previous close (the window
    would end before it starts).
    """
    dates = sorted(trading_dates)
    if reaction_day not in dates or dates.index(reaction_day) == 0:
        return None
    start, end = session_close(dates[dates.index(reaction_day) - 1]), min(now, session_close(reaction_day))
    return (start, end) if end >= start else None


def release_timing(accepted_at: datetime, reaction_day: date) -> str:
    """Say when in the day a release came out.

    Args:
        accepted_at: When the filing was accepted.
        reaction_day: The first session that can react to it.

    Returns:
        `after_close` if accepted before the reaction day, else `before_open` or `during_session`.
    """
    local = accepted_at.astimezone(MARKET_TZ)
    if local.date() < reaction_day:
        return "after_close"
    return "before_open" if local.time() < SESSION_OPEN else "during_session"
