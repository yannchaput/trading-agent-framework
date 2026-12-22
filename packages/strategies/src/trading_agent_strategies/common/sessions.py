"""Session helpers shared by the daily strategies (pure): today's partial bar, and the iteration's market time."""

from __future__ import annotations

import re
from collections.abc import Collection, Mapping
from datetime import date, time

import pandas as pd

from trading_agent_framework.utils.clock import MARKET_TZ
from trading_agent_framework.utils.errors import ConfigurationError

# A start at or after close - minutes_before_closing runs no iteration that session (the executor skips it), so
# the latest value assumes the strategy's default minutes_before_closing = 1.
_REBALANCE_EARLIEST = time(9, 30)
_REBALANCE_LATEST = time(15, 59)
_REBALANCE_TIME_PATTERN = re.compile(r"\d{2}:\d{2}")


def parse_rebalance_time(value: str) -> time:
    """`HH:MM` in market time (America/New_York), 09:30 <= t < 15:59: when the executor runs each session's iteration.

    On a half-day (13:00 close) a start at or after 12:59 runs no iteration that session, so such a Tuesday loses that
    week's rebalance (the default 12:00 is safe).
    """
    if not isinstance(value, str) or not _REBALANCE_TIME_PATTERN.fullmatch(value):
        raise ConfigurationError(f"rebalance_time must be HH:MM in market time, got {value!r}")
    try:
        parsed = time.fromisoformat(value)
    except ValueError:
        raise ConfigurationError(f"rebalance_time must be a valid HH:MM in market time, got {value!r}") from None
    if not _REBALANCE_EARLIEST <= parsed < _REBALANCE_LATEST:
        raise ConfigurationError(f"rebalance_time must be at or after {_REBALANCE_EARLIEST:%H:%M} and before {_REBALANCE_LATEST:%H:%M} (market time), got {value!r}")
    return parsed


def bar_dates(frame: pd.DataFrame) -> list[date]:
    """List the session dates of a daily-bar frame.

    Args:
        frame: Daily bars indexed by timezone-aware timestamps.

    Returns:
        The dates in the market timezone, in frame order.

    Raises:
        ValueError: If the index is not timezone-aware.
    """
    index = pd.DatetimeIndex(frame.index)
    if index.tz is None:
        raise ValueError("daily bars must be indexed by tz-aware timestamps")
    return [stamp.date() for stamp in index.tz_convert(MARKET_TZ)]


def completed_bars(df: pd.DataFrame, today: date) -> pd.DataFrame:
    """`df` without its bars dated `today` or later (market time): while a session is open its daily bar is partial.

    The strategy only iterates between its start time and the close, so a bar dated today is always partial
    there. In backtests the data gate already hides it and this is a no-op.
    """
    return df.loc[df.index < pd.Timestamp(today, tz=MARKET_TZ)]


def stopped_trading(last_sessions: Mapping[str, date], held: Collection[str]) -> set[str]:
    """The stocks a backtest must not rank: their last bar is older than the newest one, so they are halted or delisted.

    Without this a delisted stock keeps its rank, and a place that nothing can be bought for, until the month's list drops
    it. Backtests only: live, Yahoo can miss the last day of a stock that trades.

    Args:
        last_sessions: Day of the last completed bar of every stock.
        held: Held stocks, never returned: the broker closes the delisted ones, so these are only halted.
    """
    newest = max(last_sessions.values(), default=None)
    return {symbol for symbol, day in last_sessions.items() if day != newest and symbol not in held}
