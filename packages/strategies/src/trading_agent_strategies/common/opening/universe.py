"""The monthly lists of the opening in a backtest: the most traded stocks of the session before each month, dead companies included."""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from datetime import date
from itertools import pairwise

import pandas as pd

from trading_agent_framework.utils.errors import UniverseHistoryError
from trading_agent_strategies.common.all_stocks.bars import read_bars
from trading_agent_strategies.common.all_stocks.build import FIRST_MONTH, AllStocks, ensure_all_stocks
from trading_agent_strategies.common.opening.parameters import OpeningParameters
from trading_agent_strategies.common.universe_history import _month_keys, monthly_lists

FIRST_START = date(2016, 2, 1)  # Alpaca's prices start in January 2016, and a month is ranked on the session before it


def opening_stocks(start: date, end: date) -> AllStocks:
    """The all-stocks universe for a window, with prices from January 2016 on.

    It refuses to be built for months before `FIRST_MONTH`, a limit of other strategies: `backtest_lists` ranks those itself.
    """
    return ensure_all_stocks(max(start, FIRST_MONTH), max(end, FIRST_MONTH))


def rank_months(frames: Mapping[str, pd.DataFrame], sessions: Sequence[date], months: Sequence[str], params: OpeningParameters) -> dict[str, tuple[str, ...]]:
    """The ranking rule: a price above the limit, then the highest dollar volume of the last session before the month.

    Args:
        frames: Daily bars by stock, with `traded_close` and `traded_volume`.
        sessions: Market sessions, from the last one before the first month on.
        months: Months to rank ("YYYY-MM").
        params: Price limit and number of stocks.

    Returns:
        The keys of `frames` by month, highest first.
    """
    above = math.nextafter(params.min_price, math.inf)
    return monthly_lists(frames, sessions, months, min_price=above, min_dollar_volume=0, top_n=params.universe_size, lookback=1)


def backtest_lists(stocks: AllStocks, sessions: Sequence[date], start: date, end: date, params: OpeningParameters) -> dict[str, tuple[str, ...]]:
    """The tickers traded each month, by dollar volume of the last session before the month, highest first.

    Args:
        stocks: The universe and its cached daily prices.
        sessions: Every market session from the month before `start` to the end of `end`'s month.
        start: First day of the backtest.
        end: Last day of the backtest.
        params: Price limit and number of stocks.

    Returns:
        The tickers by month ("YYYY-MM"), from `start`'s to `end`'s.

    Raises:
        UniverseHistoryError: If `start` is before `FIRST_START`, or `sessions` does not cover the months.
    """
    if start < FIRST_START:
        raise UniverseHistoryError(f"the first day a backtest can start on is {FIRST_START}, not {start}: a month is ranked on the session before it, and Alpaca has no prices before 2016")
    # Only the last session of each month is kept: a stock that did not trade that day is not ranked on an older one.
    ranked_on = pd.DatetimeIndex([before for before, after in pairwise(sorted(sessions)) if before.month != after.month])
    frames: dict[str, pd.DataFrame] = {}
    for listing in stocks.listings:
        bars = read_bars(stocks.cache_dir, listing.file, ["traded_close", "traded_volume"]).loc[listing.first_session.isoformat() : listing.last_session.isoformat()]
        frames[listing.key] = bars.loc[pd.DatetimeIndex(bars.index).tz_localize(None).normalize().isin(ranked_on)]
    by_key = rank_months(frames, sessions, _month_keys(start, end), params)
    ticker_of = {listing.key: listing.ticker for listing in stocks.listings}
    return {month: tuple(ticker_of[key] for key in keys) for month, keys in by_key.items()}
