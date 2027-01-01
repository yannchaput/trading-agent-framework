"""The bar maths of the opening: splits, ATR, relative volume, the figures of each stock and the flat minute bars.

Signals read floats (bar maths); a `Pick` carries `Decimal`, converted through `str`.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from datetime import date, timedelta
from decimal import ROUND_HALF_UP, Decimal
from math import isfinite
from typing import cast

import numpy as np
import pandas as pd

from trading_agent_framework.entities.asset import Asset
from trading_agent_framework.entities.enums import OrderType, PositionSide
from trading_agent_framework.utils.clock import MARKET_TZ, MarketSession
from trading_agent_strategies.common.indicators import true_range
from trading_agent_strategies.common.opening.parameters import OpeningParameters
from trading_agent_strategies.common.universe_history import market_day

# `split_ratios` only counts a split that moved the opening price by half of it or more, so below this move a missed one is at most 4%.
SPLIT_MOVE = 0.02
_CENT = Decimal("0.01")
_COUNT_COLUMNS = ("volume", "trade_count")


@dataclass(frozen=True, slots=True)
class Candidate:
    """What the selection reads about one stock: today's opening bar, its relative volume, its ATR in dollars and yesterday.

    `volume` is the opening bar's. `previous_close` is yesterday's close as traded, in today's shares. `fall_before` is
    yesterday's low against the close before it (adjusted bars), 0.0 when unknown.
    """

    open: float
    high: float
    low: float
    close: float
    relative_volume: float
    atr: float
    volume: float
    previous_close: float
    fall_before: float


@dataclass(frozen=True, slots=True)
class Pick:
    """One trade to send: an entry, then a protective stop at `stop`, for `quantity` whole shares.

    `entry` is the price of a stop or limit entry. A market entry has none: it is the level the size and the stop are
    counted from.
    """

    symbol: str
    side: PositionSide
    entry: Decimal
    stop: Decimal
    quantity: Decimal
    relative_volume: float
    atr: float
    entry_type: OrderType = OrderType.STOP  # a MARKET or LIMIT entry without a fill is cancelled at the entry deadline


def split_ratios(daily: pd.DataFrame) -> pd.Series:
    """Shares after a split for one share before, per session; 1.0 without a split.

    The adjusted and traded volumes give the ratio, but they also differ on days without a split (`TBIO`), and Alpaca
    records a spin-off as a reverse split (`RTX`): it counts only when the traded price really moved by it at the open.

    Args:
        daily: One company's daily bars, oldest first, with `open`, `close`, `volume`, `traded_close` and `traded_volume`.

    Returns:
        The ratio of each session; 1.0 for the first, and where a price or volume is 0 or missing. A session's value uses its
        opening price, so it may be used from the open on, not before.
    """
    # In numpy: it runs for every stock every day, and is several times faster than on pandas columns.
    values = daily[["open", "close", "volume", "traded_close", "traded_volume"]].to_numpy(dtype="float64")
    opens, closes, volumes, traded_closes, traded_volumes = np.where(values > 0, values, np.nan).T
    scale = traded_volumes / volumes
    ratio = scale[1:] / scale[:-1]
    move = opens[1:] * traded_closes[1:] / closes[1:] / traded_closes[:-1]
    real = np.abs(np.log(move * ratio)) < np.abs(np.log(move))
    ratios = np.ones(len(daily))
    ratios[1:] = np.where(real, ratio, 1.0)
    return pd.Series(ratios, index=daily.index)


def wilder_atr(daily: pd.DataFrame, period: int) -> float | None:
    """Average true range with Wilder's smoothing.

    Args:
        daily: Adjusted daily bars, oldest first, with `high`, `low` and `close`.
        period: Bars of the average.

    Returns:
        The ATR in the bars' dollars, or None with fewer than `period + 1` bars (the first has no previous close).
    """
    if len(daily) < period + 1:
        return None
    high, low, close = (cast(pd.Series, daily[column]) for column in ("high", "low", "close"))
    true_ranges = true_range(high, low, close).iloc[1:].tolist()
    atr = sum(true_ranges[:period]) / period
    for value in true_ranges[period:]:
        atr = (atr * (period - 1) + value) / period
    return float(atr)


def relative_volume(today: float, past: Sequence[float], minimum: int) -> float | None:
    """Today's opening volume over the mean of the past ones.

    Args:
        today: Volume of today's opening bar.
        past: Volumes of the previous opening bars, on the same split scale as `today`.
        minimum: Fewest past bars that say anything.

    Returns:
        The ratio, or None with fewer than `minimum` past bars or a zero mean.
    """
    if len(past) < minimum or not sum(past):
        return None
    return today * len(past) / sum(past)


def enough_bars(shown: int, listed: int, limit: float) -> bool:
    """Whether no more than this share of the list is without an opening bar."""
    return listed - shown <= limit * listed


def build_candidates(
    opening: Mapping[Asset, pd.DataFrame], past: Mapping[date, Mapping[Asset, pd.DataFrame]], daily: Mapping[Asset, pd.DataFrame], split: Callable[[Asset], float], params: OpeningParameters
) -> dict[str, Candidate]:
    """The figures of every stock with an opening bar today, enough history and a relative volume above `min_relative_volume`.

    Args:
        opening: Today's opening bars.
        past: The previous opening bars, by day.
        daily: Daily bars through yesterday.
        split: Shares today for one share yesterday; only asked when the price moved.
        params: Strategy values.
    """
    candidates: dict[str, Candidate] = {}
    for asset, bars in daily.items():
        first = cast(dict[str, float], opening[asset].iloc[0].to_dict())
        moved = abs(first["open"] / bars["traded_close"].iloc[-1] - 1) > SPLIT_MOVE
        volumes = {day: frames[asset]["volume"].iloc[0] for day, frames in past.items() if asset in frames}
        candidate = _candidate(first, bars, volumes, split(asset) if moved else 1.0, params)
        if candidate is not None:
            candidates[asset.symbol] = candidate
    return candidates


def _candidate(first: Mapping[str, float], daily: pd.DataFrame, volumes: Mapping[date, float], split: float, params: OpeningParameters) -> Candidate | None:
    """One stock's figures, all in today's shares and in the dollars really traded.

    Args:
        first: Today's opening bar.
        daily: The company's daily bars through yesterday, oldest first.
        volumes: Volume of the previous opening bars, by day.
        split: Shares today for one share yesterday.
        params: Strategy values.

    Returns:
        The figures, or None without enough past opening bars or daily bars, or with a relative volume that is not above
        `min_relative_volume`: the ATR, slow to compute, is spared.
    """
    so_far = split_ratios(daily).cumprod()
    shares_now = so_far.iloc[-1] / so_far * split  # today's shares for one share of each session
    if not volumes:
        return None
    recent = shares_now[shares_now.index >= pd.Timestamp(min(volumes), tz=MARKET_TZ)]  # `market_day` is slow: not for every bar
    # A day without a daily bar is one of the company that had the ticker before.
    past = [volumes[day] * factor for stamp, factor in recent.items() if (day := market_day(cast(pd.Timestamp, stamp))) in volumes]
    volume = relative_volume(first["volume"], past, params.min_opening_bars)
    if volume is None or volume <= params.min_relative_volume:
        return None
    dollars = daily["traded_close"] / daily["close"] / shares_now  # today's dollars for one adjusted dollar of each session
    atr = wilder_atr(cast(pd.DataFrame, daily[["high", "low", "close"]]).mul(dollars, axis=0), params.atr_period)
    if atr is None:
        return None
    previous_close = float(daily["traded_close"].iloc[-1] / split)
    fall = float((daily["low"] / daily["close"].shift()).iloc[-1]) - 1
    return Candidate(first["open"], first["high"], first["low"], first["close"], volume, atr, first["volume"], previous_close, fall if isfinite(fall) else 0.0)


def is_sound(candidate: Candidate) -> bool:
    """Whether every figure is finite and every price above 0; anything else is bad data.

    `previous_close` is left to the strategy that reads it: ORB trades a stock whatever it is.
    """
    prices = (candidate.open, candidate.high, candidate.low, candidate.close)
    figures = (candidate.relative_volume, candidate.atr, candidate.volume, candidate.fall_before)
    return all(isfinite(value) for value in (*prices, *figures)) and min(prices) > 0


def cents(price: Decimal) -> Decimal:
    """A price to the nearest cent."""
    return price.quantize(_CENT, rounding=ROUND_HALF_UP)


def add_flat_bars(minutes: pd.DataFrame, session: MarketSession, exit_minutes: int) -> pd.DataFrame:
    """Add the minute bars an opening strategy cannot do without, when no trade made them.

    The backtest broker fills nothing without a bar: the bar closing 5 minutes after the open (entries are sent then), and
    those from the exit to the close. Each is flat at the last close before it, with no volume, so it uses past
    prices only.

    Args:
        minutes: One asset's bars of one session, indexed by bar close in New York time. Not modified.
        session: The session of the bars.
        exit_minutes: The exit comes this many minutes before the close.

    Returns:
        The bars with the missing ones added; same columns and dtypes.
    """
    if minutes.empty:
        return minutes
    index = pd.DatetimeIndex(minutes.index)
    for stamp in (session.open + timedelta(minutes=5), *(session.close - timedelta(minutes=left) for left in range(exit_minutes, -1, -1))):
        closes = cast(pd.Series, minutes.loc[index < stamp, "close"])
        if closes.empty or stamp in index:
            continue
        row = {column: 0 if column in _COUNT_COLUMNS else closes.iloc[-1] for column in minutes.columns}
        flat = pd.DataFrame(row, index=pd.DatetimeIndex([stamp]).tz_convert(index.tz).as_unit(index.unit)).astype(minutes.dtypes.to_dict())
        minutes = pd.concat([minutes, flat]).sort_index()
        index = pd.DatetimeIndex(minutes.index)
    return minutes
