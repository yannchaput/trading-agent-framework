"""Which stocks have fallen far and started to rise again. Pure, no I/O.

A backtest's `close` is adjusted for splits that came later: a stock that traded at $4.88 can read $170. Percentages are
right with it, but any price shown to an agent must be the one traded that day.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from trading_agent_strategies.diamonds.parameters import DiamondsParams

YEAR = 252
MONTH = 20
AVERAGE = 50


@dataclass(frozen=True, slots=True)
class PoolRow:
    """One candidate.

    Attributes:
        symbol: Ticker.
        fall: Fall from the one-year high (0.6 = down 60%).
        rise: Rise from the one-year low.
        change_20: Change over 20 sessions.
        price: Price really traded at the last close.
        dollars_per_day: Median dollars traded per day over 20 sessions.
        company: Company name, the ticker when unknown.
        forms: SEC forms filed in the last sessions.
        has_filings: Whether the company is known to the SEC.
    """

    symbol: str
    fall: float
    rise: float
    change_20: float
    price: float
    dollars_per_day: float
    company: str = ""
    forms: tuple[str, ...] = ()
    has_filings: bool = False


def pool_row(symbol: str, frame: pd.DataFrame, params: DiamondsParams) -> PoolRow | None:
    """The stock's figures when it fits the pool, else None.

    Args:
        symbol: Ticker.
        frame: Its completed daily bars, oldest first.
        params: The settings.
    """
    if len(frame) < YEAR:
        return None
    close = frame["close"].to_numpy(dtype=float)[-YEAR:]
    last = close[-1]
    fall = 1 - last / close.max()
    # Rounded: 1 - 60 / 100 is 0.40000000000000002 or less depending on the prices. A NaN anywhere fails the comparisons.
    if not (round(fall, 9) >= params.min_fall and last > close[-AVERAGE:].mean() and last > close[-MONTH - 1]):
        return None
    traded = "traded_close" in frame.columns
    price = frame["traded_close" if traded else "close"].to_numpy(dtype=float)[-MONTH:]
    volume = frame["traded_volume" if traded else "volume"].to_numpy(dtype=float)[-MONTH:]
    return PoolRow(
        symbol=symbol,
        fall=float(fall),
        rise=float(last / close.min() - 1),
        change_20=float(last / close[-MONTH - 1] - 1),
        price=float(price[-1]),
        dollars_per_day=float(np.median(price * volume)),
        company=symbol,
    )


def as_traded(frame: pd.DataFrame) -> pd.DataFrame:
    """The bars in the share count of the last one, so that they end at the price really traded that day."""
    if "traded_close" not in frame.columns:
        return frame
    scale = frame["traded_close"].iloc[-1] / frame["close"].iloc[-1]
    shown = frame.copy()
    shown[["open", "high", "low", "close"]] *= scale
    shown["volume"] /= scale
    return shown
