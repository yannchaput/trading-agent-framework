"""Pure signals: the leverage tier and the ATR from daily bars (completed sessions only, oldest first)."""

from dataclasses import dataclass
from decimal import Decimal

import numpy as np
import pandas as pd
import pandas_ta_classic as ta


@dataclass(frozen=True)
class SignalParams:
    """Indicator lengths (in sessions) and the volatility caps of the 2x tier (yearly fractions: 0.25 = 25%)."""

    ema_length: int = 100
    vol_x2: float = 0.25  # a sleeve already at 2x keeps it under this cap
    vol_x2_entry: float | None = None  # any other sleeve enters 2x only under this cap; None = `vol_x2`
    vol_length: int = 20


@dataclass(frozen=True)
class Reading:
    """The tier (1 or 2) of the last session and the values behind it, for the log line."""

    tier: int
    close: Decimal
    ema: Decimal
    vol: Decimal  # realised volatility, yearly fraction


def read_tier(frame: pd.DataFrame, params: SignalParams, previous: int | None = None) -> Reading | None:
    """Read the tier on the last row of `frame`: 2 while the close is above its EMA and the volatility is under the cap, else 1.

    Args:
        frame: daily `close` column.
        params: indicator settings.
        previous: the sleeve's tier at its last plan; 2 keeps the `vol_x2` cap, anything else needs `vol_x2_entry`.

    Returns:
        The reading, or None when the history is too short for any of the indicators.
    """
    if len(frame) < params.ema_length:
        return None
    close = frame["close"]
    ema = ta.ema(close, length=params.ema_length)
    vol = close.transform(np.log).diff().rolling(params.vol_length).std() * np.sqrt(252)
    if ema is None:
        return None
    values = (close.iloc[-1], ema.iloc[-1], vol.iloc[-1])
    if any(pd.isna(value) for value in values):
        return None
    last, average, volatility = (float(value) for value in values)
    cap = params.vol_x2 if previous == 2 or params.vol_x2_entry is None else params.vol_x2_entry
    tier = 2 if last > average and volatility < cap else 1
    return Reading(tier, Decimal(str(last)), Decimal(str(average)), Decimal(str(volatility)))


def atr(frame: pd.DataFrame, length: int) -> Decimal | None:
    """Wilder ATR of the last row of `frame` (`high`, `low`, `close`), in price units; None when too short."""
    values = ta.atr(frame["high"], frame["low"], frame["close"], length=length, mamode="rma")
    if values is None or pd.isna(values.iloc[-1]):
        return None
    return Decimal(str(float(values.iloc[-1])))
