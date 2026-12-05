"""Pure signals: the leverage tier and the ATR from daily bars (completed sessions only, oldest first)."""

from dataclasses import dataclass
from decimal import Decimal

import pandas as pd
import pandas_ta_classic as ta


@dataclass(frozen=True)
class SignalParams:
    """Indicator lengths (in sessions), the ADX levels of the 2x and 3x tiers and the direction filter."""

    ema_length: int = 100
    adx_length: int = 14
    adx_x2: float = 20
    adx_x3: float = 30
    macd_fast: int = 12
    macd_slow: int = 26
    macd_signal: int = 9
    di_filter: bool = False  # tiers 2 and 3 also need +DI above -DI (a rising trend, not a falling one)


@dataclass(frozen=True)
class Reading:
    """The tier (0-3) of the last session and the values behind it, for the log line."""

    tier: int
    close: Decimal
    ema: Decimal
    adx: Decimal
    plus_di: Decimal
    minus_di: Decimal
    macd_up: bool


def read_tier(frame: pd.DataFrame, params: SignalParams) -> Reading | None:
    """Read the tier on the last row of `frame`.

    Args:
        frame: daily `high`, `low`, `close` columns.
        params: indicator settings.

    Returns:
        The reading, or None when the history is too short for any of the indicators.
    """
    if len(frame) < params.ema_length:
        return None
    close = frame["close"]
    ema = ta.ema(close, length=params.ema_length)
    adx = ta.adx(frame["high"], frame["low"], close, length=params.adx_length)
    macd = ta.macd(close, fast=params.macd_fast, slow=params.macd_slow, signal=params.macd_signal)
    if ema is None or adx is None or macd is None:
        return None
    suffix = f"{params.macd_fast}_{params.macd_slow}_{params.macd_signal}"
    values = (
        close.iloc[-1],
        ema.iloc[-1],
        adx[f"ADX_{params.adx_length}"].iloc[-1],
        adx[f"DMP_{params.adx_length}"].iloc[-1],
        adx[f"DMN_{params.adx_length}"].iloc[-1],
        macd[f"MACD_{suffix}"].iloc[-1],
        macd[f"MACDs_{suffix}"].iloc[-1],
    )
    if any(pd.isna(value) for value in values):
        return None
    last, average, strength, plus_di, minus_di, line, signal = (float(value) for value in values)

    up = last > average
    leveraged = up and (plus_di > minus_di or not params.di_filter)
    macd_up = line > signal
    if leveraged and strength > params.adx_x3:
        tier = 3
    elif leveraged and strength > params.adx_x2:
        tier = 2
    elif up or macd_up:
        tier = 1
    else:
        tier = 0
    return Reading(tier, Decimal(str(last)), Decimal(str(average)), Decimal(str(strength)), Decimal(str(plus_di)), Decimal(str(minus_di)), macd_up)


def atr(frame: pd.DataFrame, length: int) -> Decimal | None:
    """Wilder ATR of the last row of `frame` (`high`, `low`, `close`), in price units; None when too short."""
    values = ta.atr(frame["high"], frame["low"], frame["close"], length=length, mamode="rma")
    if values is None or pd.isna(values.iloc[-1]):
        return None
    return Decimal(str(float(values.iloc[-1])))
