"""Pure signals: the leverage tier and the ATR from daily bars (completed sessions only, oldest first)."""

from dataclasses import dataclass
from decimal import Decimal

import numpy as np
import pandas as pd
import pandas_ta_classic as ta


@dataclass(frozen=True)
class SignalParams:
    """Indicator lengths (in sessions), the ADX levels of the 2x and 3x tiers, and the two optional rule changes.

    `park_below_ema` False: below the EMA the tier is 1, never 0 (the stop is the only defence).
    `vol_x2` set: the 2x tier needs the index's realised volatility (yearly, over `vol_length` sessions) under it,
    in place of ADX above `adx_x2`. `macd_x2` True: the 2x tier also needs MACD above its signal. `sma_x2` set: the
    2x tier also needs the close above its simple average over that many sessions (never while the history is shorter).
    """

    ema_length: int = 100
    adx_length: int = 14
    adx_x2: float = 20
    adx_x3: float = 101  # above ADX's ceiling of 100: the 3x tier is off, as in the strategy's defaults
    macd_fast: int = 12
    macd_slow: int = 26
    macd_signal: int = 9
    park_below_ema: bool = True
    vol_x2: float | None = None
    vol_length: int = 20
    macd_x2: bool = False
    sma_x2: int | None = None


@dataclass(frozen=True)
class Reading:
    """The tier (0-3) of the last session and the values behind it, for the log line."""

    tier: int
    close: Decimal
    ema: Decimal
    adx: Decimal
    macd_up: bool
    vol: Decimal  # realised volatility, yearly fraction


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
    vol = close.transform(np.log).diff().rolling(params.vol_length).std() * np.sqrt(252)
    if ema is None or adx is None or macd is None:
        return None
    suffix = f"{params.macd_fast}_{params.macd_slow}_{params.macd_signal}"
    values = (
        close.iloc[-1],
        ema.iloc[-1],
        adx[f"ADX_{params.adx_length}"].iloc[-1],
        macd[f"MACD_{suffix}"].iloc[-1],
        macd[f"MACDs_{suffix}"].iloc[-1],
        vol.iloc[-1],
    )
    if any(pd.isna(value) for value in values):
        return None
    last, average, strength, line, signal, volatility = (float(value) for value in values)

    up = last > average
    macd_up = line > signal
    strong = volatility < params.vol_x2 if params.vol_x2 is not None else strength > params.adx_x2
    strong = strong and (macd_up or not params.macd_x2)
    if params.sma_x2 is not None:
        strong = strong and len(close) >= params.sma_x2 and last > float(np.mean(close.tail(params.sma_x2).to_numpy()))
    if up and strength > params.adx_x3:
        tier = 3
    elif up and strong:
        tier = 2
    elif up or macd_up or not params.park_below_ema:
        tier = 1
    else:
        tier = 0
    return Reading(tier, Decimal(str(last)), Decimal(str(average)), Decimal(str(strength)), macd_up, Decimal(str(volatility)))


def atr(frame: pd.DataFrame, length: int) -> Decimal | None:
    """Wilder ATR of the last row of `frame` (`high`, `low`, `close`), in price units; None when too short."""
    values = ta.atr(frame["high"], frame["low"], frame["close"], length=length, mamode="rma")
    if values is None or pd.isna(values.iloc[-1]):
        return None
    return Decimal(str(float(values.iloc[-1])))
