"""Pure signals: a sleeve's leverage from its index's volatility, and the fund weights it becomes (completed sessions only, oldest first)."""

from collections.abc import Mapping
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
    vol_x2_entry: float = 0.20  # any other sleeve enters 2x only under this lower cap
    vol_length: int = 20


@dataclass(frozen=True)
class TierReading:
    """The tier (1 or 2) of the last session and the values behind it, for the log line."""

    tier: int
    close: Decimal
    ema: Decimal
    vol: Decimal  # realised volatility, yearly fraction


@dataclass(frozen=True)
class VolParams:
    """The volatility target (yearly fraction), the window in sessions, and the leverage bounds."""

    target_vol: float = 0.28
    vol_length: int = 20
    leverage_min: float = 0.5
    leverage_max: float = 2.0


@dataclass(frozen=True)
class Reading:
    """One index's realised volatility (yearly fraction) and the leverage it gives."""

    vol: float
    leverage: float


def read_leverage(closes: pd.Series, params: VolParams) -> Reading | None:
    """`target_vol / volatility` of the last `vol_length` daily log returns, kept within the bounds.

    Args:
        closes: daily closes, oldest first.
        params: the target, the window and the bounds.

    Returns:
        The reading, or None when there are fewer than `vol_length + 1` closes or the volatility is not a number.
    """
    if len(closes) < params.vol_length + 1:
        return None
    returns = closes.iloc[-params.vol_length - 1 :].transform(np.log).diff().iloc[1:]
    vol = float(returns.std() * np.sqrt(252))
    if np.isnan(vol):
        return None
    leverage = params.leverage_max if vol == 0 else params.target_vol / vol
    return Reading(vol, min(max(leverage, params.leverage_min), params.leverage_max))


def sleeve_weights(leverage: float, weight: float, funds: Mapping[int, str]) -> dict[str, float]:
    """The book weight of a sleeve's 1x fund `funds[1]` and 2x fund `funds[2]` at `leverage`.

    At or above 1x the sleeve is fully invested, split so that its exposure is `weight * leverage`; under 1x only the 1x
    fund is held and the rest of `weight` is left to the parking symbol. Both funds are always listed, at 0 when unused.
    """
    one, two = (2 - leverage, leverage - 1) if leverage >= 1 else (leverage, 0.0)
    return {funds[1]: weight * one, funds[2]: weight * two}


def read_tier(frame: pd.DataFrame, params: SignalParams, previous: int | None = None) -> TierReading | None:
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
    cap = params.vol_x2 if previous == 2 else params.vol_x2_entry
    tier = 2 if last > average and volatility < cap else 1
    return TierReading(tier, Decimal(str(last)), Decimal(str(average)), Decimal(str(volatility)))


def atr(frame: pd.DataFrame, length: int) -> Decimal | None:
    """Wilder ATR of the last row of `frame` (`high`, `low`, `close`), in price units; None when too short."""
    values = ta.atr(frame["high"], frame["low"], frame["close"], length=length, mamode="rma")
    if values is None or pd.isna(values.iloc[-1]):
        return None
    return Decimal(str(float(values.iloc[-1])))
