"""Pure signals: a sleeve's leverage from its index's volatility, and the fund weights it becomes (completed sessions only, oldest first)."""

from collections.abc import Mapping
from dataclasses import dataclass

import numpy as np
import pandas as pd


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
    if returns.isna().any():  # `std` would skip it and read a shorter window
        return None
    vol = float(returns.std() * np.sqrt(252))
    leverage = params.leverage_max if vol == 0 else params.target_vol / vol
    return Reading(vol, min(max(leverage, params.leverage_min), params.leverage_max))


def sleeve_weights(leverage: float, weight: float, funds: Mapping[int, str]) -> dict[str, float]:
    """The book weight of a sleeve's 1x fund `funds[1]` and 2x fund `funds[2]` at `leverage`.

    At or above 1x the sleeve is fully invested, split so that its exposure is `weight * leverage`; under 1x only the 1x
    fund is held and the rest of `weight` is left to the parking symbol. Both funds are always listed, at 0 when unused.
    """
    one, two = (2 - leverage, leverage - 1) if leverage >= 1 else (leverage, 0.0)
    return {funds[1]: weight * one, funds[2]: weight * two}
