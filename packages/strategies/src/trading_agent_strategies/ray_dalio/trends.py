"""The price trend of an ETF as one label, computed by code so no agent has to do arithmetic on bars (pure)."""

from __future__ import annotations

from collections.abc import Sequence
from statistics import fmean

from trading_agent_strategies.common.scoring import compute_return_from_prices

NO_HISTORY = "no price history"
_AVERAGE_SESSIONS = 200
_RETURN_SESSIONS = 63  # about 3 months


def trend_label(closes: Sequence[float]) -> str:
    """Label the trend of daily `closes` (oldest first): `NO_HISTORY` when there are fewer than 200."""
    if len(closes) < _AVERAGE_SESSIONS:
        return NO_HISTORY
    side = "above" if closes[-1] > fmean(closes[-_AVERAGE_SESSIONS:]) else "below"
    direction = "up" if (compute_return_from_prices(closes, _RETURN_SESSIONS) or 0.0) > 0 else "down"
    return f"{side} its 200-day average, {direction} over 3 months"
