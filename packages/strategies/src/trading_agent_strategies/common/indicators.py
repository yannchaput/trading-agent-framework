"""Bar indicator maths shared by strategies (pure, float64)."""

from __future__ import annotations

import pandas as pd


def true_range(high: pd.Series, low: pd.Series, close: pd.Series) -> pd.Series:
    """Per-bar true range: the widest of high-low and the gaps from the previous close.

    Args:
        high: Bar highs, oldest first.
        low: Bar lows, same index.
        close: Bar closes, same index.

    Returns:
        One value per bar; the first, which has no previous close, is its high minus its low.
    """
    previous = close.shift(1)
    return pd.concat([high - low, (high - previous).abs(), (low - previous).abs()], axis=1).max(axis=1)
