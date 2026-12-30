"""The true range shared by the ATR calculations."""

from __future__ import annotations

import math

import pandas as pd

from trading_agent_strategies.common.indicators import true_range


def test_true_range_is_the_widest_of_the_range_and_the_gaps_from_the_previous_close() -> None:
    high = pd.Series([11.0, 16.0, 13.0])
    low = pd.Series([9.0, 15.0, 12.0])
    close = pd.Series([10.0, 15.5, 12.5])

    ranges = true_range(high, low, close).tolist()

    assert ranges == [2.0, 6.0, 3.5]  # no previous close; gap up 16 - 10; gap down 15.5 - 12
    assert not any(math.isnan(value) for value in ranges)
