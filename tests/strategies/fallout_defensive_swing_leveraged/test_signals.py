"""Tier and ATR signals on synthetic daily bars."""

from decimal import Decimal

import pandas as pd
import pytest

from trading_agent_strategies.fallout_defensive_swing_leveraged.signals import SignalParams, atr, read_tier

RISING = [100.0 + i for i in range(300)]
FALLING = [1000.0 - 0.005 * i * i for i in range(300)]
# Same rise, swinging 5 points up and down every session: about 40% realised volatility a year.
CHOPPY_RISE = [100.0 + i + (5.0 if i % 2 else -5.0) for i in range(300)]


def _frame(closes: list[float], spread: float = 0.5) -> pd.DataFrame:
    return pd.DataFrame({"high": [c + spread for c in closes], "low": [c - spread for c in closes], "close": closes})


def test_calm_uptrend_is_tier_2():
    reading = read_tier(_frame(RISING), SignalParams())

    assert reading is not None
    assert reading.close > reading.ema
    assert reading.vol < Decimal("0.25")
    assert reading.tier == 2


def test_choppy_uptrend_stays_tier_1_over_the_volatility_cap():
    reading = read_tier(_frame(CHOPPY_RISE), SignalParams())

    assert reading is not None
    assert reading.close > reading.ema
    assert reading.vol > Decimal("0.25")
    assert reading.tier == 1


def test_the_cap_is_a_setting():
    reading = read_tier(_frame(RISING), SignalParams(vol_x2=0.0))

    assert reading is not None
    assert reading.tier == 1


def test_downtrend_holds_tier_1_never_cash():
    reading = read_tier(_frame(FALLING), SignalParams())

    assert reading is not None
    assert reading.close < reading.ema
    assert reading.tier == 1


def test_too_short_history_reads_nothing():
    assert read_tier(_frame(RISING[:50]), SignalParams()) is None


def test_history_too_short_for_the_volatility_reads_nothing():
    assert read_tier(_frame(RISING[:20]), SignalParams(ema_length=10)) is None


def test_atr_of_a_constant_range_is_that_range():
    assert atr(_frame([100.0] * 60, spread=0.5), 14) == Decimal("1.0")


def test_atr_of_too_short_history_is_none():
    assert atr(_frame([100.0] * 5), 14) is None


def _choppy_vol() -> float:
    reading = read_tier(_frame(CHOPPY_RISE), SignalParams())
    assert reading is not None
    return float(reading.vol)


@pytest.mark.parametrize(("previous", "tier"), [(2, 2), (1, 1), (None, 1)])
def test_2x_is_entered_under_the_entry_cap_and_kept_under_the_exit_cap(previous: int | None, tier: int) -> None:
    v = _choppy_vol()
    reading = read_tier(_frame(CHOPPY_RISE), SignalParams(vol_x2=v + 0.01, vol_x2_entry=v - 0.01), previous=previous)

    assert reading is not None
    assert reading.tier == tier


def test_without_an_entry_cap_the_previous_tier_does_not_matter() -> None:
    v = _choppy_vol()
    reading = read_tier(_frame(CHOPPY_RISE), SignalParams(vol_x2=v + 0.01), previous=1)

    assert reading is not None
    assert reading.tier == 2
