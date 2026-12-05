"""Tier and ATR signals on synthetic daily bars."""

from decimal import Decimal

import pandas as pd

from trading_agent_strategies.fallout_defensive_swing_leveraged.signals import SignalParams, atr, read_tier

RISING = [100.0 + i for i in range(300)]
# Accelerating fall: a straight line leaves MACD equal to its signal, up to float noise.
FALLING = [1000.0 - 0.005 * i * i for i in range(300)]
FALL_THEN_BOUNCE = [400.0 - i for i in range(250)] + [151.0 + 3.0 * i for i in range(1, 11)]


def _frame(closes: list[float], spread: float = 0.5) -> pd.DataFrame:
    return pd.DataFrame({"high": [c + spread for c in closes], "low": [c - spread for c in closes], "close": closes})


def _tier(closes: list[float], params: SignalParams) -> int:
    reading = read_tier(_frame(closes), params)
    assert reading is not None
    return reading.tier


def test_strong_uptrend_is_tier_3():
    assert _tier(RISING, SignalParams()) == 3


def test_x3_threshold_is_a_parameter():
    assert _tier(RISING, SignalParams(adx_x3=1000)) == 2


def test_weak_uptrend_is_tier_1():
    assert _tier(RISING, SignalParams(adx_x2=1000, adx_x3=1000)) == 1


def test_downtrend_is_tier_0():
    assert _tier(FALLING, SignalParams()) == 0


def test_below_ema_with_macd_turning_up_is_tier_1():
    reading = read_tier(_frame(FALL_THEN_BOUNCE), SignalParams())

    assert reading is not None
    assert reading.close < reading.ema
    assert reading.macd_up
    assert reading.tier == 1


def test_too_short_history_reads_nothing():
    assert read_tier(_frame(RISING[:50]), SignalParams()) is None


def test_history_too_short_for_adx_reads_nothing():
    assert read_tier(_frame(RISING[:20]), SignalParams(ema_length=10)) is None


def test_atr_of_a_constant_range_is_that_range():
    assert atr(_frame([100.0] * 60, spread=0.5), 14) == Decimal("1.0")


def test_atr_of_too_short_history_is_none():
    assert atr(_frame([100.0] * 5), 14) is None


# Steep rise, then a sharp drop that stays above the EMA100: up, ADX still high, but -DI > +DI.
RISE_THEN_DROP = [100.0 + 2.0 * i for i in range(290)] + [678.0 - 8.0 * i for i in range(1, 11)]


def test_rise_then_drop_is_up_with_a_falling_direction():
    reading = read_tier(_frame(RISE_THEN_DROP), SignalParams())
    assert reading is not None
    assert reading.close > reading.ema and reading.minus_di > reading.plus_di
    assert reading.tier >= 2


def test_di_filter_drops_a_falling_strong_trend_to_tier_1():
    assert _tier(RISE_THEN_DROP, SignalParams(di_filter=True)) == 1


def test_di_filter_keeps_a_rising_strong_trend_at_tier_3():
    assert _tier(RISING, SignalParams(di_filter=True)) == 3


def test_di_filter_leaves_a_downtrend_at_tier_0():
    assert _tier(FALLING, SignalParams(di_filter=True)) == 0
