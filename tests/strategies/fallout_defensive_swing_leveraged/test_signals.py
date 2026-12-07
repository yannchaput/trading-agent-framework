"""Tier and ATR signals on synthetic daily bars."""

from decimal import Decimal

import pandas as pd

from trading_agent_strategies.fallout_defensive_swing_leveraged.signals import SignalParams, atr, read_tier

RISING = [100.0 + i for i in range(300)]
# Accelerating fall: a straight line leaves MACD equal to its signal, up to float noise.
FALLING = [1000.0 - 0.005 * i * i for i in range(300)]
FALL_THEN_BOUNCE = [400.0 - i for i in range(250)] + [151.0 + 3.0 * i for i in range(1, 11)]
# A long steady rise, then 10 falling sessions: still above its EMA100 with a high ADX, but MACD is under its signal.
RISE_THEN_DIP = [100.0 + i for i in range(250)] + [349.0 - 2.0 * j for j in range(1, 11)]
# A long fall, then a rally: above its EMA100 (about 245) but still under its SMA200 (about 285).
RALLY_IN_A_FALL = [400.0 - i for i in range(200)] + [201.0 + 3.0 * j for j in range(1, 21)]
# Accelerating rise: above the EMA100 with MACD above its signal.
ACCELERATING = [100.0 + 0.01 * i * i for i in range(300)]
# Same rise, swinging 5 points up and down every session: about 40% realised volatility a year.
CHOPPY_RISE = [100.0 + i + (5.0 if i % 2 else -5.0) for i in range(300)]


def _frame(closes: list[float], spread: float = 0.5) -> pd.DataFrame:
    return pd.DataFrame({"high": [c + spread for c in closes], "low": [c - spread for c in closes], "close": closes})


def _tier(closes: list[float], params: SignalParams) -> int:
    reading = read_tier(_frame(closes), params)
    assert reading is not None
    return reading.tier


def test_strong_uptrend_is_tier_3_when_the_3x_tier_is_on():
    assert _tier(RISING, SignalParams(adx_x3=30)) == 3


def test_strong_uptrend_stays_tier_2_by_default():  # the 3x tier is off: its threshold is above ADX's ceiling of 100
    assert _tier(RISING, SignalParams()) == 2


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


def test_downtrend_holds_the_index_when_parking_is_off():
    assert _tier(FALLING, SignalParams(park_below_ema=False)) == 1


def test_calm_uptrend_is_tier_2_under_the_volatility_cap():
    reading = read_tier(_frame(RISING), SignalParams(adx_x2=1000, vol_x2=0.12))

    assert reading is not None
    assert reading.vol < Decimal("0.12")
    assert reading.tier == 2  # the cap replaces ADX: an ADX level of 1000 would give tier 1


def test_choppy_uptrend_stays_tier_1_over_the_volatility_cap():
    reading = read_tier(_frame(CHOPPY_RISE), SignalParams(vol_x2=0.12))

    assert reading is not None
    assert reading.close > reading.ema
    assert reading.vol > Decimal("0.12")
    assert reading.tier == 1


def test_parking_and_adx_tier_2_are_the_defaults():
    assert SignalParams().park_below_ema is True
    assert SignalParams().vol_x2 is None


def test_macd_under_its_signal_holds_tier_1_when_the_2x_tier_needs_macd():
    ungated = read_tier(_frame(RISE_THEN_DIP), SignalParams())
    gated = read_tier(_frame(RISE_THEN_DIP), SignalParams(macd_x2=True))

    assert ungated is not None and gated is not None
    assert gated.close > gated.ema and not gated.macd_up and gated.adx > 20  # the frame is what the test needs
    assert (ungated.tier, gated.tier) == (2, 1)


def test_macd_above_its_signal_keeps_tier_2_when_the_2x_tier_needs_macd():
    reading = read_tier(_frame(ACCELERATING), SignalParams(macd_x2=True))

    assert reading is not None
    assert reading.macd_up
    assert reading.tier == 2


def test_the_macd_condition_also_applies_to_the_volatility_cap():
    reading = read_tier(_frame(RISE_THEN_DIP), SignalParams(vol_x2=1.0, macd_x2=True))

    assert reading is not None
    assert reading.tier == 1  # volatility is under a 100% cap, but MACD is down


def test_the_2x_tier_does_not_need_macd_by_default():
    assert SignalParams().macd_x2 is False


def test_a_rally_under_the_sma_holds_tier_1_when_the_2x_tier_needs_it():
    ungated = read_tier(_frame(RALLY_IN_A_FALL), SignalParams(vol_x2=1.0))
    gated = read_tier(_frame(RALLY_IN_A_FALL), SignalParams(vol_x2=1.0, sma_x2=200))

    assert ungated is not None and gated is not None
    assert gated.close > gated.ema  # the frame is what the test needs
    assert (ungated.tier, gated.tier) == (2, 1)


def test_a_rise_above_the_sma_keeps_tier_2_when_the_2x_tier_needs_it():
    reading = read_tier(_frame(RISING), SignalParams(sma_x2=200))

    assert reading is not None
    assert reading.tier == 2


def test_too_short_a_history_for_the_sma_blocks_the_2x_tier():
    reading = read_tier(_frame(RISING[:150]), SignalParams(sma_x2=200))

    assert reading is not None
    assert reading.tier == 1


def test_the_2x_tier_does_not_need_the_sma_by_default():
    assert SignalParams().sma_x2 is None


def test_too_short_history_reads_nothing():
    assert read_tier(_frame(RISING[:50]), SignalParams()) is None


def test_history_too_short_for_adx_reads_nothing():
    assert read_tier(_frame(RISING[:20]), SignalParams(ema_length=10)) is None


def test_atr_of_a_constant_range_is_that_range():
    assert atr(_frame([100.0] * 60, spread=0.5), 14) == Decimal("1.0")


def test_atr_of_too_short_history_is_none():
    assert atr(_frame([100.0] * 5), 14) is None
