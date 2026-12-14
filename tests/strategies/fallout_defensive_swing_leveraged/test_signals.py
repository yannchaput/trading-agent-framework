"""Leverage from volatility, the sleeve's fund weights, and the old tier and ATR signals."""

from collections.abc import Sequence
from decimal import Decimal

import pandas as pd
import pytest

from trading_agent_framework.utils.helpers import BUY_BUFFER
from trading_agent_strategies.common.portfolio import target_portfolio
from trading_agent_strategies.fallout_defensive_swing_leveraged.signals import SignalParams, VolParams, atr, read_leverage, read_tier, sleeve_weights


def _closes(returns: Sequence[float]) -> pd.Series:
    prices = [100.0]
    for move in returns:
        prices.append(prices[-1] * (1 + move))
    return pd.Series(prices)


def _leverage(returns: Sequence[float]) -> float:
    reading = read_leverage(_closes(returns), VolParams())
    assert reading is not None
    return reading.leverage


def test_calm_index_is_capped_at_two() -> None:
    assert _leverage([0.005, -0.005] * 15) == 2.0


def test_wild_index_is_floored_at_half() -> None:
    assert _leverage([0.05, -0.05] * 15) == 0.5


def test_leverage_is_target_over_vol_in_between() -> None:
    reading = read_leverage(_closes([0.012, -0.012] * 15), VolParams())

    assert reading is not None
    assert reading.leverage == pytest.approx(0.28 / reading.vol)
    assert 0.5 < reading.leverage < 2.0


def test_zero_volatility_is_capped_at_two() -> None:
    reading = read_leverage(pd.Series([100.0] * 30), VolParams())

    assert reading is not None
    assert reading.leverage == 2.0


def test_short_history_has_no_reading() -> None:
    assert read_leverage(pd.Series([100.0 + i for i in range(20)]), VolParams()) is None  # 20 closes = 19 returns


def test_vol_uses_only_the_last_twenty_returns() -> None:
    assert _leverage([0.2, -0.2] * 10 + [0.005, -0.005] * 10) == 2.0


@pytest.mark.parametrize(("leverage", "one_x", "two_x"), [(2.0, 0.0, 0.49), (1.5, 0.245, 0.245), (1.0, 0.49, 0.0), (0.7, 0.343, 0.0), (0.5, 0.245, 0.0)])
def test_sleeve_weights(leverage: float, one_x: float, two_x: float) -> None:
    assert sleeve_weights(leverage, 0.49, {1: "QQQ", 2: "QLD"}) == pytest.approx({"QQQ": one_x, "QLD": two_x})


def test_weights_never_exceed_the_investable_book() -> None:
    weights = {**sleeve_weights(2.0, 0.49, {1: "SPY", 2: "SSO"}), **sleeve_weights(2.0, 0.49, {1: "QQQ", 2: "QLD"})}

    assert sum(weights.values()) == pytest.approx(0.98)
    target_portfolio(weights, cash_buffer=float(BUY_BUFFER))  # raises above the investable book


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


def test_the_entry_cap_is_a_setting():
    reading = read_tier(_frame(RISING), SignalParams(vol_x2_entry=0.0))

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
