"""Leverage from volatility, and the sleeve's fund weights."""

from collections.abc import Sequence

import pandas as pd
import pytest

from trading_agent_framework.utils.helpers import BUY_BUFFER
from trading_agent_strategies.common.portfolio import target_portfolio
from trading_agent_strategies.fallout_defensive_swing_leveraged.signals import VolParams, read_leverage, sleeve_weights

PARAMS = VolParams(target_vol=0.28, vol_length=20, leverage_min=0.5, leverage_max=2.0)


def _closes(returns: Sequence[float]) -> pd.Series:
    prices = [100.0]
    for move in returns:
        prices.append(prices[-1] * (1 + move))
    return pd.Series(prices)


def _leverage(returns: Sequence[float]) -> float:
    reading = read_leverage(_closes(returns), PARAMS)
    assert reading is not None
    return reading.leverage


def test_calm_index_is_capped_at_two() -> None:
    assert _leverage([0.005, -0.005] * 15) == 2.0


def test_wild_index_is_floored_at_half() -> None:
    assert _leverage([0.05, -0.05] * 15) == 0.5


def test_leverage_is_target_over_vol_in_between() -> None:
    reading = read_leverage(_closes([0.012, -0.012] * 15), PARAMS)

    assert reading is not None
    assert reading.leverage == pytest.approx(0.28 / reading.vol)
    assert 0.5 < reading.leverage < 2.0


def test_zero_volatility_is_capped_at_two() -> None:
    reading = read_leverage(pd.Series([100.0] * 30), PARAMS)

    assert reading is not None
    assert reading.leverage == 2.0


def test_short_history_has_no_reading() -> None:
    assert read_leverage(pd.Series([100.0 + i for i in range(20)]), PARAMS) is None  # 20 closes = 19 returns


def test_vol_uses_only_the_last_twenty_returns() -> None:
    assert _leverage([0.2, -0.2] * 10 + [0.005, -0.005] * 10) == 2.0


@pytest.mark.parametrize(("leverage", "one_x", "two_x"), [(2.0, 0.0, 0.49), (1.5, 0.245, 0.245), (1.0, 0.49, 0.0), (0.7, 0.343, 0.0), (0.5, 0.245, 0.0)])
def test_sleeve_weights(leverage: float, one_x: float, two_x: float) -> None:
    assert sleeve_weights(leverage, 0.49, {1: "QQQ", 2: "QLD"}) == pytest.approx({"QQQ": one_x, "QLD": two_x})


def test_weights_never_exceed_the_investable_book() -> None:
    weights = {**sleeve_weights(2.0, 0.49, {1: "SPY", 2: "SSO"}), **sleeve_weights(2.0, 0.49, {1: "QQQ", 2: "QLD"})}

    assert sum(weights.values()) == pytest.approx(0.98)
    target_portfolio(weights, cash_buffer=float(BUY_BUFFER))  # raises above the investable book


def test_a_missing_close_inside_the_window_has_no_reading() -> None:
    closes = _closes([0.01, -0.01] * 15)
    closes.iloc[-5] = float("nan")

    assert read_leverage(closes, PARAMS) is None
