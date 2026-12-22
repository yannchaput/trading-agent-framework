"""Tests for the predefined backtest windows."""

from datetime import datetime

import pytest

from trading_agent_framework.backtesting.time_window import PredefinedWindow, backtest_window
from trading_agent_framework.utils.clock import MARKET_TZ


def test_every_latest_window_keeps_its_base_start_and_ends_later() -> None:
    """A `_latest` twin differs from its base window only by a later end."""
    latest = [w for w in PredefinedWindow if w.endswith("_latest")]
    twinned = {PredefinedWindow(w.removesuffix("_latest")) for w in latest}
    assert set(PredefinedWindow) - twinned - set(latest) == {PredefinedWindow.BASELINE_2Y_HI_TECH_FALL}
    for window in latest:
        base_start, base_end = backtest_window(PredefinedWindow(window.removesuffix("_latest")))
        start, end = backtest_window(window)
        assert start == base_start
        assert end > base_end
        assert start.tzinfo is not None and end.tzinfo is not None


def test_hi_tech_fall_baseline_has_its_own_fixed_dates() -> None:
    """The baseline has no `_latest` twin and its own start and end, in that order."""
    assert backtest_window(PredefinedWindow.BASELINE_2Y_HI_TECH_FALL) == (
        datetime(2025, 1, 6, tzinfo=MARKET_TZ),
        datetime(2026, 12, 4, tzinfo=MARKET_TZ),
    )


@pytest.mark.parametrize(
    ("window", "end"),
    [(PredefinedWindow.DECADE, datetime(2026, 10, 5, tzinfo=MARKET_TZ)), (PredefinedWindow.DECADE_LATEST, datetime(2026, 12, 4, tzinfo=MARKET_TZ))],
)
def test_the_decade_starts_where_alpaca_has_a_year_of_prices_before(window: PredefinedWindow, end: datetime) -> None:
    assert backtest_window(window) == (datetime(2017, 3, 1, tzinfo=MARKET_TZ), end)
