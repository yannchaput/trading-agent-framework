"""The predefined backtest windows."""

from datetime import datetime

import pytest

from trading_agent_framework.backtesting.time_window import PredefinedWindow, backtest_window
from trading_agent_framework.utils.clock import MARKET_TZ


@pytest.mark.parametrize(
    ("window", "end"),
    [(PredefinedWindow.DECADE, datetime(2026, 10, 5, tzinfo=MARKET_TZ)), (PredefinedWindow.DECADE_LATEST, datetime(2026, 12, 4, tzinfo=MARKET_TZ))],
)
def test_the_decade_starts_where_alpaca_has_a_year_of_prices_before(window: PredefinedWindow, end: datetime) -> None:
    assert backtest_window(window) == (datetime(2017, 3, 1, tzinfo=MARKET_TZ), end)
