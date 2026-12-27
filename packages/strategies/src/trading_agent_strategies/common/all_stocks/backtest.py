"""What a backtest on the most traded stocks starts from: the stocks as they were listed each month, and their cached prices."""

from __future__ import annotations

from datetime import datetime
from functools import partial
from typing import TYPE_CHECKING, Any

from trading_agent_framework.entities.asset import Asset
from trading_agent_strategies.common.all_stocks.build import AllStocks, ensure_universe_history
from trading_agent_strategies.common.all_stocks.data import AllStocksBacktestData
from trading_agent_strategies.common.all_stocks.sec_records import past_records
from trading_agent_strategies.common.universe_history import market_day, window_symbols

if TYPE_CHECKING:
    from trading_agent_framework.fundamentals.edgar_client import SecEdgarClient


def top_stocks_backtest(edgar: SecEdgarClient, start: datetime, end: datetime, *, parking: str, benchmark: str) -> tuple[AllStocks, dict[str, Any]]:
    """The stocks of a backtest and the arguments `Strategy.run_backtesting` needs to run on them.

    Never today's universe file, which holds today's winners.

    Args:
        edgar: SEC client, for the names and ids the companies had then.
        start: Start of the backtest.
        end: End of the backtest.
        parking: Fund that holds the idle cash, never a stock.
        benchmark: Symbol the backtest is compared with.

    Raises:
        UniverseHistoryError: The stock lists cannot be built, so the run must not start.
    """
    first, last = market_day(start), market_day(end)
    stocks = ensure_universe_history(first, last)
    symbols = [*window_symbols(stocks.history, start, end, exclude={parking}), parking, benchmark]
    return stocks, {
        "data_source": partial(AllStocksBacktestData, stocks=stocks, records=past_records(edgar, first, last, stocks)),  # prices from the universe's cache, not downloaded
        "preload_assets": [Asset(symbol=symbol) for symbol in dict.fromkeys(symbols)],
        "timestep": "day",
        "agent_telemetry": True,
    }
