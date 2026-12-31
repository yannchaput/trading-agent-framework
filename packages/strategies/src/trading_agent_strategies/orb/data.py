"""ORB's backtest data: the shared day caches and paged sources around the all-stocks daily prices. SIP only."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import date, datetime, time
from functools import partial
from pathlib import Path

from trading_agent_framework.backtesting.data.alpaca import AlpacaBacktestData
from trading_agent_framework.backtesting.data.day_cache import DayCache
from trading_agent_framework.backtesting.data.day_paged import DayPagedData
from trading_agent_framework.brokers.alpaca.market_data import AlpacaStockDataClient
from trading_agent_strategies.common.all_stocks.bars import read_bars
from trading_agent_strategies.common.all_stocks.build import AllStocks
from trading_agent_strategies.common.all_stocks.data import AllStocksBacktestData
from trading_agent_strategies.common.all_stocks.intraday import intraday_fetch, listing_key
from trading_agent_strategies.common.all_stocks.listings import owner_at
from trading_agent_strategies.orb.signals import add_flat_bars, split_ratios

FEED = "sip"
OPEN, OPENING_END, CLOSE = time(9, 30), time(9, 35), time(16, 0)
ATR_BARS = 100  # daily bars read per stock: Wilder's average forgets its first value slowly


@dataclass(frozen=True)
class OrbData:
    """The two sources of a backtest; both serve the same daily bars and sessions.

    Attributes:
        prices: Minute bars of the day, for the broker.
        opening: The 09:30-09:35 bar of each day, as its only "minute" bar, for the last 15 sessions.
    """

    prices: DayPagedData
    opening: DayPagedData


def orb_data(start: datetime, end: datetime, *, stocks: AllStocks, client: AlpacaStockDataClient, cache_dir: Path, exit_minutes: int) -> OrbData:
    """Put together the data of a backtest.

    Args:
        start: First day of the window.
        end: Last day of the window.
        stocks: The universe, for the daily prices and to know which company a ticker is.
        client: Alpaca market-data client.
        cache_dir: The project's `cache` folder; the day files go to `intraday/sip/` in it, shared by every strategy.
        exit_minutes: The exit comes this many minutes before the close.
    """
    daily = AllStocksBacktestData(start, end, stocks=stocks, inner=AlpacaBacktestData(start, end, feed=FEED, client=client))
    folder, key = cache_dir / "intraday" / FEED, listing_key(stocks)
    opening = DayCache(folder / "5min_0930-0935", intraday_fetch(client, feed=FEED, minutes=5, start=OPEN, end=OPENING_END, stocks=stocks), key=key)
    minutes = DayCache(folder / "1min_0930-1600", intraday_fetch(client, feed=FEED, minutes=1, start=OPEN, end=CLOSE, stocks=stocks), key=key)
    return OrbData(prices=DayPagedData(daily, minutes, keep_days=1, prepare=partial(add_flat_bars, exit_minutes=exit_minutes)), opening=DayPagedData(daily, opening, keep_days=15))


def split_today(stocks: AllStocks, ticker: str, day: date) -> float:
    """The `split_ratios` of `day` for the company that has the ticker then; 1.0 without a bar that day.

    Like it, to be used from the open of `day` on. Only the ratio is returned, never the day's prices or volume.
    """
    owner = owner_at([listing for listing in stocks.listings if listing.ticker == ticker], day)
    if owner is None:
        return 1.0
    columns = ["open", "close", "volume", "traded_close", "traded_volume"]
    bars = read_bars(stocks.cache_dir, owner.file, columns).loc[owner.first_session.isoformat() : day.isoformat()].tail(2)
    if bars.empty or bars.index[-1].date() != day:
        return 1.0
    return split_ratios(bars).iloc[-1]
