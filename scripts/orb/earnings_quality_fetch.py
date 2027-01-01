"""ORB earnings test, step 1: the 09:30-09:35 bars of docs/superpowers/replays/2027-01-01-orb-earnings-quality.md.

Research script, not product code. Downloads the opening bars of ORB's monthly lists from December 2016 to August 2024
into the day cache the `orb` backtest also uses, and saves the monthly lists. About two hours the first time; it can be
stopped and started again. Needs the all-stocks universe history.

    uv run python scripts/orb/earnings_quality_fetch.py
"""

from __future__ import annotations

import json
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from datetime import date
from datetime import time as day_time
from pathlib import Path

import pandas as pd

from trading_agent_framework.backtesting.data.day_cache import DayCache
from trading_agent_framework.brokers.alpaca.client import build_stock_data_client
from trading_agent_framework.config.env import AlpacaCredentials, load_strategy_env
from trading_agent_framework.entities.asset import Asset
from trading_agent_strategies.common.all_stocks import build
from trading_agent_strategies.common.all_stocks.intraday import intraday_fetch, listing_key
from trading_agent_strategies.common.opening.universe import backtest_lists
from trading_agent_strategies.orb.parameters import OrbParameters

CACHE = Path("cache/orb_earnings_quality")
LISTS = CACHE / "lists.json"  # month -> tickers
OPENING_BARS = Path("cache/intraday/sip/5min_0930-0935")
STOCK_CACHE = Path("cache") / build.ALL_STOCKS.cache_name
FIRST, LAST = date(2016, 12, 5), date(2024, 8, 30)
LOOKBACK = 15  # sessions before its month for which a stock's opening volume is needed


def wanted_days(lists: dict[str, list[str]], sessions: list[date]) -> dict[date, list[str]]:
    """The tickers to read each session: the month's list, and the next one's from `LOOKBACK` sessions before."""
    wanted = {}
    for i, day in enumerate(sessions):
        if FIRST <= day <= LAST:
            ahead = sessions[min(i + LOOKBACK, len(sessions) - 1)]
            tickers = set(lists.get(f"{day:%Y-%m}", ())) | set(lists.get(f"{ahead:%Y-%m}", ()))
            if tickers:
                wanted[day] = sorted(tickers)
    return wanted


def main() -> None:
    """Save the monthly lists, then download each missing day."""
    load_strategy_env("orb", "backtesting")
    path = build.batch.default_output_dir() / build.ALL_STOCKS.history_file
    history = build._load_usable(path, build.ALL_STOCKS)
    if history is None:
        sys.exit(f"no usable universe history in {path}")
    stocks = build._load(history, path, STOCK_CACHE)
    sessions = [d.date() for d in pd.to_datetime(pd.read_parquet(STOCK_CACHE / "bars/AAPL.parquet", columns=["close"]).index)]
    lists = {month: list(tickers) for month, tickers in backtest_lists(stocks, sessions, date(2017, 1, 1), LAST, OrbParameters()).items()}
    CACHE.mkdir(parents=True, exist_ok=True)
    LISTS.write_text(json.dumps(lists))

    client = build_stock_data_client(AlpacaCredentials.for_data())
    fetch = intraday_fetch(client, feed="sip", minutes=5, start=day_time(9, 30), end=day_time(9, 35), stocks=stocks)
    cache = DayCache(OPENING_BARS, fetch, key=listing_key(stocks))
    wanted = wanted_days(lists, sessions)
    failed = []

    def read(day: date) -> None:
        for attempt in range(6):
            try:
                cache.read(day, [Asset(ticker) for ticker in wanted[day]])
                return
            except Exception as error:
                print(day, attempt, type(error).__name__, flush=True)
                time.sleep(5 * (attempt + 1))
        failed.append(day)

    with ThreadPoolExecutor(4) as pool:
        for i, _ in enumerate(pool.map(read, wanted)):
            if i % 100 == 0:
                print(f"{i} of {len(wanted)} days", flush=True)
    print("done, failed days:", failed)


if __name__ == "__main__":
    main()
