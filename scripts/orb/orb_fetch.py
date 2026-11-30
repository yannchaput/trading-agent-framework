"""ORB swing spike, step 1: the point-in-time universe and the 09:30-10:30 five-minute bars of every session.

Research spike, not product code. The universe is ranked monthly from the cached Yahoo pool
(`cache/universe_history/bars/`, see `strategies/common/universe_history.monthly_lists`) with a looser floor than
cross_momentum's (price >= $5, $5M a day, top 3,000) so small caps stay in. The five-minute bars come from Alpaca
SIP, raw (unadjusted) prices, one request per session and 150 symbols, saved one parquet per session in
`cache/orb_spike/bars/` so a crash resumes where it stopped. Free plan: 200 requests a minute, so this takes hours.

    uv run python scripts/orb/orb_fetch.py universe
    uv run python scripts/orb/orb_fetch.py bars
"""

from __future__ import annotations

import json
import sys
import time
from datetime import date, datetime
from datetime import time as clock_time
from pathlib import Path
from zoneinfo import ZoneInfo

import pandas as pd
from alpaca.data.enums import Adjustment, DataFeed
from alpaca.data.historical.stock import StockHistoricalDataClient
from alpaca.data.requests import StockBarsRequest
from alpaca.data.timeframe import TimeFrame, TimeFrameUnit
from dotenv import dotenv_values

from trading_agent_framework.backtesting.data.yahoo import parse_yahoo_frame
from trading_agent_framework.strategies.common.universe_history import monthly_lists

NY = ZoneInfo("America/New_York")
POOL = Path("cache/universe_history/bars")
CACHE = Path("cache/orb_spike")
UNIVERSE = CACHE / "universe.json"
BARS = CACHE / "bars"
ENV_FILE = Path("env/.env.bull_bear.paper")  # borrowed for its read-only data keys

START, END = date(2016, 1, 4), date(2026, 11, 19)  # the pool's Yahoo bars end on 2026-11-19
MIN_PRICE, MIN_DOLLAR_VOLUME, TOP_N = 5.0, 5_000_000.0, 3000
CHUNK = 150
MIN_INTERVAL = 60 / 190  # seconds between requests: under the free plan's 200 a minute


def load_pool() -> dict[str, pd.DataFrame]:
    """Every cached pool frame, parsed (traded_close / traded_volume added), stamped by session date."""
    frames = {}
    for path in sorted(POOL.glob("*.parquet")):
        frame = parse_yahoo_frame(pd.read_parquet(path))
        if not frame.empty:
            frames[path.stem] = frame
    return frames


def sessions(frames: dict[str, pd.DataFrame]) -> list[date]:
    """SPY's session dates over the spike window (plus the 63-session lookback before it for the ranking)."""
    return [stamp.date() for stamp in frames["SPY"].index]


def build_universe() -> None:
    """Rank every month from START to END and save {"YYYY-MM": [symbols, best first]}."""
    frames = load_pool()
    days = sessions(frames)
    months = sorted({f"{d:%Y-%m}" for d in days if START <= d <= END})
    lists = monthly_lists({s: f for s, f in frames.items() if s != "SPY"}, days, months, min_price=MIN_PRICE, min_dollar_volume=MIN_DOLLAR_VOLUME, top_n=TOP_N)
    CACHE.mkdir(parents=True, exist_ok=True)
    UNIVERSE.write_text(json.dumps({m: list(s) for m, s in lists.items()}))
    print(f"{len(months)} months, {min(len(s) for s in lists.values())}-{max(len(s) for s in lists.values())} symbols a month")


def next_month(month: str) -> str:
    """The "YYYY-MM" after `month`."""
    year, number = map(int, month.split("-"))
    return f"{year + number // 12}-{number % 12 + 1:02d}"


def day_symbols(universe: dict[str, list[str]], day: date) -> list[str]:
    """The symbols to fetch on `day`: its month's list plus next month's, so a newcomer has a volume baseline."""
    month = f"{day:%Y-%m}"
    return sorted(set(universe[month]) | set(universe.get(next_month(month), [])))


def alpaca_symbol(yahoo: str) -> str:
    """Yahoo's class-share dash to Alpaca's dot (BRK-B -> BRK.B)."""
    return yahoo.replace("-", ".")


def fetch_day(client: StockHistoricalDataClient, day: date, symbols: list[str], last_call: list[float]) -> pd.DataFrame:
    """The 09:30-10:25 five-minute bars (bar start stamps) of `symbols` on `day`, raw prices, SIP."""
    start = datetime.combine(day, clock_time(9, 30), NY)
    end = datetime.combine(day, clock_time(10, 29, 59), NY)
    rows = []
    for i in range(0, len(symbols), CHUNK):
        chunk = [alpaca_symbol(s) for s in symbols[i : i + CHUNK]]
        request = StockBarsRequest(symbol_or_symbols=chunk, timeframe=TimeFrame(5, TimeFrameUnit.Minute), start=start, end=end, feed=DataFeed.SIP, adjustment=Adjustment.RAW)
        for attempt in range(6):
            wait = MIN_INTERVAL - (time.monotonic() - last_call[0])
            if wait > 0:
                time.sleep(wait)
            last_call[0] = time.monotonic()
            try:
                barset = client.get_stock_bars(request)
                break
            except Exception as exc:  # 429 or a dropped connection: back off and retry
                print(f"{day} chunk {i}: {exc!r}, retry {attempt + 1}", file=sys.stderr)
                time.sleep(15 * (attempt + 1))
        else:
            raise RuntimeError(f"{day}: chunk {i} failed 6 times")
        for symbol, bars in barset.data.items():
            rows.extend((symbol.replace(".", "-"), b.timestamp, b.open, b.high, b.low, b.close, b.volume) for b in bars)
    return pd.DataFrame(rows, columns=["symbol", "ts", "open", "high", "low", "close", "volume"])


def fetch_bars() -> None:
    """Fetch every session not cached yet, oldest first."""
    universe = json.loads(UNIVERSE.read_text())
    days = [d for d in sessions({"SPY": parse_yahoo_frame(pd.read_parquet(POOL / "SPY.parquet"))}) if START <= d <= END]
    env = dotenv_values(ENV_FILE)
    client = StockHistoricalDataClient(env["ALPACA_DATA_API_KEY"], env["ALPACA_DATA_API_SECRET"])
    BARS.mkdir(parents=True, exist_ok=True)
    last_call = [0.0]
    todo = [d for d in days if not (BARS / f"{d}.parquet").exists()]
    print(f"{len(todo)} of {len(days)} sessions to fetch", flush=True)
    for n, day in enumerate(todo, 1):
        frame = fetch_day(client, day, day_symbols(universe, day), last_call)
        tmp = BARS / f"{day}.parquet.tmp"
        frame.to_parquet(tmp)
        tmp.rename(BARS / f"{day}.parquet")
        if n % 20 == 0:
            print(f"{day}: {n}/{len(todo)}, {frame['symbol'].nunique()} symbols", flush=True)


if __name__ == "__main__":
    {"universe": build_universe, "bars": fetch_bars}[sys.argv[1]]()
