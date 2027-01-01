"""ORB earnings test, step 2: the frozen rules of docs/superpowers/replays/2027-01-01-orb-earnings-quality.md.

Research script, not product code. Reads the opening bars saved by `earnings_quality_fetch.py`, the all-stocks daily bars
and the SEC filing lists. The measured quotes and fills are kept in `cache/orb_earnings_quality/`: a second run asks
Alpaca for nothing. The test years are spent: do not tune the rules on them.

    uv run python scripts/orb/earnings_quality.py          # the test, then the check of the shorts blocked at the bid
    uv run python scripts/orb/earnings_quality.py explore  # the trades the rules were found on
"""

from __future__ import annotations

import json
import sys
import time
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pandas as pd
from alpaca.data.enums import DataFeed
from alpaca.data.requests import StockQuotesRequest, StockTradesRequest
from earnings_quality_fetch import CACHE, LISTS, OPENING_BARS, STOCK_CACHE  # the script's own folder is on sys.path

from trading_agent_framework.brokers.alpaca.client import build_stock_data_client
from trading_agent_framework.config.env import AlpacaCredentials, load_strategy_env

NY = "America/New_York"
EXPLORED = (("2016-01-01", "2016-12-01"), ("2024-08-12", "2027-01-01"))  # opening bars read: [start, end)
TEST = (("2016-12-01", "2024-08-31"),)
TEST_START = "2017-01-01"  # the days before only fill the volume average

MIN_RELATIVE_VOLUME, MIN_ATR, MAX_GAP, MAX_COST, MAX_MOVE = 5, 0.50, 0.50, 15, 0.30
EARNINGS_AGE = pd.Timedelta("3.8D")  # a filing older than this before the open is not the weekend's
# ln(half spread in bps) from ln(price), ln(opening dollar volume), ln(ATR / price); fitted on 1,069 quotes of 2024-2026
COST_MODEL = (10.447214551589198, 0.6525400497171452, -0.4846577452198257, 0.7898486756967619)
COST_MODEL_HALF_VARIANCE = 0.32367109395605087

SAMPLE, SEED = 600, 3
ENTRY_TIME, CANCEL_TIME = "09:35:05", "09:40"
BLOCKED_FALL = -0.10  # Rule 201: below it, no short sale at the bid
NOT_REGULAR = set("BCGHILMNPQRTUVWZ4789")  # trade conditions: odd lots, late or out of order prints, averages, auctions
FULL_POSITION, YEAR = 0.10, 365.25


# --- the trades


def opening_bars(periods: tuple[tuple[str, str], ...]) -> pd.DataFrame:
    """The 09:30-09:35 bar of every stock and day of `periods`."""
    files = [f for f in sorted(OPENING_BARS.glob("*.parquet")) if any(start <= f.stem < end for start, end in periods)]
    bars = pd.concat([pd.read_parquet(f).assign(day=f.stem) for f in files])
    return bars[bars.close > 0]


def add_daily_values(bars: pd.DataFrame, files: dict[str, str]) -> pd.DataFrame:
    """Add what each stock's daily bars give: relative volume, ATR, overnight gap, official close, the day before's fall."""
    out = []
    for asset, stock in bars.groupby("asset"):
        path = STOCK_CACHE / "bars" / f"{files.get(str(asset), asset)}.parquet"
        if not path.exists():
            continue
        daily = pd.read_parquet(path)
        daily.index = pd.to_datetime(daily.index).strftime("%Y-%m-%d")
        previous = daily.close.shift()
        true_range = np.maximum(daily.high, previous) - np.minimum(daily.low, previous)
        stock = stock.sort_values("day").set_index("day")
        stock["relative_volume"] = stock.volume / stock.volume.rolling(14, min_periods=10).mean().shift()
        stock["official_close"] = daily.traded_close.reindex(stock.index)
        stock["atr"] = (true_range / daily.close).rolling(14).mean().shift().reindex(stock.index)  # share of the price
        stock["previous_close"] = daily.traded_close.shift().reindex(stock.index)
        stock["fall_before"] = (daily.low / previous - 1).shift().reindex(stock.index)
        out.append(stock)
    return pd.concat(out).reset_index().dropna(subset=["relative_volume", "official_close", "atr"])


def earnings_days(ciks: list[str], sessions: list[str], years: tuple[str, str]) -> set[tuple[str, str]]:
    """Company and session of each results filing (8-K item 2.02) accepted from 16:00 the evening before to 09:30."""
    rows, covered = [], 0
    for cik in ciks:
        paths = list(CACHE.parent.glob(f"sec/submissions/CIK{cik}*.json"))
        covered += bool(paths)
        for path in paths:
            filings = json.loads(path.read_text())
            recent = filings.get("filings", {}).get("recent", filings)
            for form, accepted, items in zip(recent["form"], recent["acceptanceDateTime"], recent["items"], strict=True):
                if form == "8-K" and "2.02" in items and years[0] <= accepted[:4] <= years[1]:
                    rows.append((cik, accepted))
    print(f"companies with SEC filings: {covered} of {len(ciks)}")
    opens = pd.DatetimeIndex([pd.Timestamp(f"{day} 09:30", tz=NY) for day in sessions])
    found = set()
    for (cik, _), accepted in zip(rows, pd.to_datetime([a for _, a in rows], utc=True).tz_convert(NY), strict=True):
        i = opens.searchsorted(accepted)
        if i < len(opens) and opens[i] - accepted < EARNINGS_AGE and (accepted.hour >= 16 or f"{accepted:%Y-%m-%d}" == sessions[i]):
            found.add((cik, sessions[i]))
    return found


def find_trades(periods: tuple[tuple[str, str], ...], lists: dict[str, list[str]] | None) -> pd.DataFrame:
    """Every trade of the frozen rules, with its `gross` result and modelled `cost` in bps; `lists` None keeps all stocks."""
    listings = json.loads((STOCK_CACHE / "listings.json").read_text())
    listings = listings["listings"] if isinstance(listings, dict) else listings
    bars = add_daily_values(opening_bars(periods), {x["key"]: x["file"] for x in listings})
    if lists is not None:
        months = {month: set(tickers) for month, tickers in lists.items()}
        bars = bars[bars.day >= TEST_START]
        bars = bars[[asset.split("@")[0] in months[day[:7]] for asset, day in zip(bars.asset, bars.day, strict=True)]]
    sessions = sorted(bars.day.unique())
    bars["side"] = np.sign(bars.close - bars.open)
    bars["gap"] = bars.open / bars.previous_close - 1
    setup = (bars.relative_volume > MIN_RELATIVE_VOLUME) & (bars.atr * bars.open > MIN_ATR)
    trades = bars[setup & (bars.gap.abs() < MAX_GAP) & (bars.side * bars.gap > 0)].copy()
    base, price, volume, atr = COST_MODEL
    log_cost = base + price * np.log(trades.close) + volume * np.log(trades.volume * trades.close) + atr * np.log(trades.atr)
    trades["cost"] = np.exp(log_cost + COST_MODEL_HALF_VARIANCE)
    trades = trades[trades.cost < MAX_COST]
    trades["cik"] = trades.asset.map({x["key"]: str(x["cik"]).zfill(10) for x in listings if x["cik"]})
    years = (periods[0][0][:4], sessions[-1][:4])
    earnings = earnings_days(list(trades.cik.dropna().unique()), sessions, years)
    trades = trades[[pair in earnings for pair in zip(trades.cik, trades.day, strict=True)]].reset_index(drop=True)
    trades["gross"] = 1e4 * trades.side * (trades.official_close / trades.close - 1).clip(-MAX_MOVE, MAX_MOVE)
    trades["blocked"] = (trades.side < 0) & ((trades.low / trades.previous_close - 1 <= BLOCKED_FALL) | (trades.fall_before <= BLOCKED_FALL))
    print(f"{len(sessions)} sessions, {sessions[0]} to {sessions[-1]}, {len(trades)} trades")
    return trades


# --- real quotes and trades


class Market:
    """Alpaca's historical quotes and trades; the client is only built when a measure is not in the cache."""

    def __init__(self) -> None:
        """Load the data keys."""
        load_strategy_env("orb", "backtesting")
        self._client = build_stock_data_client(AlpacaCredentials.for_data())

    def _ask(self, request: Callable, query: object, symbol: str) -> list:
        for attempt in range(7):
            try:
                return request(query).data.get(symbol, [])
            except Exception:
                time.sleep(2 * (attempt + 1))
        return request(query).data.get(symbol, [])

    def quotes(self, symbol: str, start: pd.Timestamp, end: pd.Timestamp) -> list[tuple[pd.Timestamp, float, float]]:
        """Time, bid and ask of each usable quote."""
        query = StockQuotesRequest(symbol_or_symbols=symbol, start=start, end=end, feed=DataFeed.SIP)
        found = self._ask(self._client.get_stock_quotes, query, symbol)
        return [(q.timestamp, q.bid_price, q.ask_price) for q in found if q.ask_price >= q.bid_price > 0]

    def trades(self, symbol: str, start: pd.Timestamp, end: pd.Timestamp) -> list[tuple[pd.Timestamp, float]]:
        """Time and price of each regular trade."""
        query = StockTradesRequest(symbol_or_symbols=symbol, start=start, end=end, feed=DataFeed.SIP)
        found = self._ask(self._client.get_stock_trades, query, symbol)
        return [(t.timestamp, t.price) for t in found if not set(t.conditions or []) & NOT_REGULAR]


def measure(name: str, trades: pd.DataFrame, one: Callable) -> pd.DataFrame:
    """`trades` with what `one(market, trade)` measured, from `cache/orb_earnings_quality/<name>.pkl` when it is there."""
    path = CACHE / f"{name}.pkl"
    if not path.exists():
        market = Market()
        with ThreadPoolExecutor(4) as pool:
            rows = list(pool.map(lambda trade: one(market, trade), trades.itertuples()))
        pd.DataFrame(rows, index=trades.index).assign(day=trades.day, asset=trades.asset).to_pickle(path)
    return trades.merge(pd.read_pickle(path), on=["day", "asset"], validate="1:1")


def symbol_of(trade) -> str:
    """The ticker Alpaca knows the trade's company by."""
    return trade.asset.split("@")[0].replace("-", ".")


def quote_at_entry(market: Market, trade) -> dict:
    """Bid and ask in force at the entry, NaN without one."""
    at = pd.Timestamp(f"{trade.day} {ENTRY_TIME}", tz=NY) + pd.Timedelta("100ms")  # the time an order takes
    found = market.quotes(symbol_of(trade), at - pd.Timedelta("30s"), at)
    return {"bid": found[-1][1], "ask": found[-1][2]} if found else {"bid": np.nan, "ask": np.nan}


def limit_above_bid(market: Market, trade) -> dict:
    """A sell limit one cent above the bid at the entry, and whether a later trade printed strictly above it."""
    at, until = (pd.Timestamp(f"{trade.day} {t}", tz=NY) for t in (ENTRY_TIME, CANCEL_TIME))
    found = market.quotes(symbol_of(trade), at - pd.Timedelta("30s"), at)
    if not found or abs(found[-1][1] / trade.close - 1) > 0.2:  # a quote far from the bar is another company's
        return {"limit": np.nan, "filled": False}
    limit = round(found[-1][1] + 0.01, 4)
    return {"limit": limit, "filled": any(price > limit + 1e-6 for _, price in market.trades(symbol_of(trade), at, until))}


# --- results


def report(name: str, trades: pd.DataFrame) -> None:
    """Print the three pass marks and the portfolio at 10% a trade."""
    daily = trades.groupby("day").net.agg(["sum", "mean", "size"])
    t = daily["sum"].mean() / daily["sum"].sem()
    years = trades.groupby(trades.day.str[:4]).net.agg(["mean", "sum"])
    passed = trades.net.mean() >= 20 and t >= 2 and (years["sum"] > 0).sum() >= 6
    equity = (1 + np.minimum(FULL_POSITION * daily["size"], 1) * daily["mean"] / 1e4).cumprod()
    length = (pd.Timestamp(trades.day.max()) - pd.Timestamp(trades.day.min())).days / YEAR
    print(f"\n{name}: {len(trades)} trades, net {trades.net.mean():.1f} bps (se {trades.net.sem():.1f}), t {t:.2f}, {'PASS' if passed else 'FAIL'}")
    print("  net by year:", years["mean"].round(1).to_dict())
    print(f"  {100 * (equity.iloc[-1] ** (1 / length) - 1):.1f}% a year, worst fall {100 * (equity / equity.cummax() - 1).min():.1f}%")


def main() -> None:
    """Run the test and the check of the blocked shorts, or show the trades the rules were found on."""
    if sys.argv[1:] == ["explore"]:
        trades = find_trades(EXPLORED, None)
        print(f"gross {trades.gross.mean():.1f} bps, net of the modelled cost {(trades.gross - trades.cost).mean():.1f}")
        return
    trades = find_trades(TEST, json.loads(LISTS.read_text()))
    sample = measure("quotes", trades.sample(SAMPLE, random_state=SEED), quote_at_entry).dropna(subset=["bid"])
    sample = sample[(sample.bid / sample.close - 1).abs() < 0.2]
    half_spread = 1e4 * (sample.ask - sample.bid) / (sample.ask + sample.bid)
    ratio = half_spread.mean() / sample.cost.mean()
    print(f"half spread on {len(sample)} quotes: {half_spread.mean():.1f} bps, {ratio:.2f} times the model's")
    trades["net"] = trades.gross - trades.cost * ratio
    report("The test", trades)
    for name, side in (("long", 1), ("short", -1)):
        print(f"  {name}: {trades.net[trades.side == side].mean():.1f} bps")

    free = trades[~trades.blocked]
    report("Without the blocked shorts", free)
    shorts = measure("fills", trades[trades.blocked], limit_above_bid)
    filled = shorts[shorts.filled].copy()
    filled["net"] = 1e4 * (1 - filled.official_close / filled.limit).clip(-MAX_MOVE, MAX_MOVE)
    report(f"Blocked shorts sold just above the bid ({len(filled)} of {len(shorts)} filled, {filled.net.mean():.1f} bps)", pd.concat([free, filled]))


if __name__ == "__main__":
    main()
