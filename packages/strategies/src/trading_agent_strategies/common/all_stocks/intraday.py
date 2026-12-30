"""Intraday bars of one day for any stock of the universe, dead companies included, as a `DayCache` downloads them.

Alpaca can answer with another company's bars, or silently with none: `intraday_fetch` asks again in every way that can
bring them back before it leaves a stock out, because the cache records an absent stock for good.
"""

from __future__ import annotations

import logging
from collections.abc import Callable, Sequence
from datetime import date, datetime, time, timedelta
from functools import partial
from itertools import batched
from time import sleep

import pandas as pd

from trading_agent_framework.backtesting.data.base import FULL_HISTORY
from trading_agent_framework.backtesting.data.day_cache import DayFetch
from trading_agent_framework.brokers.alpaca.market_data import AlpacaStockDataClient, build_bars_request, parse_bars
from trading_agent_framework.entities.asset import Asset
from trading_agent_framework.utils.clock import MARKET_TZ
from trading_agent_framework.utils.errors import BacktestDataError
from trading_agent_strategies.common.all_stocks.bars import read_bars
from trading_agent_strategies.common.all_stocks.build import AllStocks
from trading_agent_strategies.common.all_stocks.listings import Listing, owner_at

logger = logging.getLogger(__name__)

STOCKS_PER_REQUEST = 500
OUTAGE_STOCKS = 3  # an answer without a bar for this many stocks that traded that day is a failure, not a quiet morning
RANGE_TOLERANCE = 0.02  # adjusted prices are rounded, so the day's traded low and high are not exact
RATE_LIMIT_WAIT = 60.0  # seconds; Alpaca allows 200 requests a minute, and its SDK gives up after about 9 seconds


def listing_key(stocks: AllStocks) -> Callable[[Asset, date], str]:
    """The name of an asset in a day's cache file: the `Listing.key` of the company that has the ticker that day, else the ticker."""
    owner = _owners(stocks)

    def key(asset: Asset, day: date) -> str:
        listing = owner(asset, day)
        return asset.symbol if listing is None else listing.key

    return key


def intraday_fetch(client: AlpacaStockDataClient, *, feed: str, minutes: int, start: time, end: time, stocks: AllStocks | None = None) -> DayFetch:
    """The download function of a `DayCache`: one day of unadjusted bars, stamped at their close.

    Args:
        client: Alpaca market-data client.
        feed: `sip` or `iex`.
        minutes: Length of a bar.
        start: Market time of the first bar's open.
        end: Market time of the last bar's close.
        stocks: The universe that says which company a ticker is, and which stocks traded that day. Without it every
            ticker is read as today's company, and an empty answer cannot be told from a quiet day: it is taken as it is.

    Returns:
        The function. It raises `BacktestDataError` when a request fails, or when Alpaca has nothing at all for at least
        `OUTAGE_STOCKS` stocks that traded that day; fewer stocks left without bars are only named in a warning.
    """
    owner = _owners(stocks) if stocks is not None else lambda asset, day: None

    def request(day: date, assets: Sequence[Asset], asof: date | None) -> dict[Asset, pd.DataFrame]:
        first, last = datetime.combine(day, start, MARKET_TZ), datetime.combine(day, end, MARKET_TZ) - timedelta(seconds=1)
        frames: dict[Asset, pd.DataFrame] = {}
        for batch in batched(assets, STOCKS_PER_REQUEST, strict=False):
            bars_request = build_bars_request(batch, "minute", first, last, feed=feed, adjustment="raw", asof=asof, minutes=minutes)
            try:
                answer = parse_bars(_patiently(partial(client.get_stock_bars, bars_request)), batch, "minute", FULL_HISTORY)
            except Exception as exc:
                raise BacktestDataError(f"failed to fetch the {minutes}-minute bars of {day} for {len(batch)} stocks (starting with {batch[0].symbol}): {exc}") from exc
            for asset, bars in answer.items():
                frames[asset] = bars.df.set_axis(bars.df.index + timedelta(minutes=minutes))
        return frames

    def ask(day: date, assets: Sequence[Asset], asof: date | None) -> dict[Asset, pd.DataFrame]:
        frames = request(day, assets, asof)
        missing = [asset for asset in assets if asset not in frames]
        if frames and missing:  # Alpaca leaves out a stock asked for beside another one that has its old bars (DOW beside DD)
            frames |= request(day, missing, asof)
        return frames

    def fetch(day: date, assets: Sequence[Asset]) -> dict[Asset, pd.DataFrame]:
        listings = {asset: listing for asset in assets if (listing := owner(asset, day)) is not None}
        gone = {asset for asset, listing in listings.items() if listing.gone}
        today = [asset for asset in assets if asset not in gone]
        frames = ask(day, today, None)
        answered = bool(frames)

        # From here on the answer can be another company's: it counts only inside the prices the right one traded at that
        # day. A stock without a daily bar did not trade, so there is nothing to ask for.
        ranges: dict[Asset, tuple[float, float]] = {}
        for asset, listing in listings.items():
            if asset not in frames and stocks is not None and (traded := _traded_range(stocks, listing, day)) is not None:
                ranges[asset] = traded

        def ask_checked(wanted: Sequence[Asset], asof: date) -> None:
            nonlocal answered
            answer = ask(day, wanted, asof)
            answered = answered or bool(answer)
            frames.update({asset: frame for asset, frame in answer.items() if _inside(frame, ranges[asset])})

        # A stock of today can be missing because its security number changed since (TNDM).
        for group in ([asset for asset in ranges if asset not in gone], [asset for asset in ranges if asset in gone]):
            ask_checked(group, day)

        # A dead company that took its ticker after that day is only found as of a day it had it.
        months: dict[str, list[Asset]] = {}
        for asset in ranges:
            if asset in gone and asset not in frames:
                months.setdefault(f"{listings[asset].last_session:%Y-%m}", []).append(asset)
        for group in months.values():
            ask_checked(group, min(listings[asset].last_session for asset in group))

        absent = ", ".join(asset.symbol for asset in ranges if asset not in frames)
        if not answered and len(ranges) >= OUTAGE_STOCKS:
            raise BacktestDataError(f"Alpaca has no {minutes}-minute bar of {day} for any of the stocks asked, although these traded that day: {absent}")
        if absent:
            logger.warning("No %d-minute bars between %s and %s on %s for stocks that traded that day: %s", minutes, start, end, day, absent)
        return frames

    return fetch


def _patiently[T](download: Callable[[], T]) -> T:
    """The result of `download`, tried again after a wait in real time when Alpaca got too many requests: a first run sends many."""
    try:
        return download()
    except Exception as exc:
        if getattr(exc, "status_code", None) != 429:
            raise
    sleep(RATE_LIMIT_WAIT)
    return download()


def _owners(stocks: AllStocks) -> Callable[[Asset, date], Listing | None]:
    """Which company has a ticker on a day; None when unknown."""
    by_ticker: dict[str, list[Listing]] = {}
    for listing in stocks.listings:
        by_ticker.setdefault(listing.ticker, []).append(listing)
    return lambda asset, day: owner_at(by_ticker.get(asset.symbol, []), day)


def _traded_range(stocks: AllStocks, listing: Listing, day: date) -> tuple[float, float] | None:
    """The lowest and highest price the company really traded at that day; None when it did not trade."""
    if day > listing.last_session:
        return None
    rows = read_bars(stocks.cache_dir, listing.file, ["low", "high", "close", "traded_close"]).loc[day.isoformat() : day.isoformat()]
    if rows.empty:
        return None
    bar = rows.iloc[0]
    scale = bar["traded_close"] / bar["close"]
    return bar["low"] * scale, bar["high"] * scale


def _inside(frame: pd.DataFrame, traded: tuple[float, float]) -> bool:
    """Whether the median close is within the day's range, give or take the tolerance: one wild print says nothing about the company."""
    low, high = traded
    return bool(low * (1 - RANGE_TOLERANCE) <= frame["close"].median() <= high * (1 + RANGE_TOLERANCE))
