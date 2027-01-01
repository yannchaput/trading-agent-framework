"""The data of the opening on paper and live: the month's list, the daily bars and the opening bars, read from Alpaca each morning.

The daily bars are always SIP, as in a backtest: a free account may read them once they are 15 minutes old. The opening
bars, today's and the past ones they are compared with, and the bids come from one feed: `ALPACA_DATA_FEED`.
"""

from __future__ import annotations

import json
import logging
import os
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from datetime import date, datetime, time, timedelta
from decimal import Decimal
from functools import partial
from pathlib import Path
from typing import TYPE_CHECKING

import pandas as pd
from alpaca.data.enums import DataFeed

from trading_agent_framework.backtesting.data.alpaca import AlpacaBacktestData
from trading_agent_framework.backtesting.data.day_cache import DayCache
from trading_agent_framework.brokers.alpaca.market_data import AlpacaStockDataClient, build_latest_quote_request, chunk_assets, parse_quote
from trading_agent_framework.entities.asset import Asset
from trading_agent_framework.utils.clock import MARKET_TZ, MarketSession
from trading_agent_framework.utils.errors import BacktestDataError, BrokerError, ConfigurationError
from trading_agent_strategies.common.all_stocks.bars import download_bars
from trading_agent_strategies.common.all_stocks.intraday import intraday_fetch, patiently
from trading_agent_strategies.common.opening.bars import enough_bars, split_ratios
from trading_agent_strategies.common.opening.data import ATR_BARS, OPEN, OPENING_END
from trading_agent_strategies.common.opening.parameters import OpeningParameters
from trading_agent_strategies.common.opening.universe import rank_months
from trading_agent_strategies.common.universe_history import market_day

if TYPE_CHECKING:
    from trading_agent_framework.core.strategy import Strategy

logger = logging.getLogger(__name__)

CALENDAR_DAYS = timedelta(days=160)  # holds 100 sessions, and the last one of the month before
OUTAGE_STOCKS = 100  # an answer without a bar for any of this many stocks is a failed one: nothing may be kept from it

# Alpaca may show an opening bar a few seconds late, or before its last trades are in it.
READ_AGAIN_EVERY = 5.0  # seconds
READ_AGAIN_FOR = timedelta(seconds=30)
NOT_BEFORE = time(9, 35, 15)  # two equal readings can both lack the last minute: they count from here on

_FIGURES = ["high", "low", "close", "volume"]
_DATA_FEEDS = ("iex", "sip")


def alpaca_data_feed(env: Mapping[str, str] | None = None) -> str:
    """The feed of the opening bars and bids (`ALPACA_DATA_FEED`): `iex` (default) or `sip`, which needs a paid plan.

    Nothing else reads it: the other market data requests name their feed themselves.
    """
    source = env if env is not None else os.environ
    feed = (source.get("ALPACA_DATA_FEED") or "iex").strip().lower()
    if feed not in _DATA_FEEDS:
        raise ConfigurationError(f"ALPACA_DATA_FEED must be iex or sip, got {feed!r}")
    return feed


@dataclass(frozen=True)
class Morning:
    """What is known before the open of `day`.

    Attributes:
        day: The day to trade.
        tickers: The month's list.
        daily: Daily bars through yesterday, by ticker.
        past: The previous opening bars, by day.
    """

    day: date
    tickers: list[str]
    daily: dict[str, pd.DataFrame]
    past: dict[date, dict[Asset, pd.DataFrame]]


class LiveData:
    """Reads what the selection needs. Every method downloads; past opening bars are kept on disk.

    Attributes:
        feed: Feed of the opening bars and bids, `iex` or `sip`.
        max_missing: Share of the list without an opening bar above which the day is not traded, for this feed.
    """

    def __init__(self, client: AlpacaStockDataClient, *, feed: str, cache_dir: Path, list_file: Path, params: OpeningParameters) -> None:
        """Create the reader.

        Args:
            client: Alpaca market-data client.
            feed: Feed of the opening bars and bids, `iex` or `sip`.
            cache_dir: The project's `cache` folder; the opening bars go to `intraday/live/<feed>/` in it.
            list_file: The stocks saved by `uv run batch-universe --all-stocks`.
            params: Strategy values.
        """
        self._client, self._list_file, self._params = client, list_file, params
        self.feed = feed
        self.max_missing = params.max_missing_iex if feed == "iex" else params.max_missing_sip
        self._today: date | None = None
        self._fetch = intraday_fetch(client, feed=feed, minutes=5, start=OPEN, end=OPENING_END)
        self._opening = DayCache(cache_dir / "intraday" / "live" / feed / "5min_0930-0935", self._checked_fetch)

    def prepare(self, now: datetime, month_list: Sequence[str]) -> Morning:
        """Everything that can be read before the open.

        Args:
            now: The current time.
            month_list: This month's list when it is known already, else empty.
        """
        today = self._today = market_day(now)
        sessions = AlpacaBacktestData(now - CALENDAR_DAYS, now, client=self._client).sessions(now - CALENDAR_DAYS, now)
        past = [session for session in sessions if market_day(session.open) < today]
        tickers = list(month_list)
        if not tickers:
            symbols = json.loads(self._list_file.read_text(encoding="utf-8"))["symbols"]
            tickers = live_list(symbols, past, today, self._client, self._params)
        assets = [Asset(ticker) for ticker in tickers]
        days = [market_day(session.open) for session in past[-self._params.volume_days :]]
        return Morning(today, tickers, daily_frames(tickers, past, self._client), {day: self._opening.read(day, assets) for day in days})

    def opening_bars(self, morning: Morning) -> dict[Asset, pd.DataFrame]:
        """Today's opening bars as Alpaca has them now; not kept, as some may still be missing."""
        return self._opening.read(morning.day, [Asset(ticker) for ticker in morning.tickers], save=False)

    def finished_opening_bars(self, morning: Morning, strategy: Strategy, limit: float) -> dict[Asset, pd.DataFrame]:
        """Today's opening bars, read again until two readings are the same, not before 09:35:15 and for 30 seconds at most; the last reading.

        Args:
            morning: The day's data.
            strategy: Its clock, its log, and whether it was asked to stop.
            limit: Largest share of the list that may be without a bar: with more missing, two equal readings are not the end.
        """
        begun, listed = strategy.clock.now(), len(morning.tickers)
        not_before = datetime.combine(morning.day, NOT_BEFORE, MARKET_TZ)
        opening = self.opening_bars(morning)
        changes = []  # at each reading, how many stocks differ from the one before
        while strategy.clock.now() < begun + READ_AGAIN_FOR and not strategy.executor.stopped:
            strategy.sleep(READ_AGAIN_EVERY)
            asked, before, opening = strategy.clock.now(), opening, self.opening_bars(morning)
            changes.append(still_changing(before, opening))
            if not changes[-1] and asked >= not_before and enough_bars(len(opening), listed, limit):
                break  # nothing more comes: the others did not trade
        took = (strategy.clock.now() - begun).total_seconds()
        last = changes[-1] if changes else 0
        each = ", ".join(map(str, changes))
        strategy.log_info(f"opening bars read for {took:.0f} s: {len(opening)} of {listed} stocks, {last} stocks still changed at the last reading; changed at each reading: {each}")
        return opening

    def bids(self, symbols: Sequence[str]) -> dict[str, Decimal]:
        """The latest bid of each stock on `feed`, by the symbol as given; a stock without a bid is absent.

        On `sip` it is the national best bid, which `Strategy.get_quote` (always IEX) can be below.

        Raises:
            BrokerError: The request failed. It is not tried again here: the caller decides.
        """
        if not symbols:
            return {}
        request = build_latest_quote_request([Asset(symbol) for symbol in symbols], DataFeed(self.feed))
        try:
            response = self._client.get_stock_latest_quote(request)
        except Exception as exc:
            raise BrokerError(f"Failed to fetch the latest bids ({len(symbols)} symbols): {exc}") from exc
        quotes = {symbol: parse_quote(response, Asset(symbol)) for symbol in symbols}
        return {symbol: quote.bid for symbol, quote in quotes.items() if quote is not None and quote.bid is not None}

    def log_late_changes(self, day: date, used: Mapping[Asset, pd.DataFrame], strategy: Strategy) -> None:
        """After the close, read the picks' opening bars once more and log which ones changed since the entries. It only informs."""
        try:
            now = self._fetch(day, list(used))
        except Exception as exc:  # whatever it is: nothing depends on this reading
            strategy.log_warning(f"the opening bars could not be read again to see whether they changed since the entries: {exc}")
            return
        changed = []
        for asset, bars in used.items():
            old, new = bars[_FIGURES].iloc[0], now[asset][_FIGURES].iloc[0] if asset in now else None
            if new is None:
                changed.append(f"{asset.symbol} is gone")
            elif old.tolist() != new.tolist():
                changed.append(f"{asset.symbol} high {old['high']} -> {new['high']}, low {old['low']} -> {new['low']}")
        text = f"opening bars changed since the entries: {len(changed)} of {len(used)}"
        if changed:
            strategy.log_warning(f"{text}: {'; '.join(changed)}")
        else:
            strategy.log_info(text)

    def _checked_fetch(self, day: date, assets: Sequence[Asset]) -> dict[Asset, pd.DataFrame]:
        """`intraday_fetch`, refusing an empty answer for a past day."""
        frames = self._fetch(day, assets)
        if not frames and day != self._today and len(assets) >= OUTAGE_STOCKS:
            raise BacktestDataError(f"Alpaca has no opening bar of {day} for any of {len(assets)} stocks")
        return frames


def still_changing(before: Mapping[Asset, pd.DataFrame], now: Mapping[Asset, pd.DataFrame]) -> int:
    """How many stocks differ between two readings of the opening bars, one that came or went included."""
    return sum(asset not in before or asset not in now or not before[asset][_FIGURES].equals(now[asset][_FIGURES]) for asset in before.keys() | now.keys())


def live_list(tickers: Sequence[str], sessions: Sequence[MarketSession], today: date, client: AlpacaStockDataClient, params: OpeningParameters) -> list[str]:
    """The stocks of `today`'s month, by dollar volume of the last session before it, highest first: a backtest's list.

    Args:
        tickers: Every stock listed.
        sessions: Market sessions, from the month before on.
        today: Any day of the month.
        client: Alpaca market-data client.
        params: Price limit and number of stocks.

    Raises:
        BacktestDataError: Alpaca has no bar at all for that session.
    """
    last = [session for session in sessions if market_day(session.open) < today.replace(day=1)][-1:]
    frames = _download(tickers, last, client)
    month = f"{today:%Y-%m}"
    days = [*(market_day(session.open) for session in last), today]
    return list(rank_months(frames, days, [month], params)[month])


def daily_frames(tickers: Sequence[str], sessions: Sequence[MarketSession], client: AlpacaStockDataClient) -> dict[str, pd.DataFrame]:
    """The daily bars of the last 100 of these sessions, adjusted, with `traded_close` and `traded_volume`; a stock without any is absent."""
    return _download(tickers, sessions[-ATR_BARS:], client)


def _download(tickers: Sequence[str], sessions: Sequence[MarketSession], client: AlpacaStockDataClient) -> dict[str, pd.DataFrame]:
    """The daily bars of these sessions, by ticker."""
    start, end = market_day(sessions[0].open), market_day(sessions[-1].open)
    frames: dict[str, pd.DataFrame] = {}
    for assets in chunk_assets(Asset(ticker) for ticker in tickers):
        answer = patiently(partial(download_bars, assets, start, end, None, client, sessions))
        missing = [asset for asset in assets if asset not in answer]
        if missing:  # a bad answer, or a stock Alpaca leaves out beside another one that has its old bars (DOW beside DD)
            answer |= patiently(partial(download_bars, missing, start, end, None, client, sessions))
        if not answer and len(assets) >= OUTAGE_STOCKS:
            raise BacktestDataError(f"Alpaca has no daily bar from {start} to {end} for any of {len(assets)} stocks, starting with {assets[0].symbol}")
        frames |= {asset.symbol: frame for asset, frame in answer.items()}
    if not frames:
        raise BacktestDataError(f"Alpaca has no daily bar from {start} to {end} for any of {len(tickers)} stocks")
    if absent := [ticker for ticker in tickers if ticker not in frames]:
        logger.warning("no daily bar for %d of %d stocks from %s to %s: %s", len(absent), len(tickers), start, end, ", ".join(absent[:10]))
    return frames


def split_this_morning(daily: pd.DataFrame, opening_price: float) -> float:
    """Shares today for one share of the last daily bar; 1.0 without a split.

    This morning's adjusted bars already hold a split effective today, and the traded ones do not: the ratio is between
    them. `split_ratios` decides whether it is real, from today's first price.

    Args:
        daily: The company's daily bars through yesterday.
        opening_price: Today's first price.
    """
    today = pd.DataFrame({"open": opening_price, "close": opening_price, "volume": 1.0, "traded_close": opening_price, "traded_volume": 1.0}, index=[daily.index[-1] + timedelta(days=1)])
    return split_ratios(pd.concat([daily.tail(1), today])).iloc[-1]
