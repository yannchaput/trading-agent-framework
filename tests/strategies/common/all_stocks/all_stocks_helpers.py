"""A small stock market shared by the all-stocks tests: companies with a ticker, a life and a price."""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, replace
from datetime import UTC, date, datetime, time
from pathlib import Path

import alpaca.data.models as alpaca_data_models
import pandas as pd
from alpaca.data.enums import Adjustment
from alpaca.data.requests import StockBarsRequest
from tests.fakes import ET, bar_payload, make_session

from trading_agent_framework.utils.clock import MarketSession
from trading_agent_strategies.common.all_stocks.build import TOP_STOCKS, AllStocks
from trading_agent_strategies.common.all_stocks.listings import Listing
from trading_agent_strategies.common.universe_history import UniverseHistory


def weekdays(start: date, end: date) -> list[date]:
    """Every weekday in [start, end]: the sessions of the fake market."""
    return [day.date() for day in pd.bdate_range(start, end)]


def market_sessions(days: Sequence[date]) -> list[MarketSession]:
    return [make_session(day) for day in days]


@dataclass
class Company:
    """A company trading at one price from `first` to `last`; `idle` more sessions follow without volume.

    `renamed` is the day it took this ticker, when it traded under another one before: its bars start at `first` all the same.
    `renumbered` is the day its security number changed under the same ticker: asked from that day on, Alpaca has no older bars.
    `volume` differs by ticker when omitted: two series with the same bars are one company.
    """

    ticker: str
    first: date
    last: date
    adjusted: float = 100.0
    traded: float = 100.0
    volume: float = 0.0
    idle: int = 0
    renamed: date | None = None
    renumbered: date | None = None

    def __post_init__(self) -> None:
        self.volume = self.volume or 1000.0 + int.from_bytes(self.ticker.encode()) % 997


class FakeBarsClient:
    """Answers `get_stock_bars` like Alpaca: `asof` picks the company that used the ticker then, no `asof` today's.

    With `joined`, or for one of `joined_tickers`, a ticker's series holds every company that used it, one after the other: Alpaca does that too.
    `older` gives the stock whose bars Alpaca puts before a ticker's own when `asof` is a day before its owner's first.
    `hidden_by` gives the ticker beside which another one is left out of the answer (DOW beside DD).
    """

    def __init__(self, today: date, companies: Sequence[Company]) -> None:
        self.today = today
        self.companies = list(companies)
        self.requests: list[StockBarsRequest] = []
        self.fail_after: int | None = None
        self.joined = False
        self.joined_tickers: set[str] = set()
        self.hidden_by: dict[str, str] = {}
        self.older: dict[str, Company] = {}
        self.volumes: dict[tuple[str, date], float] = {}  # volumes of single days that differ from the company's own

    def get_stock_bars(self, request_params: StockBarsRequest) -> alpaca_data_models.BarSet:
        if self.fail_after is not None and len(self.requests) >= self.fail_after:
            raise RuntimeError("connection lost")
        self.requests.append(request_params)
        asof = date.fromisoformat(request_params.asof) if request_params.asof else self.today
        assert request_params.start is not None and request_params.end is not None
        payload = {}
        for symbol in request_params.symbol_or_symbols:
            if self.hidden_by.get(symbol) in request_params.symbol_or_symbols:
                continue
            owners = [company for company in self.companies if company.ticker == symbol and (company.renamed or company.first) <= asof]
            if not owners and symbol in self.older:
                joined = [self.older[symbol], *(company for company in self.companies if company.ticker == symbol)]
                payload[symbol] = [bar for company in joined for bar in self._bars(company, request_params)]
                continue
            if not owners:
                continue
            owner = max(owners, key=lambda company: company.renamed or company.first)
            if request_params.asof is None and owner.last < self.today:
                continue
            served = (
                sorted((company for company in self.companies if company.ticker == symbol), key=lambda company: company.first)
                if self.joined or symbol in self.joined_tickers
                else [owner if owner.renumbered is None or asof < owner.renumbered else replace(owner, first=owner.renumbered)]
            )
            payload[symbol] = [bar for company in served for bar in self._bars(company, request_params)]
        return alpaca_data_models.BarSet(payload)

    def _bars(self, company: Company, request: StockBarsRequest) -> list[dict[str, object]]:
        assert request.start is not None and request.end is not None
        days = [*weekdays(company.first, company.last), *[day.date() for day in pd.bdate_range(company.last, periods=company.idle + 1)[1:]]]
        price = company.traded if request.adjustment is Adjustment.RAW else company.adjusted
        stamps = {day: datetime.combine(day, time(), ET).astimezone(UTC) for day in days}
        return [
            bar_payload(stamp.isoformat(), price, self.volumes.get((company.ticker, day), company.volume) if day <= company.last else 0.0)
            for day, stamp in stamps.items()
            if request.start <= stamp.replace(tzinfo=None) <= request.end  # the SDK turns both into naive UTC
        ]

    def requested(self) -> list[tuple[list[str], str | None]]:
        """The symbols and `asof` of each adjusted-price request."""
        return [(list(request.symbol_or_symbols), request.asof) for request in self.requests if request.adjustment is Adjustment.ALL]


def cached_universe(cache_dir: Path, history: UniverseHistory, first: date, last: date, *, ended: Mapping[str, date] | None = None) -> AllStocks:
    """A built universe with its price files: every stock of `history` and the funds, rising unevenly, from `first` to `last` or its `ended` day."""
    ended = ended or {}
    (cache_dir / "bars").mkdir(parents=True)
    listings = []
    for ticker in sorted({*TOP_STOCKS.funds, *(symbol for symbols in history.months.values() for symbol in symbols)}):
        end = ended.get(ticker, last)
        index = pd.DatetimeIndex([session.close for session in market_sessions(weekdays(first, end))], name="timestamp")
        price = pd.Series([100.0 + day / 10 + day % 3 for day in range(len(index))], index=index)
        pd.DataFrame({**dict.fromkeys(["open", "high", "low", "close", "traded_close"], price), "volume": 1e7, "traded_volume": 1e7}).to_parquet(cache_dir / "bars" / f"{ticker}.parquet")
        listings.append(Listing(ticker, ticker, ticker, None, ticker, first, end))
    return AllStocks(history, listings, cache_dir, {"live": len(listings) - len(ended), "dead": len(ended)})


class FakeIntradayClient:
    """Answers `get_stock_bars` with one bar per time step of the request, high and low 1 dollar around `price(symbol, asof)`; no bar when it gives None.

    `hidden_by` gives the ticker beside which another one is left out of the answer (DOW beside DD).
    `first_price` gives the price of a ticker's first bar when it differs from the others.
    """

    def __init__(self, price: Callable[[str, str | None], float | None]) -> None:
        self.price = price
        self.requests: list[StockBarsRequest] = []
        self.error: Exception | None = None
        self.hidden_by: dict[str, str] = {}
        self.first_price: dict[str, float] = {}

    def get_stock_bars(self, request_params: StockBarsRequest) -> alpaca_data_models.BarSet:
        self.requests.append(request_params)
        if self.error is not None:
            raise self.error
        assert request_params.start is not None and request_params.end is not None
        step = f"{request_params.timeframe.amount_value}min"
        stamps = [stamp.tz_localize(UTC).isoformat() for stamp in pd.date_range(request_params.start, request_params.end, freq=step)]
        payload = {}
        for symbol in request_params.symbol_or_symbols:
            price = self.price(symbol, request_params.asof)
            if price is not None and self.hidden_by.get(symbol) not in request_params.symbol_or_symbols:
                prices = [self.first_price.get(symbol, price), *[price] * (len(stamps) - 1)]
                payload[symbol] = [bar_payload(stamp, close) for stamp, close in zip(stamps, prices, strict=True)]
        return alpaca_data_models.BarSet(payload)

    def get_stock_latest_trade(self, request_params: object) -> dict[str, alpaca_data_models.Trade]:
        raise AssertionError("a backtest reads bars only")

    def get_stock_latest_quote(self, request_params: object) -> dict[str, alpaca_data_models.Quote]:
        raise AssertionError("a backtest reads bars only")

    def requested(self) -> list[tuple[list[str], str | None]]:
        """The symbols and `asof` of each request."""
        return [(list(request.symbol_or_symbols), request.asof) for request in self.requests]


def stocks_with_bars(cache_dir: Path, bars: Mapping[Listing, pd.DataFrame]) -> AllStocks:
    """A built universe of these listings, each with its daily price file; its monthly lists are empty."""
    (cache_dir / "bars").mkdir(parents=True)
    for listing, frame in bars.items():
        frame.to_parquet(cache_dir / "bars" / f"{listing.file}.parquet")
    return AllStocks(UniverseHistory(date(2026, 1, 1), date(2026, 1, 1), 0, 0.0, 0.0, 63, {}), list(bars), cache_dir, {})


def daily_bars(days: Sequence[date], traded: float, *, volume: float = 1000.0, split: float = 1.0) -> pd.DataFrame:
    """Daily bars at one price, high and low 1 dollar around it; `split` is what the adjusted prices are divided by."""
    index = pd.DatetimeIndex([session.close for session in market_sessions(days)], name="timestamp")
    columns = {"open": traded / split, "high": (traded + 1) / split, "low": (traded - 1) / split, "close": traded / split, "volume": volume * split}
    return pd.DataFrame({**columns, "traded_close": traded, "traded_volume": volume}, index=index)
