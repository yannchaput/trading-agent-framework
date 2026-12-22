"""A small stock market shared by the all-stocks tests: companies with a ticker, a life and a price."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from datetime import UTC, date, datetime, time

import alpaca.data.models as alpaca_data_models
import pandas as pd
from alpaca.data.enums import Adjustment
from alpaca.data.requests import StockBarsRequest
from tests.fakes import ET, bar_payload, make_session

from trading_agent_framework.utils.clock import MarketSession


def weekdays(start: date, end: date) -> list[date]:
    """Every weekday in [start, end]: the sessions of the fake market."""
    return [day.date() for day in pd.bdate_range(start, end)]


def market_sessions(days: Sequence[date]) -> list[MarketSession]:
    return [make_session(day) for day in days]


@dataclass
class Company:
    """A company trading at one price from `first` to `last`; `idle` more sessions follow without volume.

    `renamed` is the day it took this ticker, when it traded under another one before: its bars start at `first` all the same.
    """

    ticker: str
    first: date
    last: date
    adjusted: float = 100.0
    traded: float = 100.0
    volume: float = 1000.0
    idle: int = 0
    renamed: date | None = None


class FakeBarsClient:
    """Answers `get_stock_bars` like Alpaca: `asof` picks the company that used the ticker then, no `asof` today's.

    With `joined`, a ticker's series holds every company that used it, one after the other: Alpaca does that too.
    """

    def __init__(self, today: date, companies: Sequence[Company]) -> None:
        self.today = today
        self.companies = list(companies)
        self.requests: list[StockBarsRequest] = []
        self.fail_after: int | None = None
        self.joined = False

    def get_stock_bars(self, request_params: StockBarsRequest) -> alpaca_data_models.BarSet:
        if self.fail_after is not None and len(self.requests) >= self.fail_after:
            raise RuntimeError("connection lost")
        self.requests.append(request_params)
        asof = date.fromisoformat(request_params.asof) if request_params.asof else self.today
        assert request_params.start is not None and request_params.end is not None
        payload = {}
        for symbol in request_params.symbol_or_symbols:
            owners = [company for company in self.companies if company.ticker == symbol and (company.renamed or company.first) <= asof]
            if not owners:
                continue
            owner = max(owners, key=lambda company: company.renamed or company.first)
            if request_params.asof is None and owner.last < self.today:
                continue
            served = sorted((company for company in self.companies if company.ticker == symbol), key=lambda company: company.first) if self.joined else [owner]
            payload[symbol] = [bar for company in served for bar in self._bars(company, request_params)]
        return alpaca_data_models.BarSet(payload)

    @staticmethod
    def _bars(company: Company, request: StockBarsRequest) -> list[dict[str, object]]:
        assert request.start is not None and request.end is not None
        days = [*weekdays(company.first, company.last), *[day.date() for day in pd.bdate_range(company.last, periods=company.idle + 1)[1:]]]
        price = company.traded if request.adjustment is Adjustment.RAW else company.adjusted
        stamps = {day: datetime.combine(day, time(), ET).astimezone(UTC) for day in days}
        return [
            bar_payload(stamp.isoformat(), price, company.volume if day <= company.last else 0.0)
            for day, stamp in stamps.items()
            if request.start <= stamp.replace(tzinfo=None) <= request.end  # the SDK turns both into naive UTC
        ]

    def requested(self) -> list[tuple[list[str], str | None]]:
        """The symbols and `asof` of each adjusted-price request."""
        return [(list(request.symbol_or_symbols), request.asof) for request in self.requests if request.adjustment is Adjustment.ALL]
