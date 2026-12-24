"""Which stocks exist on a day, and which company each ticker was: from the point-in-time universe in a backtest, from today's lists otherwise."""

from __future__ import annotations

import json
from collections.abc import Callable
from datetime import date, datetime, time, timedelta
from pathlib import Path
from typing import TYPE_CHECKING, Protocol

from trading_agent_framework.entities.asset import Asset
from trading_agent_framework.utils.clock import MARKET_TZ
from trading_agent_strategies.common.universe_history import UniverseHistory, month_universe

if TYPE_CHECKING:
    from trading_agent_framework.fundamentals.edgar_client import SecEdgarClient
    from trading_agent_strategies.common.all_stocks.data import AllStocksBacktestData
    from trading_agent_strategies.common.all_stocks.sec_records import SecRecords


class Companies(Protocol):
    """What the strategy asks about tickers."""

    def symbols(self, day: date) -> list[str]:
        """The stocks that may be bought that day."""
        ...

    def cik(self, symbol: str, at: datetime) -> str | None:
        """SEC company id of the ticker's owner, None when unknown."""
        ...

    def name(self, symbol: str, at: datetime) -> str | None:
        """Name of the ticker's owner, None when unknown."""
        ...

    def still_listed(self, symbol: str, at: datetime) -> bool:
        """Whether the ticker's owner at that time still has it today."""
        ...


class PastCompanies:
    """A backtest's companies. Names are those of the time: a later name would tell the future ("... Bitcoin Treasury")."""

    def __init__(self, history: UniverseHistory, data: AllStocksBacktestData, records: SecRecords) -> None:
        """The stocks of `history`, owned as `data` knows them."""
        self._history = history
        self._data = data
        self._records = records

    def symbols(self, day: date) -> list[str]:
        """The month's list, without the companies whose ticker would tell the future (`SecRecords.identified`)."""
        at = datetime.combine(day, time(), MARKET_TZ)
        month = dict.fromkeys(month_universe(self._history, day, exclude=()))  # a ticker that changed hands that month is in the list twice
        return [symbol for symbol in month if self._records.identified(self.cik(symbol, at), symbol, day)]

    def cik(self, symbol: str, at: datetime) -> str | None:
        """The company that owned the ticker at that time."""
        return self._data.company_id(Asset(symbol), at)

    def name(self, symbol: str, at: datetime) -> str | None:
        """The name the data source gives for that day."""
        return self._data.company_name(Asset(symbol), at)

    def still_listed(self, symbol: str, at: datetime) -> bool:
        """False for a company that is gone or changed ticker."""
        owner = self._data.owner(Asset(symbol), at)
        return owner is not None and not owner.gone


class ListedCompanies:
    """Paper and live: the stocks of the last universe build and the SEC's current list."""

    def __init__(self, path: Path, edgar: SecEdgarClient, *, max_age_days: int, warn: Callable[[str], None]) -> None:
        """Read the list.

        Args:
            path: The live list the universe build saved.
            edgar: SEC client.
            max_age_days: Age from which no stock may be bought: new and dead companies are missing from the list.
            warn: Logs a warning.
        """
        saved = json.loads(path.read_text(encoding="utf-8"))
        self._built = date.fromisoformat(saved["date"])
        self._max_age, self._warn = timedelta(days=max_age_days), warn
        self._ciks = {ticker: cik for cik, tickers in edgar.tickers_by_cik().items() for ticker in tickers}
        self._symbols = [symbol for symbol in saved["symbols"] if symbol in self._ciks]  # as in a backtest: no filing could be read

    def symbols(self, day: date) -> list[str]:
        """The list, empty when it is too old."""
        if day - self._built > self._max_age:
            self._warn(f"the stock list dates from {self._built}: nothing will be bought until the universe is built again")
            return []
        return self._symbols

    def cik(self, symbol: str, at: datetime) -> str | None:
        """The ticker's owner today."""
        return self._ciks.get(symbol)

    def name(self, symbol: str, at: datetime) -> str | None:
        """Not needed: the news provider knows today's names."""
        return None

    def still_listed(self, symbol: str, at: datetime) -> bool:
        """Always: these are today's owners."""
        return True
