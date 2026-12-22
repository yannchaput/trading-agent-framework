"""Which stocks exist on a day, and which company each ticker was: from the point-in-time universe in a backtest, from today's lists otherwise."""

from __future__ import annotations

import json
from collections import defaultdict
from collections.abc import Callable
from datetime import date, datetime, time, timedelta
from pathlib import Path
from typing import TYPE_CHECKING, Protocol

import pandas as pd

from trading_agent_framework.entities.asset import Asset
from trading_agent_framework.fundamentals import sec
from trading_agent_framework.utils.clock import MARKET_TZ
from trading_agent_framework.utils.errors import FundamentalsError, FundamentalsNotFoundError
from trading_agent_strategies.common.sector_provider import UNKNOWN, sector_of_industry
from trading_agent_strategies.common.universe_history import UniverseHistory, market_day, month_universe

if TYPE_CHECKING:
    from trading_agent_framework.fundamentals.edgar_client import SecEdgarClient
    from trading_agent_strategies.common.all_stocks.data import AllStocksBacktestData

_YEAR = timedelta(days=365)
_AGENT_COMPANIES = 10  # a "ticker" in the files of more companies than this is a filing agent's mark ("TMB")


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


class Sectors:
    """Sector of each company, in Yahoo's words.

    Yahoo knows nothing about a company that is gone, or answers for the ticker's new owner. "Unknown" would tell a backtest
    which companies will disappear, so those get the sector of their SEC industry code, under the same names.
    """

    def __init__(self, edgar: SecEdgarClient, yahoo: Callable[[str], str]) -> None:
        """Ask `yahoo` for a ticker's sector, 'UNKNOWN' when it has none."""
        self._edgar, self._yahoo = edgar, yahoo
        self._known: dict[tuple[str, str], str] = {}

    def get(self, symbol: str, cik: str | None, *, listed: bool, at: datetime) -> str:
        """Sector of the company `cik` that has the ticker at that time; `listed` when it still has it today."""
        if cik is None:  # none is known for many dead companies: Yahoo's answer for the living ones alone would tell them apart
            return UNKNOWN
        company = (symbol, cik)
        if company not in self._known:
            sector = self._yahoo(symbol) if listed else UNKNOWN
            self._known[company] = self._from_sec(cik, at) if sector == UNKNOWN else sector
        return self._known[company]

    def _from_sec(self, cik: str, at: datetime) -> str:
        try:
            return sector_of_industry(self._edgar.get_submissions_payload(cik, as_of=at).get("sic"))
        except FundamentalsError:
            return UNKNOWN


class SecRecords:
    """What the SEC's quarterly filing tables said about each company on a past day."""

    def __init__(self, edgar: SecEdgarClient, start: date, end: date) -> None:
        """Read the tables covering the window and the year before it."""
        names: dict[str, list[tuple[date, str]]] = defaultdict(list)
        tickers: dict[str, list[tuple[date, str]]] = defaultdict(list)
        users: dict[str, set[str]] = defaultdict(set)
        for quarter in pd.period_range(start - _YEAR, end, freq="Q"):
            try:
                table = edgar.get_filers_table(quarter.year, quarter.quarter)
            except FundamentalsNotFoundError:
                continue  # not published yet
            for cik, filed, name in sec.parse_filer_names(table):
                names[cik].append((filed, name))
            for filer in sec.parse_filers(table)[0]:
                tickers[filer.cik].append((filer.filed, filer.ticker))
                users[filer.ticker].add(filer.cik)
        self._names = {cik: sorted(filed) for cik, filed in names.items()}
        self._tickers = {cik: sorted(row for row in filed if len(users[row[1]]) <= _AGENT_COMPANIES) for cik, filed in tickers.items()}
        self._today = edgar.tickers_by_cik()

    def name(self, cik: str | None, day: date) -> str | None:
        """The company's name on its last report before that day."""
        known = [name for filed, name in self._names.get(cik or "", []) if filed < day]
        return known[-1] if known else None

    def identified(self, cik: str | None, ticker: str, day: date) -> bool:
        """Whether showing the ticker on that day tells nothing of the future.

        The universe knows a company by its last ticker. When its reports until then show another one, the new ticker beside
        the old name would announce the merger or the change of business. Almost only dead companies have no SEC number.
        """
        if cik is None:
            return False
        filed = [name for day_filed, name in self._tickers.get(cik, []) if day_filed < day]
        return not filed or ticker in filed or filed[-1] in self._today.get(cik, ())


class PastCompanies:
    """A backtest's companies. Names are those of the time: a later name would tell the future ("... Bitcoin Treasury")."""

    def __init__(self, history: UniverseHistory, data: AllStocksBacktestData, edgar: SecEdgarClient, start: date, end: date) -> None:
        """Read the SEC's tables covering the window."""
        self._history = history
        self._data = data
        self._records = SecRecords(edgar, start, end)

    def symbols(self, day: date) -> list[str]:
        """The month's list, without the companies whose ticker would tell the future (`SecRecords.identified`)."""
        at = datetime.combine(day, time(), MARKET_TZ)
        month = dict.fromkeys(month_universe(self._history, day, exclude=()))  # a ticker that changed hands that month is in the list twice
        return [symbol for symbol in month if self._records.identified(self.cik(symbol, at), symbol, day)]

    def cik(self, symbol: str, at: datetime) -> str | None:
        """The company that owned the ticker at that time."""
        return self._data.company_id(Asset(symbol), at)

    def name(self, symbol: str, at: datetime) -> str | None:
        """The name on its last report before that day, else the name the universe has for a company that is gone."""
        if name := self._records.name(self.cik(symbol, at), market_day(at)):
            return name
        owner = self._data.owner(Asset(symbol), at)
        return owner.name if owner is not None and owner.gone else None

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
