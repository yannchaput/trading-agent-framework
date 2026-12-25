"""What the SEC's quarterly filing tables tell about a past day: which company had a ticker, and its name and ticker of that time."""

from __future__ import annotations

import re
from collections import defaultdict
from collections.abc import Mapping, Sequence
from datetime import date, timedelta
from typing import TYPE_CHECKING

import pandas as pd

from trading_agent_framework.fundamentals import sec
from trading_agent_framework.utils.errors import FundamentalsNotFoundError
from trading_agent_strategies.common.all_stocks.listings import Listing, is_stock_ticker
from trading_agent_strategies.common.all_stocks.renames import RENAMES_KNOWN_FROM, read_renames, ticker_on

if TYPE_CHECKING:
    from trading_agent_framework.fundamentals.edgar_client import SecEdgarClient
    from trading_agent_strategies.common.all_stocks.build import AllStocks

_YEAR = timedelta(days=365)
_AGENT_COMPANIES = 10  # a "ticker" in the files of more companies than this is a filing agent's mark ("TMB")


class SecRecords:
    """What the SEC's quarterly filing tables said about each company on a past day."""

    def __init__(self, edgar: SecEdgarClient, start: date, end: date, renames: Mapping[str, Sequence[tuple[str, date]]], listings: Sequence[Listing]) -> None:
        """Read the tables covering the window and the year before it.

        Args:
            edgar: SEC client.
            start: First day of the window.
            end: Last day of the window.
            renames: The changes of ticker from then until the universe was built (`read_renames`).
            listings: Those of the universe.
        """
        self._owners: dict[str, set[str | None]] = defaultdict(set)  # ticker -> the companies the universe gives it to
        for listing in listings:
            self._owners[listing.ticker].add(listing.cik)
        self._renames = renames
        names: dict[str, list[tuple[date, str]]] = defaultdict(list)
        tickers: dict[str, list[tuple[date, str]]] = defaultdict(list)
        users: dict[str, set[str]] = defaultdict(set)
        filers: dict[str, list[tuple[date, str]]] = defaultdict(list)  # ticker -> (day, company) of the files that show it
        for quarter in pd.period_range(start - _YEAR, end, freq="Q"):
            try:
                table = edgar.get_filers_table(quarter.year, quarter.quarter)
            except FundamentalsNotFoundError:
                continue  # not published yet
            for cik, filed, name in sec.parse_filer_names(table):
                names[cik].append((filed, name))
            for filer in sec.parse_filers(table)[0]:
                tickers[filer.cik].append((filer.filed, filer.ticker))
            for filer in sec.parse_filers(table, foreign=True)[0]:  # a foreign ticker finds a company, and is never shown
                filers[filer.ticker].append((filer.filed, filer.cik))
                users[filer.ticker].add(filer.cik)
        self._names = {cik: sorted(filed) for cik, filed in names.items()}
        self._tickers = {cik: sorted(row for row in filed if len(users[row[1]]) <= _AGENT_COMPANIES) for cik, filed in tickers.items()}
        self._filers = {ticker: filed for ticker, filed in filers.items() if len(users[ticker]) <= _AGENT_COMPANIES}
        self._today = edgar.tickers_by_cik()
        self._edgar = edgar

    def name(self, cik: str | None, day: date) -> str | None:
        """The company's name on its last report before that day."""
        return _last_before(self._names.get(cik or "", []), day)

    def mark(self, cik: str | None, day: date) -> str | None:
        """The ticker in the company's last file before that day. Not always the real one: PEG filed as `PSEG`."""
        return _last_before(self._tickers.get(cik or "", []), day)

    def ticker(self, listing: Listing, day: date) -> str:
        """The ticker the stock had on that day: from its later renames, or from its SEC files before Alpaca knows renames."""
        ticker = ticker_on(listing.ticker, day, listing.last_session, self._renames)
        if day >= RENAMES_KNOWN_FROM:
            return ticker
        cik = self.company_id(listing, day)
        mark = self.mark(cik, day)
        return mark if mark is not None and is_stock_ticker(mark) and not self.identified(cik, ticker, day) else ticker

    def company_id(self, listing: Listing, day: date) -> str | None:
        """The company behind the stock on that day: the universe gives one SEC id for the listing's whole life.

        A reorganisation gives a company a new SEC id (Exxon in 2026), and the figures of the years before stay under the old
        one. So the company that filed under the ticker in the year before is taken when the listing's filed nothing then, or
        when the listing's is a former parent that has taken over its name since (IAC became Match Group in 2020). Never one
        that has its own listing under the ticker: that is another stock.
        """
        cik, ticker = listing.cik, ticker_on(listing.ticker, day, listing.last_session, self._renames)
        filers = dict.fromkeys(company for filed, company in sorted(self._filers.get(ticker, [])) if filed < day)  # the first to file comes first
        active = [company for company in filers if company not in self._owners[listing.ticker] and self._filed_within_a_year(company, day)]
        if cik is None or not active or self.mark(cik, day) == ticker:
            return cik
        before = active[0]  # a subsidiary that shares the ticker files later
        if not self._filed_within_a_year(cik, day):
            return before
        name = _plain(self.name(before, day))
        return before if name != _plain(self.name(cik, day)) and name == _plain(self._edgar.get_submissions_payload(cik).get("name")) else cik

    def _filed_within_a_year(self, cik: str, day: date) -> bool:
        return any(day - _YEAR <= filed < day for filed, _ in self._names.get(cik, []))

    def identified(self, cik: str | None, ticker: str, day: date) -> bool:
        """Whether showing the ticker on that day tells nothing of the future.

        The universe knows a company by its last ticker. When its reports until then show another one, the new ticker beside
        the old name would announce the merger or the change of business. Almost only dead companies have no SEC number.
        """
        if cik is None:
            return False
        filed = [name for day_filed, name in self._tickers.get(cik, []) if day_filed < day]
        return not filed or ticker in filed or filed[-1] in self._today.get(cik, ())


def past_records(edgar: SecEdgarClient, start: date, end: date, stocks: AllStocks) -> SecRecords:
    """The records of a window for a built universe, with the changes of ticker until it was built."""
    return SecRecords(edgar, start, end, read_renames(start, stocks.history.built), stocks.listings)


def _last_before(rows: Sequence[tuple[date, str]], day: date) -> str | None:
    """The last value filed before that day; `rows` are sorted by day."""
    return next((value for filed, value in reversed(rows) if filed < day), None)


def _plain(name: str | None) -> str:
    """A company name without case and punctuation: the SEC writes the same one in several ways."""
    return re.sub(r"\W+", "", name or "").casefold()
