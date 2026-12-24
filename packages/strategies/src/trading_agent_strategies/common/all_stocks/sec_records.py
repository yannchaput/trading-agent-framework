"""What the SEC's quarterly filing tables tell about a company on a past day: its name and ticker of that time."""

from __future__ import annotations

from collections import defaultdict
from datetime import date, timedelta
from typing import TYPE_CHECKING

import pandas as pd

from trading_agent_framework.fundamentals import sec
from trading_agent_framework.utils.errors import FundamentalsNotFoundError

if TYPE_CHECKING:
    from trading_agent_framework.fundamentals.edgar_client import SecEdgarClient

_YEAR = timedelta(days=365)
_AGENT_COMPANIES = 10  # a "ticker" in the files of more companies than this is a filing agent's mark ("TMB")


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
