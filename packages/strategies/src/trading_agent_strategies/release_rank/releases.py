"""The newest earnings release of a stock, read from the SEC: an 8-K with item 2.02 and its press release."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from datetime import datetime, timedelta
from typing import TYPE_CHECKING

from trading_agent_framework.fundamentals.sec import older_pages
from trading_agent_framework.utils.clock import MARKET_TZ
from trading_agent_framework.utils.errors import FundamentalsNotFoundError
from trading_agent_strategies.earnings_drift.events import EarningsEvent, earnings_events

if TYPE_CHECKING:
    from trading_agent_framework.fundamentals.edgar_client import SecEdgarClient


@dataclass(frozen=True, slots=True)
class Release:
    """An earnings release.

    Attributes:
        accession: SEC number of the filing; it identifies the release.
        filed: Day it was filed, market time (ISO).
        text: The press release.
    """

    accession: str
    filed: str
    text: str


class ReleaseSource:
    """Finds the newest release of a stock that was public at a given time."""

    def __init__(self, client: SecEdgarClient, *, company_id: Callable[[str], str | None], max_age: timedelta) -> None:
        """Create the source.

        Args:
            client: SEC client.
            company_id: SEC company of a symbol at the time of the review (`Broker.company_id`), None when unknown.
            max_age: An older release is ignored: the company has stopped reporting this way.
        """
        self._client = client
        self._company_id = company_id
        self._max_age = max_age

    def newest(self, symbol: str, now: datetime) -> Release | None:
        """The newest release public at `now`; None when there is none, or none with a text.

        Raises:
            FundamentalsError: The SEC could not be read, which says nothing about the company.
        """
        try:
            cik = self._company_id(symbol) or self._client.ticker_to_cik(symbol)
            events = self._events(symbol, cik, now)
        except FundamentalsNotFoundError:
            return None
        public = [event for event in events if now - self._max_age <= event.accepted_at <= now]
        if not public:
            return None
        newest = public[-1]  # events come oldest first
        text = self._client.get_press_release(cik, newest.accession_number)
        filed = newest.accepted_at.astimezone(MARKET_TZ).date().isoformat()
        return Release(newest.accession_number, filed, text) if text else None

    def _events(self, symbol: str, cik: str, now: datetime) -> list[EarningsEvent]:
        """The company's earnings filings, oldest first; `max_age_days=0` so a release of this morning is never missed."""
        recent = self._client.get_submissions_payload(cik, as_of=now, max_age_days=0)
        since = (now - self._max_age).date()
        pages = [self._client.get_submissions_page(name) for name in older_pages(recent, since)]
        return earnings_events(symbol, [recent, *pages])
