"""SEC submissions for the universe, reduced to earnings events and kept in memory (spec §3.2).

The only module of the strategy that talks to SEC EDGAR. Every payload goes through `SecEdgarClient`'s cache with
`max_age_days=0` against the load's `as_of`: a file fetched after `as_of` is served, an older one is fetched again.
A backtest loads once (`reload_every_cycle=False`) with `as_of` = the run's end (the scanner's `load_as_of`), so a file
fetched before the end is refreshed; paper/live load at every cycle with `as_of` = now, so they always refetch.
Older pages (`filings.files`) are fetched again only when the SEC added filings to them (`get_submissions_page`).
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field
from datetime import date, datetime
from typing import Protocol

from trading_agent_framework.fundamentals.edgar_client import SecEdgarClient, read_earnings_events
from trading_agent_framework.fundamentals.sec import EarningsEvent
from trading_agent_framework.utils.errors import FundamentalsError


@dataclass(frozen=True, slots=True)
class LoadReport:
    """Counts describing what one event load fetched."""

    loaded: int
    failed: dict[str, str] = field(default_factory=dict)  # symbol -> error message

    def is_hollow(self, fraction: float, min_failures: int) -> bool:
        """Too many symbols failed to trust the events: at least `min_failures`, and more than `fraction` of all."""
        total = self.loaded + len(self.failed)
        return total > 0 and len(self.failed) >= min_failures and len(self.failed) > fraction * total


class EventProvider(Protocol):
    """Source of earnings events, as a protocol so tests can fake it."""

    def needs_load(self) -> bool:
        """Whether events must be loaded before use."""
        ...

    def load(self, symbols: Sequence[str], *, as_of: datetime, since: date) -> LoadReport:
        """Load events for `symbols` filed since `since`, as known at `as_of`."""
        ...

    def discard(self) -> None:
        """Forget the loaded events."""
        ...

    def all_events(self) -> list[EarningsEvent]:
        """Every loaded event."""
        ...


class EventSource:
    """Earnings events read from SEC EDGAR filings."""

    def __init__(self, client: SecEdgarClient, *, reload_every_cycle: bool) -> None:
        """Create the source; `reload_every_cycle` forces a fresh load on each cycle (backtests need it)."""
        self._client = client
        self._reload_every_cycle = reload_every_cycle
        self._events: dict[str, list[EarningsEvent]] | None = None

    def needs_load(self) -> bool:
        """Whether events have not been loaded yet or must be reloaded each cycle."""
        return self._events is None or self._reload_every_cycle

    def load(self, symbols: Sequence[str], *, as_of: datetime, since: date) -> LoadReport:
        """Load the symbols' events from EDGAR and report what was fetched."""
        events: dict[str, list[EarningsEvent]] = {}
        failed: dict[str, str] = {}
        for symbol in symbols:
            try:
                events[symbol.upper()] = read_earnings_events(self._client, symbol, self._client.ticker_to_cik(symbol), as_of=as_of, since=since)
            except (FundamentalsError, OSError, AttributeError, TypeError) as exc:  # a malformed 200 body or a cache I/O error fails one symbol
                failed[symbol.upper()] = str(exc) or type(exc).__name__
        self._events = events
        return LoadReport(loaded=len(events), failed=failed)

    def discard(self) -> None:
        """Forget the loaded events so the next cycle reloads them."""
        self._events = None

    def all_events(self) -> list[EarningsEvent]:
        """Every loaded event, across all symbols."""
        return [event for events in (self._events or {}).values() for event in events]
