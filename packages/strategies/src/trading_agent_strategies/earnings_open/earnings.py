"""Which companies filed their results (an SEC 8-K with item 2.02) between the last close and today's open."""

from __future__ import annotations

from collections.abc import Mapping
from concurrent.futures import ThreadPoolExecutor
from datetime import date, datetime
from typing import TYPE_CHECKING

from trading_agent_framework.fundamentals.edgar_client import read_earnings_events
from trading_agent_framework.utils.clock import MARKET_TZ
from trading_agent_framework.utils.errors import FundamentalsError, FundamentalsNotFoundError
from trading_agent_strategies.common.opening.data import CLOSE, OPEN
from trading_agent_strategies.common.universe_history import market_day

if TYPE_CHECKING:
    from trading_agent_framework.fundamentals.edgar_client import SecEdgarClient

THREADS = 4


def reported(client: SecEdgarClient, companies: Mapping[str, str], *, previous_day: date, now: datetime) -> tuple[set[str], dict[str, str]]:
    """The symbols that released their results since the last close.

    A release counts when the SEC accepted it from 16:00 of `previous_day` up to the earlier of 09:30 today and `now`,
    New York time.

    Args:
        client: SEC client.
        companies: SEC company (CIK) of each symbol to look up.
        previous_day: The last session before today.
        now: The strategy's clock (timezone-aware).

    Returns:
        The symbols with a release, and the error of each symbol that could not be read. A company unknown to the SEC
        is in neither.
    """
    since_close = datetime.combine(previous_day, CLOSE, tzinfo=MARKET_TZ)
    today_open = datetime.combine(market_day(now), OPEN, tzinfo=MARKET_TZ)
    symbols_by_cik: dict[str, list[str]] = {}
    for symbol, cik in companies.items():
        symbols_by_cik.setdefault(cik, []).append(symbol)

    def read(cik: str) -> tuple[bool, str | None]:
        """Whether the company released in the window, and why it could not be read."""
        try:
            # `since` picks older pages by filing date, which is never before the day of acceptance.
            events = read_earnings_events(client, symbols_by_cik[cik][0], cik, as_of=now, since=previous_day, fresh_only=True)
        except FundamentalsNotFoundError:
            return False, None
        except FundamentalsError as exc:
            return False, str(exc)
        return any(since_close <= event.accepted_at <= now and event.accepted_at < today_open for event in events), None

    found: set[str] = set()
    errors: dict[str, str] = {}
    with ThreadPoolExecutor(max_workers=THREADS) as pool:
        for symbols, (released, error) in zip(symbols_by_cik.values(), pool.map(read, symbols_by_cik), strict=True):
            if released:
                found.update(symbols)
            if error is not None:
                errors.update(dict.fromkeys(symbols, error))
    return found, errors
