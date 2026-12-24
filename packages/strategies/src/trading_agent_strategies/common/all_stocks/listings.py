"""Which companies existed, under which ticker, and when. Pure, no I/O.

A ticker is not a company: `BBBY` was Bed Bath & Beyond until 2023 and another company uses it now. A `Candidate` is one
company to ask prices for; a `Listing` is a candidate whose prices were found, with the sessions they cover.
"""

from __future__ import annotations

import re
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from datetime import date, timedelta

from trading_agent_framework.brokers.alpaca.market_data import EndedSymbol
from trading_agent_framework.fundamentals.sec import Filer

COMMODITY_TRUST_SIC = "6221"  # funds such as DBA, which file 10-Ks like a company
# Nasdaq's fifth letter tells the security: a share class or foreign share (Y) here, else a warrant (W), right (R), unit (U), mutual fund (X)...
_STOCK_TICKER = re.compile(r"[A-Z]{1,4}[ABKLY]?(-[A-CV])?")
BEFORE_END = timedelta(days=7)  # an ended symbol is asked for as of a day it still traded


@dataclass(frozen=True, slots=True)
class Candidate:
    """A company to ask prices for.

    Attributes:
        ticker: Its ticker, in our own form (`BRK-B`).
        cik: SEC company id, None when unknown.
        name: Company name, the ticker when unknown.
        asof: A day it used the ticker, None when it is listed today.
    """

    ticker: str
    cik: str | None
    name: str
    asof: date | None

    @property
    def key(self) -> str:
        """The ticker, plus `asof` for a company that is gone: unique even when two companies used the ticker."""
        return self.ticker if self.asof is None else f"{self.ticker}@{self.asof.isoformat()}"


@dataclass(frozen=True, slots=True)
class Listing:
    """One company under one ticker, with the first and last session it has bars for.

    Attributes:
        key: Unique name.
        file: Name of its price file, which can also hold other companies that used the ticker.
        ticker: Its ticker.
        cik: SEC company id, None when unknown.
        name: Company name.
        first_session: Session of its first bar.
        last_session: Session of its last bar.
    """

    key: str
    file: str
    ticker: str
    cik: str | None
    name: str
    first_session: date
    last_session: date

    @property
    def gone(self) -> bool:
        """Whether the company no longer has the ticker. Its `name` is a real one only then: a listed company's is its ticker."""
        return self.key != self.ticker


def is_stock_ticker(ticker: str) -> bool:
    """Whether the ticker has the shape of a stock's: not a warrant, a unit, a right or a preferred share."""
    return _STOCK_TICKER.fullmatch(ticker) is not None


def merge_candidates(today: Sequence[str], ciks: Mapping[str, set[str]], filers: Iterable[Filer], ended: Iterable[EndedSymbol]) -> list[Candidate]:
    """Today's stocks plus the companies that disappeared, once per ticker they had, sorted by key.

    A company is asked for under each of its tickers: Alpaca may only have the exchange one, not the later over-the-counter one.

    Args:
        today: Tickers listed on an exchange today; warrants, units, rights and preferred shares among them are dropped.
        ciks: Tickers per company id in the SEC's current list, which also holds over-the-counter ones.
        filers: 10-K and 10-Q filings of the period.
        ended: Listings ended by a corporate action in the period.
    """
    listed = {ticker for ticker in today if is_stock_ticker(ticker)}
    cik_of = {ticker: cik for cik, tickers in ciks.items() for ticker in tickers}
    latest: dict[tuple[str, str], Filer] = {}
    funds: set[str] = set()
    for filer in filers:
        company = (filer.cik, filer.ticker)
        if filer.sic == COMMODITY_TRUST_SIC:
            funds.add(filer.ticker)
        elif company not in latest or filer.filed > latest[company].filed:
            latest[company] = filer

    gone: list[Candidate] = []
    for filer in latest.values():
        still_listed = bool(ciks.get(filer.cik, set()) & listed)
        owner_unknown = filer.ticker in listed and filer.ticker not in cik_of  # probably the same company
        if not still_listed and not owner_unknown:
            gone.append(Candidate(filer.ticker, filer.cik, filer.name, filer.filed))
    known = funds | {candidate.ticker for candidate in gone}
    gone += [Candidate(item.symbol, None, item.symbol, item.day - BEFORE_END) for item in ended if item.kind != "rename" and item.symbol not in known and is_stock_ticker(item.symbol)]

    # Alpaca has one price series for a ticker in a month. When several companies claim it, whose it is stays unknown.
    claims: dict[tuple[str, str], list[Candidate]] = {}
    for candidate in gone:
        claims.setdefault((candidate.ticker, f"{candidate.asof:%Y-%m}"), []).append(candidate)
    candidates = [Candidate(ticker, cik_of.get(ticker), ticker, None) for ticker in listed]
    for (ticker, _), claimants in claims.items():
        first = min(claimants, key=lambda candidate: candidate.key)
        candidates.append(first if len(claimants) == 1 else Candidate(ticker, None, ticker, first.asof))
    return sorted(candidates, key=lambda candidate: candidate.key)


def owner_at(listings: Sequence[Listing], day: date) -> Listing | None:
    """Which of the `listings` of one ticker owns it on `day`: the last to have started trading; None before the first."""
    started = [listing for listing in listings if listing.first_session <= day]
    return max(started, key=lambda listing: listing.first_session, default=None)
