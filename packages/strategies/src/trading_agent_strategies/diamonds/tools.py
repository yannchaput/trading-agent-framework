"""The researcher's own tools: the stock search, prices as they were that day, earnings releases and insider trades.

Every answer is limited to what was public at the strategy's clock. This module deliberately has NO
`from __future__ import annotations`: the tool schemas are built from the real annotations.
"""

import functools
from collections.abc import Callable, Iterable, Mapping
from datetime import date, datetime, timedelta
from typing import TYPE_CHECKING, Any

import numpy as np

from trading_agent_framework.brokers.alpaca.symbols import from_alpaca_symbol
from trading_agent_framework.fundamentals import sec
from trading_agent_framework.fundamentals.edgar_client import read_earnings_events
from trading_agent_framework.utils.errors import FundamentalsError, FundamentalsNotFoundError, InsiderDataError, TradingFrameworkError
from trading_agent_strategies.common.form4 import Form4Trade, parse_form4
from trading_agent_strategies.common.sessions import bar_dates, completed_bars
from trading_agent_strategies.common.universe_history import market_day
from trading_agent_strategies.diamonds.milestones import source_key
from trading_agent_strategies.diamonds.parameters import DiamondsParams
from trading_agent_strategies.diamonds.pool import YEAR, PoolRow, as_traded

if TYPE_CHECKING:
    from trading_agent_framework.core.strategy import Strategy
    from trading_agent_framework.fundamentals.edgar_client import SecEdgarClient

_REPORTS = frozenset({"8-K", "10-Q", "10-K", "6-K", "20-F", "40-F"})  # what a company says about its business, unlike an insider's form
_RELEASE_CHARS = 8_000
_MAX_FORM4 = 40  # filings read per stock: a large company files several a day
_MAX_TRADES = 20
_MAX_FILINGS = 1_000


class Sources:
    """The filings and articles the tools returned in this run: what a milestone may be based on.

    `seen` holds their day by ticker, then by `source_key`: a filing says nothing about another company. It is one mapping for the whole run, so a recorder armed with it sees later additions.
    """

    def __init__(self) -> None:
        """Start without any source."""
        self.seen: dict[str, dict[str, date]] = {}
        self._searches: list[bool] = []  # one per news search: whether it was answered

    def add(self, symbol: str, name: str, day: date) -> None:
        """Remember a filing number or an article title about a stock, and its day."""
        self.seen.setdefault(symbol.strip().upper(), {})[source_key(name)] = day

    @property
    def news_down(self) -> bool:
        """Whether news was searched and no search was answered: a rejected key, or a source that is down."""
        return bool(self._searches) and not any(self._searches)

    def count_search(self, answered: bool) -> None:
        """Remember whether a news search was answered."""
        self._searches.append(answered)

    def clear(self) -> None:
        """Forget them all, before a new run."""
        self.seen.clear()
        self._searches.clear()


def tracked(tools: Iterable[Callable[..., dict[str, Any]]], sources: Sources) -> list[Callable[..., dict[str, Any]]]:
    """The same tools; what `get_filings` and `search_news` return is also added to `sources`."""

    def wrap(tool: Callable[..., dict[str, Any]]) -> Callable[..., dict[str, Any]]:
        @functools.wraps(tool)
        def call(*args: Any, **kwargs: Any) -> dict[str, Any]:
            answer = tool(*args, **kwargs)
            if tool.__name__ == "search_news":
                sources.count_search("error" not in answer)
            for filing in answer.get("filings", []):
                sources.add(answer["symbol"], filing["accession_number"], date.fromisoformat(filing["filing_date"]))
            for article in answer.get("facts", {}).get("articles", []):
                day = market_day(datetime.fromisoformat(str(article["created_at"])))
                for symbol in article["symbols"]:
                    sources.add(from_alpaca_symbol(symbol), str(article["headline"]), day)
            return answer

        return call

    return [wrap(tool) if tool.__name__ in ("get_filings", "search_news") else tool for tool in tools]


def recent_forms(edgar: SecEdgarClient, today: date, sessions: int, warn: Callable[[str], None]) -> dict[str, tuple[str, ...]]:
    """What each company filed in the last sessions before `today`, per CIK, as `2025-05-07 8-K`, newest first.

    A day without index is a day the SEC was closed. When every day is without one, `warn` is called: the SEC gives the same answer
    to a client it refuses. It is also called for a day that cannot be read.
    """
    forms: dict[str, list[str]] = {}
    closed = 0
    for back in range(1, sessions + 1):
        day = np.busday_offset(today, -back, roll="forward").astype(object)
        try:
            index = sec.parse_daily_index(edgar.get_daily_index(day))
        except FundamentalsNotFoundError:
            closed += 1
            continue
        except FundamentalsError as exc:
            warn(f"no SEC filing index for {day}: {exc}")
            continue
        for cik, filed in index.items():
            forms.setdefault(cik, []).extend(f"{day} {form}" for form in sorted(filed, key=lambda form: (form not in _REPORTS, form)))
    if closed == sessions:
        warn(f"the SEC has a filing index for none of the last {sessions} sessions: the SEC may be refusing our requests")
    return {cik: tuple(filed) for cik, filed in forms.items()}


def _newest_filing(row: PoolRow) -> tuple[bool, str, float]:
    """Sort key: companies with a new report first, then those with any new form, then the strongest rise."""
    reports = [form for form in row.forms if form.split(" ", 1)[1] in _REPORTS]
    return bool(reports), (reports or row.forms or ("",))[0][:10], row.rise


_ORDERS: dict[str, Callable[[PoolRow], Any]] = {
    "newest filing": _newest_filing,
    "rise": lambda row: row.rise,
    "fall": lambda row: row.fall,
    "traded dollars": lambda row: row.dollars_per_day,
}


def _shown(row: PoolRow, sector: str) -> dict[str, Any]:
    return {
        "symbol": row.symbol,
        "company": row.company,
        "sector": sector,
        "fall_from_high_pct": round(row.fall * 100),
        "rise_from_low_pct": round(row.rise * 100),
        "change_20_sessions_pct": round(row.change_20 * 100),
        "price": round(row.price, 4),
        "dollars_traded_per_day": round(row.dollars_per_day, -3),
        "new_forms": list(row.forms),
    }


def _insider_filings(edgar: SecEdgarClient, cik: str, since: date, now: datetime) -> list[dict[str, Any]]:
    """The company's insider filings (form 4) since `since` and public at `now`, newest first."""
    recent = edgar.get_submissions_payload(cik, as_of=now)
    older = [{"filings": {"recent": edgar.get_submissions_page(name)}} for name in sec.older_pages(recent, since)]
    rows = [row for payload in (recent, *older) for row in sec.parse_filings(payload, cik=cik, as_of=now, form="4", limit=_MAX_FILINGS)]
    unique = {row["accession_number"]: row for row in rows}  # a filing can be on two pages
    return [row for row in unique.values() if date.fromisoformat(row["filing_date"]) >= since]


def _newest_results(edgar: SecEdgarClient, symbol: str, cik: str, now: datetime) -> sec.EarningsEvent | None:
    """The company's newest earnings release public at `now`."""
    events = read_earnings_events(edgar, symbol, cik, as_of=now, since=market_day(now) - timedelta(days=365))
    return next((event for event in reversed(events) if event.accepted_at <= now), None)


def results_day(edgar: SecEdgarClient, symbol: str, cik: str, since: date, now: datetime) -> date | None:
    """Day of the company's newest results if they were filed after `since`; most foreign companies never file this form.

    A 10-Q does not count: it often follows the results before `since` by a day.
    """
    release = _newest_results(edgar, symbol, cik, now)
    day = date.fromisoformat(release.filing_date) if release else None
    return day if day and day > since else None


def _trade(trade: Form4Trade) -> dict[str, Any]:
    return {
        "person": trade.owner_name,
        "role": trade.role,
        "action": "bought" if trade.code == "P" else "sold",
        "traded": trade.trade_date.isoformat(),
        "filed": trade.filed.isoformat(),
        "shares": round(trade.shares),
        "price": round(float(trade.price), 4),
        "dollars": round(trade.dollars),
        "planned_in_advance": trade.plan,
    }


def diamond_tools(
    strategy: Strategy,
    *,
    pool: Callable[[], list[PoolRow]],
    cik_of: Callable[[str], str],
    sector_of: Callable[[str], str],
    sources: Sources,
    edgar: SecEdgarClient,
    params: DiamondsParams,
) -> list[Callable[..., dict[str, Any]]]:
    """The researcher's own tools.

    Args:
        strategy: Gives the clock and the prices.
        pool: Today's fallen stocks.
        cik_of: SEC company of a ticker today; raises `FundamentalsError` when unknown.
        sector_of: Sector of a ticker today.
        sources: Receives the filings returned.
        edgar: SEC client.
        params: The settings.
    """

    def search_fallen_stocks(sort: str = "newest filing", page: int = 1) -> dict[str, Any]:
        """List US stocks far below their one-year high that are rising again; sort is newest filing, rise, fall or traded dollars."""
        if sort not in _ORDERS:
            return {"error": f"sort must be one of: {', '.join(_ORDERS)}"}
        rows = sorted(pool(), key=_ORDERS[sort], reverse=True)
        first = (max(int(page), 1) - 1) * params.page_size
        return {"total": len(rows), "pages": -(-len(rows) // params.page_size), "stocks": [_shown(row, sector_of(row.symbol)) for row in rows[first : first + params.page_size]]}

    def get_price_history(symbol: str, sessions: int = 60) -> dict[str, Any]:
        """Get a stock's daily closing prices and volumes, as traded, up to yesterday."""
        symbol = symbol.strip().upper()
        wanted = min(max(int(sessions), 1), YEAR)
        try:
            bars = strategy.get_historical_prices(symbol, wanted + 1)  # one more: today's own bar is dropped
        except TradingFrameworkError as exc:
            return {"error": str(exc)}
        frame = None if bars is None else completed_bars(bars.df, market_day(strategy.clock.now())).tail(wanted)
        if frame is None or frame.empty:
            return {"error": f"no prices for {symbol}"}
        shown = as_traded(frame)
        days = [day.isoformat() for day in bar_dates(shown)]
        return {"symbol": symbol, "prices": [{"date": day, "close": round(close, 4), "volume": round(volume)} for day, close, volume in zip(days, shown["close"], shown["volume"], strict=True)]}

    def get_earnings_release(symbol: str) -> dict[str, Any]:
        """Read a company's latest earnings press release (from its 8-K)."""
        symbol = symbol.strip().upper()
        try:
            cik = cik_of(symbol)
            release = _newest_results(edgar, symbol, cik, strategy.clock.now())
            if release is None:
                return {"error": f"no earnings release filed by {symbol}; try get_filings (foreign companies use form 6-K)"}
            text = edgar.get_press_release(cik, release.accession_number)
        except FundamentalsError as exc:
            return {"error": str(exc)}
        if text is None:
            return {"error": f"the 8-K {release.accession_number} of {release.filing_date} has no press release attached"}
        sources.add(symbol, release.accession_number, date.fromisoformat(release.filing_date))
        return {"symbol": symbol, "accession_number": release.accession_number, "filing_date": release.filing_date, "text": text[:_RELEASE_CHARS], "truncated": len(text) > _RELEASE_CHARS}

    def get_insider_trades(symbol: str) -> dict[str, Any]:
        """List the recent open-market purchases and sales of a company's own shares by its officers and directors."""
        symbol, now = symbol.strip().upper(), strategy.clock.now()
        since = market_day(now) - timedelta(days=params.insider_days)
        trades: list[Form4Trade] = []
        unreadable = 0
        try:
            cik = cik_of(symbol)
            filings = _insider_filings(edgar, cik, since, now)
            for row in filings[:_MAX_FORM4]:
                filed = date.fromisoformat(row["filing_date"])
                text = edgar.get_filing_text(cik, row["accession_number"], sec.raw_form4_document(row["primary_document"]))
                try:
                    filing = parse_form4(text, accession=row["accession_number"], filed=filed, ticker=symbol)
                except InsiderDataError:
                    unreadable += 1
                    continue
                if filing.issuer_cik.lstrip("0") != cik.lstrip("0"):
                    continue  # the company trading another company's shares
                trades += filing.trades
                sources.add(symbol, row["accession_number"], filed)
        except FundamentalsError as exc:
            return {"error": str(exc)}
        answer: dict[str, Any] = {
            "symbol": symbol,
            "since": since.isoformat(),
            "dollars_bought": sum(round(trade.dollars) for trade in trades if trade.code == "P"),
            "dollars_sold": sum(round(trade.dollars) for trade in trades if trade.code == "S"),
            "trades": [_trade(trade) for trade in trades[:_MAX_TRADES]],
        }
        notes: Mapping[str, int] = {"unreadable_filings": unreadable, "older_filings_not_read": len(filings[_MAX_FORM4:]), "older_trades_not_listed": len(trades[_MAX_TRADES:])}
        return answer | {name: count for name, count in notes.items() if count}

    return [search_fallen_stocks, get_price_history, get_earnings_release, get_insider_trades]
