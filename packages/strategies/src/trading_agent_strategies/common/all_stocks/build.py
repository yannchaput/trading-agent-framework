"""Build the all-stocks universe: one list per month without any limit, with the companies that disappeared since.

The pool is today's stocks plus the dead companies found in the SEC's filing tables and Alpaca's corporate actions. Every
source must answer, or nothing is saved.
"""

from __future__ import annotations

import json
import logging
from collections.abc import Callable, Sequence
from dataclasses import asdict, dataclass, replace
from datetime import date, timedelta
from pathlib import Path
from typing import Any, cast

import pandas as pd

from trading_agent_framework.backtesting.delistings import HALT_SESSIONS
from trading_agent_framework.brokers.alpaca import account, market_data
from trading_agent_framework.brokers.alpaca.client import build_corporate_actions_client, build_stock_data_client, build_trading_client
from trading_agent_framework.config import find_project_root
from trading_agent_framework.config.env import AlpacaCredentials
from trading_agent_framework.fundamentals import sec
from trading_agent_framework.fundamentals.edgar_client import SecEdgarClient, default_client
from trading_agent_framework.utils.clock import MARKET_TZ
from trading_agent_framework.utils.errors import FundamentalsNotFoundError, UniverseHistoryError
from trading_agent_strategies.common import batch_us_stock_universe as batch
from trading_agent_strategies.common.all_stocks.bars import ensure_bars, read_bars, split_lives
from trading_agent_strategies.common.all_stocks.listings import Candidate, Listing, merge_candidates
from trading_agent_strategies.common.universe_history import UniverseHistory, _month_keys, monthly_lists

logger = logging.getLogger(__name__)

HISTORY_FILE = "us_stock_universe_all_history.json"
LIVE_FILE = "us_stock_universe_all.json"
LOOKBACK = 63  # sessions a stock needs before a month to be listed
WARMUP_DAYS = 400  # a 52-week high exists on the first day of the window
SAME_BARS = 20  # two series ending with this many identical closes and volumes are one company
FIRST_ALPACA_DAY = date(2016, 1, 4)


@dataclass(frozen=True)
class AllStocks:
    """A built universe.

    Attributes:
        history: The list of every month, as plain tickers.
        listings: Which company used each ticker, and when.
        cache_dir: Directory of the price files.
        counts: Number of `live` and `dead` listings, of candidates left out (`dead_without_bars`, and `still_trading`: not dead
            after all) and of `filers_without_ticker`.
    """

    history: UniverseHistory
    listings: list[Listing]
    cache_dir: Path
    counts: dict[str, int]


def all_stocks_parameters(built: AllStocks) -> dict[str, Any]:
    """What a backtest on this universe records in `parameters["universe"]`, so that `settings.json` shows it."""
    return {"mode": "all_stocks_point_in_time", "history_built": built.history.built.isoformat(), **built.counts}


def save_live_list(symbols: Sequence[str], output_dir: Path, day: date) -> Path:
    """Save today's stocks, without any limit, as the list paper and live use."""
    output_dir.mkdir(parents=True, exist_ok=True)
    path = output_dir / LIVE_FILE
    path.write_text(json.dumps({"date": day.isoformat(), "symbols": sorted(symbols)}, indent=2))
    return path


def ensure_all_stocks(
    start: date,
    end: date,
    *,
    output_dir: Path | None = None,
    cache_dir: Path | None = None,
    today: Callable[[], date] = date.today,
    pool: Callable[[], batch.HistoryPool] | None = None,
    edgar: SecEdgarClient | None = None,
    bars_client: market_data.AlpacaStockDataClient | None = None,
    actions_client: market_data.AlpacaCorporateActionsClient | None = None,
    calendar_client: Any = None,
) -> AllStocks:
    """The universe covering every month from `start`'s to `end`'s, built when a month is missing.

    Args:
        start: Day of the first month.
        end: Day of the last month.
        output_dir: Directory of the monthly lists; `data/universe` when omitted.
        cache_dir: Directory of the prices and listings; `cache/universe_all_stocks` when omitted.
        today: Supplies the build date.
        pool: Supplies today's stocks; `build_history_pool` when omitted.
        edgar: SEC client; built from `SEC_EDGAR_USER_AGENT` when omitted.
        bars_client: Alpaca market-data client; this one and the next two are built from `ALPACA_DATA_*` when omitted.
        actions_client: Alpaca corporate-actions client.
        calendar_client: Alpaca trading client, for the calendar.

    Raises:
        UniverseHistoryError: If a source fails, or too many of today's stocks have no bars. Nothing is saved then.
    """
    path = (output_dir or batch.default_output_dir()) / HISTORY_FILE
    cache_dir = cache_dir or find_project_root() / "cache" / "universe_all_stocks"
    with batch._build_lock(cache_dir):
        saved = UniverseHistory.load(path)
        if saved is not None and saved.covers(start, end):
            return _load(saved, cache_dir)
        months = sorted({*(saved.months if saved is not None else ()), *_month_keys(start, end)})
        first, last = date.fromisoformat(f"{months[0]}-01"), date.fromisoformat(f"{months[-1]}-01")
        if first - timedelta(days=WARMUP_DAYS) < FIRST_ALPACA_DAY:
            raise UniverseHistoryError(f"{months[0]} needs prices from {WARMUP_DAYS} days before, and Alpaca has none before {FIRST_ALPACA_DAY}")
        try:
            return _build(
                first=first,
                last=last,
                path=path,
                cache_dir=cache_dir,
                now=today(),
                pool=pool,
                edgar=edgar or default_client(find_project_root()),
                bars_client=bars_client or cast(market_data.AlpacaStockDataClient, build_stock_data_client(AlpacaCredentials.for_data())),
                actions_client=actions_client or cast(market_data.AlpacaCorporateActionsClient, build_corporate_actions_client(AlpacaCredentials.for_data())),
                calendar_client=calendar_client or build_trading_client(AlpacaCredentials.for_data()),
            )
        except UniverseHistoryError:
            raise
        except Exception as exc:
            raise UniverseHistoryError(f"the all-stocks universe failed: {exc}") from exc


def _build(
    *,
    first: date,
    last: date,
    path: Path,
    cache_dir: Path,
    now: date,
    pool: Callable[[], batch.HistoryPool] | None,
    edgar: SecEdgarClient,
    bars_client: market_data.AlpacaStockDataClient,
    actions_client: market_data.AlpacaCorporateActionsClient,
    calendar_client: Any,
) -> AllStocks:
    """Compute and save every month from `first`'s to `last`'s."""
    bars_start, bars_end = first - timedelta(days=WARMUP_DAYS), now - timedelta(days=1)  # today's bar is not final
    pool_date, live = batch._resolve_pool(cache_dir, now.replace(day=1), now, pool)
    filers, without_ticker = _filers(edgar, first - timedelta(days=365), last, now)
    ended = market_data.parse_ended(actions_client.get_corporate_actions(market_data.build_ended_request(bars_start, bars_end)))
    candidates = merge_candidates(live.symbols, edgar.tickers_by_cik(), filers, ended)
    batch.console.print(f"  {len(live.symbols)} stocks of today and {len(candidates) - len(live.symbols)} companies that may have disappeared")

    sessions = account.parse_calendar(calendar_client.get_calendar(filters=account.build_calendar_request(bars_start, bars_end)), MARKET_TZ)
    days = [session.open.date() for session in sessions]
    without_bars = set(ensure_bars(candidates, bars_start, bars_end, cache_dir=cache_dir, client=bars_client, sessions=sessions))
    live_keys = {candidate.key for candidate in candidates if candidate.asof is None}
    live_without = sorted(without_bars & live_keys)
    dead_without = sorted(without_bars - live_keys)
    if len(live_without) > batch.MAX_ABSENT_FRACTION * len(live.symbols):
        raise UniverseHistoryError(f"Alpaca has no bars for {len(live_without)} of {len(live.symbols)} stocks of today (e.g. {', '.join(live_without[:20])})")
    if without_bars:
        logger.warning("Alpaca has no bars for %d stocks of today: %s; and %d dead companies: %s", len(live_without), live_without, len(dead_without), dead_without)

    listings, frames, still_trading = _listings([candidate for candidate in candidates if candidate.key not in without_bars], filers, cache_dir, days)
    logger.info("Left out %d candidates that still trade: %s", len(still_trading), still_trading)
    ticker_of = {listing.key: listing.ticker for listing in listings}
    by_key = monthly_lists(frames, days, _month_keys(first, last), min_price=0.0, min_dollar_volume=0.0, top_n=len(frames), lookback=LOOKBACK)
    history = UniverseHistory(
        built=now,
        pool_date=pool_date,
        top_n=0,  # no limit
        min_price=0.0,
        min_dollar_volume=0.0,
        lookback=LOOKBACK,
        months={month: tuple(ticker_of[key] for key in keys) for month, keys in by_key.items()},
        pool_size=len(live.symbols),
        unanswered=tuple(live.unanswered),
        bars_absent=tuple(live_without),
    )
    dead = sum(listing.key not in live_keys for listing in listings)
    counts = {"live": len(listings) - dead, "dead": dead, "dead_without_bars": len(dead_without), "still_trading": len(still_trading), "filers_without_ticker": without_ticker}
    content = {"counts": counts, "dead_without_bars": dead_without, "still_trading": still_trading, "listings": [asdict(listing) for listing in listings]}
    temporary = cache_dir / "listings.json.tmp"
    temporary.write_text(json.dumps(content, default=str))
    temporary.replace(cache_dir / "listings.json")
    history.save(path)  # last: its presence says that the rest is complete
    return AllStocks(history, listings, cache_dir, counts)


def _load(history: UniverseHistory, cache_dir: Path) -> AllStocks:
    """The universe saved by an earlier build."""
    try:
        content = json.loads((cache_dir / "listings.json").read_text())
        listings = [Listing(**{**row, "first_session": date.fromisoformat(row["first_session"]), "last_session": date.fromisoformat(row["last_session"])}) for row in content["listings"]]
    except (OSError, ValueError, KeyError, TypeError) as exc:
        raise UniverseHistoryError(f"the listings in {cache_dir} are missing or unreadable, delete {HISTORY_FILE} to build again: {exc}") from exc
    return AllStocks(history, listings, cache_dir, content["counts"])


def _filers(edgar: SecEdgarClient, first: date, last: date, now: date) -> tuple[list[sec.Filer], int]:
    """The filings of every finished quarter from `first`'s to `last`'s, and the largest number of filers without a ticker in one.

    The newest quarter may not be published yet; any other one missing is an error.
    """
    quarters = [quarter for quarter in pd.period_range(first, last, freq="Q") if quarter.end_time.date() < now]
    filers: list[sec.Filer] = []
    without_ticker = 0
    for quarter in quarters:
        try:
            found, unreadable = sec.parse_filers(edgar.get_filers_table(quarter.year, quarter.quarter))
        except FundamentalsNotFoundError as exc:
            if quarter != quarters[-1]:
                raise UniverseHistoryError(f"the SEC has no filer table for {quarter.year} Q{quarter.quarter}") from exc
            logger.warning("The SEC has not published its filer table for %d Q%d yet: companies that stopped filing before are still found", quarter.year, quarter.quarter)
            continue
        filers += found
        without_ticker = max(without_ticker, unreadable)
        batch.console.print(f"  SEC {quarter.year} Q{quarter.quarter}: {len(found)} filings with a ticker, {unreadable} companies without")
    return filers, without_ticker


def _listings(candidates: Sequence[Candidate], filers: Sequence[sec.Filer], cache_dir: Path, days: Sequence[date]) -> tuple[list[Listing], dict[str, pd.DataFrame], list[str]]:
    """The listings of the candidates with bars, one owner per ticker at a time, and the prices each is ranked on.

    Also returns the candidates left out because they still trade: funds, and stocks of today under another ticker.
    """
    still_trading_from = days[-HALT_SESSIONS - 1]  # a last bar on or after this day is at most a halt
    filed: dict[str, list[sec.Filer]] = {}
    for filer in filers:
        filed.setdefault(filer.ticker, []).append(filer)

    found: list[tuple[Listing, pd.DataFrame]] = []
    still_trading: list[str] = []
    for candidate in candidates:
        lives = split_lives(read_bars(cache_dir, candidate.key).loc[:, ["close", "traded_close", "traded_volume"]], days)
        own = len(lives) - 1
        if candidate.asof is not None:
            own = max(sum(life.index[0].date() <= candidate.asof for life in lives) - 1, 0)
        for number, life in enumerate(lives):
            first, last = life.index[0].date(), life.index[-1].date()
            if number == own:
                if candidate.asof is not None and last >= still_trading_from:
                    still_trading.append(candidate.key)
                    continue
                found.append((Listing(candidate.key, candidate.key, candidate.ticker, candidate.cik, candidate.name, first, last), life))
            elif last < still_trading_from:
                companies = {filer.cik: filer.name for filer in filed.get(candidate.ticker, []) if first <= filer.filed <= last}
                cik, name = next(iter(companies.items())) if len(companies) == 1 else (None, candidate.ticker)
                found.append((Listing(f"{candidate.ticker}@{last}", candidate.key, candidate.ticker, cik, name, first, last), life))

    # The same life can be found several times, with the same bars: in the files of two owners of a ticker, or under two
    # tickers of one company. A stock of today is kept first, then the ticker seen nearest to the last session.
    asof = {candidate.key: candidate.asof for candidate in candidates}

    def preference(item: tuple[Listing, pd.DataFrame]) -> tuple[bool, bool, int]:
        listing = item[0]
        used = asof.get(listing.key) or listing.last_session
        return listing.key != listing.ticker, listing.key != listing.file, abs((used - listing.last_session).days)

    kept: dict[tuple[object, ...], tuple[Listing, pd.DataFrame]] = {}
    for listing, life in sorted(found, key=preference):
        last_bars: tuple[object, ...] = (life.index[-1].timestamp(), *life[["traded_close", "traded_volume"]].tail(SAME_BARS).to_numpy().ravel())
        if listing.key == listing.ticker and last_bars in kept:
            last_bars = (listing.key, *last_bars)  # two stocks of today are never one
        if last_bars not in kept:
            kept[last_bars] = listing, life
        elif kept[last_bars][0].cik is None:
            kept[last_bars] = replace(kept[last_bars][0], cik=listing.cik, name=listing.name), kept[last_bars][1]
    by_ticker: dict[str, list[tuple[Listing, pd.DataFrame]]] = {}
    for listing, life in kept.values():
        by_ticker.setdefault(listing.ticker, []).append((listing, life))

    listings: list[Listing] = []
    frames: dict[str, pd.DataFrame] = {}
    for owners in by_ticker.values():
        taken_until: pd.Timestamp | None = None
        for listing, life in sorted(owners, key=lambda owner: owner[1].index[-1]):
            # Alpaca also serves the years a company traded under an older ticker, when another one owned this ticker.
            frame = life if taken_until is None else life.loc[life.index > taken_until]
            if frame.empty or listing.key in frames:
                continue
            frames[listing.key] = frame
            taken_until = frame.index[-1]
            listings.append(replace(listing, first_session=frame.index[0].date()))
    return sorted(listings, key=lambda listing: listing.key), frames, sorted(still_trading)
