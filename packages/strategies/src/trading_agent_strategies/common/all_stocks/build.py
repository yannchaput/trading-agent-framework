"""Build the all-stocks universe: one list per month without any limit, with the companies that disappeared since.

The pool is today's stocks plus the dead companies found in the SEC's filing tables and Alpaca's corporate actions. Every
source must answer, or nothing is saved.
"""

from __future__ import annotations

import json
import logging
from collections.abc import Callable, Sequence
from dataclasses import asdict, dataclass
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
from trading_agent_strategies.common.all_stocks.bars import ensure_bars, read_bars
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
        counts: Number of `live` and `dead` listings, of `dead_without_bars` (left out) and of `filers_without_ticker`.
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

    listings, frames = _listings([candidate for candidate in candidates if candidate.key not in without_bars], cache_dir, days)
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
    counts = {"live": len(listings) - dead, "dead": dead, "dead_without_bars": len(dead_without), "filers_without_ticker": without_ticker}
    content = {"counts": counts, "dead_without_bars": dead_without, "listings": [asdict(listing) for listing in listings]}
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


def _listings(candidates: Sequence[Candidate], cache_dir: Path, days: Sequence[date]) -> tuple[list[Listing], dict[str, pd.DataFrame]]:
    """The listings of the candidates with bars, one owner per ticker at a time, and the prices each is ranked on."""
    still_trading = days[-HALT_SESSIONS - 1]  # a last bar on or after this day is at most a halt
    frames: dict[str, pd.DataFrame] = {}
    by_ticker: dict[str, list[Candidate]] = {}
    # A company that changed its ticker can be found under both, with the same bars: a stock of today is kept first,
    # then the one whose company is known, then the latest.
    seen: set[tuple[float, ...]] = set()
    for candidate in sorted(candidates, key=lambda candidate: (candidate.asof is not None, candidate.cik is None, -(candidate.asof or date.max).toordinal())):
        frame = read_bars(cache_dir, candidate.key).loc[:, ["traded_close", "traded_volume"]]
        if candidate.asof is not None and frame.index[-1].date() >= still_trading:
            continue  # not dead: a fund, or a stock of today under another id
        last_bars = (frame.index[-1].timestamp(), *frame.tail(SAME_BARS).to_numpy().ravel())
        if candidate.asof is not None and last_bars in seen:
            continue
        seen.add(last_bars)
        frames[candidate.key] = frame
        by_ticker.setdefault(candidate.ticker, []).append(candidate)

    listings: list[Listing] = []
    for owners in by_ticker.values():
        taken_until: pd.Timestamp | None = None
        for candidate in sorted(owners, key=lambda owner: frames[owner.key].index[-1]):
            # Alpaca also serves the years a company traded under an older ticker, when another one owned this ticker.
            frame = frames[candidate.key]
            if taken_until is not None:
                frame = frame.loc[frame.index > taken_until]
            if frame.empty:
                del frames[candidate.key]
                continue
            frames[candidate.key] = frame
            taken_until = frame.index[-1]
            listings.append(Listing(candidate.key, candidate.ticker, candidate.cik, candidate.name, frame.index[0].date(), frame.index[-1].date()))
    return sorted(listings, key=lambda listing: listing.key), frames
