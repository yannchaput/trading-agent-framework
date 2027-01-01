"""Build a point-in-time universe: one list per month, with the companies that disappeared since.

There are two, which differ only by their `UniverseSpec`: `ALL_STOCKS` has no limit, `TOP_STOCKS` keeps the most traded.

The pool is today's stocks plus the dead companies found in the SEC's filing tables and Alpaca's corporate actions. Every
source must answer, or nothing is saved.
"""

from __future__ import annotations

import json
import logging
from collections.abc import Callable, Iterator, Mapping, Sequence
from dataclasses import asdict, dataclass, replace
from datetime import date, datetime, time, timedelta
from functools import cached_property
from pathlib import Path
from typing import Any, cast

import pandas as pd

from trading_agent_framework.backtesting.delistings import HALT_SESSIONS
from trading_agent_framework.backtesting.warmup import warmup_calendar_days
from trading_agent_framework.brokers.alpaca import account, market_data
from trading_agent_framework.brokers.alpaca.client import build_corporate_actions_client, build_stock_data_client, build_trading_client
from trading_agent_framework.config import find_project_root
from trading_agent_framework.config.env import AlpacaCredentials
from trading_agent_framework.fundamentals import sec
from trading_agent_framework.fundamentals.edgar_client import SecEdgarClient, default_client
from trading_agent_framework.utils.clock import MARKET_TZ
from trading_agent_framework.utils.errors import FundamentalsNotFoundError, UniverseHistoryError
from trading_agent_strategies.common import batch_us_stock_universe as batch
from trading_agent_strategies.common.all_stocks.bars import ensure_bars, read_bars, restore_older_bars, split_lives
from trading_agent_strategies.common.all_stocks.listings import Candidate, Listing, merge_candidates, owner_at
from trading_agent_strategies.common.universe_history import ALPACA_SOURCE, UniverseHistory, _month_keys, monthly_lists
from trading_agent_strategies.common.universe_params import BACKTEST_FUNDS, LOOKBACK, MIN_DOLLAR_VOLUME, MIN_PRICE, TOP_N

logger = logging.getLogger(__name__)

LIVE_FILE = "us_stock_universe_all.json"
WARMUP_DAYS = warmup_calendar_days(300)  # the sessions the strategies ask for before the first month
SAME_BARS = 20  # two series ending with this many identical closes and volumes are one company
FIRST_ALPACA_DAY = date(2016, 1, 4)
ALPACA_DELAY = timedelta(minutes=15)
FIRST_MONTH = date(2017, 3, 1)  # the 12-1 month return needs 274 sessions


@dataclass(frozen=True)
class UniverseSpec:
    """What tells one universe from the other.

    Attributes:
        mode: Its name in a backtest's `settings.json`.
        history_file: File of the monthly lists.
        cache_name: Directory of its prices, under `cache/`.
        top_n: Most stocks a month can list; 0 for no limit.
        min_price: Lowest traded price of a listed stock.
        min_dollar_volume: Lowest average of dollars traded a day.
        funds: Funds cached with the stocks and never listed, so that a backtest finds them there.
    """

    mode: str
    history_file: str
    cache_name: str
    top_n: int = 0
    min_price: float = 0.0
    min_dollar_volume: float = 0.0
    funds: tuple[str, ...] = ()


ALL_STOCKS = UniverseSpec("all_stocks_point_in_time", "us_stock_universe_all_history.json", "universe_all_stocks")
TOP_STOCKS = UniverseSpec("point_in_time", "us_stock_universe_history.json", "universe_history", TOP_N, float(MIN_PRICE), float(MIN_DOLLAR_VOLUME), BACKTEST_FUNDS)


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

    @cached_property
    def by_ticker(self) -> dict[str, list[Listing]]:
        """The listings of each ticker."""
        found: dict[str, list[Listing]] = {}
        for listing in self.listings:
            found.setdefault(listing.ticker, []).append(listing)
        return found

    def owner(self, ticker: str, day: date) -> Listing | None:
        """The company that has the ticker on that day; None when unknown."""
        return owner_at(self.by_ticker.get(ticker, []), day)


def all_stocks_parameters(built: AllStocks) -> dict[str, Any]:
    """What a backtest on this universe records in `parameters["universe"]`, so that `settings.json` shows it."""
    return {"mode": ALL_STOCKS.mode, "history_built": built.history.built.isoformat(), **built.counts}


def universe_parameters(built: AllStocks) -> dict[str, Any]:
    """What a backtest on the top stocks records in `parameters["universe"]`, so that `settings.json` shows it."""
    history = built.history
    return {
        "mode": TOP_STOCKS.mode,
        "history_built": history.built.isoformat(),
        "pool_date": history.pool_date.isoformat(),
        "top_n": history.top_n,
        "pool_size": history.pool_size,
        "unanswered_count": len(history.unanswered),
        "bars_absent_count": len(history.bars_absent),
        **built.counts,
    }


def save_live_list(symbols: Sequence[str], output_dir: Path, day: date) -> Path:
    """Save today's stocks, without any limit, as the list paper and live use."""
    output_dir.mkdir(parents=True, exist_ok=True)
    path = output_dir / LIVE_FILE
    path.write_text(json.dumps({"date": day.isoformat(), "symbols": sorted(symbols)}, indent=2))
    return path


def ensure_universe_history(start: date, end: date, *, output_dir: Path | None = None) -> AllStocks:
    """The top stocks of every month from `start`'s to `end`'s: `ensure_all_stocks` with the filters of `TOP_STOCKS`."""
    return ensure_all_stocks(start, end, spec=TOP_STOCKS, output_dir=output_dir)


def _market_today() -> date:
    """The date in New York, 15 minutes late: Alpaca refuses newer prices, and the build asks for every day before this one."""
    return (datetime.now(MARKET_TZ) - ALPACA_DELAY).date()


def ensure_all_stocks(
    start: date,
    end: date,
    *,
    spec: UniverseSpec = ALL_STOCKS,
    output_dir: Path | None = None,
    cache_dir: Path | None = None,
    today: Callable[[], date] = _market_today,
    pool: Callable[[], batch.HistoryPool] | None = None,
    edgar: SecEdgarClient | None = None,
    bars_client: market_data.AlpacaStockDataClient | None = None,
    actions_client: market_data.AlpacaCorporateActionsClient | None = None,
    calendar_client: Any = None,
) -> AllStocks:
    """The universe covering every month from `start`'s to `end`'s.

    It is built when a month is missing, when the saved one had other filters, or when its prices stop before `end`:
    a stock without bars for the last sessions of a window looks delisted.

    Args:
        start: Day of the first month.
        end: Day of the last month.
        spec: Which universe.
        output_dir: Directory of the monthly lists; `data/universe` when omitted.
        cache_dir: Directory of the prices and listings; the one of `spec` when omitted.
        today: Supplies the build date.
        pool: Supplies today's stocks; `build_history_pool` when omitted.
        edgar: SEC client; built from `SEC_EDGAR_USER_AGENT` when omitted.
        bars_client: Alpaca market-data client; this one and the next two are built from `ALPACA_DATA_*` when omitted.
        actions_client: Alpaca corporate-actions client.
        calendar_client: Alpaca trading client, for the calendar.

    Raises:
        UniverseHistoryError: If a source fails, or too many of today's stocks have no bars. Nothing is saved then.
    """
    path = (output_dir or batch.default_output_dir()) / spec.history_file
    cache_dir = cache_dir or find_project_root() / "cache" / spec.cache_name
    now = today()
    yesterday = timedelta(days=1)
    with batch._build_lock(cache_dir):
        saved = _load_usable(path, spec)
        if saved is not None and saved.covers(start, end) and saved.built - yesterday >= min(end, now - yesterday):
            return _load(saved, path, cache_dir)
        months = sorted({*(saved.months if saved is not None else ()), *_month_keys(start, end)})
        first, last = date.fromisoformat(f"{months[0]}-01"), date.fromisoformat(f"{months[-1]}-01")
        if first < FIRST_MONTH:
            raise UniverseHistoryError(f"the first month a backtest can use is {FIRST_MONTH:%Y-%m}, not {months[0]}: it needs a year of prices before, and Alpaca has none before {FIRST_ALPACA_DAY}")
        try:
            return _build(
                spec=spec,
                first=first,
                last=last,
                path=path,
                cache_dir=cache_dir,
                now=now,
                pool=pool,
                edgar=edgar or default_client(find_project_root()),
                bars_client=bars_client or cast(market_data.AlpacaStockDataClient, build_stock_data_client(AlpacaCredentials.for_data())),
                actions_client=actions_client or cast(market_data.AlpacaCorporateActionsClient, build_corporate_actions_client(AlpacaCredentials.for_data())),
                calendar_client=calendar_client or build_trading_client(AlpacaCredentials.for_data()),
            )
        except UniverseHistoryError:
            raise
        except Exception as exc:
            raise UniverseHistoryError(f"the universe build failed: {exc}") from exc


def _load_usable(path: Path, spec: UniverseSpec) -> UniverseHistory | None:
    """The saved history, unless there is none or it was built from Yahoo's prices or with other filters."""
    try:
        saved = UniverseHistory.load(path)
    except Exception as exc:
        raise UniverseHistoryError(f"the universe history at {path} is unreadable: {exc}") from exc
    wanted = (ALPACA_SOURCE, LOOKBACK, spec.top_n, spec.min_price, spec.min_dollar_volume)
    if saved is None or (saved.source, saved.lookback, saved.top_n, saved.min_price, saved.min_dollar_volume) != wanted:
        return None
    return saved


def _build(
    *,
    spec: UniverseSpec,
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
    bars_start, bars_end = max(first - timedelta(days=WARMUP_DAYS), FIRST_ALPACA_DAY), now - timedelta(days=1)  # today's bar is not final
    pool_date, live = batch._resolve_pool(cache_dir, now, pool)
    filers, without_ticker = _filers(edgar, first - timedelta(days=365), last, now)
    actions = actions_client.get_corporate_actions(market_data.build_ended_request(bars_start, bars_end))
    ended = market_data.parse_ended(actions)
    candidates = merge_candidates(live.symbols, edgar.tickers_by_cik(as_of=datetime.combine(now, time(), MARKET_TZ)), filers, ended)
    batch.console.print(f"  {len(live.symbols)} stocks of today and {len(candidates) - len(live.symbols)} companies that may have disappeared")
    candidates += [Candidate(ticker, None, ticker, None) for ticker in spec.funds]

    sessions = account.parse_calendar(calendar_client.get_calendar(filters=account.build_calendar_request(bars_start, max(bars_end, last + timedelta(days=30)))), MARKET_TZ)
    calendar = [session.open.date() for session in sessions]  # past `bars_end`: a month is ranked before its first session
    days = [day for day in calendar if day <= bars_end]
    without_bars = set(ensure_bars(candidates, bars_start, bars_end, cache_dir=cache_dir, client=bars_client, sessions=sessions))
    if fundless := sorted(without_bars & set(spec.funds)):
        raise UniverseHistoryError(f"Alpaca has no bars for {', '.join(fundless)}")
    listed = {candidate.key for candidate in candidates if candidate.asof is None} - without_bars
    restore_older_bars(sorted(listed), bars_start, bars_end, cache_dir=cache_dir, client=bars_client, sessions=sessions)
    live_keys = set(live.symbols)
    live_without = sorted(without_bars & live_keys)
    dead_without = sorted(without_bars - live_keys)
    if len(live_without) > batch.MAX_ABSENT_FRACTION * len(live.symbols):
        raise UniverseHistoryError(f"Alpaca has no bars for {len(live_without)} of {len(live.symbols)} stocks of today (e.g. {', '.join(live_without[:20])})")
    if without_bars:
        logger.warning("Alpaca has no bars for %d stocks of today: %s; and %d dead companies: %s", len(live_without), live_without, len(dead_without), dead_without)

    listings, frames, still_trading = _listings([candidate for candidate in candidates if candidate.key not in without_bars], filers, cache_dir, days)
    logger.info("Left out %d candidates that still trade: %s", len(still_trading), still_trading)
    ticker_of = {listing.key: listing.ticker for listing in listings}
    stocks = {key: frame for key, frame in frames.items() if key not in spec.funds}
    by_key = monthly_lists(
        stocks,
        calendar,
        _month_keys(first, last),
        min_price=spec.min_price,
        min_dollar_volume=spec.min_dollar_volume,
        top_n=spec.top_n or len(stocks),
        lookback=LOOKBACK,
    )
    if empty := [month for month, keys in by_key.items() if not keys]:
        raise UniverseHistoryError(f"no stock passes the filters in {', '.join(empty)}")
    history = UniverseHistory(
        built=now,
        pool_date=pool_date,
        top_n=spec.top_n,
        min_price=spec.min_price,
        min_dollar_volume=spec.min_dollar_volume,
        lookback=LOOKBACK,
        months={month: tuple(ticker_of[key] for key in keys) for month, keys in by_key.items()},
        pool_size=len(live.symbols),
        unanswered=tuple(live.unanswered),
        bars_absent=tuple(live_without),
    )
    dead = sum(key not in live_keys for key in stocks)
    counts = {"live": len(stocks) - dead, "dead": dead, "dead_without_bars": len(dead_without), "still_trading": len(still_trading), "filers_without_ticker": without_ticker}
    content = {"counts": counts, "dead_without_bars": dead_without, "still_trading": still_trading, "listings": [asdict(listing) for listing in listings]}
    temporary = cache_dir / "listings.json.tmp"
    temporary.write_text(json.dumps(content, default=str))
    temporary.replace(cache_dir / "listings.json")
    history.save(path)  # last: its presence says that the rest is complete
    return AllStocks(history, listings, cache_dir, counts)


def _load(history: UniverseHistory, path: Path, cache_dir: Path) -> AllStocks:
    """The universe saved by an earlier build."""
    try:
        content = json.loads((cache_dir / "listings.json").read_text())
        listings = [Listing(**{**row, "first_session": date.fromisoformat(row["first_session"]), "last_session": date.fromisoformat(row["last_session"])}) for row in content["listings"]]
    except (OSError, ValueError, KeyError, TypeError) as exc:
        raise UniverseHistoryError(f"the listings in {cache_dir} are missing or unreadable, delete {path} to build again: {exc}") from exc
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
            found, unreadable = sec.parse_filers(edgar.get_filers_table(quarter.year, quarter.quarter), foreign=True)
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
        return listing.gone, listing.key != listing.file, abs((used - listing.last_session).days)

    kept: dict[tuple[object, ...], tuple[Listing, pd.DataFrame]] = {}
    for listing, life in sorted(found, key=preference):
        last_bars: tuple[object, ...] = (life.index[-1].timestamp(), *life[["traded_close", "traded_volume"]].tail(SAME_BARS).to_numpy().ravel())
        if not listing.gone and last_bars in kept:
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
    uncut: dict[str, pd.DataFrame] = {}
    for owners in by_ticker.values():
        taken_until: pd.Timestamp | None = None
        for listing, life in sorted(owners, key=lambda owner: owner[1].index[-1]):
            # Alpaca also serves the years a company traded under an older ticker, when another one owned this ticker.
            frame = life if taken_until is None else life.loc[life.index > taken_until]
            if frame.empty or listing.key in frames:
                continue
            frames[listing.key], uncut[listing.key] = frame, life
            taken_until = frame.index[-1]
            listings.append(replace(listing, first_session=frame.index[0].date()))
    renamed = _cut_at_takeovers(listings, frames, uncut, _renamed(listings, frames), asof, {filer.cik: filer.name for filer in filers})
    listings = _without_old_tickers(listings, frames, renamed)
    return sorted(listings, key=lambda listing: listing.key), {listing.key: frames[listing.key] for listing in listings}, sorted(still_trading)


def _renamed(listings: Sequence[Listing], frames: Mapping[str, pd.DataFrame]) -> dict[str, list[Listing]]:
    """Key of each listing whose last bars are inside other listings that went on, and those listings: the stock changed ticker."""
    ended: dict[tuple[int, float, float], list[Listing]] = {}  # last bar -> the listings that end with it
    bars = {key: frame.loc[:, ["traded_close", "traded_volume"]] for key, frame in frames.items()}
    for listing in listings:
        ended.setdefault(next(_rows(bars[listing.key].tail(1))), []).append(listing)
    renamed: dict[str, list[Listing]] = {}
    for listing in listings:
        for row in ended.keys() & set(_rows(bars[listing.key])):
            for old in ended[row]:
                if listing.last_session > old.last_session and bars[old.key].tail(SAME_BARS).equals(bars[listing.key].loc[: bars[old.key].index[-1]].tail(SAME_BARS)):
                    renamed.setdefault(old.key, []).append(listing)
    return renamed


def _cut_at_takeovers(
    listings: list[Listing],
    frames: dict[str, pd.DataFrame],
    uncut: Mapping[str, pd.DataFrame],
    renamed: dict[str, list[Listing]],
    asof: Mapping[str, date | None],
    names: Mapping[str, str],
) -> dict[str, list[Listing]]:
    """Cut the old tickers that two companies had one after the other without a gap, and return `renamed` for what is left.

    `GOLD` was Randgold's until 2018, then Barrick's, now `B`: until the takeover its prices are not those of `B`.

    Args:
        listings: Every listing; the one of the second company is added.
        frames: Prices per listing, cut accordingly.
        uncut: Prices per listing, with the years another company owned its ticker.
        renamed: From `_renamed`.
        asof: Day each candidate is known to have used its ticker.
        names: Company name per SEC id.
    """
    result = dict(renamed)
    for number, old in enumerate(list(listings)):
        if old.key not in renamed:
            continue
        new = max(renamed[old.key], key=lambda listing: listing.last_session)
        ours, theirs = uncut[old.key]["traded_close"].align(uncut[new.key]["traded_close"], join="inner")
        others = ours.loc[ours != theirs].index
        known = asof.get(old.key)
        if others.empty or known is None or known > others[-1].date() or new.cik in (None, old.cik):
            continue
        frame = frames[old.key]
        before, after = frame.loc[: others[-1]], frame.loc[frame.index > others[-1]]
        if before.empty:
            continue
        second = Listing(f"{old.ticker}@{old.last_session}", old.file, old.ticker, new.cik, names.get(new.cik, old.ticker), after.index[0].date(), old.last_session)
        listings[number] = replace(old, last_session=before.index[-1].date())
        listings.append(second)
        frames[old.key], frames[second.key] = before, after
        result[second.key] = result.pop(old.key)
    return result


def _without_old_tickers(listings: Sequence[Listing], frames: dict[str, pd.DataFrame], renamed: Mapping[str, list[Listing]]) -> list[Listing]:
    """The listings with one per company at a time: Alpaca serves a company's whole life under its new ticker, and its life until then under the old one.

    The new ticker is kept. When its bars start later, because another company had it before (`HZN`), the old one is kept
    too and the new one starts after it; `frames` is cut accordingly.
    """
    kept = {listing.key: listing for listing in listings}
    for old in sorted(listings, key=lambda listing: listing.last_session, reverse=True):  # the last name and SEC id first
        if old.key not in renamed:
            continue
        new = kept[max(renamed[old.key], key=lambda listing: listing.last_session).key]
        if new.cik is None:
            new = replace(new, cik=old.cik, name=old.name)
        if any(listing.first_session <= old.first_session for listing in renamed[old.key]):
            del kept[old.key]
        elif new.first_session <= old.last_session:
            frame = frames[new.key]
            frames[new.key] = frame.loc[frame.index > frames[old.key].index[-1]]
            new = replace(new, first_session=frames[new.key].index[0].date())
        kept[new.key] = new
    return list(kept.values())


def _rows(bars: pd.DataFrame) -> Iterator[tuple[int, float, float]]:
    """Each bar as (time, traded close, traded volume)."""
    return zip(cast("pd.DatetimeIndex", bars.index).asi8.tolist(), bars["traded_close"].tolist(), bars["traded_volume"].tolist(), strict=True)
