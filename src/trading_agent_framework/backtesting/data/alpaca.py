"""`BacktestDataSource` backed by Alpaca bars, reusing the existing pure `brokers/alpaca/market_data.py` translation and `brokers/alpaca/account.py`'s calendar parsing.

Exact sessions (early closes included) -- the choice when exact
sessions matter more than Yahoo's decades of free history (design spec, section 4.2).

The feed is SIP by default (every exchange): IEX alone is ~2-3% of volume, so a thin
stock has no bar in many minutes and a simulated stop fills late or never. Live and
paper read SIP daily bars too, but IEX minute bars (SIP data under 15 minutes old needs
a paid plan), so a minute backtest's signals are cleaner than the ones live trading
sees; pass `feed="iex"` for parity.

Bars are re-indexed from Alpaca's bar-START convention to this subsystem's
bar-CLOSE convention (see `data/base.py`): a daily bar's index becomes its
session's actual close (handling early closes correctly); a minute bar's index
becomes `timestamp + 1 minute` (Alpaca minute bars are exactly 1-minute windows
starting at `timestamp`).

Mirrors `YahooBacktestData`'s shape on purpose (same `(start, end)`-first
constructor, same lazy-default-client/batched-`load`/locked-fetch pattern) so the
two sources are interchangeable wherever `Strategy.run_backtesting`'s `data_source`
parameter accepts a bare class.
"""

from __future__ import annotations

import threading
from collections.abc import Sequence
from datetime import UTC, datetime, time, timedelta
from typing import TYPE_CHECKING, Protocol, cast

from trading_agent_framework.backtesting.data.base import FULL_HISTORY, BacktestDataSource
from trading_agent_framework.brokers.alpaca import account, market_data
from trading_agent_framework.config.env import AlpacaCredentials
from trading_agent_framework.entities.asset import Asset
from trading_agent_framework.entities.bars import Bars
from trading_agent_framework.utils.clock import MarketSession
from trading_agent_framework.utils.errors import BacktestDataError

if TYPE_CHECKING:
    import pandas as pd
    from alpaca.trading.requests import GetCalendarRequest


class AlpacaTradingCalendarClient(Protocol):
    """The one trading-client method this module needs -- narrower than the full `orders.AlpacaTradingClient` Protocol since this module never submits orders."""

    def get_calendar(self, filters: GetCalendarRequest) -> list[object]:
        """Fetch the market calendar.

        Args:
            filters: Calendar request holding the date range.

        Returns:
            One calendar entry per trading day in the range.
        """
        ...


class AlpacaBacktestData(BacktestDataSource):
    """Exact Alpaca calendar sessions; SIP (or IEX) daily/minute bars, fetched lazily per asset.

    Bars cover the fixed `[start, end]` window given at construction (`bars()`'s own lazy-fetch path, which carries no
    window of its own, uses that fixed window; `load()` always honors its own caller-supplied `start`/`end`). The calendar
    cache backing `sessions()` is NOT fixed to that window, though: it grows on demand to cover the union of every range
    it's ever been queried with (see `sessions()`).
    """

    def __init__(
        self,
        start: datetime,
        end: datetime,
        *,
        feed: str = "sip",
        client: market_data.AlpacaStockDataClient | None = None,
        trading_client: AlpacaTradingCalendarClient | None = None,
    ) -> None:
        """Create a source over a fixed window.

        Args:
            start: First day of the window.
            end: Last day of the window.
            feed: Alpaca market-data feed, `iex` or `sip`.
            client: Stock data client; built from the environment's credentials when omitted (injected in tests).
            trading_client: Trading client used for the calendar; built from the environment when omitted.

        Raises:
            ValueError: If `feed` is neither `iex` nor `sip`.
        """
        if feed not in ("iex", "sip"):
            raise ValueError(f"unknown feed {feed!r}: expected 'iex' or 'sip'")
        self._feed = feed
        # Per instance: a run's settings.json records which feed it was tested on.
        self.name = f"alpaca_{feed}"
        self._start = start
        self._end = end
        self._client = client  # injected in tests; built from env credentials otherwise
        self._trading_client = trading_client  # ditto
        # Keyed by (asset, timestep), NOT asset alone: `runner._run` always loads the
        # benchmark asset at the strategy's own timestep first (e.g. "minute"), then
        # separately asks `bars()` for it at "day" (hardcoded there so annualization
        # stays correct). An asset-only key let that second call find the "minute"
        # frame already cached and silently hand it back relabeled as "day" data,
        # instead of fetching real daily bars -- corrupting every benchmark-relative
        # metric without any single value looking obviously wrong (Bug report:
        # 2026-09-23 news_binary backtest, metrics.json's benchmark stats disagreeing
        # with equity.parquet's own benchmark_close/benchmark_return columns).
        self._frames: dict[tuple[Asset, str], pd.DataFrame] = {}
        self._sessions_cache: list[MarketSession] | None = None
        # The [start, end] the cached calendar actually covers -- starts as the
        # constructor's own window and grows (never shrinks) to the union of every
        # range `sessions()` has ever been asked about. See `sessions()`'s docstring
        # for why this must track queried ranges rather than staying fixed.
        self._calendar_start = start
        self._calendar_end = end
        # Serializes calls into the Alpaca clients -- mirrors `YahooBacktestData
        # ._download_lock`: `CrossMomentumStrategy` fans out data fetches across a
        # `ThreadPoolExecutor`, so an asset requested outside a `load()`-preloaded
        # batch (e.g. a position held from a prior run) still goes through `bars()`'s
        # lazy fetch, possibly from several worker threads at once, and firing several
        # Alpaca requests concurrently races the shared client's session state.
        self._client_lock = threading.Lock()

    def load(self, assets: Sequence[Asset], start: datetime, end: datetime, timestep: str) -> None:
        """Batch-fetch `assets` in one Alpaca request instead of one per ticker.

        Mirrors `YahooBacktestData.load()`: a strategy filtering a large universe (e.g. cross_momentum, hundreds of tickers)
        calling this once up front gets a single `get_stock_bars` call rather than falling back to `bars()`'s lazy per-asset
        fetch for each one. Already-cached assets are skipped, same as `YahooBacktestData.load()`.
        """
        missing = [asset for asset in assets if (asset, timestep) not in self._frames]
        if not missing:
            return
        self._fetch_many(missing, timestep, start, end)

    def bars(self, asset: Asset, cutoff: datetime, length: int, timestep: str) -> Bars | None:
        """Return the bars visible at a cutoff, fetching them lazily.

        Args:
            asset: Instrument to read.
            cutoff: Latest bar close the caller may see; later bars are never returned.
            length: Maximum number of bars, counted back from the cutoff.
            timestep: Bar size (`day` or `minute`).

        Returns:
            The visible bars, or None when there are none at or before the cutoff.
        """
        df = self._frames.get((asset, timestep))
        if df is None:
            df = self._fetch(asset, timestep, self._start, self._end)
        if df is None or df.empty:
            return None
        visible = cast("pd.DataFrame", df[df.index <= cutoff])
        if visible.empty:
            return None
        return Bars(asset=asset, timestep=timestep, df=visible.tail(length))

    def sessions(self, start: datetime, end: datetime) -> list[MarketSession]:
        """Sessions in `[start, end]`, fetched from Alpaca's calendar and cached.

        Membership is by CALENDAR DATE, not exact clock time -- `first_date <=
        session_date <= last_date`, mirroring `YahooBacktestData.sessions()` exactly
        (same design-spec date granularity for `start`/`end`). This module used to
        compare exact datetimes (`s.open >= start and s.close <= end`), which made it
        incompatible with the normal, framework-wide way callers spell a backtest's
        last day: `Strategy.backtesting_end`/`BACKTESTING_PARAMS` are conventionally a
        bare midnight `datetime` (e.g. `datetime(2026, 4, 24, tzinfo=MARKET_TZ)`),
        meaning "through the end of April 24th" the same way `YahooBacktestData`
        already reads it -- not "stop at the stroke of midnight, before that day's
        session even opens". Under the old exact-time filter, that midnight `end`
        excluded April 24th's own session while the bars fetch (a separate, date-only
        Alpaca request) still returned its daily bar, so `reindex_to_bar_close` raised
        `BacktestDataError` -- not a fetch failure, an outside-market-hours
        `backtesting_end` alone reliably broke the run before a single log line was
        written (Bug report: 2026-09-17 cross_momentum backtest, empty log file).

        The cache is keyed by the UNION of every range ever asked for, not the fixed
        constructor window (Critical review finding, Task 6): `_fetch_many` calls this
        with whatever `start`/`end` its own caller used, which for `load()` can be
        wider than the constructor's `self._start`/`self._end` (e.g. `runner._run`'s
        warmup-widened eager benchmark load). A cache request fixed at the constructor
        window would silently omit any date `load()` widened past it, so
        `reindex_to_bar_close` would raise `BacktestDataError` for those bars('no
        trading session found') even though the requested warm-up range is completely
        valid -- not a cosmetic gap: it made `AlpacaBacktestData` incompatible with the
        exact widened-eager-load mechanism `warmup_trading_days` relies on. Re-fetches
        only when the requested range isn't already covered, so the common case (every
        query within `[self._start, self._end]`) still costs exactly one calendar call.
        """
        if self._sessions_cache is None or start < self._calendar_start or end > self._calendar_end:
            fetch_start = min(start, self._calendar_start)
            fetch_end = max(end, self._calendar_end)
            request = account.build_calendar_request(fetch_start.date(), fetch_end.date())
            try:
                days = self._real_trading_client().get_calendar(filters=request)
            except Exception as exc:
                raise BacktestDataError(f"failed to fetch the Alpaca calendar: {exc}") from exc
            # Assign the cache BEFORE widening the bounds it's keyed by, and preserve
            # this order: `CrossMomentumStrategy` fans out `get_historical_prices`
            # across a `ThreadPoolExecutor`, so `sessions()` can race here. A reader
            # that sees the new `_sessions_cache` but still the OLD `_calendar_start`/
            # `_calendar_end` only over-fetches (re-runs this branch for a range the
            # cache already covers) -- safe. The reverse order would let a racing
            # reader see bounds that claim coverage the cache doesn't actually contain
            # yet, and skip a fetch it needed -- an under-covering read, which is the
            # failure mode this whole module exists to prevent.
            self._sessions_cache = account.parse_calendar(days, market_data.MARKET_TZ)
            self._calendar_start, self._calendar_end = fetch_start, fetch_end
        first_date = start.astimezone(market_data.MARKET_TZ).date()
        last_date = end.astimezone(market_data.MARKET_TZ).date()
        return [s for s in self._sessions_cache if first_date <= s.open.astimezone(market_data.MARKET_TZ).date() <= last_date]

    def _fetch(self, asset: Asset, timestep: str, start: datetime, end: datetime) -> pd.DataFrame | None:
        self._fetch_many([asset], timestep, start, end)
        return self._frames.get((asset, timestep))

    def _fetch_many(self, assets: Sequence[Asset], timestep: str, start: datetime, end: datetime) -> None:
        """Batch-fetch `assets`, chunked to `market_data.MAX_SYMBOLS_PER_REQUEST` per Alpaca request.

        The same `chunk_assets` split `AlpacaBroker.get_bars`/`get_last_prices` already use, so a universe larger than one
        request's symbol limit (e.g. cross_momentum's) still costs a handful of calls, not one per ticker.
        """
        import pandas as pd

        parsed: dict[Asset, Bars] = {}
        # `end` is a calendar date, as `sessions()` reads it: a bare midnight would cut that day's minute bars.
        request_end = datetime.combine(end.astimezone(market_data.MARKET_TZ).date(), time.max, market_data.MARKET_TZ)
        for chunk in market_data.chunk_assets(assets):
            request = market_data.build_bars_request(chunk, timestep, start, request_end, feed=self._feed)
            try:
                with self._client_lock:
                    barset = self._real_client().get_stock_bars(request)
                parsed.update(market_data.parse_bars(barset, chunk, timestep, FULL_HISTORY))
            except Exception as exc:
                raise BacktestDataError(f"failed to fetch Alpaca bars for {len(chunk)} ticker(s) (starting {chunk[0].symbol!r}): {exc}") from exc
        # Calendar failures here surface as BacktestDataError from sessions() itself
        # (message already mentions "calendar"), and a daily bar with no matching
        # session surfaces as BacktestDataError from reindex_to_bar_close itself
        # (message already names the symbol/date) -- both kept outside the try/except
        # above so those messages aren't swallowed by the generic one.
        sessions = self.sessions(start, end)
        for asset in assets:
            source_bars = parsed.get(asset)
            self._frames[(asset, timestep)] = pd.DataFrame() if source_bars is None else reindex_to_bar_close(source_bars.df, timestep, sessions, symbol=asset.symbol)

    def _real_client(self) -> market_data.AlpacaStockDataClient:
        if self._client is None:
            from trading_agent_framework.brokers.alpaca.client import build_stock_data_client

            self._client = cast(market_data.AlpacaStockDataClient, build_stock_data_client(AlpacaCredentials.for_data()))
        return self._client

    def _real_trading_client(self) -> AlpacaTradingCalendarClient:
        if self._trading_client is None:
            from trading_agent_framework.brokers.alpaca.client import build_trading_client

            self._trading_client = cast(AlpacaTradingCalendarClient, build_trading_client(AlpacaCredentials.for_data()))
        return self._trading_client


def reindex_to_bar_close(
    df: pd.DataFrame,
    timestep: str,
    sessions: Sequence[MarketSession],
    *,
    symbol: str | None = None,
) -> pd.DataFrame:
    """Pure: shift Alpaca's bar-START index to bar-CLOSE.

    Minute bars are exactly 1-minute windows starting at `timestamp`: shift by
    +1 minute. Daily bars are timestamped at midnight *market time* -- a
    DST-aware UTC offset (`04:00Z` in EDT, `05:00Z` in EST), not a fixed
    `00:00:00Z` (see `brokers/alpaca/market_data.py`'s own documented
    convention). `market_data._bars_frame` already converts that index to
    America/New_York, which lands exactly on midnight ET of the nominal
    session date. Converting back to UTC before taking `.date()` is a
    defensive no-op for correctly-shaped data -- both `.date()` and
    `.astimezone(UTC).date()` agree on the nominal session date for any
    midnight-ET timestamp -- kept in case this function ever receives
    timestamps that aren't already market-time-aware.

    A daily bar whose date has NO session in `sessions` raises `BacktestDataError`.
    This used to fall back to the bar's ORIGINAL index instead, which is a real
    no-look-ahead violation and not a cosmetic one (Important whole-branch review
    finding): that original index is midnight ET, i.e. ~9.5 hours before the session
    it belongs to even OPENS, so the bar would become visible to the strategy through
    `bars(..., cutoff)` most of a day early -- silently, and looking entirely
    plausible. `sessions()` filters by calendar date (not exact clock time -- see its
    own docstring), so this is no longer reachable merely from an `end` that lands
    mid-session or at midnight; it now only fires for a genuine calendar/data mismatch
    (e.g. Alpaca's calendar has no entry at all for a date its own bars endpoint
    returned a bar for). Still worth failing loudly rather than guessing, since there
    is no correct close time to re-index to.
    """
    import pandas as pd

    if df.empty:
        return df
    if timestep == "minute":
        df = df.copy()
        df.index = df.index + timedelta(minutes=1)
        return df.sort_index()
    close_by_date = {s.open.astimezone(market_data.MARKET_TZ).date(): s.close for s in sessions}
    new_index: list[datetime] = []
    for ts in df.index:
        bar_date = ts.astimezone(UTC).date()
        close = close_by_date.get(bar_date)
        if close is None:
            subject = f"{symbol} " if symbol else ""
            raise BacktestDataError(
                f"no trading session found for the {subject}daily bar dated {bar_date}: "
                "cannot re-index it from bar-open to bar-close, and keeping its "
                "bar-open index would expose the bar hours before its session closes. "
                "Construct the data source with a window that fully covers every "
                "session you request bars for (whole sessions, not a mid-session end)."
            )
        new_index.append(close)
    df = df.copy()
    df.index = pd.DatetimeIndex(new_index, name="timestamp")
    return df.sort_index()
