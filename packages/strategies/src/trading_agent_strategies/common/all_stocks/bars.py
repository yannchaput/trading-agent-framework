"""Alpaca daily prices of every candidate, dead ones included, one parquet file each.

Two prices are kept per day: the adjusted one, and the one really traded (`traded_close`, `traded_volume`), because reverse
splits are common among fallen stocks. Adjusted prices are adjusted up to the download, so a wider window replaces a file and
never extends it. The file of a stock dead for long is final: only an earlier start replaces it.
"""

from __future__ import annotations

from bisect import bisect_right
from collections.abc import Iterable, Sequence
from datetime import date, datetime, time, timedelta
from pathlib import Path

import numpy as np
import pandas as pd

from trading_agent_framework.backtesting.data.alpaca import reindex_to_bar_close
from trading_agent_framework.backtesting.data.base import FULL_HISTORY
from trading_agent_framework.backtesting.delistings import HALT_SESSIONS
from trading_agent_framework.brokers.alpaca.market_data import AlpacaStockDataClient, build_bars_request, chunk_assets, parse_bars
from trading_agent_framework.entities.asset import Asset
from trading_agent_framework.utils.clock import MARKET_TZ, MarketSession
from trading_agent_framework.utils.errors import UniverseHistoryError
from trading_agent_strategies.common import batch_us_stock_universe as batch
from trading_agent_strategies.common.all_stocks.listings import BEFORE_END, Candidate

MAX_GAP = 90  # sessions without a trade: thin share classes such as BIO-B stay under it, tickers taken over do not
RESTART_JUMP = 3.0  # after a halt, adjusted prices this many times higher are new shares: DBD's old ones ended worthless
AROUND_FIRST_BAR = timedelta(days=15)  # enough sessions on each side to compare two series
SAME_STOCK_JUMP = 1.5  # a larger move is new shares after a bankruptcy, or a change Alpaca does not adjust for (CDLR's receipts): a false gain or loss


def read_bars(cache_dir: Path, key: str, columns: list[str] | None = None) -> pd.DataFrame:
    """The cached daily bars of a candidate, indexed by bar close: adjusted OHLCV plus `traded_close` and `traded_volume`.

    `columns` limits what is read; it must hold `traded_close`.
    """
    frame = pd.read_parquet(cache_dir / "bars" / f"{key}.parquet", columns=columns)
    if "traded_close" not in frame:
        raise UniverseHistoryError(f"{key} was cached from Yahoo by an earlier version: move {cache_dir} away to download every price again")
    return frame


def split_lives(frame: pd.DataFrame, days: Sequence[date]) -> list[pd.DataFrame]:
    """Cut a series where another stock starts: Alpaca joins every company that used a ticker, whatever `asof` says.

    Args:
        frame: Bars from `read_bars`, with at least `close` and `traded_volume`, ending on a day with volume.
        days: Every market session, ascending.

    Returns:
        One frame per stock, oldest first, each ending on its last day with volume.
    """
    traded = frame.loc[frame["traded_volume"] > 0]
    missing = np.diff(np.searchsorted(np.array(days, dtype="datetime64[D]"), traded.index.tz_localize(None).values.astype("datetime64[D]"))) - 1
    closes = traded["close"].to_numpy()
    restarts = np.flatnonzero((missing > MAX_GAP) | ((missing > HALT_SESSIONS) & (closes[1:] > RESTART_JUMP * closes[:-1])))
    starts = [frame.index[0], *traded.index[restarts + 1]]
    ends = [*traded.index[restarts], frame.index[-1]]
    return [frame.loc[start:end] for start, end in zip(starts, ends, strict=True)]


def ensure_bars(candidates: Sequence[Candidate], start: date, end: date, *, cache_dir: Path, client: AlpacaStockDataClient, sessions: Sequence[MarketSession]) -> list[str]:
    """Cache the daily bars of every candidate over [start, end], downloading only what is missing.

    Args:
        candidates: Companies to ask for.
        start: First day.
        end: Last day.
        cache_dir: Directory of the price files.
        client: Alpaca market-data client.
        sessions: Every market session of [start, end].

    Returns:
        The keys of the candidates Alpaca has no bars for, sorted.
    """
    bars_dir = cache_dir / "bars"
    bars_dir.mkdir(parents=True, exist_ok=True)
    index = batch._load_bars_index(bars_dir)

    days = [session.open.date() for session in sessions]

    # Live stocks in one group; dead ones by the month of `asof`, since a request has a single `asof`.
    groups: dict[str, list[Candidate]] = {}
    for candidate in candidates:
        if not batch._is_cached(bars_dir, index, candidate.key, start, end) and not _is_final(cache_dir, index, candidate, start, days):
            groups.setdefault("" if candidate.asof is None else f"{candidate.asof:%Y-%m}", []).append(candidate)
    total = sum(len(group) for group in groups.values())
    batch.console.print(f"  Bars: {len(candidates) - total} stocks cached, {total} to download")

    absent: list[str] = []
    done = 0
    for _, group in sorted(groups.items()):
        by_asset = {Asset(candidate.ticker): candidate for candidate in group}
        asof = min((candidate.asof for candidate in group if candidate.asof is not None), default=None)
        for assets in chunk_assets(by_asset):
            frames = download_bars(assets, start, end, asof, client, sessions)
            missing = [asset for asset in assets if asset not in frames]
            if frames and missing:  # Alpaca leaves out a stock asked for beside another one that has its old bars (DOW beside DD)
                frames |= download_bars(missing, start, end, asof, client, sessions)
            absent += batch._store_batch(bars_dir, index, {by_asset[asset].key: frames.get(asset, pd.DataFrame()) for asset in assets}, (start, end))
            done += len(assets)
            batch.console.print(f"  Downloaded {done}/{total}")
    return sorted(absent)


def restore_older_bars(tickers: Iterable[str], start: date, end: date, *, cache_dir: Path, client: AlpacaStockDataClient, sessions: Sequence[MarketSession]) -> None:
    """Download again the live stocks whose cached bars start late although the same stock already traded before.

    Asked as of today, Alpaca sometimes has only the bars since the security number (CUSIP) changed (`TNDM`, `MT`); asked as
    of a day before, all of them. Most late starters are new companies, so the days around the first bar are looked at first.

    Args:
        tickers: Cached live stocks.
        start: First day.
        end: Last day.
        cache_dir: Directory of the price files.
        client: Alpaca market-data client.
        sessions: Every market session of [start, end].
    """
    bars_dir = cache_dir / "bars"
    index = batch._load_bars_index(bars_dir)
    months: dict[str, dict[Asset, pd.DataFrame]] = {}  # by month of the first bar, since a request has a single `asof`
    for ticker in tickers:
        cached = read_bars(cache_dir, ticker)
        if cached.index[0] > sessions[0].close:
            months.setdefault(f"{cached.index[0]:%Y-%m}", {})[Asset(ticker)] = cached.loc[:, ["traded_close"]]
    for late in months.values():
        firsts = [cached.index[0].date() for cached in late.values()]
        first, last = max(min(firsts) - AROUND_FIRST_BAR, start), min(max(firsts) + AROUND_FIRST_BAR, end)
        for assets in chunk_assets(late):
            for asset, around in download_bars(assets, first, last, min(firsts) - BEFORE_END, client, sessions).items():
                cached = late[asset]
                if not _same_stock_before(around, cached):
                    continue
                frame = download_bars([asset], start, end, cached.index[0].date() - BEFORE_END, client, sessions).get(asset)
                if frame is not None and frame.index[-1] == cached.index[-1]:
                    batch._store_batch(bars_dir, index, {asset.symbol: frame}, (start, end))


def _same_stock_before(around: pd.DataFrame, cached: pd.DataFrame) -> bool:
    """True when the bars before the first cached one are of the same stock.

    Alpaca can put an earlier stock's bars there, up to the day before: one that no longer traded, or the old shares of a bankruptcy.
    """
    before, after = around.loc[around.index < cached.index[0]], around.loc[around.index >= cached.index[0]]
    if before.empty or after.empty or not after["traded_close"].equals(cached["traded_close"].reindex(after.index)):
        return False
    jump = after["close"].iloc[0] / before["close"].iloc[-1]
    return before["traded_volume"].median() > 0 and 1 / SAME_STOCK_JUMP < jump < SAME_STOCK_JUMP


def _is_final(cache_dir: Path, index: dict[str, tuple[date, date]], candidate: Candidate, start: date, days: Sequence[date]) -> bool:
    """True when a dead stock had been silent for over `MAX_GAP` sessions at its download: what trades later is another stock."""
    if candidate.asof is None or not batch._is_cached(cache_dir / "bars", index, candidate.key, start, start):
        return False
    downloaded_to = index[candidate.key][1]
    last = read_bars(cache_dir, candidate.key).index[-1].date()
    return bisect_right(days, downloaded_to) - bisect_right(days, last) > MAX_GAP


def download_bars(assets: Sequence[Asset], start: date, end: date, asof: date | None, client: AlpacaStockDataClient, sessions: Sequence[MarketSession]) -> dict[Asset, pd.DataFrame]:
    """The joined adjusted and traded bars of one batch; an asset without bars is left out."""
    first, last = datetime.combine(start, time.min, MARKET_TZ), datetime.combine(end, time.max, MARKET_TZ)

    def fetch(adjustment: str) -> dict[Asset, pd.DataFrame]:
        request = build_bars_request(assets, "day", first, last, feed="sip", adjustment=adjustment, asof=asof)
        return {asset: bars.df for asset, bars in parse_bars(client.get_stock_bars(request), assets, "day", FULL_HISTORY).items()}

    adjusted, raw = fetch("all"), fetch("raw")
    frames: dict[Asset, pd.DataFrame] = {}
    for asset in adjusted.keys() & raw.keys():
        traded = pd.DataFrame({"traded_close": raw[asset]["close"], "traded_volume": raw[asset]["volume"]})
        frame = adjusted[asset].join(traded, how="inner")
        # Alpaca adjusts a few stocks down to 0 or below: nobody can trade at that price.
        frame = frame.loc[(frame[["open", "high", "low", "close"]] > 0).all(axis=1)]
        # Alpaca can go on quoting a dead stock with empty days: its last real session is the last one with volume.
        with_volume = np.flatnonzero(frame["traded_volume"].to_numpy() > 0)
        if len(with_volume):
            frames[asset] = reindex_to_bar_close(frame.iloc[: with_volume[-1] + 1], "day", sessions, symbol=asset.symbol)
    return frames
