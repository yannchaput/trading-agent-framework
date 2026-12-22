"""Alpaca daily prices of every candidate, dead ones included, one parquet file each.

Two prices are kept per day: the adjusted one, and the one really traded (`traded_close`, `traded_volume`), because reverse
splits are common among fallen stocks. Adjusted prices are adjusted up to the download, so a wider window replaces a file and
never extends it.
"""

from __future__ import annotations

from collections.abc import Sequence
from datetime import date, datetime, time
from pathlib import Path

import numpy as np
import pandas as pd

from trading_agent_framework.backtesting.data.alpaca import reindex_to_bar_close
from trading_agent_framework.backtesting.data.base import FULL_HISTORY
from trading_agent_framework.brokers.alpaca.market_data import AlpacaStockDataClient, build_bars_request, chunk_assets, parse_bars
from trading_agent_framework.entities.asset import Asset
from trading_agent_framework.utils.clock import MARKET_TZ, MarketSession
from trading_agent_strategies.common import batch_us_stock_universe as batch
from trading_agent_strategies.common.all_stocks.listings import Candidate


def _bars_file(cache_dir: Path, key: str) -> Path:
    return cache_dir / "bars" / f"{key}.parquet"


def read_bars(cache_dir: Path, key: str) -> pd.DataFrame:
    """The cached daily bars of a candidate, indexed by bar close: adjusted OHLCV plus `traded_close` and `traded_volume`."""
    return pd.read_parquet(_bars_file(cache_dir, key))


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

    def cached(key: str) -> bool:
        return key in index and index[key][0] <= start and index[key][1] >= end and _bars_file(cache_dir, key).exists()

    # Live stocks in one group; dead ones by the month of `asof`, since a request has a single `asof`.
    groups: dict[str, list[Candidate]] = {}
    for candidate in candidates:
        if not cached(candidate.key):
            groups.setdefault("" if candidate.asof is None else f"{candidate.asof:%Y-%m}", []).append(candidate)
    total = sum(len(group) for group in groups.values())
    batch.console.print(f"  Bars: {len(candidates) - total} stocks cached, {total} to download")

    absent: list[str] = []
    done = 0
    for _, group in sorted(groups.items()):
        by_asset = {Asset(candidate.ticker): candidate for candidate in group}
        asof = min((candidate.asof for candidate in group if candidate.asof is not None), default=None)
        for assets in chunk_assets(by_asset):
            frames = _download(assets, start, end, asof, client, sessions)
            keys = {asset: by_asset[asset].key for asset in assets}
            # The entries go before the files change: a crash leaves a file to download again, never a wrong window.
            for key in keys.values():
                index.pop(key, None)
            batch._save_bars_index(bars_dir, index)
            for asset, key in keys.items():
                if asset in frames:
                    batch._write_frame(frames[asset], _bars_file(cache_dir, key))
                    index[key] = (start, end)
                else:
                    absent.append(key)
                    _bars_file(cache_dir, key).unlink(missing_ok=True)
            batch._save_bars_index(bars_dir, index)
            done += len(assets)
            batch.console.print(f"  Downloaded {done}/{total}")
    return sorted(absent)


def _download(assets: Sequence[Asset], start: date, end: date, asof: date | None, client: AlpacaStockDataClient, sessions: Sequence[MarketSession]) -> dict[Asset, pd.DataFrame]:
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
        # Alpaca can go on quoting a dead stock with empty days: its last real session is the last one with volume.
        with_volume = np.flatnonzero(frame["traded_volume"].to_numpy() > 0)
        if len(with_volume):
            frames[asset] = reindex_to_bar_close(frame.iloc[: with_volume[-1] + 1], "day", sessions, symbol=asset.symbol)
    return frames
