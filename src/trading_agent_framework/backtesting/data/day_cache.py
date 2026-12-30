"""A disk cache of bars with one parquet file per day, asking its fetch only for what a day's file lacks."""

from __future__ import annotations

import os
import threading
from collections.abc import Callable, Sequence
from datetime import date
from pathlib import Path
from typing import cast

import pandas as pd

from trading_agent_framework.entities.asset import Asset
from trading_agent_framework.utils.clock import MARKET_TZ
from trading_agent_framework.utils.errors import BacktestDataError

# One day of bars, indexed by bar CLOSE (tz-aware), with the same numeric columns for every asset.
# An asset without a bar that day is absent from the result, and stays recorded so: a failed download must raise instead.
DayFetch = Callable[[date, Sequence[Asset]], dict[Asset, pd.DataFrame]]


class DayCache:
    """Files `<directory>/<YYYY-MM-DD>.parquet`, each holding every asset read for that day; nothing is kept in memory.

    Bars come back with float64 columns and an index named `timestamp` in market time, whether fetched or read from disk.
    An asset without a bar is stored as one empty row, so it is not asked for again. A file is replaced atomically: of two
    processes writing the same day, one may lose its rows, which are then fetched again.
    """

    def __init__(self, directory: Path, fetch: DayFetch, *, key: Callable[[Asset, date], str] | None = None) -> None:
        """Create a cache.

        Args:
            directory: Folder of the day files, created on the first write.
            fetch: Downloads one day of bars for some assets.
            key: Name of an asset in a day's file; its symbol by default. Give one when a ticker can change owner.
        """
        self._directory = Path(directory)
        self._fetch = fetch
        self._key = key or (lambda asset, day: asset.symbol)

    def read(self, day: date, assets: Sequence[Asset], *, save: bool = True) -> dict[Asset, pd.DataFrame]:
        """The bars of one day, fetching the assets the day's file does not have.

        Args:
            day: Day to read.
            assets: Assets to read.
            save: Write what was fetched. Pass False while the day is not finished, or its partial bars stay for good.

        Returns:
            The bars by asset, oldest first; an asset without a bar is absent.

        Raises:
            BacktestDataError: If the day's file cannot be read or written.
        """
        path = self._directory / f"{day.isoformat()}.parquet"
        names = {asset: self._key(asset, day) for asset in assets}
        table = _load(path)
        known = set() if table is None else set(table["asset"])
        missing = {name: asset for asset, name in names.items() if name not in known}
        if missing:
            fetched = self._fetch(day, list(missing.values()))
            new = pd.concat([_rows(name, fetched.get(asset)) for name, asset in missing.items()], ignore_index=True)
            table = new if table is None else pd.concat([table, new], ignore_index=True)
            if save:
                _save(path, new)
        if table is None or "timestamp" not in table:
            return {}
        bars = table.dropna(subset="timestamp").set_index("timestamp")
        by_name = {name: rows.drop(columns="asset") for name, rows in bars.groupby("asset", sort=False)}
        return {asset: by_name[name] for asset, name in names.items() if name in by_name}


def _rows(name: str, frame: pd.DataFrame | None) -> pd.DataFrame:
    """The file rows of one asset: its bars, or one row without any when it has none."""
    if frame is None or frame.empty:
        return pd.DataFrame({"asset": [name]})
    index = pd.DatetimeIndex(frame.index).tz_convert(MARKET_TZ).as_unit("ns").rename("timestamp")
    return frame.astype("float64").set_axis(index).sort_index().reset_index().assign(asset=name)


def _load(path: Path) -> pd.DataFrame | None:
    """The rows of a day's file; None when there is no file yet."""
    try:
        return pd.read_parquet(path)
    except FileNotFoundError:
        return None
    except (OSError, ValueError) as exc:
        raise BacktestDataError(f"Failed to read cache file {path}: {exc}") from exc


def _save(path: Path, new: pd.DataFrame) -> None:
    """Add rows to a day's file, keeping what another writer added since it was read."""
    latest = _load(path)
    if latest is not None:
        kept = cast(pd.DataFrame, latest[~latest["asset"].isin(new["asset"])])
        new = pd.concat([kept, new], ignore_index=True)
    temporary = path.with_name(f"{path.name}.{os.getpid()}.{threading.get_ident()}.tmp")
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        new.to_parquet(temporary)
        os.replace(temporary, path)
    except OSError as exc:
        raise BacktestDataError(f"Failed to write cache file {path}: {exc}") from exc
    finally:
        temporary.unlink(missing_ok=True)
