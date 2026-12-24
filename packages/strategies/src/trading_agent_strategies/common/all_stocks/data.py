"""Backtest prices of a built universe, read from its cache: the date decides which company a ticker is."""

from __future__ import annotations

from collections.abc import Sequence
from datetime import datetime
from typing import TYPE_CHECKING, cast

import pandas as pd

from trading_agent_framework.backtesting.data.alpaca import AlpacaBacktestData
from trading_agent_framework.backtesting.data.base import BacktestDataSource
from trading_agent_framework.entities.asset import Asset
from trading_agent_framework.entities.bars import Bars
from trading_agent_framework.utils.clock import MarketSession
from trading_agent_framework.utils.errors import BacktestDataError
from trading_agent_strategies.common.all_stocks.bars import read_bars
from trading_agent_strategies.common.all_stocks.build import AllStocks
from trading_agent_strategies.common.all_stocks.listings import Listing, owner_at
from trading_agent_strategies.common.universe_history import market_day

if TYPE_CHECKING:
    from trading_agent_strategies.common.all_stocks.sec_records import SecRecords


class AllStocksBacktestData(BacktestDataSource):
    """Daily bars of every listing, dead companies included; tickers outside the universe come from Alpaca."""

    def __init__(self, start: datetime, end: datetime, *, stocks: AllStocks, records: SecRecords | None = None, inner: BacktestDataSource | None = None) -> None:
        """Create the data source.

        Args:
            start: First day of the window.
            end: Last day of the window; no later bar is served.
            stocks: The built universe.
            records: The SEC's filing tables, for the companies, names and tickers of the time; a strategy whose agents read about companies needs them.
            inner: Source of the sessions and of the tickers outside the universe; `AlpacaBacktestData` when omitted.
        """
        self.inner = inner if inner is not None else AlpacaBacktestData(start, end)
        self._end = market_day(end)
        self._records = records
        self.name = f"alpaca_{stocks.cache_dir.name}"
        self._cache_dir = stocks.cache_dir
        self._listings: dict[str, list[Listing]] = {}
        for listing in stocks.listings:
            self._listings.setdefault(listing.ticker, []).append(listing)
        self._frames: dict[str, pd.DataFrame] = {}

    def load(self, assets: Sequence[Asset], start: datetime, end: datetime, timestep: str) -> None:
        """Read the assets of the universe from the cache, and fetch the others.

        A ticker that is not loaded is read when first asked for, but another run may have rebuilt the cache by then.
        """
        for asset in assets:
            for listing in self._listings.get(asset.symbol, []):
                self._frame(listing)
        others = [asset for asset in assets if asset.symbol not in self._listings]
        if others:
            self.inner.load(others, start, end, timestep)

    def bars(self, asset: Asset, cutoff: datetime, length: int, timestep: str) -> Bars | None:
        """The last `length` bars closed by `cutoff` of the company that owns the ticker at `cutoff`.

        Raises:
            BacktestDataError: For minute bars of a stock of the universe: only daily ones are cached.
        """
        if asset.symbol not in self._listings:
            return self.inner.bars(asset, cutoff, length, timestep)
        if timestep != "day":
            raise BacktestDataError(f"only daily bars are available for {asset.symbol}, got timestep {timestep!r}")
        frame = self._visible(asset, cutoff, cutoff)
        return None if frame is None else Bars(asset=asset, timestep=timestep, df=frame.tail(length))

    def sessions(self, start: datetime, end: datetime) -> list[MarketSession]:
        """The inner source's sessions."""
        return self.inner.sessions(start, end)

    def last_bar_close(self, asset: Asset, at: datetime, end: datetime) -> datetime | None:
        """Close of the last bar up to `end` of the company that owns the ticker at `at`."""
        if asset.symbol not in self._listings:
            return self.inner.last_bar_close(asset, at, end)
        frame = self._visible(asset, at, end)
        return None if frame is None else cast("pd.Timestamp", frame.index[-1]).to_pydatetime()

    def company_id(self, asset: Asset, at: datetime) -> str | None:
        """SEC company id, on that day, of the owner of the ticker at `at`."""
        owner = self.owner(asset, at)
        if owner is None:
            return None
        return owner.cik if self._records is None else self._records.company_id(owner, market_day(at))

    def ticker(self, asset: Asset, at: datetime) -> str:
        """The ticker the stock had on that day."""
        owner = self.owner(asset, at)
        return asset.symbol if owner is None or self._records is None else self._records.ticker(owner, market_day(at))

    def company_name(self, asset: Asset, at: datetime) -> str | None:
        """The name on the owner's last report before that day, else the universe's name of a company that is gone."""
        owner = self.owner(asset, at)
        if owner is None:
            return None
        name = self._records.name(self.company_id(asset, at), market_day(at)) if self._records is not None else None
        return name or (owner.name if owner.gone and owner.cik else None)  # without an id the universe only has the ticker

    def owner(self, asset: Asset, at: datetime) -> Listing | None:
        """The company that has the ticker at `at`; None when unknown."""
        return owner_at(self._listings.get(asset.symbol, []), market_day(at))

    def _visible(self, asset: Asset, at: datetime, until: datetime) -> pd.DataFrame | None:
        """Bars closed by `until` of the company that owns the ticker at `at`; None without any."""
        owner = self.owner(asset, at)
        if owner is None:
            return None
        frame = self._frame(owner)
        visible = cast("pd.DataFrame", frame.loc[:until])
        return None if visible.empty else visible

    def _frame(self, listing: Listing) -> pd.DataFrame:
        """The listing's bars inside its own period and the window, read once."""
        if listing.key not in self._frames:
            # By date, not by instant: the window's end is often written as a bare midnight.
            first, last = listing.first_session.isoformat(), min(listing.last_session, self._end).isoformat()
            self._frames[listing.key] = read_bars(self._cache_dir, listing.file).loc[first:last]
        return self._frames[listing.key]
