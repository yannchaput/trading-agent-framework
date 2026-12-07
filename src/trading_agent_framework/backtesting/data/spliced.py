"""Daily bars from one source, with older daily history from another where the first has none.

Alpaca serves no stock bars before 2016-01-04, so a backtest starting then gets no indicator warmup from it. This
source prepends the daily bars of `history` (e.g. Yahoo) dated before the inner source's first daily bar, rescaled so
the two closes match on that first bar's date. Both sources must adjust prices the same way (Alpaca `Adjustment.ALL`
and Yahoo's auto-adjusted prices are both split- and dividend-adjusted), so one ratio is enough.
"""

from __future__ import annotations

import logging
from collections.abc import Sequence
from datetime import datetime, timedelta
from typing import cast

import pandas as pd

from trading_agent_framework.backtesting.data.base import FULL_HISTORY, BacktestDataSource
from trading_agent_framework.entities.asset import Asset
from trading_agent_framework.entities.bars import Bars
from trading_agent_framework.utils.clock import MARKET_TZ, MarketSession

logger = logging.getLogger(__name__)

PRICE_COLUMNS = ("open", "high", "low", "close", "vwap")  # rescaled; volume and counts are kept as they are


class SplicedDailyData(BacktestDataSource):
    """`inner`'s bars and sessions, with `history`'s older daily bars before `inner`'s first daily bar.

    Only assets `load()`ed as `"day"` are spliced; anything else (minute bars, a daily read of an asset never loaded)
    goes to `inner` unchanged.
    """

    def __init__(self, inner: BacktestDataSource, history: BacktestDataSource) -> None:
        """Wrap `inner`, taking older daily bars from `history`.

        Args:
            inner: The source of every bar it has, and of the sessions.
            history: The source of the daily bars dated before `inner`'s first one.
        """
        self._inner = inner
        self._history = history
        self.name = inner.name
        self._days: dict[Asset, pd.DataFrame] = {}

    def load(self, assets: Sequence[Asset], start: datetime, end: datetime, timestep: str) -> None:
        """Load `inner`; for `"day"`, also splice each asset's older history from `start`."""
        self._inner.load(assets, start, end, timestep)
        if timestep != "day":
            return
        for asset in assets:
            if asset not in self._days:
                self._days[asset] = self._spliced(asset, start, end)

    def bars(self, asset: Asset, cutoff: datetime, length: int, timestep: str) -> Bars | None:
        """The last `length` bars closed at or before `cutoff`; spliced daily bars for a loaded asset."""
        df = self._days.get(asset) if timestep == "day" else None
        if df is None:
            return self._inner.bars(asset, cutoff, length, timestep)
        visible = cast("pd.DataFrame", df[df.index <= cutoff])
        return None if visible.empty else Bars(asset=asset, timestep=timestep, df=visible.tail(length))

    def sessions(self, start: datetime, end: datetime) -> list[MarketSession]:
        """`inner`'s sessions."""
        return self._inner.sessions(start, end)

    def _spliced(self, asset: Asset, start: datetime, end: datetime) -> pd.DataFrame:
        """`inner`'s daily frame, preceded by `history`'s rescaled bars when `inner` starts after `start`."""
        recent_bars = self._inner.bars(asset, end + timedelta(days=1), FULL_HISTORY, "day")
        recent = pd.DataFrame() if recent_bars is None else recent_bars.df
        if recent.empty or recent.index[0] <= start:
            return recent
        first = recent.index[0]
        self._history.load([asset], start, first, "day")
        old_bars = self._history.bars(asset, first + timedelta(days=1), FULL_HISTORY, "day")
        if old_bars is None:
            return recent
        old = old_bars.df
        same_day = cast("pd.DataFrame", old[pd.DatetimeIndex(old.index).tz_convert(MARKET_TZ).date == first.astimezone(MARKET_TZ).date()])
        if same_day.empty:
            logger.warning("No %s history on %s to join to: daily bars start there", asset.symbol, first.date())
            return recent
        ratio = recent["close"].iloc[0] / same_day["close"].iloc[-1]
        prefix = cast("pd.DataFrame", old[(old.index >= start) & (old.index < first)]).filter(items=list(recent.columns))
        prices = [column for column in PRICE_COLUMNS if column in prefix.columns]
        prefix[prices] = prefix[prices] * ratio
        return cast("pd.DataFrame", pd.concat([prefix, recent]))
