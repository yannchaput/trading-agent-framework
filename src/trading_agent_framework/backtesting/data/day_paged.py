"""Minute bars held in memory a few days at a time, for runs too long to hold them all."""

from __future__ import annotations

import threading
from collections.abc import Callable, Sequence
from datetime import date, datetime, time, timedelta
from typing import Any, cast

import pandas as pd

from trading_agent_framework.backtesting.data.base import BacktestDataSource
from trading_agent_framework.backtesting.data.day_cache import DayCache
from trading_agent_framework.entities.asset import Asset
from trading_agent_framework.entities.bars import Bars
from trading_agent_framework.utils.clock import MARKET_TZ, MarketSession

# Alpaca serves recent SIP data with a delay, so a session's last bars are complete only this long after its close.
SIP_DELAY = timedelta(minutes=20)


class DayPagedData(BacktestDataSource):
    """Minute bars from a `DayCache`, at most `keep_days` sessions in memory; everything else from the wrapped source.

    A day is read whole, the cutoff only filtering what is returned, and written to disk once its session is finished.
    Only the bars of the regular session are kept. A stock without a trade in the kept days has no price: `keep_days=1`
    is only for a strategy that holds nothing overnight, whose holdings would have none until their first trade of the day.
    """

    def __init__(self, inner: BacktestDataSource, days: DayCache, *, keep_days: int = 2, prepare: Callable[[pd.DataFrame, MarketSession], pd.DataFrame] | None = None) -> None:
        """Wrap a source.

        Args:
            inner: Source of the sessions, of the other timesteps and of the company data.
            days: Cache of one day of minute bars.
            keep_days: Number of sessions held in memory, at least 1; also how far back `bars()` looks.
            prepare: Applied once to each asset's session bars as they are loaded (e.g. to add columns); it must keep them oldest first.
        """
        self._inner = inner
        self._days = days
        self._keep_days = keep_days
        self._prepare = prepare
        self.name = inner.name
        # day -> the bars of each asset read so far; None for an asset without any
        self._pages: dict[date, dict[Asset, pd.DataFrame | None]] = {}
        self._last_sessions: tuple[date, date, list[MarketSession]] | None = None  # the last answer of `_sessions_between`
        self._lock = threading.Lock()  # a strategy may read from several threads

    def load(self, assets: Sequence[Asset], start: datetime, end: datetime, timestep: str) -> None:
        """Read one day's minute bars ahead of use. A longer minute window is ignored: it would not fit in memory."""
        if timestep != "minute":
            self._inner.load(assets, start, end, timestep)
            return
        day = start.astimezone(MARKET_TZ).date()
        if day != end.astimezone(MARKET_TZ).date():
            return
        for session in self._sessions_between(day, day):
            self._page(session, assets)

    def bars(self, asset: Asset, cutoff: datetime, length: int, timestep: str) -> Bars | None:
        """The last `length` bars closed at or before `cutoff`.

        Minute bars go back over the last `keep_days` sessions opened before `cutoff`, no further.

        Args:
            asset: Instrument to read.
            cutoff: Latest bar close the caller may see.
            length: Maximum number of bars.
            timestep: `minute` is paged here; any other goes to the wrapped source.

        Returns:
            The bars, oldest first, or None when there are none.
        """
        if timestep != "minute":
            return self._inner.bars(asset, cutoff, length, timestep)
        # Twice the days plus ten covers weekends and holidays.
        first = (cutoff - timedelta(days=2 * self._keep_days + 10)).astimezone(MARKET_TZ).date()
        opened = [s for s in self._sessions_between(first, cutoff.astimezone(MARKET_TZ).date()) if s.open < cutoff]
        frames: list[pd.DataFrame] = []
        count = 0
        for session in reversed(opened[-self._keep_days :]):
            for frame in self._visible(session, [asset], cutoff).values():
                frames.insert(0, frame)
                count += len(frame)
            if count >= length:
                break
        if not frames:
            return None
        df = frames[0] if len(frames) == 1 else pd.concat(frames)
        return Bars(asset=asset, timestep=timestep, df=df.tail(length))

    def day_bars(self, day: date, assets: Sequence[Asset], cutoff: datetime) -> dict[Asset, pd.DataFrame]:
        """One day's minute bars for several assets, closed at or before `cutoff`.

        Args:
            day: Day to read.
            assets: Assets to read; those not yet in memory are read together.
            cutoff: Latest bar close the caller may see.

        Returns:
            The bars by asset; an asset without a visible bar is absent.
        """
        for session in self._sessions_between(day, day):
            if session.open < cutoff:
                return self._visible(session, assets, cutoff)
        return {}

    def sessions(self, start: datetime, end: datetime) -> list[MarketSession]:
        """Trading sessions in the range, from the wrapped source."""
        return self._inner.sessions(start, end)

    def last_bar_close(self, asset: Asset, at: datetime, end: datetime) -> datetime | None:
        """From the wrapped source."""
        return self._inner.last_bar_close(asset, at, end)

    def company_id(self, asset: Asset, at: datetime) -> str | None:
        """From the wrapped source."""
        return self._inner.company_id(asset, at)

    def ticker(self, asset: Asset, at: datetime) -> str:
        """From the wrapped source."""
        return self._inner.ticker(asset, at)

    def company_name(self, asset: Asset, at: datetime) -> str | None:
        """From the wrapped source."""
        return self._inner.company_name(asset, at)

    def _sessions_between(self, first: date, last: date) -> list[MarketSession]:
        """Sessions of the days `first` to `last`, both included.

        The last answer is kept: the broker asks for the same days every minute, and a source can scan its whole calendar each time.
        """
        kept = self._last_sessions
        if kept is None or kept[:2] != (first, last):
            sessions = self._inner.sessions(datetime.combine(first, time(), MARKET_TZ), datetime.combine(last, time(), MARKET_TZ))
            kept = self._last_sessions = (first, last, sessions)
        return kept[2]

    def _visible(self, session: MarketSession, assets: Sequence[Asset], cutoff: datetime) -> dict[Asset, pd.DataFrame]:
        """The session's bars closed at or before `cutoff`."""
        page = self._page(session, assets)
        # `DayCache` returns the bars oldest first, and `prepare` must keep them so.
        visible = {asset: frame.iloc[: cast(Any, frame.index).searchsorted(cutoff, side="right")] for asset in assets if (frame := page[asset]) is not None}
        return {asset: frame for asset, frame in visible.items() if not frame.empty}

    def _page(self, session: MarketSession, assets: Sequence[Asset]) -> dict[Asset, pd.DataFrame | None]:
        """The session's page, after reading the assets it does not hold yet."""
        day = session.open.astimezone(MARKET_TZ).date()
        with self._lock:
            if day not in self._pages:
                while len(self._pages) >= self._keep_days:
                    del self._pages[min(self._pages)]  # before the read, so the limit also holds during it
                self._pages[day] = {}
            page = self._pages[day]
            missing = [asset for asset in assets if asset not in page]
            if missing:
                # The real clock only decides whether a file is written, never what is visible.
                read = self._days.read(day, missing, save=datetime.now(MARKET_TZ) >= session.close + SIP_DELAY)
                for asset in missing:
                    page[asset] = self._session_bars(read.get(asset), session)
            return page

    def _session_bars(self, frame: pd.DataFrame | None, session: MarketSession) -> pd.DataFrame | None:
        """The bars closed inside the session, prepared; None when there are none."""
        if frame is None:
            return None
        frame = cast(pd.DataFrame, frame[(frame.index > session.open) & (frame.index <= session.close)])
        if frame.empty:
            return None
        return frame if self._prepare is None else self._prepare(frame, session)
