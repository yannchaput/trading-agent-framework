from __future__ import annotations

from collections.abc import Sequence
from datetime import UTC, date, datetime, time, timedelta, tzinfo
from pathlib import Path
from zoneinfo import ZoneInfo

import pandas as pd
import pytest
from tests.backtesting.fakes import FakeBacktestDataSource

from trading_agent_framework.backtesting.data.day_cache import DayCache
from trading_agent_framework.backtesting.data.day_paged import DayPagedData
from trading_agent_framework.entities.asset import Asset
from trading_agent_framework.utils.clock import MarketSession

ET = ZoneInfo("America/New_York")
AAA, BBB = Asset("AAA"), Asset("BBB")
DAYS = [date(2026, 1, d) for d in (5, 6, 7, 8, 9)]
# pre-market, first minute, mid-morning, the early close, after it, last regular minute, after hours
STAMPS = ["09:30", "09:31", "10:00", "13:00", "13:01", "16:00", "16:01"]


def _at(day: date, hhmm: str) -> datetime:
    return datetime.combine(day, time.fromisoformat(hhmm), tzinfo=ET)


def _session(day: date, close: str = "16:00") -> MarketSession:
    return MarketSession(open=_at(day, "09:30"), close=_at(day, close))


class FakeFetch:
    def __init__(self) -> None:
        self.calls: list[tuple[date, list[str]]] = []

    def __call__(self, day: date, assets: Sequence[Asset]) -> dict[Asset, pd.DataFrame]:
        self.calls.append((day, [a.symbol for a in assets]))
        index = pd.DatetimeIndex([_at(day, s) for s in STAMPS], name="timestamp")
        return {a: pd.DataFrame({"close": [float(day.day)] * len(STAMPS)}, index=index) for a in assets}


class Inner(FakeBacktestDataSource):
    def __init__(self) -> None:
        super().__init__()
        self.set_sessions([_session(d) for d in DAYS])

    def last_bar_close(self, asset, at, end):
        return _at(DAYS[-1], "16:00")

    def company_id(self, asset, at):
        return "cik"

    def ticker(self, asset, at):
        return "OLD"

    def company_name(self, asset, at):
        return "Old Co"


def _source(tmp_path: Path, **kwargs) -> tuple[DayPagedData, FakeFetch, Inner]:
    fetch, inner = FakeFetch(), Inner()
    return DayPagedData(inner, DayCache(tmp_path, fetch), **kwargs), fetch, inner


def _times(df: pd.DataFrame) -> list[str]:
    return [f"{t:%d %H:%M}" for t in df.index]


def test_minutes_never_close_after_the_cutoff(tmp_path: Path) -> None:
    source, _, _ = _source(tmp_path)
    source.load([AAA], _at(DAYS[0], "00:00"), _at(DAYS[0], "00:00"), "minute")  # the whole day is in memory
    cutoff = _at(DAYS[0], "10:00")

    bars = source.bars(AAA, cutoff, 100, "minute")
    assert bars is not None
    assert _times(bars.df) == ["05 09:31", "05 10:00"]
    assert _times(source.day_bars(DAYS[0], [AAA], cutoff)[AAA]) == ["05 09:31", "05 10:00"]
    assert source.day_bars(DAYS[1], [AAA], cutoff) == {}
    assert source.day_bars(DAYS[0], [AAA], _at(DAYS[0], "09:30")) == {}


@pytest.mark.parametrize("zone", [ET, UTC], ids=["market time", "UTC"])
def test_a_cut_keeps_the_bars_a_comparison_would_keep(tmp_path: Path, zone: tzinfo) -> None:
    source, _, _ = _source(tmp_path)
    whole = source.day_bars(DAYS[0], [AAA], _at(DAYS[0], "20:00"))[AAA]
    instant = timedelta(microseconds=1)
    for bar in ("09:31", "10:00", "16:00"):  # the first, one in the middle, the last
        for cutoff in (_at(DAYS[0], bar) - instant, _at(DAYS[0], bar), _at(DAYS[0], bar) + instant):
            expected = whole[whole.index <= cutoff]
            seen = source.day_bars(DAYS[0], [AAA], cutoff.astimezone(zone))
            assert (AAA in seen) is not expected.empty
            if AAA in seen:
                pd.testing.assert_frame_equal(seen[AAA], expected)


def test_old_days_leave_memory(tmp_path: Path) -> None:
    source, fetch, _ = _source(tmp_path, keep_days=2)
    for day in DAYS:
        source.day_bars(day, [AAA], _at(day, "16:00"))

    assert sorted(source._pages) == DAYS[-2:]
    assert len(fetch.calls) == 5


def test_bars_go_back_over_the_kept_days_only(tmp_path: Path) -> None:
    one, fetch, _ = _source(tmp_path / "one", keep_days=1)
    bars = one.bars(AAA, _at(DAYS[2], "09:00"), 100, "minute")  # before the open: the previous session's bars
    assert bars is not None
    assert {t.date() for t in bars.df.index} == {DAYS[1]}
    assert [day for day, _ in fetch.calls] == [DAYS[1]]

    two, _, _ = _source(tmp_path / "two", keep_days=2)
    bars = two.bars(AAA, _at(DAYS[2], "09:31"), 3, "minute")
    assert bars is not None
    assert _times(bars.df) == ["06 13:01", "06 16:00", "07 09:31"]
    assert two.bars(AAA, _at(DAYS[0], "09:00"), 1, "minute") is None


def test_loading_one_day_reads_its_assets_in_one_fetch(tmp_path: Path) -> None:
    source, fetch, _ = _source(tmp_path)
    source.load([AAA, BBB], _at(DAYS[0], "00:00"), _at(DAYS[0], "16:00"), "minute")
    source.day_bars(DAYS[0], [AAA, BBB], _at(DAYS[0], "16:00"))
    source.bars(BBB, _at(DAYS[0], "16:00"), 1, "minute")

    assert fetch.calls == [(DAYS[0], ["AAA", "BBB"])]


def test_loading_a_longer_window_fetches_nothing(tmp_path: Path) -> None:
    source, fetch, inner = _source(tmp_path)
    source.load([AAA], _at(DAYS[0], "00:00"), _at(DAYS[-1], "00:00"), "minute")
    source.load([AAA], _at(date(2026, 1, 10), "00:00"), _at(date(2026, 1, 10), "00:00"), "minute")  # no session

    assert fetch.calls == []
    assert inner.load_calls == []
    assert source.day_bars(date(2026, 1, 10), [AAA], _at(date(2026, 1, 10), "16:00")) == {}


def test_bars_outside_the_session_are_dropped(tmp_path: Path) -> None:
    source, _, inner = _source(tmp_path)
    inner.set_sessions([_session(DAYS[0], "13:00")])  # an early close
    frames = source.day_bars(DAYS[0], [AAA], _at(DAYS[0], "20:00"))

    assert _times(frames[AAA]) == ["05 09:31", "05 10:00", "05 13:00"]


def test_prepare_is_applied_once_per_asset_and_day(tmp_path: Path) -> None:
    seen: list[tuple[date, int]] = []

    def prepare(df: pd.DataFrame, session: MarketSession) -> pd.DataFrame:
        seen.append((session.open.date(), len(df)))
        return df.assign(double=df["close"] * 2)

    source, _, _ = _source(tmp_path, prepare=prepare)
    cutoff = _at(DAYS[0], "16:00")
    frames = source.day_bars(DAYS[0], [AAA, BBB], cutoff)
    source.day_bars(DAYS[0], [AAA], cutoff)
    source.bars(BBB, cutoff, 1, "minute")

    assert seen == [(DAYS[0], 5), (DAYS[0], 5)]
    assert frames[AAA]["double"].iloc[0] == 10.0


def test_everything_else_goes_to_the_inner_source(tmp_path: Path) -> None:
    source, fetch, inner = _source(tmp_path)
    at = _at(DAYS[-1], "16:00")
    inner.set_bars(AAA, pd.DataFrame({"close": [1.0]}, index=pd.DatetimeIndex([at], name="timestamp")))

    bars = source.bars(AAA, at, 5, "day")
    assert bars is not None
    assert bars.df["close"].tolist() == [1.0]
    source.load([AAA], _at(DAYS[0], "00:00"), at, "day")
    assert inner.load_calls == [(AAA,)]
    assert source.sessions(at, at) == [_session(DAYS[-1])]
    assert source.last_bar_close(AAA, at, at) == at
    assert source.company_id(AAA, at) == "cik"
    assert source.ticker(AAA, at) == "OLD"
    assert source.company_name(AAA, at) == "Old Co"
    assert source.name == "fake"
    assert fetch.calls == []


def test_only_the_assets_not_in_memory_are_read(tmp_path: Path) -> None:
    source, fetch, _ = _source(tmp_path)
    cutoff = _at(DAYS[0], "16:00")
    source.day_bars(DAYS[0], [AAA], cutoff)
    next(tmp_path.glob("*.parquet")).unlink()  # reading AAA again would now fetch it again
    source.day_bars(DAYS[0], [AAA, BBB], cutoff)

    assert fetch.calls == [(DAYS[0], ["AAA"]), (DAYS[0], ["BBB"])]


def test_an_asset_without_a_session_bar_is_absent(tmp_path: Path) -> None:
    pre_market = pd.DataFrame({"close": [1.0]}, index=pd.DatetimeIndex([_at(DAYS[0], "09:00")], name="timestamp"))
    source = DayPagedData(Inner(), DayCache(tmp_path, lambda day, assets: {AAA: pre_market}))
    cutoff = _at(DAYS[0], "16:00")

    assert source.day_bars(DAYS[0], [AAA, BBB], cutoff) == {}
    assert source.bars(AAA, cutoff, 1, "minute") is None


@pytest.mark.parametrize("closes_in", [timedelta(hours=1), timedelta(minutes=-10)], ids=["still open", "closed 10 minutes ago"])
def test_an_unfinished_session_is_served_but_not_written(tmp_path: Path, closes_in: timedelta) -> None:
    close = datetime.now(ET) + closes_in
    session = MarketSession(open=close - timedelta(hours=2), close=close)
    inner = Inner()
    inner.set_sessions([session])
    bar = pd.DataFrame({"close": [1.0]}, index=pd.DatetimeIndex([session.open + timedelta(minutes=1)], name="timestamp"))
    calls: list[date] = []

    def fetch(day: date, assets: Sequence[Asset]) -> dict[Asset, pd.DataFrame]:
        calls.append(day)
        return {AAA: bar}

    for _ in range(2):  # a new instance each time, as a second run
        source = DayPagedData(inner, DayCache(tmp_path, fetch))
        assert set(source.day_bars(session.open.date(), [AAA, BBB], session.close)) == {AAA}

    assert len(calls) == 2
    assert list(tmp_path.iterdir()) == []


def test_a_finished_session_is_written(tmp_path: Path) -> None:
    source, _, _ = _source(tmp_path)
    source.day_bars(DAYS[0], [AAA], _at(DAYS[0], "16:00"))

    assert [p.name for p in tmp_path.iterdir()] == ["2026-01-05.parquet"]


def test_by_default_a_holding_keeps_a_price_after_the_open(tmp_path: Path) -> None:
    source, _, _ = _source(tmp_path)
    for day in DAYS:
        bars = source.bars(AAA, _at(day, "09:30") + timedelta(seconds=30), 1, "minute")
        if day != DAYS[0]:
            assert bars is not None
            assert bars.df.index[-1] == _at(DAYS[DAYS.index(day) - 1], "16:00")
    source.day_bars(DAYS[-1], [AAA], _at(DAYS[-1], "16:00"))

    assert len(source._pages) == 2


def test_with_one_kept_day_there_is_no_price_before_the_first_bar(tmp_path: Path) -> None:
    source, _, _ = _source(tmp_path, keep_days=1)

    assert source.bars(AAA, _at(DAYS[1], "09:30") + timedelta(seconds=30), 1, "minute") is None


def test_the_calendar_is_read_once_a_day(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """The inner source scans its whole calendar at each call, and the broker asks for bars every minute."""
    source, _, inner = _source(tmp_path, keep_days=1)
    calls: list[tuple[datetime, datetime]] = []
    sessions = inner.sessions
    monkeypatch.setattr(inner, "sessions", lambda start, end: calls.append((start, end)) or sessions(start, end))

    for day in DAYS[:2]:
        for clock in ("09:31", "10:00", "13:00"):
            for asset in (AAA, BBB):
                bars = source.bars(asset, _at(day, clock), 1, "minute")
                assert bars is not None and bars.df.index[-1] == _at(day, clock)

    assert len(calls) == 2
