from __future__ import annotations

from datetime import datetime, timedelta

import pytest
from tests.backtesting.fakes import FakeBacktestDataSource, make_close_indexed_frame

from trading_agent_framework.backtesting.data.spliced import SplicedDailyData
from trading_agent_framework.entities.asset import Asset
from trading_agent_framework.utils.clock import MARKET_TZ

A = Asset("AAA")
HISTORY_START = datetime(2015, 12, 1, 16, tzinfo=MARKET_TZ)  # 40 daily closes: Dec 1 .. Jan 9
INNER_START = datetime(2016, 1, 4, 16, tzinfo=MARKET_TZ)  # the inner source starts here (index 34 of the history)
END = datetime(2016, 1, 20, 16, tzinfo=MARKET_TZ)


def _sources(history_closes: list[float] | None = None) -> tuple[SplicedDailyData, FakeBacktestDataSource, FakeBacktestDataSource]:
    inner, history = FakeBacktestDataSource(), FakeBacktestDataSource()
    inner.set_bars(A, make_close_indexed_frame([200.0 + i for i in range(17)], start=INNER_START))  # Jan 4 .. Jan 20
    if history_closes is not None:
        history.set_bars(A, make_close_indexed_frame(history_closes, start=HISTORY_START))
    return SplicedDailyData(inner, history), inner, history


def test_daily_history_before_the_inner_source_comes_from_history_rescaled_to_meet_it() -> None:
    source, _, _ = _sources([100.0 + i for i in range(40)])  # history close on Jan 4 is 134, the inner's is 200
    source.load([A], HISTORY_START, END, "day")

    bars = source.bars(A, END, 1000, "day")

    assert bars is not None
    df = bars.df
    assert df.index[0] == HISTORY_START and df.index[-1] == END
    assert df.index.is_unique and df.index.is_monotonic_increasing
    assert df.loc[INNER_START, "close"] == 200.0  # the inner source's own bars are kept as they are
    ratio = 200.0 / 134.0
    before = INNER_START - timedelta(days=1)
    assert df.loc[before, "close"] == pytest.approx(133.0 * ratio)
    assert df.loc[before, "high"] == pytest.approx(134.0 * ratio)
    assert df.loc[before, "volume"] == 1000.0  # volumes are not rescaled


def test_no_bar_after_the_cutoff_is_ever_served() -> None:
    source, _, _ = _sources([100.0 + i for i in range(40)])
    source.load([A], HISTORY_START, END, "day")
    cutoff = INNER_START + timedelta(days=2)

    bars = source.bars(A, cutoff, 1000, "day")

    assert bars is not None
    assert bars.df.index[-1] == cutoff
    assert source.bars(A, HISTORY_START - timedelta(days=1), 10, "day") is None


def test_without_history_the_inner_bars_are_served_unchanged() -> None:
    source, inner, _ = _sources(None)
    source.load([A], HISTORY_START, END, "day")

    bars = source.bars(A, END, 1000, "day")

    expected = inner.bars(A, END, 1000, "day")
    assert bars is not None and expected is not None
    assert bars.df.equals(expected.df)


def test_history_without_the_inner_first_day_is_not_spliced() -> None:
    source, _, _ = _sources([100.0 + i for i in range(30)])  # ends Dec 30: no overlap day to rescale on

    source.load([A], HISTORY_START, END, "day")

    bars = source.bars(A, END, 1000, "day")
    assert bars is not None
    assert bars.df.index[0] == INNER_START


def test_minute_bars_and_unloaded_assets_go_to_the_inner_source() -> None:
    source, inner, history = _sources([100.0 + i for i in range(40)])
    source.load([A], HISTORY_START, END, "minute")

    source.bars(A, END, 5, "minute")
    source.bars(A, END, 5, "day")  # not loaded as "day": served lazily by the inner source

    assert inner.load_timesteps == ["minute"]
    assert history.load_calls == []
    assert [call[3] for call in inner.bars_calls] == ["minute", "day"]
