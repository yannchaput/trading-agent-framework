from __future__ import annotations

from collections.abc import Sequence
from datetime import date
from pathlib import Path

import pandas as pd
import pytest

from trading_agent_framework.backtesting.data.day_cache import DayCache
from trading_agent_framework.entities.asset import Asset
from trading_agent_framework.utils.errors import BacktestDataError

AAA, BBB, NONE = Asset("AAA"), Asset("BBB"), Asset("NONE")
DAY = date(2026, 1, 5)


def _frame(day: date, price: float) -> pd.DataFrame:
    index = pd.DatetimeIndex([f"{day} 09:31", f"{day} 09:32"], tz="America/New_York", name="timestamp")
    return pd.DataFrame({"open": [price, price + 1], "volume": [100.0, 200.0]}, index=index)


class FakeFetch:
    """Bars for every asset but NONE; records its calls."""

    def __init__(self, price: float = 10.0) -> None:
        self.price = price
        self.calls: list[tuple[date, list[str]]] = []
        self.error: Exception | None = None

    def __call__(self, day: date, assets: Sequence[Asset]) -> dict[Asset, pd.DataFrame]:
        self.calls.append((day, [a.symbol for a in assets]))
        if self.error:
            raise self.error
        return {a: _frame(day, self.price) for a in assets if a != NONE}


def test_second_read_does_not_fetch(tmp_path: Path) -> None:
    fetch = FakeFetch()
    cache = DayCache(tmp_path, fetch)
    first = cache.read(DAY, [AAA])
    second = cache.read(DAY, [AAA])
    third = DayCache(tmp_path, fetch).read(DAY, [AAA])

    assert len(fetch.calls) == 1
    pd.testing.assert_frame_equal(first[AAA], _frame(DAY, 10.0), check_index_type=False)
    pd.testing.assert_frame_equal(second[AAA], first[AAA])
    pd.testing.assert_frame_equal(third[AAA], first[AAA])
    assert str(third[AAA].index.dtype) == "datetime64[ns, America/New_York]"
    assert third[AAA].index.name == "timestamp"


def test_only_the_missing_assets_are_fetched(tmp_path: Path) -> None:
    fetch = FakeFetch()
    cache = DayCache(tmp_path, fetch)
    cache.read(DAY, [AAA])
    both = cache.read(DAY, [AAA, BBB])

    assert fetch.calls == [(DAY, ["AAA"]), (DAY, ["BBB"])]
    assert set(both) == {AAA, BBB}
    assert [p.name for p in tmp_path.iterdir()] == ["2026-01-05.parquet"]


def test_an_asset_without_bars_is_remembered(tmp_path: Path) -> None:
    fetch = FakeFetch()
    cache = DayCache(tmp_path, fetch)
    assert cache.read(DAY, [NONE]) == {}
    mixed = cache.read(DAY, [NONE, AAA])
    again = cache.read(DAY, [NONE, AAA])

    assert fetch.calls == [(DAY, ["NONE"]), (DAY, ["AAA"])]
    assert set(mixed) == set(again) == {AAA}
    pd.testing.assert_frame_equal(again[AAA], mixed[AAA])


def test_two_owners_of_a_ticker_do_not_share_bars(tmp_path: Path) -> None:
    old, new = FakeFetch(1.0), FakeFetch(2.0)
    DayCache(tmp_path, old, key=lambda asset, day: f"{asset.symbol}#1").read(DAY, [AAA])
    frames = DayCache(tmp_path, new, key=lambda asset, day: f"{asset.symbol}#2").read(DAY, [AAA])

    assert len(new.calls) == 1
    assert frames[AAA]["open"].iloc[0] == 2.0


def test_days_already_written_survive_a_failed_fetch(tmp_path: Path) -> None:
    fetch = FakeFetch()
    cache = DayCache(tmp_path, fetch)
    cache.read(DAY, [AAA])
    fetch.error = RuntimeError("down")
    with pytest.raises(RuntimeError, match="down"):
        cache.read(DAY, [AAA, BBB])
    with pytest.raises(RuntimeError, match="down"):
        cache.read(date(2026, 1, 6), [AAA])

    assert set(cache.read(DAY, [AAA])) == {AAA}
    assert [p.name for p in tmp_path.iterdir()] == ["2026-01-05.parquet"]


def test_save_false_writes_nothing(tmp_path: Path) -> None:
    fetch = FakeFetch()
    cache = DayCache(tmp_path / "bars", fetch)
    assert set(cache.read(DAY, [AAA, NONE], save=False)) == {AAA}
    assert not (tmp_path / "bars").exists()
    cache.read(DAY, [AAA])
    assert len(fetch.calls) == 2


def test_an_unreadable_file_raises_backtest_data_error(tmp_path: Path) -> None:
    (tmp_path / "2026-01-05.parquet").write_bytes(b"not parquet")
    with pytest.raises(BacktestDataError, match="2026-01-05"):
        DayCache(tmp_path, FakeFetch()).read(DAY, [AAA])


def test_a_failed_write_raises_and_leaves_no_file(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    def fail(*args: object) -> None:
        raise OSError("disk full")

    monkeypatch.setattr("os.replace", fail)
    with pytest.raises(BacktestDataError, match="disk full"):
        DayCache(tmp_path, FakeFetch()).read(DAY, [AAA])
    assert list(tmp_path.iterdir()) == []
