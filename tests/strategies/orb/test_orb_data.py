"""ORB's backtest data: opening bars, minute bars, and the split of the day."""

from __future__ import annotations

from datetime import date, datetime, timedelta
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from alpaca.data.enums import DataFeed
from tests.fakes import ET, FakeTradingClient, make_alpaca_calendar
from tests.strategies.common.all_stocks.all_stocks_helpers import FakeIntradayClient, daily_bars, stocks_with_bars, weekdays

from trading_agent_framework.entities.asset import Asset
from trading_agent_strategies.common.all_stocks.listings import Listing
from trading_agent_strategies.common.opening.bars import split_ratios
from trading_agent_strategies.common.opening.data import OpeningData, opening_data, split_today

AAPL = Asset("AAPL")
DAYS = weekdays(date(2020, 8, 3), date(2020, 9, 4))
LISTING = Listing("AAPL", "AAPL", "AAPL", None, "AAPL", DAYS[0], DAYS[-1])
SPLIT_DAY = date(2020, 8, 31)


def _at(hour: int, minute: int, day: date = SPLIT_DAY) -> datetime:
    return datetime(day.year, day.month, day.day, hour, minute, tzinfo=ET)


@pytest.fixture
def client() -> FakeIntradayClient:
    return FakeIntradayClient(lambda symbol, asof: 100.0)


@pytest.fixture
def data(monkeypatch: pytest.MonkeyPatch, tmp_path: Path, client: FakeIntradayClient) -> OpeningData:
    trading = FakeTradingClient()
    trading.calendar_response = [make_alpaca_calendar(day.isoformat()) for day in DAYS]
    monkeypatch.setattr("trading_agent_framework.brokers.alpaca.client.build_trading_client", lambda credentials: trading)
    monkeypatch.setenv("ALPACA_DATA_API_KEY", "key")
    monkeypatch.setenv("ALPACA_DATA_API_SECRET", "secret")
    monkeypatch.setenv("ALPACA_DATA_FEED", "iex")  # paper and live only
    stocks = stocks_with_bars(tmp_path / "universe", {LISTING: daily_bars(DAYS, 100.0)})
    return opening_data(_at(0, 0, DAYS[0]), _at(0, 0, DAYS[-1]), stocks=stocks, client=client, cache_dir=tmp_path / "cache", exit_minutes=5)


def test_the_opening_bar_is_unknown_before_it_closes(data: OpeningData) -> None:
    assert data.opening.day_bars(SPLIT_DAY, [AAPL], _at(9, 34)) == {}

    assert list(data.opening.day_bars(SPLIT_DAY, [AAPL], _at(9, 35))[AAPL].index) == [_at(9, 35)]


def test_both_use_sip_and_folders_any_strategy_can_share(data: OpeningData, client: FakeIntradayClient, tmp_path: Path) -> None:
    data.opening.day_bars(SPLIT_DAY, [AAPL], _at(16, 0))
    data.prices.day_bars(SPLIT_DAY, [AAPL], _at(16, 0))

    assert [(request.feed, request.timeframe.value) for request in client.requests] == [(DataFeed.SIP, "5Min"), (DataFeed.SIP, "1Min")]
    files = sorted(path.relative_to(tmp_path / "cache").as_posix() for path in (tmp_path / "cache").rglob("*.parquet"))
    assert files == ["intraday/sip/1min_0930-1600/2020-08-31.parquet", "intraday/sip/5min_0930-0935/2020-08-31.parquet"]


def test_prices_hold_the_whole_session_of_one_day(data: OpeningData) -> None:
    bars = data.prices.bars(AAPL, _at(10, 0), 1000, "minute")

    assert bars is not None and (bars.df.index[0], bars.df.index[-1], len(bars.df)) == (_at(9, 31), _at(10, 0), 30)


def test_prices_add_the_flat_bars(data: OpeningData, client: FakeIntradayClient, monkeypatch: pytest.MonkeyPatch) -> None:
    whole_day = client.get_stock_bars

    def first_two_minutes(request):  # the last trade is at 09:32
        request.end = request.start + timedelta(minutes=1)
        return whole_day(request)

    monkeypatch.setattr(client, "get_stock_bars", first_two_minutes)

    index = data.prices.day_bars(SPLIT_DAY, [AAPL], _at(16, 0))[AAPL].index

    assert list(index) == [_at(9, 31), _at(9, 32), _at(9, 35), *(_at(15, minute) for minute in range(55, 60)), _at(16, 0)]


def test_days_kept_in_memory(data: OpeningData) -> None:
    for day in DAYS[:16]:
        data.opening.day_bars(day, [AAPL], _at(16, 0, day))
        data.prices.day_bars(day, [AAPL], _at(16, 0, day))

    assert (sorted(data.opening._pages), list(data.prices._pages)) == (DAYS[1:16], [DAYS[15]])


def test_daily_bars_come_from_the_universe(data: OpeningData, client: FakeIntradayClient) -> None:
    bars = data.prices.bars(AAPL, _at(16, 0), 1, "day")

    assert bars is not None and bars.df["traded_close"].tolist() == [100.0]
    assert client.requests == []


def test_split_today_is_the_ratio_of_the_days_split(tmp_path: Path) -> None:
    before, after = [day for day in DAYS if day < SPLIT_DAY], [day for day in DAYS if day >= SPLIT_DAY]
    bars = pd.concat([daily_bars(before, 499.23, volume=46_907_479.0, split=4.0), daily_bars(after, 129.04, volume=225_702_688.0)])
    bars.loc["2020-09-02", ["volume", "traded_volume"]] = 0.0
    old = Listing("AAPL@2020-08-05", "AAPL", "AAPL", None, "AAPL", DAYS[0], date(2020, 8, 5))
    new = Listing("AAPL", "AAPL", "AAPL", None, "AAPL", date(2020, 8, 6), DAYS[-1])
    stocks = stocks_with_bars(tmp_path, {old: bars, new: bars})

    assert split_today(stocks, "AAPL", SPLIT_DAY) == pytest.approx(4.0)
    assert split_today(stocks, "AAPL", date(2020, 8, 28)) == 1.0
    assert split_today(stocks, "AAPL", date(2020, 8, 6)) == 1.0  # the day before is another company's
    assert split_today(stocks, "AAPL", date(2020, 9, 2)) == split_today(stocks, "AAPL", date(2020, 9, 3)) == 1.0  # no volume
    assert split_today(stocks, "AAPL", date(2020, 9, 7)) == split_today(stocks, "SPY", SPLIT_DAY) == 1.0  # no bar


def _two_sessions(traded: tuple[float, float], scale: tuple[float, float]) -> pd.DataFrame:
    """Two sessions at these traded prices, with these `traded_volume / volume`."""
    return pd.concat([daily_bars([day], price, split=1 / factor) for day, price, factor in zip(DAYS[:2], traded, scale, strict=True)])


@pytest.mark.parametrize(
    ("traded", "scale", "expected"),
    [
        ((400.0, 102.0), (0.25, 1.0), 4.0),
        ((10.0, 82.0), (8.0, 1.0), 0.125),  # a reverse split
        ((100.0, 99.0), (1.0, 1.54), 1.0),  # volumes that differ with no split (TBIO)
        ((100.0, 95.0), (2.0, 1.0), 1.0),  # a spin-off recorded as a reverse split (RTX)
        ((100.0, 100.0), (1.0, 1.0), 1.0),
    ],
)
def test_a_split_counts_only_when_the_traded_price_moved_by_it(traded: tuple[float, float], scale: tuple[float, float], expected: float) -> None:
    assert split_ratios(_two_sessions(traded, scale)).tolist() == pytest.approx([1.0, expected])


def test_the_move_is_measured_at_the_open() -> None:
    bars = _two_sessions((400.0, 200.0), (0.25, 1.0))  # doubled during the day, so its close says less
    bars.iloc[1, bars.columns.get_indexer(["open"])] = 100.0

    assert split_ratios(bars).tolist() == pytest.approx([1.0, 4.0])


@pytest.mark.parametrize("column", ["open", "close", "volume", "traded_close", "traded_volume"])
@pytest.mark.parametrize("value", [0.0, float("nan")])
@pytest.mark.parametrize("row", [0, 1])
def test_no_split_where_a_price_or_volume_is_missing(column: str, value: float, row: int) -> None:
    bars = _two_sessions((400.0, 100.0), (0.25, 1.0))
    bars.iloc[row, bars.columns.get_indexer([column])] = value

    unused = row == 0 and column in ("open", "close")  # of the session before, only the traded close and the volumes count
    assert split_ratios(bars).tolist() == [1.0, 4.0 if unused else 1.0]


def _split_ratios_in_pandas(daily: pd.DataFrame) -> pd.Series:
    """The rule of `split_ratios` as first written, one pandas column at a time."""
    opens, closes, volumes, traded_closes, traded_volumes = (daily[column].where(daily[column] > 0) for column in ("open", "close", "volume", "traded_close", "traded_volume"))
    scale = traded_volumes / volumes
    ratio = scale / scale.shift()
    move = opens * traded_closes / closes / traded_closes.shift()
    return ratio.where(np.abs(np.log(move * ratio)) < np.abs(np.log(move)), 1.0)


def test_split_ratios_are_those_of_the_rule_in_pandas() -> None:
    before, after = DAYS[:10], DAYS[10:20]
    bars = pd.concat([daily_bars(before, 499.23, volume=46_907_479.0, split=4.0), daily_bars(after, 129.04, volume=225_702_688.0)])
    bars.iloc[3, bars.columns.get_indexer(["volume", "traded_volume"])] = 0.0
    bars.iloc[6, bars.columns.get_indexer(["traded_close"])] = float("nan")
    bars.iloc[15, bars.columns.get_indexer(["open"])] = float("nan")

    assert split_ratios(bars).iloc[10] == pytest.approx(4.0)
    for daily in (bars, bars.iloc[9:11], bars.iloc[3:5], bars.iloc[:1], bars.iloc[:0]):
        pd.testing.assert_series_equal(split_ratios(daily), _split_ratios_in_pandas(daily), check_exact=True)
