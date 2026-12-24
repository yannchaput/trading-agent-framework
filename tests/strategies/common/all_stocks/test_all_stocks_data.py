from __future__ import annotations

import threading
from dataclasses import replace
from datetime import date, datetime
from decimal import Decimal
from pathlib import Path
from typing import cast

import pandas as pd
import pytest
from tests.backtesting.fakes import FakeBacktestDataSource
from tests.strategies.common.all_stocks.all_stocks_helpers import market_sessions, weekdays

from trading_agent_framework.backtesting.broker import BacktestBroker
from trading_agent_framework.backtesting.clock import BacktestClock
from trading_agent_framework.backtesting.delistings import MERGER, Ending
from trading_agent_framework.entities.asset import Asset
from trading_agent_framework.entities.enums import OrderSide
from trading_agent_framework.entities.order import Order
from trading_agent_framework.utils.errors import BacktestDataError
from trading_agent_strategies.common.all_stocks.build import AllStocks
from trading_agent_strategies.common.all_stocks.data import AllStocksBacktestData
from trading_agent_strategies.common.all_stocks.listings import Listing
from trading_agent_strategies.common.all_stocks.sec_records import SecRecords
from trading_agent_strategies.common.universe_history import UniverseHistory

BBBY, SPY = Asset("BBBY"), Asset("SPY")
SESSIONS = market_sessions(weekdays(date(2024, 1, 2), date(2024, 3, 29)))
OLD_LAST, NEW_FIRST = date(2024, 1, 19), date(2024, 2, 5)


def _close(day: date) -> datetime:
    return next(session.close for session in SESSIONS if session.open.date() == day)


def _frame(first: date, last: date, price: float) -> pd.DataFrame:
    index = pd.DatetimeIndex([session.close for session in SESSIONS if first <= session.open.date() <= last], name="timestamp")
    return pd.DataFrame(dict.fromkeys(["open", "high", "low", "close", "volume", "traded_close", "traded_volume"], price), index=index)


@pytest.fixture
def source(tmp_path: Path) -> AllStocksBacktestData:
    """BBBY: Bed Bath at 10 until 2024-01-19, then Beyond at 50 from 2024-02-05 (its file also has earlier years)."""
    (tmp_path / "bars").mkdir()
    _frame(SESSIONS[0].open.date(), OLD_LAST, 10.0).to_parquet(tmp_path / "bars" / "BBBY@2023-12-07.parquet")
    _frame(SESSIONS[0].open.date(), SESSIONS[-1].open.date(), 50.0).to_parquet(tmp_path / "bars" / "BBBY.parquet")
    listings = [
        Listing("BBBY", "BBBY", "BBBY", "2", "Beyond", NEW_FIRST, SESSIONS[-1].open.date()),
        Listing("BBBY@2023-12-07", "BBBY@2023-12-07", "BBBY", "1", "Bed Bath", SESSIONS[0].open.date(), OLD_LAST),
    ]
    history = UniverseHistory(date(2024, 4, 1), date(2024, 4, 1), 0, 0.0, 0.0, 63, {})
    inner = FakeBacktestDataSource()
    inner.set_sessions(SESSIONS)
    inner.set_bars(SPY, _frame(SESSIONS[0].open.date(), SESSIONS[-1].open.date(), 400.0))
    return AllStocksBacktestData(SESSIONS[0].open, _close(date(2024, 3, 15)), stocks=AllStocks(history, listings, tmp_path, {}), inner=inner)


def test_bars_come_from_the_company_that_owned_the_ticker(source: AllStocksBacktestData) -> None:
    before, after = source.bars(BBBY, _close(date(2024, 1, 10)), 100, "day"), source.bars(BBBY, _close(date(2024, 2, 7)), 100, "day")

    assert before is not None and after is not None
    assert (set(before.df["close"]), before.df.index[-1]) == ({10.0}, _close(date(2024, 1, 10)))
    assert (set(after.df["close"]), after.df.index[0], len(after.df)) == ({50.0}, _close(NEW_FIRST), 3)


def test_between_two_owners_the_first_ones_bars_are_served(source: AllStocksBacktestData) -> None:
    bars = source.bars(BBBY, _close(date(2024, 1, 30)), 1, "day")

    assert bars is not None and bars.df.index[-1] == _close(OLD_LAST)


def test_two_listings_can_share_one_price_file(source: AllStocksBacktestData) -> None:
    source._listings["BBBY"][1] = replace(source._listings["BBBY"][1], file="BBBY")

    bars = source.bars(BBBY, _close(date(2024, 1, 30)), 100, "day")

    assert bars is not None and (set(bars.df["close"]), bars.df.index[-1]) == ({50.0}, _close(OLD_LAST))


def test_no_bars_before_the_first_owner(source: AllStocksBacktestData) -> None:
    assert source.bars(BBBY, SESSIONS[0].open, 1, "day") is None


def test_a_new_owner_is_unknown_until_its_first_bar_closes(source: AllStocksBacktestData) -> None:
    bars = source.bars(BBBY, SESSIONS[weekdays(date(2024, 1, 2), NEW_FIRST).index(NEW_FIRST)].open, 1, "day")

    assert bars is None or bars.df.index[-1] == _close(OLD_LAST)


def test_unknown_ticker_and_sessions_go_to_the_inner_source(source: AllStocksBacktestData) -> None:
    bars = source.bars(SPY, _close(date(2024, 1, 10)), 1, "day")

    assert bars is not None and bars.df["close"].iloc[-1] == 400.0
    assert source.sessions(SESSIONS[0].open, SESSIONS[1].close) == SESSIONS[:2]


def test_only_unknown_tickers_are_loaded(source: AllStocksBacktestData) -> None:
    source.load([BBBY, SPY], SESSIONS[0].open, SESSIONS[-1].close, "day")

    assert isinstance(source.inner, FakeBacktestDataSource)
    assert source.inner.load_calls == [(SPY,)]


def test_the_loaded_prices_no_longer_depend_on_the_cache(source: AllStocksBacktestData, tmp_path: Path) -> None:
    """Another run can rebuild the cache meanwhile, on another adjustment base."""
    source.load([BBBY], SESSIONS[0].open, SESSIONS[-1].close, "day")
    for path in (tmp_path / "bars").iterdir():
        path.unlink()

    assert source.bars(BBBY, _close(date(2024, 1, 10)), 1, "day") is not None
    assert source.bars(BBBY, _close(date(2024, 2, 7)), 1, "day") is not None


def test_the_name_tells_which_universe(source: AllStocksBacktestData, tmp_path: Path) -> None:
    assert source.name == f"alpaca_{tmp_path.name}"


def test_minute_bars_of_a_listing_are_refused(source: AllStocksBacktestData) -> None:
    with pytest.raises(BacktestDataError, match="BBBY"):
        source.bars(BBBY, _close(date(2024, 1, 10)), 1, "minute")


def test_bars_after_the_window_end_are_not_served(source: AllStocksBacktestData) -> None:
    bars = source.bars(BBBY, SESSIONS[-1].close, 1, "day")

    assert bars is not None and bars.df.index[-1] == _close(date(2024, 3, 15))


def test_last_bar_close_and_company_id_follow_the_owner(source: AllStocksBacktestData) -> None:
    january, march, end = _close(date(2024, 1, 10)), _close(date(2024, 3, 1)), _close(date(2024, 3, 15))

    assert (source.last_bar_close(BBBY, january, end), source.company_id(BBBY, january)) == (_close(OLD_LAST), "1")
    assert (source.last_bar_close(BBBY, march, end), source.company_id(BBBY, march)) == (end, "2")
    assert (source.last_bar_close(SPY, january, end), source.company_id(SPY, january)) == (end, None)


def test_only_a_company_that_lost_the_ticker_is_gone(source: AllStocksBacktestData) -> None:
    january, march = _close(date(2024, 1, 10)), _close(date(2024, 3, 1))

    old, new = source.owner(BBBY, january), source.owner(BBBY, march)
    assert old is not None and new is not None
    assert (old.name, old.gone, new.gone) == ("Bed Bath", True, False)
    assert source.owner(SPY, january) is None


@pytest.mark.parametrize("new_first", [NEW_FIRST, date(2024, 1, 22)])  # two weeks later, or the very next session
def test_a_held_stock_whose_ticker_is_reused_is_closed_at_its_own_price(source: AllStocksBacktestData, new_first: date) -> None:
    source._listings["BBBY"][0] = replace(source._listings["BBBY"][0], first_session=new_first)
    asked = []

    def endings(symbol: str, last_session: date, cik: str | None) -> Ending:
        asked.append((symbol, last_session, cik))
        return MERGER

    sessions = [session for session in SESSIONS if session.close <= _close(date(2024, 3, 15))]
    clock = BacktestClock(start=sessions[0].close, sessions=sessions)
    broker = BacktestBroker("diamonds", data_source=source, clock=clock, budget=Decimal(1000), sessions=sessions, endings=endings)
    clock.on_advance = broker.on_advance
    broker.submit_order(Order(strategy_name="diamonds", asset=BBBY, side=OrderSide.BUY, quantity=Decimal(10)))

    for session in sessions[1:]:
        clock.wait((session.close - clock.now()).total_seconds(), threading.Event())

    assert broker.pull_positions() == []
    assert broker.get_account().cash == 1000
    assert asked == [("BBBY", OLD_LAST, "1")]


class _Records:
    """The SEC knows company 2 under an older name, and nothing of company 1. Company 2 took over the ticker's former company, 9, on 2024-02-08."""

    def name(self, cik: str | None, day: date) -> str | None:
        return "Overstock" if cik == "9" and day == date(2024, 2, 7) else None

    def company_id(self, listing: Listing, day: date) -> str | None:
        return "9" if listing.cik == "2" and day < date(2024, 2, 8) else listing.cik

    def ticker(self, listing: Listing, day: date) -> str:
        return f"{listing.ticker} of {listing.cik}"


def test_a_company_has_the_name_it_reported_under_that_day(source: AllStocksBacktestData) -> None:
    source._records = cast(SecRecords, _Records())

    assert source.company_name(BBBY, _close(date(2024, 2, 7))) == "Overstock"
    assert source.company_name(BBBY, _close(date(2024, 1, 10))) == "Bed Bath"  # no report: the universe's name of a company that is gone
    assert source.company_name(BBBY, _close(date(2024, 2, 8))) is None  # still listed: today's name applies
    assert source.company_name(SPY, _close(date(2024, 2, 7))) is None


def test_without_sec_records_only_a_company_that_is_gone_has_a_name(source: AllStocksBacktestData) -> None:
    assert (source.company_name(BBBY, _close(date(2024, 1, 10))), source.company_name(BBBY, _close(date(2024, 2, 7)))) == ("Bed Bath", None)


def test_a_gone_company_without_sec_id_has_no_name(source: AllStocksBacktestData) -> None:
    """The universe only has its ticker as a name, and a listed company gets none: showing it would tell them apart."""
    source._listings["BBBY"][1] = replace(source._listings["BBBY"][1], cik=None, name="BBBY")

    assert source.company_name(BBBY, _close(date(2024, 1, 10))) is None


def test_the_company_id_is_the_one_of_that_day(source: AllStocksBacktestData) -> None:
    source._records = cast(SecRecords, _Records())

    assert [source.company_id(BBBY, _close(date(2024, 2, day))) for day in (7, 8)] == ["9", "2"]


def test_the_ticker_shown_is_the_one_of_the_owner_of_that_day(source: AllStocksBacktestData) -> None:
    february = _close(date(2024, 2, 7))
    assert source.ticker(BBBY, february) == "BBBY"  # without SEC records

    source._records = cast(SecRecords, _Records())

    assert (source.ticker(BBBY, february), source.ticker(BBBY, _close(date(2024, 1, 10)))) == ("BBBY of 2", "BBBY of 1")
    assert source.ticker(SPY, february) == "SPY"
