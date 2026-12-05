"""A DAY order still unfilled when its session closes is canceled by `BacktestBroker`, as live brokers do."""

from __future__ import annotations

import threading
from datetime import datetime, timedelta
from decimal import Decimal
from zoneinfo import ZoneInfo

import pandas as pd
import pytest
from tests.backtesting.fakes import FakeBacktestDataSource, make_close_indexed_frame

from trading_agent_framework.backtesting.broker import BacktestBroker
from trading_agent_framework.backtesting.clock import BacktestClock
from trading_agent_framework.entities.asset import Asset
from trading_agent_framework.entities.enums import OrderSide, OrderStatus, OrderType, TimeInForce
from trading_agent_framework.entities.order import Order
from trading_agent_framework.utils.clock import MarketSession
from trading_agent_framework.utils.errors import BacktestDataError

AAPL = Asset("AAPL")
NY = ZoneInfo("America/New_York")
DAY1 = datetime(2026, 1, 5, tzinfo=NY)  # a Monday
DAY2 = DAY1 + timedelta(days=1)


def _at(day: datetime, hour: int, minute: int = 0) -> datetime:
    return day.replace(hour=hour, minute=minute)


def _minute_frame() -> pd.DataFrame:
    """Minute bars at 100 for the whole 9:30-16:00 session of both days; none outside it."""
    return pd.concat([make_close_indexed_frame([100.0] * 390, start=_at(day, 9, 31), freq="1min") for day in (DAY1, DAY2)])


def _broker(frame: pd.DataFrame, *, now: datetime, timestep: str = "minute") -> BacktestBroker:
    source = FakeBacktestDataSource()
    source.set_bars(AAPL, frame)
    source.set_sessions([MarketSession(open=_at(day, 9, 30), close=_at(day, 16)) for day in (DAY1, DAY2)])
    clock = BacktestClock(start=now, sessions=[])
    broker = BacktestBroker("momentum", data_source=source, clock=clock, budget=Decimal(10000), timestep=timestep)
    clock.on_advance = broker.on_advance
    return broker


def _advance(broker: BacktestBroker, to: datetime) -> None:
    broker.clock.wait((to - broker.clock.now()).total_seconds(), threading.Event())


def _buy(broker: BacktestBroker, limit: int | None = None, tif: TimeInForce = TimeInForce.DAY) -> Order:
    order_type = OrderType.MARKET if limit is None else OrderType.LIMIT
    limit_price = None if limit is None else Decimal(limit)
    order = Order(strategy_name="momentum", asset=AAPL, side=OrderSide.BUY, quantity=Decimal(1), order_type=order_type, limit_price=limit_price, time_in_force=tif)
    return broker.submit_order(order)


def test_unfilled_day_limit_is_canceled_at_the_close_on_minute_bars() -> None:
    broker = _broker(_minute_frame(), now=_at(DAY1, 10))
    order = _buy(broker, limit=50)

    _advance(broker, _at(DAY1, 16, 1))

    assert order.status is OrderStatus.CANCELED
    assert order in broker.tracker.canceled.snapshot()


def test_day_limit_is_not_filled_by_a_later_day_in_one_clock_jump() -> None:
    frame = _minute_frame()
    frame.loc[frame.index > _at(DAY1, 16), "low"] = 40.0  # only day 2 touches the limit
    broker = _broker(frame, now=_at(DAY1, 10))
    order = _buy(broker, limit=50)

    _advance(broker, _at(DAY2, 16))

    assert order.status is OrderStatus.CANCELED
    assert broker.ledger.fills == []


def test_day_limit_filled_during_the_session_is_not_canceled() -> None:
    broker = _broker(_minute_frame(), now=_at(DAY1, 10))
    order = _buy(broker, limit=100)

    _advance(broker, _at(DAY1, 20))

    assert order.status is OrderStatus.FILL


def test_gtc_limit_survives_the_close() -> None:
    broker = _broker(_minute_frame(), now=_at(DAY1, 10))
    order = _buy(broker, limit=50, tif=TimeInForce.GTC)

    _advance(broker, _at(DAY2, 10))

    assert order.status is OrderStatus.NEW


def test_day_order_on_daily_bars_keeps_filling_at_the_next_open() -> None:
    frame = make_close_indexed_frame([100.0, 110.0], start=_at(DAY1, 16))
    broker = _broker(frame, now=_at(DAY1, 9, 30), timestep="day")
    order = _buy(broker)

    _advance(broker, _at(DAY2, 16))

    assert order.status is OrderStatus.FILL
    assert order.avg_fill_price == Decimal("110.0")


def test_day_order_sent_after_the_close_expires_at_the_next_close() -> None:
    broker = _broker(_minute_frame(), now=_at(DAY1, 16, 5))
    order = _buy(broker, limit=50)

    _advance(broker, _at(DAY1, 16, 6))
    statuses = [order.status]
    _advance(broker, _at(DAY2, 16, 1))
    statuses.append(order.status)

    assert statuses == [OrderStatus.NEW, OrderStatus.CANCELED]


def test_expiry_is_recorded_when_the_clock_passes_the_close_without_a_new_bar() -> None:
    broker = _broker(_minute_frame().loc[: _at(DAY1, 16)], now=_at(DAY1, 10))
    order = _buy(broker, limit=50)

    _advance(broker, _at(DAY1, 16))
    _advance(broker, _at(DAY1, 20))

    assert order.status is OrderStatus.CANCELED


def test_day_order_does_not_fill_on_extended_hours_bars_before_its_session_opens() -> None:
    after_hours = make_close_indexed_frame([40.0] * 5, start=_at(DAY1, 16, 6), freq="1min")
    pre_market = make_close_indexed_frame([40.0] * 5, start=_at(DAY2, 9, 26), freq="1min")  # last one stamped at the open
    regular = make_close_indexed_frame([45.0] * 5, start=_at(DAY2, 9, 31), freq="1min")
    broker = _broker(pd.concat([after_hours, pre_market, regular]), now=_at(DAY1, 16, 5))
    order = _buy(broker, limit=50)

    _advance(broker, _at(DAY2, 9, 30))
    status_at_open = order.status
    _advance(broker, _at(DAY2, 9, 35))

    assert status_at_open is OrderStatus.NEW
    assert [fill.time for fill in broker.ledger.fills] == [_at(DAY2, 9, 31)]


def test_calendar_error_leaves_no_tracked_order(monkeypatch: pytest.MonkeyPatch) -> None:
    broker = _broker(_minute_frame(), now=_at(DAY1, 10))

    def fail(self: FakeBacktestDataSource, start: datetime, end: datetime) -> list[MarketSession]:
        raise BacktestDataError("no calendar")

    monkeypatch.setattr(FakeBacktestDataSource, "sessions", fail)

    with pytest.raises(BacktestDataError):
        _buy(broker)

    assert broker.tracker.get_all_tracked_orders() == []


def test_session_is_looked_up_once_until_it_closes(monkeypatch: pytest.MonkeyPatch) -> None:
    broker = _broker(_minute_frame(), now=_at(DAY1, 10))
    lookups: list[datetime] = []
    real = FakeBacktestDataSource.sessions

    def counting(self: FakeBacktestDataSource, start: datetime, end: datetime) -> list[MarketSession]:
        lookups.append(start)
        return real(self, start, end)

    monkeypatch.setattr(FakeBacktestDataSource, "sessions", counting)

    _buy(broker, limit=50)
    _advance(broker, _at(DAY1, 11))
    _buy(broker, limit=50)
    _advance(broker, _at(DAY1, 16))
    _buy(broker, limit=50)

    assert lookups == [_at(DAY1, 10), _at(DAY1, 16)]


@pytest.mark.parametrize("limit", [50, None])
def test_day_order_sent_in_the_last_minute_never_fills_after_hours_on_minute_bars(limit: int | None) -> None:
    after_hours = make_close_indexed_frame([45.0] * 5, start=_at(DAY1, 16, 1), freq="1min")
    frame = pd.concat([_minute_frame().loc[: _at(DAY1, 16)], after_hours])
    broker = _broker(frame, now=_at(DAY1, 15, 59).replace(second=30))
    order = _buy(broker, limit=limit)

    _advance(broker, _at(DAY1, 16, 5))

    assert order.status is OrderStatus.CANCELED
    assert broker.ledger.fills == []
