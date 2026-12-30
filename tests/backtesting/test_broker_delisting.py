"""`BacktestBroker` closes a holding whose stock stopped trading, whatever the data source."""

from __future__ import annotations

import logging
import threading
from collections.abc import Callable
from datetime import UTC, date, datetime, time, timedelta
from decimal import Decimal

import pandas as pd
import pytest
from tests.backtesting.fakes import FakeBacktestDataSource
from tests.fakes import ET, FakeStockHistoricalDataClient, FakeTradingClient, bar_payload, make_alpaca_calendar, weekday_sessions

from trading_agent_framework.backtesting.broker import BacktestBroker
from trading_agent_framework.backtesting.clock import BacktestClock
from trading_agent_framework.backtesting.data.alpaca import AlpacaBacktestData
from trading_agent_framework.backtesting.data.base import BacktestDataSource
from trading_agent_framework.backtesting.data.yahoo import YahooBacktestData
from trading_agent_framework.backtesting.delistings import BANKRUPTCY, LOOKUP_FAILED, MERGER, UNKNOWN, Ending
from trading_agent_framework.entities.asset import Asset
from trading_agent_framework.entities.enums import OrderIntent, OrderSide, OrderStatus, OrderType
from trading_agent_framework.entities.order import Order
from trading_agent_framework.utils.errors import OrderValidationError

BIG = Asset("BIG")
SESSIONS = weekday_sessions(date(2024, 8, 26), 30)
DAYS = [session.open.date() for session in SESSIONS]
LAST = 9  # position of BIG's last session, 2024-09-06


class _Endings:
    """Records each question and always gives the same answer."""

    def __init__(self, ending: Ending) -> None:
        self.ending = ending
        self.calls: list[tuple[str, date, str | None]] = []

    def __call__(self, symbol: str, last_session: date, cik: str | None) -> Ending:
        self.calls.append((symbol, last_session, cik))
        return self.ending


def _frame(days: list[int], close: float = 100.0) -> pd.DataFrame:
    index = pd.DatetimeIndex([SESSIONS[i].close for i in days], name="timestamp")
    return pd.DataFrame({"open": close, "high": close, "low": close, "close": close, "volume": 1000.0}, index=index)


def _fake_source(days: list[int]) -> FakeBacktestDataSource:
    source = FakeBacktestDataSource()
    source.set_bars(BIG, _frame(days))
    return source


def _broker(source: BacktestDataSource, endings: _Endings, *, slippage: str = "0") -> BacktestBroker:
    clock = BacktestClock(start=SESSIONS[0].close, sessions=SESSIONS)
    broker = BacktestBroker("diamonds", data_source=source, clock=clock, budget=Decimal(10000), sessions=SESSIONS, endings=endings, slippage=Decimal(slippage))
    clock.on_advance = broker.on_advance
    return broker


def _advance_to(broker: BacktestBroker, day: int) -> None:
    """Advance one session close at a time, as a daily run does."""
    for session in SESSIONS:
        if broker.clock.now() < session.close <= SESSIONS[day].close:
            broker.clock.wait((session.close - broker.clock.now()).total_seconds(), threading.Event())


def _order(side: OrderSide, *, stop_price: Decimal | None = None) -> Order:
    order_type = OrderType.MARKET if stop_price is None else OrderType.STOP
    return Order(strategy_name="diamonds", asset=BIG, side=side, quantity=Decimal(10), order_type=order_type, stop_price=stop_price)


def _held(source: BacktestDataSource, endings: _Endings, *, slippage: str = "0") -> BacktestBroker:
    """A broker holding 10 BIG bought at 100 on the second session."""
    broker = _broker(source, endings, slippage=slippage)
    broker.submit_order(_order(OrderSide.BUY))
    _advance_to(broker, 1)
    assert [position.quantity for position in broker.pull_positions()] == [Decimal(10)]
    return broker


@pytest.mark.parametrize(("ending", "received"), [(MERGER, 1000), (BANKRUPTCY, 0), (UNKNOWN, 450), (LOOKUP_FAILED, 450)])
def test_a_stopped_holding_is_closed_at_what_its_holder_received(ending: Ending, received: int) -> None:
    endings = _Endings(ending)
    broker = _held(_fake_source(list(range(LAST + 1))), endings)
    cash = broker.get_account().cash

    _advance_to(broker, LAST + 1)

    assert broker.pull_positions() == []
    assert broker.get_account().cash - cash == received
    assert endings.calls == [("BIG", date(2024, 9, 6), None)]
    assert broker.ledger.fills[-1].event_kind == f"delisting: {ending.reason}"
    assert broker.ledger.equity[-1].portfolio_value == cash + received


def test_the_close_has_no_slippage_and_reaches_the_tracker_as_a_filled_sell() -> None:
    broker = _held(_fake_source(list(range(LAST + 1))), _Endings(MERGER), slippage="0.01")

    _advance_to(broker, LAST + 1)

    fill = broker.ledger.fills[-1]
    assert (fill.side, fill.price, fill.trade_cost, fill.trade_slippage) == (OrderSide.SELL, Decimal(100), Decimal(0), Decimal(0))
    order = broker.tracker.get_tracked_order(fill.identifier)
    assert order is not None and order.status is OrderStatus.FILL


@pytest.mark.parametrize(("payout", "gain"), [(Decimal(0), 1000), (Decimal(1), 0)])
def test_a_stopped_short_is_bought_back_at_the_ending_price(payout: Decimal, gain: int) -> None:
    clock = BacktestClock(start=SESSIONS[0].close, sessions=SESSIONS)
    broker = BacktestBroker(
        "orb",
        data_source=_fake_source(list(range(LAST + 1))),
        clock=clock,
        budget=Decimal(10000),
        sessions=SESSIONS,
        endings=_Endings(Ending("test", payout)),
        allow_short=True,
    )
    clock.on_advance = broker.on_advance
    broker.submit_order(Order(strategy_name="orb", asset=BIG, side=OrderSide.SELL, quantity=Decimal(10), intent=OrderIntent.OPEN))

    _advance_to(broker, LAST + 1)

    assert broker.pull_positions() == []
    assert broker.get_account().cash == 10000 + gain
    fill = broker.ledger.fills[-1]
    assert (fill.side, fill.event_kind) == (OrderSide.BUY, "delisting: test")
    order = broker.tracker.get_tracked_order(fill.identifier)
    assert order is not None and order.intent is OrderIntent.CLOSE


def test_nothing_happens_before_the_last_bar_closed() -> None:
    endings = _Endings(BANKRUPTCY)
    broker = _held(_fake_source(list(range(LAST + 1))), endings)

    _advance_to(broker, LAST)

    assert len(broker.pull_positions()) == 1
    assert endings.calls == []


def test_open_orders_are_cancelled_and_new_ones_refused() -> None:
    broker = _held(_fake_source(list(range(LAST + 1))), _Endings(MERGER))
    stop = broker.submit_order(_order(OrderSide.SELL, stop_price=Decimal(50)))

    _advance_to(broker, LAST + 1)

    assert stop.status is OrderStatus.CANCELED
    with pytest.raises(OrderValidationError, match="BIG stopped trading on 2024-09-06"):
        broker.submit_order(_order(OrderSide.BUY))


def test_a_pending_buy_of_a_stock_that_stops_is_cancelled_without_a_lookup() -> None:
    endings = _Endings(MERGER)
    broker = _broker(_fake_source(list(range(LAST + 1))), endings)
    _advance_to(broker, LAST)
    order = broker.submit_order(_order(OrderSide.BUY))

    _advance_to(broker, LAST + 1)

    assert order.status is OrderStatus.CANCELED
    assert broker.get_account().buying_power == 10000
    assert endings.calls == []


def test_a_long_halt_that_ends_is_not_a_delisting() -> None:
    endings = _Endings(MERGER)
    broker = _held(_fake_source([*range(10), *range(25, 30)]), endings)

    _advance_to(broker, 20)
    broker.submit_order(_order(OrderSide.BUY))

    assert len(broker.pull_positions()) == 1
    assert endings.calls == []


@pytest.mark.parametrize(("last", "closed"), [(18, True), (19, False)])
def test_a_stop_in_the_last_10_sessions_keeps_the_last_price(last: int, closed: bool) -> None:
    broker = _held(_fake_source(list(range(last + 1))), _Endings(BANKRUPTCY))

    _advance_to(broker, 29)

    assert (broker.pull_positions() == []) is closed
    assert broker.ledger.equity[-1].portfolio_value == (9000 if closed else 10000)


def test_a_run_without_a_stopped_holding_makes_no_lookup() -> None:
    endings = _Endings(MERGER)
    broker = _held(_fake_source(list(range(30))), endings)

    _advance_to(broker, 29)

    assert endings.calls == []
    assert len(broker.ledger.fills) == 1


def test_each_close_is_logged_once(caplog: pytest.LogCaptureFixture) -> None:
    broker = _held(_fake_source(list(range(LAST + 1))), _Endings(UNKNOWN))

    with caplog.at_level(logging.INFO, logger="trading_agent_framework.backtesting.broker"):
        _advance_to(broker, 20)

    (message,) = [record.getMessage() for record in caplog.records if "stopped trading" in record.getMessage()]
    assert "BIG" in message and "2024-09-06" in message and "unknown" in message and "450" in message


def _yahoo() -> BacktestDataSource:
    def download(symbols: object, **_: object) -> pd.DataFrame:
        days = DAYS[: LAST + 1]
        return pd.DataFrame({"Open": 100.0, "High": 100.0, "Low": 100.0, "Close": 100.0, "Volume": 1000.0}, index=pd.DatetimeIndex(days))

    return YahooBacktestData(SESSIONS[0].open, SESSIONS[-1].close, download=download)


def _alpaca() -> BacktestDataSource:
    trading = FakeTradingClient()
    trading.calendar_response = [make_alpaca_calendar(day.isoformat()) for day in DAYS]
    data = FakeStockHistoricalDataClient()
    midnights = [datetime.combine(day, time(), ET).astimezone(UTC) for day in DAYS[: LAST + 1]]
    data.bars["BIG"] = [bar_payload(midnight.isoformat(), 100.0) for midnight in midnights]
    return AlpacaBacktestData(SESSIONS[0].open - timedelta(hours=1), SESSIONS[-1].close, client=data, trading_client=trading)


@pytest.mark.parametrize("build", [_yahoo, _alpaca])
def test_same_rule_for_every_source(build: Callable[[], BacktestDataSource]) -> None:
    endings = _Endings(BANKRUPTCY)
    broker = _held(build(), endings)

    _advance_to(broker, LAST + 1)

    assert broker.pull_positions() == []
    assert endings.calls == [("BIG", date(2024, 9, 6), None)]


def test_the_broker_knows_the_company_of_a_ticker_at_the_simulated_time(monkeypatch: pytest.MonkeyPatch) -> None:
    source = _fake_source([0])
    monkeypatch.setattr(source, "company_id", lambda asset, at: f"{asset.symbol} {at:%Y-%m-%d}")
    broker = _broker(source, _Endings(BANKRUPTCY))

    assert broker.company_id("BIG") == f"BIG {SESSIONS[0].close:%Y-%m-%d}"


def test_the_broker_knows_the_name_of_a_company_at_the_simulated_time(monkeypatch: pytest.MonkeyPatch) -> None:
    source = _fake_source([0])
    monkeypatch.setattr(source, "company_name", lambda asset, at: f"{asset.symbol} {at:%Y-%m-%d}")
    broker = _broker(source, _Endings(BANKRUPTCY))

    assert broker.company_name("big ") == f"BIG {SESSIONS[0].close:%Y-%m-%d}"


def test_the_broker_knows_the_ticker_of_a_stock_at_the_simulated_time(monkeypatch: pytest.MonkeyPatch) -> None:
    source = _fake_source([0])
    broker = _broker(source, _Endings(BANKRUPTCY))
    assert broker.ticker("big ") == "BIG"  # a source that knows no older ticker

    monkeypatch.setattr(source, "ticker", lambda asset, at: f"{asset.symbol} {at:%Y-%m-%d}")
    assert broker.ticker("BIG") == f"BIG {SESSIONS[0].close:%Y-%m-%d}"
