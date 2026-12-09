from __future__ import annotations

import dataclasses
import json
from collections.abc import Iterator, Sequence
from datetime import date
from decimal import Decimal
from pathlib import Path

import pytest
from tests.fakes import FakeBroker, FakeClock, et

from trading_agent_framework.brokers.janus.broker import JanusBroker, unallocated
from trading_agent_framework.brokers.janus.ledger import JanusLedger
from trading_agent_framework.entities.account import AccountBalances, DividendActivity
from trading_agent_framework.entities.asset import Asset
from trading_agent_framework.entities.enums import OrderEvent, OrderSide, OrderStatus, OrderType, PositionSide
from trading_agent_framework.entities.order import Order
from trading_agent_framework.entities.position import Position
from trading_agent_framework.utils.errors import BrokerError, JanusRefusedError

AAPL = Asset("AAPL")
MSFT = Asset("MSFT")


class Dividends:
    """A `DividendFetcher` fake: returns `activities` and records each `after` it was called with."""

    def __init__(self) -> None:
        self.activities: list[DividendActivity] = []
        self.calls: list[date | None] = []

    def __call__(self, after: date | None) -> list[DividendActivity]:
        self.calls.append(after)
        return [activity for activity in self.activities if after is None or activity.day > after]


@pytest.fixture
def clock() -> FakeClock:
    return FakeClock(et(2026, 12, 9, 10, 0))


@pytest.fixture
def real(clock: FakeClock) -> FakeBroker:
    real = FakeBroker(clock, "bull_bear")
    real.last_prices = {"AAPL": Decimal(100), "MSFT": Decimal(50)}
    return real


@pytest.fixture
def config(tmp_path: Path) -> Path:
    path = tmp_path / "janus_config-paper.json"
    _write_config(path, {"bull_bear": 1000, "other": 1000})
    return path


@pytest.fixture
def ledger(tmp_path: Path) -> Iterator[JanusLedger]:
    ledger = JanusLedger(tmp_path / "janus_ledger-paper.db")
    yield ledger
    ledger.close()


@pytest.fixture
def dividends() -> Dividends:
    return Dividends()


@pytest.fixture
def broker(real: FakeBroker, ledger: JanusLedger, config: Path, dividends: Dividends) -> JanusBroker:
    return JanusBroker(real, ledger, config, dividends)


def _write_config(path: Path, budgets: dict[str, int]) -> None:
    path.write_text(json.dumps({"strategies": [{"name": name, "budget": budget} for name, budget in budgets.items()]}))


def _buy(quantity: int, asset: Asset = AAPL, limit: int | None = None) -> Order:
    order_type = OrderType.MARKET if limit is None else OrderType.LIMIT
    return Order(strategy_name="bull_bear", asset=asset, side=OrderSide.BUY, order_type=order_type, quantity=Decimal(quantity), limit_price=limit)


def _sell(quantity: int, asset: Asset = AAPL, stop: int | None = None) -> Order:
    order_type = OrderType.MARKET if stop is None else OrderType.STOP
    return Order(strategy_name="bull_bear", asset=asset, side=OrderSide.SELL, order_type=order_type, quantity=Decimal(quantity), stop_price=stop)


def _fill(real: FakeBroker, order: Order, price: int) -> None:
    """Fill `order` through the shared tracker, as the trade stream would."""
    assert order.quantity is not None
    real.tracker.process_trade_event(order, OrderEvent.FILLED, price=Decimal(price), filled_quantity=order.quantity)


def _hold(ledger: JanusLedger, strategy: str, symbol: str, quantity: int, price: int = 100, day: int = 8) -> None:
    """Book a buy filled on 2026-12-`day` straight into the ledger."""
    order = Order(strategy_name=strategy, asset=Asset(symbol), side=OrderSide.BUY, quantity=Decimal(quantity))
    ledger.record_order(strategy, order, et(2026, 12, day, 10, 0))
    with ledger.write_lock():
        ledger.update_order(order.identifier, OrderStatus.FILL, Decimal(quantity), Decimal(price), et(2026, 12, day, 10, 0))


def test_get_account_is_the_slice(broker: JanusBroker, real: FakeBroker) -> None:
    _fill(real, broker.submit_order(_buy(2)), 100)
    real.last_prices["AAPL"] = Decimal(110)

    account = broker.get_account()

    assert account == AccountBalances(cash=Decimal(800), portfolio_value=Decimal(1020), buying_power=Decimal(800))


def test_pull_positions_returns_only_slice_shares(broker: JanusBroker, real: FakeBroker, ledger: JanusLedger) -> None:
    real.positions = [Position("bull_bear", AAPL, Decimal(50), PositionSide.LONG)]
    _hold(ledger, "bull_bear", "AAPL", 2)
    real.last_prices["AAPL"] = Decimal(110)

    [position] = broker.pull_positions()

    assert position.strategy_name == "bull_bear"
    assert position.asset == AAPL
    assert position.quantity == Decimal(2)
    assert position.side == PositionSide.LONG
    assert position.avg_fill_price == Decimal(100)
    assert position.current_price == Decimal(110)
    assert position.market_value == Decimal(220)


def test_buy_within_slice_and_account_is_sent_and_recorded(broker: JanusBroker, real: FakeBroker, ledger: JanusLedger) -> None:
    sent = broker.submit_order(_buy(5, limit=100))

    assert real.submitted == [sent]
    [row] = ledger.open_orders("bull_bear")
    assert (row.identifier, row.symbol, row.side, row.quantity, row.limit_price) == (sent.identifier, "AAPL", "buy", Decimal(5), Decimal(100))


def test_buy_above_slice_cash_refused(broker: JanusBroker, real: FakeBroker, ledger: JanusLedger) -> None:
    with pytest.raises(JanusRefusedError, match=r"bull_bear.*1100.*1000"):
        broker.submit_order(_buy(11, limit=100))

    assert real.submitted == []
    assert ledger.open_orders("bull_bear") == []


def test_buy_counts_own_open_buys(broker: JanusBroker) -> None:
    broker.submit_order(_buy(6, limit=100))

    with pytest.raises(JanusRefusedError, match="open buys"):
        broker.submit_order(_buy(5, limit=100))


def test_open_market_buys_are_valued_at_their_last_prices_in_one_request(broker: JanusBroker, real: FakeBroker, monkeypatch: pytest.MonkeyPatch) -> None:
    real.last_prices.update({"AAPL": Decimal(100), "MSFT": Decimal(50)})
    broker.submit_order(_buy(4))  # $400 at AAPL's last price
    broker.submit_order(_buy(4, MSFT))  # $200 at MSFT's
    requests: list[list[str]] = []
    batched = real.get_last_prices

    def record(assets: Sequence[Asset]) -> dict[Asset, Decimal | None]:
        requests.append([asset.symbol for asset in assets])
        return batched(assets)

    monkeypatch.setattr(real, "get_last_prices", record)

    with pytest.raises(JanusRefusedError, match=r"minus \$600 held by open buys"):
        broker.submit_order(_buy(5, limit=100))
    assert requests == [["AAPL", "MSFT"]]


def test_buy_above_account_buying_power_refused(broker: JanusBroker, real: FakeBroker) -> None:
    real.account = AccountBalances(cash=Decimal(500), portfolio_value=Decimal(2500), buying_power=Decimal(500))

    with pytest.raises(JanusRefusedError, match="account"):
        broker.submit_order(_buy(6, limit=100))
    assert real.submitted == []


def test_unpriced_buy_refused(broker: JanusBroker, real: FakeBroker) -> None:
    real.last_prices.clear()

    with pytest.raises(JanusRefusedError, match="price"):
        broker.submit_order(_buy(1))


def test_notional_buy_costs_its_notional(broker: JanusBroker) -> None:
    order = Order(strategy_name="bull_bear", asset=AAPL, side=OrderSide.BUY, notional=Decimal(600))
    broker.submit_order(order)

    with pytest.raises(JanusRefusedError):
        broker.submit_order(Order(strategy_name="bull_bear", asset=AAPL, side=OrderSide.BUY, notional=Decimal(500)))


def test_sell_more_than_held_refused(broker: JanusBroker, real: FakeBroker, ledger: JanusLedger) -> None:
    _hold(ledger, "bull_bear", "AAPL", 2)
    broker.submit_order(_sell(1, stop=90))  # a protective stop reserves its share

    with pytest.raises(JanusRefusedError, match=r"holds 2.*1 .*open sells"):
        broker.submit_order(_sell(2))
    assert len(real.submitted) == 1


def test_sell_of_unheld_symbol_refused(broker: JanusBroker) -> None:
    with pytest.raises(JanusRefusedError):
        broker.submit_order(_sell(1))


def test_notional_sell_refused(broker: JanusBroker, ledger: JanusLedger) -> None:
    _hold(ledger, "bull_bear", "AAPL", 2)

    with pytest.raises(JanusRefusedError, match="notional"):
        broker.submit_order(Order(strategy_name="bull_bear", asset=AAPL, side=OrderSide.SELL, notional=Decimal(50)))


def test_broker_error_on_send_records_nothing(broker: JanusBroker, real: FakeBroker, ledger: JanusLedger, monkeypatch: pytest.MonkeyPatch) -> None:
    def fail(order: Order) -> Order:
        raise BrokerError("Alpaca said no")

    monkeypatch.setattr(real, "_submit_order", fail)

    with pytest.raises(BrokerError, match="Alpaca said no"):
        broker.submit_order(_buy(1))
    assert ledger.open_orders("bull_bear") == []


def test_fill_synced_from_tracker_before_reads(broker: JanusBroker, real: FakeBroker, ledger: JanusLedger) -> None:
    order = broker.submit_order(_buy(3, limit=100))
    real.tracker.process_trade_event(order, OrderEvent.PARTIALLY_FILLED, price=Decimal(98), filled_quantity=Decimal(1))
    real.tracker.process_trade_event(order, OrderEvent.PARTIALLY_FILLED, price=Decimal(101), filled_quantity=Decimal(1))

    assert broker.get_account().cash == Decimal(801)  # 1000 - 98 - 101
    [row] = ledger.open_orders("bull_bear")
    assert (row.status, row.filled_quantity, row.avg_fill_price) == ("partial_fill", Decimal(2), Decimal("99.5"))


def test_sync_reads_untracked_open_rows_from_the_broker(broker: JanusBroker, real: FakeBroker, ledger: JanusLedger) -> None:
    order = _buy(2)
    ledger.record_order("bull_bear", order, et(2026, 12, 8, 10, 0))
    real.remote_orders[order.identifier] = dataclasses.replace(order, status=OrderStatus.FILL, filled_quantity=Decimal(2), avg_fill_price=Decimal(100))

    assert broker.get_account().cash == Decimal(800)
    assert ledger.open_orders("bull_bear") == []


def test_sync_refuses_a_fill_without_a_price(broker: JanusBroker, real: FakeBroker, ledger: JanusLedger) -> None:
    order = _buy(2)
    ledger.record_order("bull_bear", order, et(2026, 12, 8, 10, 0))
    real.remote_orders[order.identifier] = dataclasses.replace(order, status=OrderStatus.FILL, filled_quantity=Decimal(2))

    with pytest.raises(BrokerError, match="no fill price"):
        broker.get_account()
    assert len(ledger.open_orders("bull_bear")) == 1


def test_modify_moves_the_ledger_row_to_the_replacement(broker: JanusBroker, real: FakeBroker, ledger: JanusLedger) -> None:
    order = broker.submit_order(_buy(2, limit=100))

    replacement = broker.modify_order(order, limit_price=Decimal(99))

    assert real.modified == [(order, Decimal(99), None)]
    [row] = ledger.open_orders("bull_bear")
    assert (row.identifier, row.limit_price) == (replacement.identifier, Decimal(99))


def test_modify_books_a_fill_that_landed_just_before_the_replace(broker: JanusBroker, real: FakeBroker, ledger: JanusLedger, config: Path) -> None:
    _write_config(config, {"bull_bear": 10000, "other": 1000})
    order = broker.submit_order(_buy(100, limit=50))
    real.tracker.process_trade_event(order, OrderEvent.PARTIALLY_FILLED, price=Decimal(50), filled_quantity=Decimal(40))
    assert broker.get_account().cash == Decimal(8000)
    # 20 more shares filled at the broker before the replace; their event has not reached the tracker.
    real.remote_orders[order.identifier] = dataclasses.replace(order, status=OrderStatus.PARTIAL_FILL, filled_quantity=Decimal(60), avg_fill_price=Decimal(50))

    broker.modify_order(order, limit_price=Decimal(49))

    assert ledger.cash_flow("bull_bear") == Decimal(-3000)


def test_modify_keeps_the_synced_fill_when_the_old_order_cannot_be_read(broker: JanusBroker, real: FakeBroker, ledger: JanusLedger) -> None:
    order = broker.submit_order(_buy(5, limit=100))
    real.tracker.process_trade_event(order, OrderEvent.PARTIALLY_FILLED, price=Decimal(100), filled_quantity=Decimal(2))

    broker.modify_order(order, limit_price=Decimal(99))

    assert ledger.cash_flow("bull_bear") == Decimal(-200)


def test_modify_books_the_replacement_when_the_old_order_read_fails(
    broker: JanusBroker, real: FakeBroker, ledger: JanusLedger, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    order = broker.submit_order(_buy(5, limit=100))

    def fail(identifier: str) -> Order | None:
        raise BrokerError("network down")

    monkeypatch.setattr(real, "pull_order", fail)

    replacement = broker.modify_order(order, limit_price=Decimal(99))

    [row] = ledger.open_orders("bull_bear")
    assert (row.identifier, row.limit_price) == (replacement.identifier, Decimal(99))
    assert f"Janus: could not re-read replaced order {order.identifier}" in caplog.text


def test_modify_keeps_the_synced_fill_when_the_old_order_has_no_fill_price(broker: JanusBroker, real: FakeBroker, ledger: JanusLedger, caplog: pytest.LogCaptureFixture) -> None:
    order = broker.submit_order(_buy(5, limit=100))
    real.remote_orders[order.identifier] = dataclasses.replace(order, status=OrderStatus.PARTIAL_FILL, filled_quantity=Decimal(3))

    broker.modify_order(order, limit_price=Decimal(99))

    assert ledger.cash_flow("bull_bear") == Decimal(0)
    assert "no fill price" in caplog.text


def test_close_position_sells_only_the_slice_shares(broker: JanusBroker, real: FakeBroker, ledger: JanusLedger) -> None:
    real.positions = [Position("bull_bear", AAPL, Decimal(50), PositionSide.LONG)]
    _hold(ledger, "bull_bear", "AAPL", 2)

    sold = broker.close_position(AAPL)
    assert sold is not None
    assert (sold.side, sold.asset, sold.quantity) == (OrderSide.SELL, AAPL, Decimal(2))
    assert real.closed == []

    real.tracker.process_trade_event(sold, OrderEvent.CANCELED)
    half = broker.close_position(AAPL, Decimal("0.5"))
    assert half is not None
    assert half.quantity == Decimal(1)

    assert broker.close_position(MSFT) is None


def test_close_all_positions_cancels_own_orders_then_sells_each_holding(broker: JanusBroker, real: FakeBroker, ledger: JanusLedger) -> None:
    _hold(ledger, "bull_bear", "AAPL", 2)
    _hold(ledger, "bull_bear", "MSFT", 3)
    _hold(ledger, "other", "MSFT", 7)
    buy = broker.submit_order(_buy(1, limit=90))

    closed = broker.close_all_positions()

    assert real.canceled == [buy]
    assert [(o.side, o.asset, o.quantity) for o in closed] == [(OrderSide.SELL, AAPL, Decimal(2)), (OrderSide.SELL, MSFT, Decimal(3))]
    assert real.close_all_calls == []


def test_close_all_positions_skips_a_symbol_whose_stop_is_still_cancelling(broker: JanusBroker, real: FakeBroker, ledger: JanusLedger) -> None:
    _hold(ledger, "bull_bear", "AAPL", 2)
    _hold(ledger, "bull_bear", "MSFT", 3)
    stop = broker.submit_order(_sell(2, stop=90))

    closed = broker.close_all_positions()

    assert real.canceled == [stop]  # the cancel has not landed: AAPL's shares are still reserved
    assert [(o.asset, o.quantity) for o in closed] == [(MSFT, Decimal(3))]


def test_close_all_positions_sells_a_holding_once_its_stop_cancel_lands(broker: JanusBroker, real: FakeBroker, ledger: JanusLedger) -> None:
    _hold(ledger, "bull_bear", "AAPL", 10)
    stop = broker.submit_order(_sell(10, stop=90))
    real.remote_orders[stop.identifier] = dataclasses.replace(stop, status=OrderStatus.CANCELED)

    closed = broker.close_all_positions()

    assert real.canceled == [stop]
    assert [(o.side, o.asset, o.quantity) for o in closed] == [(OrderSide.SELL, AAPL, Decimal(10))]


def test_modify_raising_a_buy_limit_beyond_the_slice_refused(broker: JanusBroker, real: FakeBroker, ledger: JanusLedger) -> None:
    order = broker.submit_order(_buy(10, limit=100))

    with pytest.raises(JanusRefusedError, match="500"):
        broker.modify_order(order, limit_price=Decimal(150))
    assert real.modified == []

    replacement = broker.modify_order(order, limit_price=Decimal(90))
    assert [row.identifier for row in ledger.open_orders("bull_bear")] == [replacement.identifier]


def test_modify_raising_a_buy_limit_within_the_slice_passes(broker: JanusBroker, real: FakeBroker) -> None:
    order = broker.submit_order(_buy(5, limit=100))

    broker.modify_order(order, limit_price=Decimal(150))

    assert real.modified == [(order, Decimal(150), None)]


@pytest.mark.parametrize("text", [None, "{"])
def test_buy_refused_when_strategy_removed_from_config(broker: JanusBroker, real: FakeBroker, config: Path, text: str | None) -> None:
    if text is None:
        _write_config(config, {"other": 1000})
    else:
        config.write_text(text)

    with pytest.raises(JanusRefusedError, match=str(config)):
        broker.submit_order(_buy(1))
    assert real.submitted == []


def test_budget_raise_takes_effect_without_restart(broker: JanusBroker, config: Path) -> None:
    with pytest.raises(JanusRefusedError):
        broker.submit_order(_buy(11, limit=100))

    _write_config(config, {"bull_bear": 2000, "other": 1000})

    broker.submit_order(_buy(11, limit=100))


def test_budget_raised_beyond_the_account_is_refused(real: FakeBroker, ledger: JanusLedger, config: Path, dividends: Dividends) -> None:
    real.account = AccountBalances(cash=Decimal(10000), portfolio_value=Decimal(10000), buying_power=Decimal(10000))
    _write_config(config, {"bull_bear": 5000, "other": 3000})
    broker = JanusBroker(real, ledger, config, dividends)

    _write_config(config, {"bull_bear": 50000, "other": 3000})
    with pytest.raises(JanusRefusedError, match=str(config)):
        broker.submit_order(_buy(1, limit=100))
    assert real.submitted == []

    _write_config(config, {"bull_bear": 6000, "other": 3000})
    broker.submit_order(_buy(1, limit=100))
    assert len(real.submitted) == 1


def test_dividends_booked_once_per_session_by_shares(broker: JanusBroker, ledger: JanusLedger, clock: FakeClock, dividends: Dividends) -> None:
    _hold(ledger, "bull_bear", "AAPL", 2)
    _hold(ledger, "other", "AAPL", 1)
    dividends.activities = [DividendActivity("div-1", "AAPL", date(2026, 12, 9), Decimal(3))]

    assert broker.get_account().cash == Decimal(802)
    broker.get_account()
    assert dividends.calls == [date(2026, 12, 7)]  # from the ledger's first order day (12-08)

    clock.advance(24 * 3600)
    broker.get_account()
    assert dividends.calls == [date(2026, 12, 7), date(2026, 12, 8)]  # the day before: a same-day dividend posted later is still read
    assert ledger.dividends("other") == [(date(2026, 12, 9), Decimal(1))]


def test_dividend_split_by_the_account_shares_leaves_the_rest_unallocated(broker: JanusBroker, real: FakeBroker, ledger: JanusLedger, dividends: Dividends) -> None:
    real.positions = [Position("bull_bear", AAPL, Decimal(50), PositionSide.LONG)]
    _hold(ledger, "bull_bear", "AAPL", 2)
    dividends.activities = [DividendActivity("div-1", "AAPL", date(2026, 12, 9), Decimal(25))]

    broker.get_account()

    assert ledger.dividends("bull_bear") == [(date(2026, 12, 9), Decimal(1))]


def test_dividend_posted_later_on_a_booked_day_is_booked(broker: JanusBroker, ledger: JanusLedger, clock: FakeClock, dividends: Dividends) -> None:
    _hold(ledger, "bull_bear", "AAPL", 2)
    _hold(ledger, "bull_bear", "MSFT", 4)
    dividends.activities = [DividendActivity("div-1", "AAPL", date(2026, 12, 9), Decimal(2))]
    broker.get_account()

    dividends.activities.append(DividendActivity("div-2", "MSFT", date(2026, 12, 9), Decimal(4)))
    clock.advance(24 * 3600)
    broker.get_account()

    assert ledger.dividends("bull_bear") == [(date(2026, 12, 9), Decimal(2)), (date(2026, 12, 9), Decimal(4))]


def test_dividends_paid_before_janus_are_not_given_to_a_later_buyer(broker: JanusBroker, real: FakeBroker, ledger: JanusLedger, clock: FakeClock, dividends: Dividends) -> None:
    spy = Asset("SPY")
    real.last_prices["SPY"] = Decimal(10)
    real.positions = [Position("bull_bear", spy, Decimal(50), PositionSide.LONG)]
    dividends.activities = [DividendActivity("div-old", "SPY", date(2025, 6, 30), Decimal(480))]
    _fill(real, broker.submit_order(_buy(50, asset=spy)), 10)

    clock.advance(24 * 3600)
    broker.get_account()

    assert ledger.dividends("bull_bear") == []
    assert None not in dividends.calls
    assert dividends.calls[-1] == date(2026, 12, 8)  # from the ledger's first order day (12-09)


def test_a_dividend_dated_before_a_strategy_first_fill_gives_it_nothing(broker: JanusBroker, real: FakeBroker, ledger: JanusLedger, dividends: Dividends) -> None:
    _hold(ledger, "other", "MSFT", 1)  # an older order: the fetch starts on 12-08
    real.positions = [Position("bull_bear", AAPL, Decimal(2), PositionSide.LONG)]
    dividends.activities = [DividendActivity("div-1", "AAPL", date(2026, 12, 8), Decimal(2))]
    _hold(ledger, "bull_bear", "AAPL", 2, day=9)

    broker.get_account()

    assert ledger.dividends("bull_bear") == []


def test_a_dividend_dated_after_the_first_fill_is_split(broker: JanusBroker, real: FakeBroker, ledger: JanusLedger, clock: FakeClock, dividends: Dividends) -> None:
    real.positions = [Position("bull_bear", AAPL, Decimal(4), PositionSide.LONG)]
    _fill(real, broker.submit_order(_buy(2)), 100)
    dividends.activities = [DividendActivity("div-1", "AAPL", date(2026, 12, 10), Decimal(4))]

    clock.advance(24 * 3600)
    broker.get_account()

    assert ledger.dividends("bull_bear") == [(date(2026, 12, 10), Decimal(2))]


def test_no_dividend_fetch_before_the_first_order(broker: JanusBroker, dividends: Dividends) -> None:
    broker.get_account()

    assert dividends.calls == []


def test_a_failed_dividend_fetch_blocks_no_order_and_is_retried(real: FakeBroker, ledger: JanusLedger, config: Path) -> None:
    calls = []

    def failing(after: date) -> list[DividendActivity]:
        calls.append(after)
        raise BrokerError("activities timed out")

    broker = JanusBroker(real, ledger, config, failing)
    _hold(ledger, "bull_bear", "AAPL", 2)

    assert broker.submit_order(_sell(1)) in real.submitted
    assert broker.get_account().cash == Decimal(800)
    assert len(calls) == 2  # not marked done: every call tries again


def test_dividends_are_fetched_outside_the_ledger_lock(real: FakeBroker, ledger: JanusLedger, config: Path) -> None:
    in_transaction = []

    def fetch(after: date) -> list[DividendActivity]:
        in_transaction.append(ledger._conn.in_transaction)
        return []

    _hold(ledger, "bull_bear", "AAPL", 2)
    JanusBroker(real, ledger, config, fetch).submit_order(_sell(1))

    assert in_transaction == [False]


def test_unallocated(real: FakeBroker, ledger: JanusLedger) -> None:
    real.account = AccountBalances(cash=Decimal(2500), portfolio_value=Decimal(2500), buying_power=Decimal(2500))

    assert unallocated(real, ledger, {"bull_bear": Decimal(1000), "other": Decimal(1000)}) == Decimal(500)


def test_unallocated_values_slice_shares_at_the_last_price(real: FakeBroker, ledger: JanusLedger) -> None:
    real.account = AccountBalances(cash=Decimal(2000), portfolio_value=Decimal(2500), buying_power=Decimal(2000))
    _hold(ledger, "bull_bear", "AAPL", 2)
    real.last_prices["AAPL"] = Decimal(150)

    assert unallocated(real, ledger, {"bull_bear": Decimal(1000), "other": Decimal(1000)}) == Decimal(400)


def test_market_data_and_streams_forward_to_real(broker: JanusBroker, real: FakeBroker) -> None:
    real.news = object()

    assert broker.name == "janus"
    assert broker.tracker is real.tracker
    assert broker.get_last_price(AAPL) == Decimal(100)
    assert broker.get_last_prices([MSFT]) == {MSFT: Decimal(50)}
    assert broker.get_quote(AAPL) is None
    assert broker.get_bars([AAPL], 5) == {}
    assert real.bars_calls == [(("AAPL",), 5, "day", True)]
    assert broker.news_provider() is real.news
    broker.start_stream()
    broker.sync_open_orders()
    broker.stop_stream()
    assert real.calls == ["start_stream", "sync_open_orders", "stop_stream"]


def test_order_lookups_and_cancel_forward_to_real(broker: JanusBroker, real: FakeBroker) -> None:
    order = _buy(1)
    real.remote_orders[order.identifier] = order

    assert broker.pull_order(order.identifier) is order
    assert broker.pull_orders() == [order]
    broker.cancel_order(order)
    assert real.canceled == [order]
    broker.settle_unknown_orders()
    broker.refresh_order(order)


def test_template_hooks_are_unreachable(broker: JanusBroker) -> None:
    with pytest.raises(NotImplementedError):
        broker._conform_order(_buy(1))
    with pytest.raises(NotImplementedError):
        broker._submit_order(_buy(1))
