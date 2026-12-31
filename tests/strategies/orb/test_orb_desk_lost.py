"""ORB's order desk when an answer, a read or the run itself is lost: directly on a venue and behind a real Janus."""

from __future__ import annotations

import dataclasses
import logging
from collections.abc import Callable, Iterator
from decimal import Decimal as D
from pathlib import Path

import pytest
from tests.fakes import et
from tests.strategies.orb.test_orb_desk import CLOSE, LONG_PICK, SELL, LiveRig, behind_janus

from trading_agent_framework.entities.enums import OrderEvent, OrderIntent, OrderStatus, OrderType
from trading_agent_framework.entities.order import Order
from trading_agent_framework.utils.errors import BrokerError, OrderValidationError

EXIT = et(2026, 9, 1, 15, 59)


@pytest.fixture(params=["direct", "janus"])
def rig(request: pytest.FixtureRequest, tmp_path: Path) -> Iterator[LiveRig]:
    rig = LiveRig(tmp_path)
    ledger = behind_janus(rig, tmp_path) if request.param == "janus" else None
    yield rig
    if ledger is not None:
        ledger.close()


def _lose_once(rig: LiveRig, which: Callable[[Order], bool], error: BaseException | None = None) -> None:
    """The venue accepts the next order `which` picks, but its answer never comes back."""

    def lose(order: Order) -> BaseException | None:
        if not which(order):
            return None
        rig.broker.lose_answer = lambda order: None
        return error or BrokerError("timed out")

    rig.broker.lose_answer = lose


def _entry(order: Order) -> bool:
    return order.intent is OrderIntent.OPEN


def _stop(order: Order) -> bool:
    return order.intent is OrderIntent.CLOSE and order.order_type is OrderType.STOP


def _market(order: Order) -> bool:
    return order.order_type is OrderType.MARKET


def _fill_at_venue(rig: LiveRig, order: Order) -> None:
    """Fill at the venue an order whose answer was lost: no event."""
    remote = next(o for o in rig.broker.remote_orders.values() if o.client_order_id == order.client_order_id)
    assert remote.quantity is not None
    remote.status, remote.filled_quantity, remote.avg_fill_price = OrderStatus.FILL, remote.quantity, D(100)
    rig.broker.move(order, remote.quantity)


def _to_exit(rig: LiveRig) -> None:
    rig.clock.advance((EXIT - rig.clock.now()).total_seconds())


def _count_lookups(rig: LiveRig) -> list[int]:
    lookups: list[int] = []
    pull_orders = rig.broker.pull_orders

    def pull(limit: int = 100) -> list[Order]:
        lookups.append(limit)
        return pull_orders(limit)

    rig.broker.pull_orders = pull
    return lookups


# --- a submit without an answer --------------------------------------------------------


def test_an_entry_accepted_without_an_answer_is_taken_over_by_the_next_check(rig: LiveRig) -> None:
    _lose_once(rig, _entry)
    rig.desk.enter([LONG_PICK])
    entry = rig.broker.submitted[0]
    assert rig.desk.trades == {}
    rig.desk.reconcile()
    assert rig.trade("AAA").entry_order_id == entry.identifier and rig.broker.get_tracked_order(entry.identifier) is entry
    del rig.broker.remote_orders[entry.identifier]  # from here on its events arrive
    rig.broker.fill(entry, D(101))
    rig.deliver()
    assert [stop.quantity for stop in rig.stops()] == [D(4)]


def test_an_entry_filled_without_an_answer_gets_its_stop_at_the_next_check(rig: LiveRig) -> None:
    _lose_once(rig, _entry)
    rig.desk.enter([LONG_PICK])
    _fill_at_venue(rig, rig.broker.submitted[0])
    rig.desk.reconcile()
    assert [(stop.side, stop.quantity) for stop in rig.stops()] == [(SELL, D(4))] and rig.markets() == []


@pytest.mark.parametrize("filled", [False, True])
def test_flatten_ends_an_entry_accepted_without_an_answer(rig: LiveRig, filled: bool) -> None:
    _to_exit(rig)
    _lose_once(rig, _entry)
    rig.desk.enter([LONG_PICK])
    entry = rig.broker.submitted[0]
    if filled:
        _fill_at_venue(rig, entry)
    else:
        cancel = rig.broker.cancel_order

        def cancel_at_venue(order: Order) -> None:
            rig.broker.remote_orders[order.identifier].status = OrderStatus.CANCELED
            cancel(order)

        rig.broker.cancel_order = cancel_at_venue
    rig.desk.flatten(CLOSE)
    assert [order.quantity for order in rig.markets()] == ([D(4)] if filled else [])
    assert rig.broker.canceled == ([] if filled else [entry])
    assert rig.broker.positions == [] and rig.desk.trades == {}


def test_a_stop_accepted_without_an_answer_protects_the_trade(rig: LiveRig) -> None:
    _lose_once(rig, _stop)
    trade = rig.open(LONG_PICK)
    assert trade.stop_order_id == rig.stops()[0].identifier and trade.exit_reason is None
    rig.desk.reconcile()
    assert len(rig.stops()) == 1 and rig.markets() == []


def test_a_close_filled_without_an_answer_is_not_sent_again(rig: LiveRig) -> None:
    rig.open(LONG_PICK)
    _to_exit(rig)
    shown = rig.broker.pull_positions()
    rig.broker.pull_positions = lambda: shown  # the position read is late: it still shows the 4 shares
    _lose_once(rig, _market)
    rig.clock.on_wait = lambda: _fill_at_venue(rig, rig.markets()[0]) if rig.markets() and rig.broker.positions else None
    rig.desk.flatten(CLOSE)
    assert len(rig.markets()) == 1 and rig.broker.positions == [] and rig.desk.trades == {}
    assert rig.rows()[0]["quantity"] == "4"


def test_nothing_is_sent_while_the_outcome_of_the_last_order_is_unknown(rig: LiveRig, monkeypatch: pytest.MonkeyPatch) -> None:
    def fail(limit: int = 100) -> list[Order]:
        raise BrokerError("unavailable")

    _lose_once(rig, _stop)
    with monkeypatch.context() as patch:
        patch.setattr(rig.broker, "pull_orders", fail)
        trade = rig.open(LONG_PICK)
        rig.clock.advance(60)
        rig.desk.reconcile()
        assert trade.stop_order_id is None and len(rig.broker.submitted) == 2
    rig.desk.reconcile()
    assert trade.stop_order_id == rig.stops()[0].identifier and rig.markets() == []


def test_an_order_the_broker_never_got_is_looked_for_during_20_seconds(rig: LiveRig) -> None:
    lookups = _count_lookups(rig)
    rig.broker.refuse = lambda order: BrokerError("connection lost")
    rig.desk.enter([LONG_PICK])
    rig.broker.refuse = lambda order: None
    rig.desk.reconcile()
    rig.clock.advance(20)
    rig.desk.reconcile()
    assert len(lookups) == 2
    rig.desk.reconcile()
    assert len(lookups) == 2 and rig.desk.trades == {} and rig.broker.submitted == []


def test_an_order_refused_before_it_was_sent_is_not_looked_for(rig: LiveRig) -> None:
    lookups = _count_lookups(rig)
    rig.broker.refuse = lambda order: OrderValidationError("bad price")
    rig.desk.enter([LONG_PICK])
    rig.desk.reconcile()
    assert lookups == []


def test_a_refused_stop_is_looked_for_then_the_position_closed_at_once(rig: LiveRig) -> None:
    lookups = _count_lookups(rig)
    rig.broker.refuse = lambda order: BrokerError("price passed") if _stop(order) else None
    rig.desk.enter([LONG_PICK])
    rig.broker.fill(rig.broker.submitted[0], D(101))
    start = rig.clock.now()
    rig.deliver()
    assert len(lookups) >= 1 and len(rig.markets()) == 1 and rig.clock.now() == start


def test_a_stop_refused_by_a_resend_although_it_was_accepted_still_protects(rig: LiveRig) -> None:
    _lose_once(rig, _stop, BrokerError("403: insufficient qty available"))
    trade = rig.open(LONG_PICK)
    assert trade.stop_order_id == rig.stops()[0].identifier and rig.markets() == []


def test_a_stock_whose_entry_is_unknown_is_not_entered_twice(rig: LiveRig) -> None:
    _lose_once(rig, _entry)
    rig.desk.enter([LONG_PICK])
    rig.desk.enter([LONG_PICK])
    assert len(rig.broker.submitted) == 1


def test_a_close_found_after_another_one_was_sent_is_cancelled_and_reported(rig: LiveRig, caplog: pytest.LogCaptureFixture) -> None:
    # The first close got no answer and was not known yet; the second one closed the trade.
    rig.broker.fills_markets = False
    rig.open(LONG_PICK)
    _to_exit(rig)
    _lose_once(rig, _market)
    pull_orders = rig.broker.pull_orders
    rig.broker.pull_orders = lambda limit=100: []

    def fill_the_second() -> None:
        if len(rig.markets()) == 2 and rig.broker.positions:
            rig.broker.fill(rig.markets()[1], D(100))
            rig.broker.pull_orders = pull_orders

    rig.clock.on_wait = fill_the_second
    rig.desk.flatten(CLOSE)
    assert rig.desk.trades == {} and rig.broker.canceled[-1] is rig.markets()[0]
    errors = [record.getMessage() for record in caplog.records if record.levelno == logging.ERROR]
    assert any("AAA" in error and "market sell of 4 shares" in error and "reversed" in error for error in errors)


def test_a_close_found_after_another_one_ended_is_reported(rig: LiveRig, caplog: pytest.LogCaptureFixture) -> None:
    # The second close is over: the trade has no order at work, but fewer shares left than the first one closes.
    rig.broker.fills_markets = False
    trade = rig.open(LONG_PICK)
    trade.exit_reason = "close"
    _to_exit(rig)
    rig.broker.cancel_order(rig.stops()[0])
    rig.deliver()
    _lose_once(rig, _market)
    pull_orders = rig.broker.pull_orders
    rig.broker.pull_orders = lambda limit=100: []
    rig.desk.reconcile()
    rig.desk.reconcile()
    first, second = rig.markets()
    rig.broker.fill(second, D(100), D(3))
    rig.broker.tracker.process_trade_event(second, OrderEvent.CANCELED, total_filled=D(3))
    rig.broker.pull_orders = pull_orders
    rig.deliver()
    rig.desk.reconcile()
    assert first in rig.broker.canceled
    assert any("AAA" in record.getMessage() and "market sell of 4 shares" in record.getMessage() for record in caplog.records if record.levelno == logging.ERROR)


# --- the end of the run during the exit ------------------------------------------------


def _slow_exit(rig: LiveRig) -> None:
    """AAA held behind its stop at 15:59, with cancels that nobody confirms."""
    rig.open(LONG_PICK)
    _to_exit(rig)
    rig.broker.confirms_cancels = False


def test_a_stop_of_the_run_during_the_exit_still_closes_the_position(rig: LiveRig) -> None:
    _slow_exit(rig)

    def stop_the_run() -> None:
        rig.strategy.stop()
        if rig.clock.now() > et(2026, 9, 1, 15, 59, 5):
            rig.broker.pending_cancels.clear()  # the cancel has ended, its event is lost

    rig.clock.on_wait = stop_the_run
    rig.desk.flatten(CLOSE)
    assert len(rig.markets()) == 1 and rig.broker.positions == [] and rig.desk.trades == {}
    assert rig.clock.now() < CLOSE


def test_an_interrupted_exit_closes_the_position_then_ends_the_run(rig: LiveRig) -> None:
    _slow_exit(rig)

    def interrupt_once() -> None:
        rig.clock.on_wait = rig.broker.pending_cancels.clear
        raise KeyboardInterrupt

    rig.clock.on_wait = interrupt_once
    with pytest.raises(KeyboardInterrupt):
        rig.desk.flatten(CLOSE)
    assert len(rig.markets()) == 1 and rig.broker.positions == [] and rig.desk.trades == {}


def test_a_second_interrupt_leaves_at_once_and_says_what_stays_open(rig: LiveRig, caplog: pytest.LogCaptureFixture) -> None:
    _slow_exit(rig)

    def interrupt() -> None:
        raise KeyboardInterrupt

    rig.clock.on_wait = interrupt
    with pytest.raises(KeyboardInterrupt):
        rig.desk.flatten(CLOSE)
    assert rig.clock.now() == EXIT
    error = [record.getMessage() for record in caplog.records if record.levelno == logging.ERROR][-1]
    assert "AAA" in error and "4 shares long" in error


def test_a_close_interrupted_while_it_was_sent_is_found_not_sent_again(rig: LiveRig) -> None:
    rig.open(LONG_PICK)
    _to_exit(rig)
    _lose_once(rig, _market, KeyboardInterrupt())
    rig.clock.on_wait = lambda: _fill_at_venue(rig, rig.markets()[0]) if rig.broker.positions else None
    with pytest.raises(KeyboardInterrupt):
        rig.desk.flatten(CLOSE)
    assert len(rig.markets()) == 1 and rig.broker.positions == [] and rig.desk.trades == {}


# --- reads that fail or come late ------------------------------------------------------


@pytest.mark.parametrize("event_lost", [False, True])
def test_a_partly_filled_entry_is_cancelled_without_the_position(rig: LiveRig, monkeypatch: pytest.MonkeyPatch, event_lost: bool) -> None:
    rig.desk.enter([LONG_PICK])
    entry = rig.broker.submitted[0]
    if event_lost:
        rig.broker.partial_at_venue(entry, D(3), D(101))
    else:
        rig.broker.fill(entry, D(101), D(3))
    rig.deliver()

    def fail() -> None:
        raise BrokerError("unavailable")

    with monkeypatch.context() as patch:
        patch.setattr(rig.broker, "pull_positions", fail)
        patch.setattr(rig.strategy.broker, "pull_positions", fail)
        rig.desk.reconcile()
    assert rig.broker.canceled == [entry]
    if event_lost:
        rig.broker.remote_orders[entry.identifier].status = OrderStatus.CANCELED
    rig.clock.advance(60)
    rig.desk.reconcile()
    assert [stop.quantity for stop in rig.stops() if stop.is_active()] == [D(3)]


def test_an_order_cancelled_a_second_time_gets_20_new_seconds(rig: LiveRig) -> None:
    # The first cancel was rejected long ago: only the second one says how long to wait.
    rig.open(LONG_PICK)
    stop = rig.stops()[0]
    rig.broker.confirms_cancels = False
    rig.desk._cancel(list(rig.desk.trades.values()))
    rig.broker.reject_cancel(stop)
    _to_exit(rig)
    sent: list[float] = []
    refuse = rig.broker.refuse

    def note(order: Order) -> Exception | None:
        sent.append((rig.clock.now() - EXIT).total_seconds())
        return refuse(order)

    rig.broker.refuse = note
    rig.clock.on_wait = rig.broker.pending_cancels.clear
    rig.desk.flatten(CLOSE)
    assert len(sent) == 1 and sent[0] >= 20 and rig.broker.positions == []


def test_an_order_of_unknown_outcome_at_the_deadline_is_reported(rig: LiveRig, caplog: pytest.LogCaptureFixture, monkeypatch: pytest.MonkeyPatch) -> None:
    def fail(limit: int = 100) -> list[Order]:
        raise BrokerError("unavailable")

    _to_exit(rig)
    _lose_once(rig, _entry)
    rig.desk.enter([LONG_PICK])
    monkeypatch.setattr(rig.broker, "pull_orders", fail)
    rig.desk.flatten(CLOSE)
    error = [record.getMessage() for record in caplog.records if record.levelno == logging.ERROR][-1]
    assert "AAA" in error and "check the account" in error


def test_a_cancelled_entry_keeps_the_shares_an_older_answer_does_not_show(rig: LiveRig) -> None:
    rig.desk.enter([LONG_PICK])
    entry = rig.broker.submitted[0]
    rig.broker.fill(entry, D(101), D(3))
    rig.broker.remote_orders[entry.identifier] = dataclasses.replace(entry, filled_quantity=D(1), status=OrderStatus.PARTIAL_FILL)
    rig.broker.tracker.process_trade_event(entry, OrderEvent.CANCELED, total_filled=D(3))
    rig.deliver()
    assert [stop.quantity for stop in rig.stops()] == [D(3)]


def test_shares_a_stop_sold_are_not_forgotten_by_an_older_answer(rig: LiveRig) -> None:
    trade = rig.open(LONG_PICK)
    stop = rig.stops()[0]
    rig.broker.partial_at_venue(stop, D(3), D(100), OrderStatus.CANCELED)
    rig.desk.reconcile()  # nobody confirms the end: the stop is read again
    assert trade.exited == 3
    rig.broker.remote_orders[stop.identifier].filled_quantity = D(1)
    rig.desk.reconcile()
    assert trade.exited == 3
