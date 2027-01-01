"""ORB's order desk when an answer, a read or the run itself is lost: directly on a venue and behind a real Janus."""

from __future__ import annotations

import collections
import dataclasses
import itertools
import logging
from collections.abc import Callable, Iterator
from datetime import timedelta
from decimal import Decimal as D
from pathlib import Path

import pytest
from tests.fakes import et
from tests.strategies.orb.test_orb_desk import CLOSE, LONG_PICK, SELL, SHORT_PICK, LiveRig, behind_janus

from trading_agent_framework.entities.enums import OrderEvent, OrderIntent, OrderStatus, OrderType
from trading_agent_framework.entities.order import Order
from trading_agent_framework.utils.errors import BrokerError, BrokerRefusedError, OrderValidationError
from trading_agent_strategies.common.opening.bars import Pick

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


def test_after_a_refused_stop_the_position_is_closed_at_once(rig: LiveRig) -> None:
    lookups = _count_lookups(rig)
    rig.broker.refuse = lambda order: BrokerRefusedError("price passed") if _stop(order) else None
    rig.desk.enter([LONG_PICK])
    rig.broker.fill(rig.broker.submitted[0], D(101))
    start = rig.clock.now()
    rig.deliver()
    assert lookups == [] and len(rig.markets()) == 1 and rig.clock.now() == start


@pytest.mark.parametrize("pick", [LONG_PICK, SHORT_PICK])
def test_a_stop_that_a_failed_read_kept_back_is_sent_after_all(rig: LiveRig, monkeypatch: pytest.MonkeyPatch, pick: Pick) -> None:
    check = rig.strategy._check_short_rules
    failures = [BrokerError("the positions cannot be read")]

    def check_or_fail(order: Order) -> None:
        if _stop(order) and failures:
            raise failures.pop()
        check(order)

    monkeypatch.setattr(rig.strategy, "_check_short_rules", check_or_fail)
    trade = rig.open(pick)
    assert failures == [] and [stop.quantity for stop in rig.stops()] == [D(4)] and rig.markets() == []
    assert trade.stop_order_id == rig.stops()[0].identifier and trade.exit_reason is None


def _lose_the_stop(rig: LiveRig, monkeypatch: pytest.MonkeyPatch, pick: Pick) -> Order:
    """The stop is accepted without an answer and nothing shows it: neither the list of orders, nor later the positions."""
    monkeypatch.setattr(rig.broker, "pull_orders", lambda limit=100: [])
    _lose_once(rig, _stop)
    rig.desk.enter([pick])
    rig.broker.fill(rig.broker.submitted[0], pick.entry)
    rig.deliver()
    return rig.stops()[0]


@pytest.mark.parametrize("pick", [LONG_PICK, SHORT_PICK])
def test_nothing_is_sent_while_a_stop_may_have_been_accepted(rig: LiveRig, monkeypatch: pytest.MonkeyPatch, pick: Pick) -> None:
    """The hidden stop fills: a close or a second stop would reverse the position."""
    pull_orders, shown = rig.broker.pull_orders, rig.broker.pull_positions
    stop = _lose_the_stop(rig, monkeypatch, pick)
    before = shown()
    _fill_at_venue(rig, stop)
    monkeypatch.setattr(rig.broker, "pull_positions", lambda: before)  # late too
    rig.clock.advance(19)
    rig.desk.reconcile()
    assert rig.markets() == [] and len(rig.stops()) == 1

    monkeypatch.setattr(rig.broker, "pull_orders", pull_orders)
    monkeypatch.setattr(rig.broker, "pull_positions", shown)
    rig.desk.reconcile()
    rig.desk.reconcile()
    assert rig.desk.trades == {} and rig.markets() == [] and len(rig.stops()) == 1 and rig.broker.positions == []


def test_a_stop_that_never_arrived_is_sent_again_after_20_seconds(rig: LiveRig) -> None:
    rig.broker.refuse = lambda order: BrokerError("connection lost") if _stop(order) else None
    trade = rig.open(LONG_PICK)
    rig.broker.refuse = lambda order: None
    rig.clock.advance(20)
    rig.desk.reconcile()
    assert [stop.quantity for stop in rig.stops()] == [D(4)] and rig.markets() == []
    assert trade.stop_order_id == rig.stops()[0].identifier and trade.exit_reason is None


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
    trade = rig.open(LONG_PICK)
    stop = rig.stops()[0]
    rig.broker.confirms_cancels = False
    rig.desk._cancel([trade], 0)
    rig.broker.reject_cancel(stop)
    rig.clock.advance(60)
    rig.desk._cancel([trade], 0)
    rig.clock.advance(19)
    rig.desk.reconcile()
    assert trade.stop_order_id == stop.identifier and len(rig.stops()) == 1
    rig.broker.pending_cancels.clear()
    rig.clock.advance(1)
    rig.desk.reconcile()
    assert len(rig.stops()) == 2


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


# --- the exit: strong, but light on the broker -------------------------------------------


def _twenty(rig: LiveRig, count: int = 20) -> list[str]:
    symbols = [f"S{number:02d}" for number in range(count)]
    rig.broker.last_prices = dict.fromkeys(symbols, D(100))
    for symbol in symbols:
        rig.open(dataclasses.replace(LONG_PICK, symbol=symbol, quantity=D(1)))
    return symbols


def test_five_lost_orders_cost_one_list_request_a_pass(rig: LiveRig) -> None:
    _twenty(rig, 5)
    lookups = _count_lookups(rig)
    rig.broker.refuse = lambda order: BrokerError("refused") if _market(order) else None
    _to_exit(rig)
    seen: list[int] = []
    rig.clock.on_wait = lambda: seen.append(len(lookups))
    rig.desk.flatten(CLOSE)
    assert max(after - before for before, after in itertools.pairwise(seen)) == 1 and len(lookups) >= 5
    lookups.clear()
    rig.desk.reconcile()
    assert len(lookups) == 1


@pytest.mark.parametrize("refused", [0, 5])
def test_the_exit_of_twenty_positions_stays_well_below_the_request_limit(rig: LiveRig, refused: int) -> None:
    symbols = _twenty(rig)
    requests: list[str] = []

    def count(name: str) -> None:
        call = getattr(rig.broker, name)

        def counted(*args: object, **kwargs: object) -> object:
            requests.append(name)
            return call(*args, **kwargs)

        setattr(rig.broker, name, counted)

    for name in ("pull_order", "pull_orders", "pull_positions", "submit_order", "cancel_order"):
        count(name)
    rig.broker.refuse = lambda order: BrokerError("refused") if _market(order) and order.asset.symbol in symbols[:refused] else None
    _to_exit(rig)
    rig.desk.flatten(CLOSE)
    assert len(rig.desk.trades) == refused
    assert len(requests) <= (160 if refused else 85), collections.Counter(requests)


def test_one_slow_cancel_does_not_hold_back_the_other_closes(rig: LiveRig) -> None:
    rig.open(LONG_PICK)
    rig.open(SHORT_PICK)
    slow, cancel = rig.stops()[0], rig.broker.cancel_order
    _to_exit(rig)

    def cancel_but_one(order: Order) -> None:
        rig.broker.confirms_cancels = order is not slow
        cancel(order)

    rig.broker.cancel_order = cancel_but_one
    sent: list[tuple[str, float]] = []
    start, submit = rig.clock.now(), rig.broker._submit_order

    def timed(order: Order) -> Order:
        sent.append((order.asset.symbol, (rig.clock.now() - start).total_seconds()))
        return submit(order)

    rig.broker._submit_order = timed
    rig.desk.flatten(CLOSE)
    assert dict(reversed(sent))["BBB"] <= 2


def test_the_exit_closes_as_soon_as_the_cancel_reads_as_done(rig: LiveRig) -> None:
    # Its event is lost. Should the stop still work after all, the broker refuses the close and the next pass tries again.
    rig.open(LONG_PICK)
    _to_exit(rig)
    start = rig.clock.now()
    rig.broker.confirms_cancels = False
    rig.clock.on_wait = rig.broker.pending_cancels.clear  # done, but nobody says so
    rig.desk.flatten(CLOSE)
    assert rig.desk.trades == {} and (rig.clock.now() - start).total_seconds() <= 10


def test_the_exit_tries_until_five_seconds_before_the_close(rig: LiveRig) -> None:
    rig.open(LONG_PICK)
    _to_exit(rig)
    rig.broker.refuse = lambda order: BrokerError("halted") if _market(order) and rig.clock.now() < CLOSE - timedelta(seconds=12) else None
    rig.desk.flatten(CLOSE)
    assert rig.desk.trades == {} and rig.clock.now() <= CLOSE - timedelta(seconds=5)


def test_an_order_that_ended_with_an_event_is_not_asked_about(rig: LiveRig, monkeypatch: pytest.MonkeyPatch) -> None:
    trade = rig.open(LONG_PICK)
    stop = rig.stops()[0]
    rig.broker.fill(stop, D(100), D(1))
    rig.broker.cancel_order(stop)
    monkeypatch.setattr(rig.broker, "pull_order", lambda identifier: pytest.fail("the event carries every share filled"))
    rig.deliver()
    assert trade.exited == 1 and trade.stop_order_id is None


@pytest.mark.parametrize(("pick", "now"), [(LONG_PICK, "short"), (SHORT_PICK, "long")])
def test_too_many_closed_shares_are_reported_as_what_they_are(rig: LiveRig, caplog: pytest.LogCaptureFixture, pick: Pick, now: str) -> None:
    trade = rig.open(pick)
    trade.exits["twice"] = (D(5), D(500))
    trade.stop_order_id = None
    rig.desk.report_unfinished()
    message = caplog.records[-1].getMessage()
    assert f"now {now} 1 shares of {pick.symbol}" in message and "by hand" in message and "next open" not in message
    rig.desk._settle(trade)
    assert message.split("]")[-1] in caplog.records[-2].getMessage() + caplog.records[-1].getMessage()


def test_an_end_read_once_is_not_doubted_by_an_older_second_answer(rig: LiveRig, monkeypatch: pytest.MonkeyPatch) -> None:
    # The close traded 3 shares and ended, without an event. Left open in the tracker, it would forbid the close of the last share for good.
    rig.broker.fills_markets = False
    trade = rig.open(LONG_PICK)
    trade.exit_reason = "close"
    rig.broker.cancel_order(rig.stops()[0])
    rig.deliver()
    rig.desk.reconcile()
    close = rig.markets()[0]
    rig.broker.partial_at_venue(close, D(3), D(100), OrderStatus.EXPIRED)
    fresh, older = rig.broker.remote_orders[close.identifier], dataclasses.replace(close, filled_quantity=D(0), status=OrderStatus.NEW)
    answers = iter([fresh])
    monkeypatch.setattr(rig.broker, "pull_order", lambda identifier: next(answers, older))
    rig.desk.reconcile()
    assert [order.quantity for order in rig.markets()] == [D(4), D(1)]


def _sent_at(rig: LiveRig) -> list[float]:
    """The seconds after 15:59 at which the desk sends an order, refused ones included."""
    times: list[float] = []
    submit = rig.broker._submit_order

    def timed(order: Order) -> Order:
        times.append((rig.clock.now() - EXIT).total_seconds())
        return submit(order)

    rig.broker._submit_order = timed
    return times


def test_a_close_refused_because_of_its_own_stop_is_sent_again_at_the_next_pass(rig: LiveRig) -> None:
    # No message helps: the desk took the stop for cancelled, so nobody follows it and the stream drops the message of its end.
    rig.open(LONG_PICK)
    _to_exit(rig)
    rig.broker.confirms_cancels = False
    rig.clock.on_wait = lambda: rig.broker.pending_cancels.clear() if rig.clock.now() >= EXIT + timedelta(seconds=2) else None
    times = _sent_at(rig)
    rig.desk.flatten(CLOSE)
    assert times == [2, 7] and rig.desk.trades == {}


def test_a_close_that_stays_refused_is_tried_less_and_less_then_at_every_last_pass(rig: LiveRig) -> None:
    rig.open(LONG_PICK)
    _to_exit(rig)
    rig.broker.refuse = lambda order: BrokerError("halted") if _market(order) else None
    times = _sent_at(rig)
    rig.desk.flatten(CLOSE)
    assert times == [0, 5, 15, 30, 45, 50, 55]


def test_a_close_refused_before_the_exit_does_not_delay_the_first_pass(rig: LiveRig) -> None:
    trade = rig.open(LONG_PICK)
    trade.exit_reason = "stop_refused"
    rig.clock.advance((EXIT - rig.clock.now()).total_seconds() - 30)
    rig.broker.refuse = lambda order: BrokerError("busy") if _market(order) else None
    for _ in range(3):
        rig.desk.reconcile()
    rig.broker.refuse = lambda order: None
    _to_exit(rig)
    times = _sent_at(rig)
    rig.desk.flatten(CLOSE)
    assert times == [0] and rig.desk.trades == {}


def test_a_slow_broker_gets_no_order_after_the_close(rig: LiveRig, caplog: pytest.LogCaptureFixture) -> None:
    symbols = _twenty(rig)

    def slow(name: str) -> None:
        call = getattr(rig.broker, name)

        def later(*args: object, **kwargs: object) -> object:
            rig.clock.advance(0.4)
            return call(*args, **kwargs)

        setattr(rig.broker, name, later)

    for name in ("pull_order", "pull_orders", "pull_positions", "_submit_order", "cancel_order"):
        slow(name)
    rig.broker.refuse = lambda order: BrokerError("refused") if _market(order) and order.asset.symbol in symbols[:5] else None
    times = _sent_at(rig)
    _to_exit(rig)
    rig.desk.flatten(CLOSE)
    assert len(times) >= 20 and max(times) < 60
    errors = [record.getMessage() for record in caplog.records if "not finished before the market close" in record.getMessage()]
    assert len(errors) == len(rig.desk.trades) == 5


def test_an_entry_that_expires_at_the_close_sends_no_close(rig: LiveRig) -> None:
    rig.desk.enter([LONG_PICK])
    entry = rig.broker.submitted[0]
    _to_exit(rig)
    rig.broker.cancel_order = lambda order: None  # lost: it works until the close
    rig.desk.flatten(CLOSE)
    rig.broker.fill(entry, D(101), D(1))
    rig.clock.advance((CLOSE - rig.clock.now()).total_seconds())
    rig.broker.tracker.process_trade_event(entry, OrderEvent.CANCELED, total_filled=D(1))
    rig.deliver()
    assert rig.markets() == []
    rig.clock.advance((et(2026, 9, 2, 9, 30) - rig.clock.now()).total_seconds())
    rig.desk.close_leftovers()
    assert len(rig.markets()) == 1 and rig.broker.positions == []


def test_an_entry_of_yesterday_found_late_is_closed_not_protected(rig: LiveRig) -> None:
    _lose_once(rig, _entry)
    rig.desk.enter([LONG_PICK])
    _fill_at_venue(rig, rig.broker.submitted[0])
    rig.clock.advance((et(2026, 9, 2, 9, 35) - rig.clock.now()).total_seconds())
    rig.desk.reconcile()
    assert rig.stops() == [] and len(rig.markets()) == 1 and rig.broker.positions == []


def test_a_slow_check_leaves_the_other_stocks_to_the_exit(rig: LiveRig) -> None:
    for pick in (LONG_PICK, SHORT_PICK):
        rig.desk.enter([pick])
    rig.clock.advance((EXIT - rig.clock.now()).total_seconds() - 5)
    reads: list[str] = []
    pull_order = rig.broker.pull_order

    def slow(identifier: str) -> Order | None:
        reads.append(identifier)
        rig.clock.advance(6)
        return pull_order(identifier)

    rig.broker.pull_order = slow
    rig.desk.reconcile(EXIT)
    assert set(reads) == {rig.trade("AAA").entry_order_id}
