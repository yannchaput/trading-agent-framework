"""Janus when order messages are lost, doubled or late: the broker's own answer about an order corrects the slice."""

from __future__ import annotations

import json
from collections.abc import Iterator
from decimal import Decimal as D
from pathlib import Path

import pytest
from tests.fakes import FakeBroker, FakeClock, et

from trading_agent_framework.brokers.janus.broker import JanusBroker
from trading_agent_framework.brokers.janus.ledger import JanusLedger
from trading_agent_framework.entities.asset import Asset
from trading_agent_framework.entities.enums import OrderEvent, OrderSide, OrderStatus
from trading_agent_framework.entities.order import Order
from trading_agent_framework.utils.errors import BrokerError

NOW = et(2026, 12, 9, 10, 0)
PART, CANCELED, FILL = OrderStatus.PARTIAL_FILL, OrderStatus.CANCELED, OrderStatus.FILL


class CountingBroker(FakeBroker):
    """A venue that counts the order requests it receives."""

    reads = 0

    def pull_order(self, identifier: str) -> Order | None:
        self.reads += 1
        return super().pull_order(identifier)

    def answers(self, order: Order, filled: int, status: OrderStatus = PART) -> None:
        """What the venue says about `order` from now on."""
        price = D(100) if filled else None
        self.remote_orders[order.identifier] = Order(
            "any", order.asset, order.side, quantity=order.quantity, identifier=order.identifier, client_order_id=order.client_order_id, status=status, filled_quantity=D(filled), avg_fill_price=price
        )

    def message(self, order: Order, filled: int, event: OrderEvent = OrderEvent.PARTIALLY_FILLED, *, total: int | None = None, price: int = 100) -> None:
        """One message of the stream; Alpaca's carries the `total` filled so far and its average price."""
        with self.tracker.lock:
            if total:
                order.avg_fill_price = D(price)
            self.tracker.process_trade_event(order, event, price=D(price), filled_quantity=D(filled), total_filled=None if total is None else D(total))

    def message_during_the_next_read(self, order: Order, filled: int, event: OrderEvent, *, total: int) -> None:
        """The venue answers what `answers` said last, but a message comes before that answer does."""

        def pull(identifier: str) -> Order | None:
            del self.pull_order
            answer = self.pull_order(identifier)
            self.message(order, filled, event, total=total)
            return answer

        self.pull_order = pull


@pytest.fixture
def config(tmp_path: Path) -> Path:
    path = tmp_path / "janus.json"
    path.write_text(json.dumps({"strategies": [{"name": "one", "budget": 5000}, {"name": "two", "budget": 5000}]}))
    return path


@pytest.fixture
def ledger(tmp_path: Path) -> Iterator[JanusLedger]:
    ledger = JanusLedger(tmp_path / "ledger.db")
    yield ledger
    ledger.close()


@pytest.fixture
def venue() -> CountingBroker:
    return _venue("one")


def _venue(strategy: str) -> CountingBroker:
    venue = CountingBroker(FakeClock(NOW), strategy)
    venue.last_prices = {"AAPL": D(100)}
    return venue


@pytest.fixture
def broker(venue: CountingBroker, ledger: JanusLedger, config: Path) -> JanusBroker:
    return JanusBroker(venue, ledger, config, lambda after: [])


@pytest.fixture
def order(broker: JanusBroker) -> Order:
    """A buy of 6 that works at the venue."""
    return broker.submit_order(Order("one", Asset("AAPL"), OrderSide.BUY, quantity=D(6)))


def _held(broker: JanusBroker) -> D:
    return sum((position.quantity for position in broker.pull_positions()), D(0))


def test_a_read_teaches_the_slice_a_partial_fill_whose_message_was_lost(broker: JanusBroker, venue: CountingBroker, order: Order) -> None:
    venue.answers(order, 4)
    assert _held(broker) == 0
    answer = broker.pull_order(order.identifier)
    assert answer is not None and answer.filled_quantity == 4
    assert _held(broker) == 4 and broker.get_account().cash == 4600


def test_a_message_that_comes_after_the_read_is_not_counted_twice(broker: JanusBroker, venue: CountingBroker, order: Order) -> None:
    venue.answers(order, 4)
    broker.pull_order(order.identifier)
    venue.message(order, 4, total=4)
    assert _held(broker) == 4


def test_a_message_that_came_twice_counts_once(broker: JanusBroker, venue: CountingBroker, order: Order) -> None:
    venue.message(order, 4, total=4)
    venue.message(order, 4, total=4)
    assert _held(broker) == 4


@pytest.mark.parametrize("status", [OrderStatus.NEW, PART])
@pytest.mark.parametrize(("filled", "event"), [(3, OrderEvent.PARTIALLY_FILLED), (6, OrderEvent.FILLED)])
def test_a_fill_that_comes_during_a_read_is_booked_with_its_own_price(
    broker: JanusBroker, venue: CountingBroker, ledger: JanusLedger, order: Order, status: OrderStatus, filled: int, event: OrderEvent
) -> None:
    venue.answers(order, 0 if status is OrderStatus.NEW else 2, status)
    if status is PART:
        venue.remote_orders[order.identifier].avg_fill_price = D(90)
    venue.message_during_the_next_read(order, filled, event, total=filled)
    broker.pull_order(order.identifier)
    row = ledger.order("one", order.identifier)
    assert row is not None and (row.filled_quantity, row.avg_fill_price) == (D(filled), D(100))
    assert row.status == ("fill" if filled == 6 else "partial_fill")
    assert _held(broker) == filled and broker.get_account().cash == 5000 - 100 * filled


def test_an_older_answer_does_not_lower_the_count(broker: JanusBroker, venue: CountingBroker, ledger: JanusLedger, order: Order) -> None:
    venue.message(order, 5, total=5)
    venue.answers(order, 3)
    broker.pull_order(order.identifier)
    assert _held(broker) == 5
    venue.message(order, 0, OrderEvent.CANCELED, total=5)
    broker.pull_order(order.identifier)
    assert _held(broker) == 5 and ledger.open_orders("one") == []


def test_the_end_read_by_a_refresh_does_not_lower_the_count(broker: JanusBroker, venue: CountingBroker, ledger: JanusLedger, order: Order) -> None:
    venue.message(order, 5, total=5)
    venue.answers(order, 3)
    broker.pull_order(order.identifier)
    venue.answers(order, 3, CANCELED)
    broker.refresh_order(order)
    assert _held(broker) == 5 and ledger.open_orders("one") == []


def test_the_end_of_an_order_is_booked_even_with_an_older_count(broker: JanusBroker, venue: CountingBroker, ledger: JanusLedger, order: Order) -> None:
    venue.answers(order, 5)
    broker.pull_order(order.identifier)
    venue.tracker.untrack(order)
    venue.answers(order, 3, CANCELED)
    broker.pull_order(order.identifier)
    assert _held(broker) == 5 and ledger.open_orders("one") == []


def test_a_read_that_changes_nothing_does_not_take_the_write_lock(broker: JanusBroker, venue: CountingBroker, ledger: JanusLedger, order: Order, monkeypatch: pytest.MonkeyPatch) -> None:
    venue.answers(order, 4)
    broker.pull_order(order.identifier)
    monkeypatch.setattr(ledger, "write_lock", lambda: pytest.fail("nothing to write"))
    assert broker.pull_order(order.identifier) is not None


@pytest.mark.parametrize("status", [FILL, CANCELED])
def test_a_filled_row_without_a_price_heals_whichever_slice_reads(broker: JanusBroker, venue: CountingBroker, ledger: JanusLedger, config: Path, order: Order, status: OrderStatus) -> None:
    other_venue = _venue("two")
    other = JanusBroker(other_venue, ledger, config, lambda after: [])
    with ledger.write_lock():  # what a race of an older version left behind
        ledger.update_order(order.identifier, status, D(6), None, NOW)
    other_venue.answers(order, 6, status)
    other.pull_positions()
    row = ledger.order("one", order.identifier)
    assert row is not None and (row.status, row.filled_quantity, row.avg_fill_price) == (status.value, D(6), D(100))
    assert _held(broker) == 6 and venue.reads == 0


def test_a_row_without_a_price_waits_for_an_answer_that_is_not_older(broker: JanusBroker, venue: CountingBroker, ledger: JanusLedger, order: Order) -> None:
    with ledger.write_lock():
        ledger.update_order(order.identifier, FILL, D(6), None, NOW)
    venue.answers(order, 2)
    with pytest.raises(BrokerError, match="no fill price"):
        broker.pull_positions()
    venue.answers(order, 6, FILL)
    assert _held(broker) == 6


def test_a_reader_never_sees_the_sum_of_a_doubled_message(broker: JanusBroker, venue: CountingBroker, order: Order) -> None:
    venue.message(order, 4, total=4)
    counts: list[D] = []

    class Watched(Order):
        def __setattr__(self, name: str, value: object) -> None:
            super().__setattr__(name, value)
            if name == "filled_quantity":
                counts.append(self.filled_quantity)

    order.__class__ = Watched
    venue.message(order, 4, total=4)
    assert set(counts) <= {D(4)}


def test_a_strategy_that_reads_no_order_makes_no_request(broker: JanusBroker, venue: CountingBroker, order: Order) -> None:
    venue.message(order, 2)
    assert _held(broker) == 2
    venue.message(order, 4, OrderEvent.FILLED)
    assert _held(broker) == 6 and venue.reads == 0


def test_a_message_repairs_the_lost_one_before_it(broker: JanusBroker, venue: CountingBroker, order: Order) -> None:
    venue.message(order, 2, OrderEvent.FILLED, total=6)
    assert _held(broker) == 6 and venue.reads == 0


def test_messages_without_a_total_are_added(broker: JanusBroker, venue: CountingBroker, order: Order) -> None:
    venue.message(order, 2)
    venue.message(order, 4, OrderEvent.FILLED)
    assert _held(broker) == 6


def test_an_order_believed_cancelled_that_fills_later_still_reaches_the_slice(broker: JanusBroker, venue: CountingBroker, ledger: JanusLedger, order: Order) -> None:
    venue.answers(order, 1, CANCELED)
    broker.refresh_order(order)
    assert _held(broker) == 1 and ledger.open_orders("one") == []
    venue.answers(order, 3, CANCELED)
    broker.pull_order(order.identifier)
    assert _held(broker) == 3
    venue.answers(order, 4)  # the cancel was rejected: it works again
    broker.pull_order(order.identifier)
    assert _held(broker) == 4 and [row.identifier for row in ledger.open_orders("one")] == [order.identifier]


def test_an_order_the_tracker_still_follows_keeps_its_row_open(broker: JanusBroker, venue: CountingBroker, ledger: JanusLedger, order: Order) -> None:
    # Alpaca's `pending_cancel` reads as cancelled, and the order can still fill: its money stays reserved.
    venue.answers(order, 2, CANCELED)
    broker.pull_order(order.identifier)
    assert [row.filled_quantity for row in ledger.open_orders("one")] == [D(2)]


def test_a_late_answer_does_not_open_a_filled_order_again(broker: JanusBroker, venue: CountingBroker, ledger: JanusLedger, order: Order) -> None:
    venue.message(order, 6, OrderEvent.FILLED)
    assert _held(broker) == 6
    venue.answers(order, 2)
    broker.pull_order(order.identifier)
    assert _held(broker) == 6 and ledger.open_orders("one") == []


def test_a_fill_without_a_price_is_not_booked_by_a_read(broker: JanusBroker, venue: CountingBroker, ledger: JanusLedger, order: Order) -> None:
    venue.answers(order, 2)
    venue.remote_orders[order.identifier].avg_fill_price = None
    assert broker.pull_order(order.identifier) is not None
    assert ledger.filled_orders("one") == []


def test_a_read_never_writes_the_order_of_another_slice(venue: CountingBroker, broker: JanusBroker, ledger: JanusLedger, config: Path, order: Order) -> None:
    other = _venue("two")
    other.answers(order, 4)
    JanusBroker(other, ledger, config, lambda after: []).pull_order(order.identifier)
    assert ledger.filled_orders("one") == []


# --- two processes of one strategy, each with its own connection and tracker -----------


@pytest.fixture
def second(ledger: JanusLedger, config: Path) -> Iterator[JanusBroker]:
    ledger = JanusLedger(ledger.path)
    yield JanusBroker(_venue("one"), ledger, config, lambda after: [])
    ledger.close()


def _second_venue(second: JanusBroker) -> CountingBroker:
    assert isinstance(second.real, CountingBroker)
    return second.real


def test_an_older_answer_does_not_undo_what_another_process_read(broker: JanusBroker, second: JanusBroker, venue: CountingBroker, order: Order) -> None:
    _second_venue(second).answers(order, 5)
    second.pull_order(order.identifier)
    venue.answers(order, 3)
    broker.pull_order(order.identifier)
    assert _held(broker) == 5 and _held(second) == 5


def test_a_process_whose_messages_were_lost_does_not_undo_what_another_read(broker: JanusBroker, second: JanusBroker, order: Order) -> None:
    _second_venue(second).answers(order, 5)
    second.pull_order(order.identifier)
    assert _held(broker) == 5  # its own tracker says 0


def test_the_same_fill_read_by_one_and_announced_to_the_other_counts_once(broker: JanusBroker, second: JanusBroker, venue: CountingBroker, order: Order) -> None:
    _second_venue(second).answers(order, 4)
    second.pull_order(order.identifier)
    venue.message(order, 4)
    assert _held(broker) == 4 and _held(second) == 4


# --- an order whose submit got no answer -----------------------------------------------


def _unanswered(broker: JanusBroker, venue: CountingBroker, monkeypatch: pytest.MonkeyPatch) -> Order:
    def time_out(order: Order) -> Order:
        order.client_order_id = f"one:{order.identifier}"
        raise BrokerError("timed out")

    order = Order("one", Asset("AAPL"), OrderSide.BUY, quantity=D(6))
    with monkeypatch.context() as patch:
        patch.setattr(venue, "_submit_order", time_out)
        with pytest.raises(BrokerError, match="timed out"):
            broker.submit_order(order)
    return order


@pytest.mark.parametrize(("status", "filled"), [(OrderStatus.NEW, 0), (PART, 2), (FILL, 6)])
def test_a_lost_order_is_booked_once_found(broker: JanusBroker, venue: CountingBroker, ledger: JanusLedger, monkeypatch: pytest.MonkeyPatch, status: OrderStatus, filled: int) -> None:
    order = _unanswered(broker, venue, monkeypatch)
    assert broker.find_lost_orders([order]) == [] and ledger.strategies() == []
    venue.answers(order, filled, status)
    for _ in range(2):
        assert broker.find_lost_orders([order])[0] is order
    assert _held(broker) == filled and order.status is status
    assert len(ledger.open_orders("one")) == (status is not FILL)
