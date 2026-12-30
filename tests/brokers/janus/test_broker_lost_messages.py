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

    def message(self, order: Order, filled: int, event: OrderEvent = OrderEvent.PARTIALLY_FILLED) -> None:
        self.tracker.process_trade_event(order, event, price=D(100), filled_quantity=D(filled))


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
    venue.message(order, 4)
    assert _held(broker) == 4


def test_a_read_corrects_a_message_that_came_twice(broker: JanusBroker, venue: CountingBroker, order: Order) -> None:
    venue.answers(order, 4)
    venue.message(order, 4)
    venue.message(order, 4)
    assert _held(broker) == 8
    broker.pull_order(order.identifier)
    assert _held(broker) == 4


def test_a_message_that_comes_during_the_read_makes_the_next_sync_read_again(broker: JanusBroker, venue: CountingBroker, order: Order, monkeypatch: pytest.MonkeyPatch) -> None:
    venue.answers(order, 1)
    answer = venue.remote_orders[order.identifier]

    def answer_then_fill(identifier: str) -> Order | None:
        monkeypatch.undo()
        venue.answers(order, 3)
        venue.message(order, 2)
        return answer

    monkeypatch.setattr(venue, "pull_order", answer_then_fill)
    broker.pull_order(order.identifier)
    assert _held(broker) == 3


def test_an_order_is_read_again_only_after_a_new_message(broker: JanusBroker, venue: CountingBroker, order: Order) -> None:
    venue.answers(order, 4)
    broker.pull_order(order.identifier)
    _held(broker), _held(broker)
    assert venue.reads == 1
    venue.answers(order, 5, CANCELED)  # the message of the fifth share was lost too
    venue.message(order, 0, OrderEvent.CANCELED)
    assert _held(broker) == 5 and _held(broker) == 5
    assert venue.reads == 2


def test_a_strategy_that_reads_no_order_makes_no_request(broker: JanusBroker, venue: CountingBroker, order: Order) -> None:
    venue.message(order, 2)
    assert _held(broker) == 2
    venue.message(order, 4, OrderEvent.FILLED)
    assert _held(broker) == 6 and venue.reads == 0


@pytest.mark.parametrize("parts", [[], [4, 4]])
def test_a_filled_order_counts_for_its_whole_quantity(broker: JanusBroker, venue: CountingBroker, order: Order, parts: list[int]) -> None:
    for part in parts:  # lost, or sent twice
        venue.message(order, part)
    venue.message(order, 2, OrderEvent.FILLED)
    assert _held(broker) == 6 and venue.reads == 0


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
    assert broker.find_lost_order(order) is None and ledger.strategies() == []
    venue.answers(order, filled, status)
    for _ in range(2):
        assert broker.find_lost_order(order) is order
    assert _held(broker) == filled and order.status is status
    assert len(ledger.open_orders("one")) == (status is not FILL)
