from __future__ import annotations

import dataclasses
from decimal import Decimal

import pytest
from tests.fakes import FakeBroker, FakeClock, et

from trading_agent_framework.brokers.base import Broker
from trading_agent_framework.entities.asset import Asset
from trading_agent_framework.entities.enums import OrderSide, OrderStatus, OrderType
from trading_agent_framework.entities.order import Order
from trading_agent_framework.utils.errors import BrokerError, OrderValidationError


def _limit_order() -> Order:
    return Order(
        strategy_name="momentum",
        asset=Asset("AAPL"),
        side=OrderSide.BUY,
        order_type=OrderType.LIMIT,
        quantity=Decimal(1),
        limit_price=Decimal("100"),
    )


def test_broker_stores_clock_and_account_kind() -> None:
    clock = FakeClock(et(2026, 9, 14, 9))
    broker = FakeBroker(clock, is_paper=False)
    assert broker.clock is clock
    assert broker.is_paper is False
    assert broker.strategy_name == "momentum"


def test_default_stream_hooks_are_no_ops() -> None:
    broker = FakeBroker(FakeClock(et(2026, 9, 14, 9)))
    assert Broker.start_stream(broker) is None
    assert Broker.stop_stream(broker) is None


def test_the_base_broker_settle_is_a_no_op() -> None:
    broker = FakeBroker(FakeClock(et(2026, 9, 14, 9)))
    assert Broker.settle_unknown_orders(broker) is None
    assert broker.submitted == []


def test_fake_broker_modify_marks_the_original_replaced() -> None:
    broker = FakeBroker(FakeClock(et(2026, 9, 14, 9)))
    order = broker.submit_order(_limit_order())

    replacement = broker.modify_order(order, limit_price=Decimal("101"))

    assert replacement.identifier != order.identifier
    assert replacement.limit_price == Decimal("101")
    assert order.status == OrderStatus.CANCELED
    assert broker.tracker.get_tracked_order(replacement.identifier) is replacement


def test_market_data_methods_are_part_of_the_broker_interface() -> None:
    expected = {"get_last_price", "get_last_prices", "get_quote", "get_bars"}
    assert expected <= Broker.__abstractmethods__


@pytest.mark.parametrize("field", ["quantity", "notional"])
@pytest.mark.parametrize("value", ["-2.6", "0"])
def test_submit_order_rejects_a_non_positive_size_before_the_broker_sees_it(field: str, value: str) -> None:
    broker = FakeBroker(FakeClock(et(2026, 9, 14, 10)))
    order = Order(strategy_name="momentum", asset=Asset("QQQ"), side=OrderSide.SELL, **{field: Decimal(value)})

    with pytest.raises(OrderValidationError, match=f"{field} must be positive"):
        broker.submit_order(order)

    assert broker.tracker.get_tracked_order(order.identifier) is None


def test_news_provider_defaults_to_none() -> None:
    assert FakeBroker(FakeClock(et(2026, 9, 14, 10))).news_provider() is None


def _tracked_with_remote(status: OrderStatus) -> tuple[FakeBroker, Order, Order]:
    """A broker tracking a local order, and the venue's copy of it in `status` with one share filled at 101."""
    broker = FakeBroker(FakeClock(et(2026, 9, 14, 10)))
    order = broker.submit_order(_limit_order())
    remote = dataclasses.replace(order, status=status, filled_quantity=Decimal(1), avg_fill_price=Decimal("101"))
    broker.remote_orders[order.identifier] = remote
    return broker, order, remote


@pytest.mark.parametrize("status", [OrderStatus.FILL, OrderStatus.CANCELED, OrderStatus.EXPIRED, OrderStatus.ERROR])
def test_refresh_order_copies_a_final_venue_status_and_untracks_the_order(status: OrderStatus) -> None:
    broker, order, _ = _tracked_with_remote(status)

    broker.refresh_order(order)

    assert (order.status, order.filled_quantity, order.avg_fill_price) == (status, Decimal(1), Decimal("101"))
    assert broker.get_tracked_order(order.identifier) is None


@pytest.mark.parametrize("status", [OrderStatus.NEW, OrderStatus.PARTIAL_FILL, OrderStatus.UNKNOWN])
def test_refresh_order_leaves_an_order_the_venue_does_not_call_final(status: OrderStatus) -> None:
    broker, order, _ = _tracked_with_remote(status)

    broker.refresh_order(order)

    assert order.status == OrderStatus.UNPROCESSED and order.filled_quantity == 0
    assert broker.get_tracked_order(order.identifier) is order


def test_refresh_order_leaves_an_order_the_venue_does_not_know() -> None:
    broker, order, _ = _tracked_with_remote(OrderStatus.FILL)
    broker.remote_orders.clear()

    broker.refresh_order(order)

    assert order.status == OrderStatus.UNPROCESSED and broker.get_tracked_order(order.identifier) is order


def test_refresh_order_lets_a_failed_lookup_raise_and_changes_nothing(monkeypatch: pytest.MonkeyPatch) -> None:
    broker, order, _ = _tracked_with_remote(OrderStatus.FILL)

    def down(identifier: str) -> Order | None:
        raise BrokerError("lookup down")

    monkeypatch.setattr(broker, "pull_order", down)

    with pytest.raises(BrokerError, match="lookup down"):
        broker.refresh_order(order)

    assert order.status == OrderStatus.UNPROCESSED and broker.get_tracked_order(order.identifier) is order


def test_a_lost_order_without_a_client_id_was_never_sent_so_nothing_is_asked(monkeypatch: pytest.MonkeyPatch) -> None:
    broker = FakeBroker(FakeClock(et(2026, 9, 14, 10)))
    monkeypatch.setattr(broker, "pull_orders", lambda limit: pytest.fail("no request is needed"))
    assert broker.find_lost_orders([_limit_order()]) == []


@pytest.mark.parametrize(("status", "tracked"), [(OrderStatus.PARTIAL_FILL, True), (OrderStatus.FILL, False), (OrderStatus.CANCELED, False)])
def test_a_lost_order_found_at_the_venue_is_the_same_order_and_is_tracked_while_it_works(status: OrderStatus, tracked: bool) -> None:
    broker = FakeBroker(FakeClock(et(2026, 9, 14, 10)))
    order = _limit_order()
    order.client_order_id = "momentum:1"
    order.set_error("timed out")
    broker.remote_orders["theirs"] = dataclasses.replace(order, identifier="theirs", status=status, filled_quantity=Decimal(1), avg_fill_price=Decimal(101))
    assert broker.find_lost_orders([order])[0] is order
    assert (order.identifier, order.status, order.filled_quantity, order.avg_fill_price) == ("theirs", status, Decimal(1), Decimal(101))
    assert (broker.get_tracked_order("theirs") is order) is tracked
