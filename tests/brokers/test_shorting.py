from __future__ import annotations

from decimal import Decimal

import pytest
from tests.fakes import FakeBroker, FakeClock, et

from trading_agent_framework.brokers.shorting import free_cash, held_quantity, is_opening, refusal, signed_quantity
from trading_agent_framework.entities import Asset, Order, OrderIntent, OrderSide, Position, PositionSide
from trading_agent_framework.utils.errors import OrderValidationError

OPEN, CLOSE = OrderIntent.OPEN, OrderIntent.CLOSE


def _order(side: str, intent: OrderIntent | None, quantity: str | None = "10", notional: str | None = None) -> Order:
    return Order(
        "test",
        Asset("AAPL"),
        OrderSide(side),
        quantity=None if quantity is None else Decimal(quantity),
        notional=None if notional is None else Decimal(notional),
        intent=intent,
    )


@pytest.mark.parametrize(
    ("order", "held", "open_closing", "allow_short", "message"),
    [
        (_order("sell", OPEN), 0, 0, False, "short selling is off"),
        (_order("sell", OPEN), 0, 0, True, None),
        (_order("sell", OPEN), -5, 0, True, None),
        (_order("sell", OPEN), 5, 0, True, "cross"),
        (_order("buy", OPEN), -5, 0, True, "cross"),
        (_order("buy", None), -5, 0, True, "cross"),
        (_order("sell", CLOSE), 10, 0, True, None),
        (_order("sell", CLOSE), 0, 0, True, "nothing to close"),
        (_order("buy", CLOSE), 0, 0, True, "nothing to close"),
        (_order("buy", CLOSE), -10, 0, True, None),
        (_order("buy", CLOSE), -10, 4, True, "6"),
        (_order("sell", None), 0, 0, True, "nothing to close"),
        (_order("sell", OPEN, "1.5"), 0, 0, True, "whole shares"),
        (_order("sell", OPEN, None, "500"), 0, 0, True, "whole shares"),
        (_order("sell", CLOSE, None, "500"), 10, 0, True, "a share quantity"),
        (_order("buy", OPEN), 0, 0, False, None),
        (_order("buy", None, "1.5"), 5, 0, False, None),
        (_order("sell", None), 10, 0, False, None),
        (_order("buy", CLOSE), -10, 0, False, None),
    ],
)
def test_refusal(order: Order, held: int, open_closing: int, allow_short: bool, message: str | None) -> None:
    reason = refusal(order, Decimal(held), Decimal(open_closing), allow_short=allow_short)

    if message is None:
        assert reason is None
    else:
        assert reason is not None and message in reason


@pytest.mark.parametrize(("side", "intent", "expected"), [("buy", None, True), ("sell", None, False), ("sell", OPEN, True), ("buy", CLOSE, False)])
def test_is_opening(side: str, intent: OrderIntent | None, expected: bool) -> None:
    assert is_opening(_order(side, intent)) is expected


@pytest.mark.parametrize(
    ("quantity", "side", "expected"),
    [("10", PositionSide.LONG, 10), ("10", PositionSide.SHORT, -10), ("-10", PositionSide.SHORT, -10)],
)
def test_signed_quantity(quantity: str, side: PositionSide, expected: int) -> None:
    assert signed_quantity(Position("test", Asset("AAPL"), Decimal(quantity), side)) == expected


def test_signed_quantity_of_no_position_is_zero() -> None:
    assert signed_quantity(None) == 0


def test_held_quantity_is_signed_and_0_without_a_position() -> None:
    positions = [Position("test", Asset("MSFT"), Decimal(5), PositionSide.LONG), Position("test", Asset("AAPL"), Decimal(10), PositionSide.SHORT)]

    assert [held_quantity(positions, symbol) for symbol in ("AAPL", "MSFT", "TSLA")] == [-10, 5, 0]


def test_free_cash_takes_the_shorts_twice() -> None:
    assert free_cash(Decimal(11000), Decimal(1000)) == Decimal(9000)


def test_a_broker_does_not_short_by_default() -> None:
    broker = FakeBroker(FakeClock(et(2026, 9, 1, 10)))

    assert broker.allow_short is False
    assert not broker.is_shortable("AAPL")
    problem = broker.shorting_problem()
    assert problem is not None and "BROKER_ALLOW_SHORT=true" in problem and "allow_short" in problem


def test_a_broker_that_allows_shorts_has_no_shorting_problem() -> None:
    broker = FakeBroker(FakeClock(et(2026, 9, 1, 10)))
    broker.allow_short = True

    assert broker.is_shortable("AAPL")
    assert broker.shorting_problem() is None


def test_submit_order_refuses_to_open_a_short_when_shorting_is_off() -> None:
    broker = FakeBroker(FakeClock(et(2026, 9, 1, 10)))

    with pytest.raises(OrderValidationError, match="short selling is off"):
        broker.submit_order(_order("sell", OPEN))

    assert broker.submitted == []


@pytest.mark.parametrize(
    ("side", "intent", "allow_short"),
    [("sell", None, False), ("sell", CLOSE, False), ("buy", OPEN, False), ("buy", None, False), ("sell", OPEN, True)],
)
def test_submit_order_sends_everything_else(side: str, intent: OrderIntent | None, allow_short: bool) -> None:
    broker = FakeBroker(FakeClock(et(2026, 9, 1, 10)))
    broker.allow_short = allow_short

    broker.submit_order(_order(side, intent))

    assert len(broker.submitted) == 1
