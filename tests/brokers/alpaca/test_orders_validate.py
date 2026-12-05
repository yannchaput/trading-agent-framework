from __future__ import annotations

from decimal import Decimal

import pytest

from trading_agent_framework.brokers.alpaca.orders import validate_order
from trading_agent_framework.entities.asset import Asset
from trading_agent_framework.entities.enums import OrderSide, OrderType, TimeInForce
from trading_agent_framework.entities.order import Order
from trading_agent_framework.utils.errors import OrderValidationError


def make_order(**overrides: object) -> Order:
    defaults: dict[str, object] = {
        "strategy_name": "momentum",
        "asset": Asset(symbol="AAPL"),
        "side": OrderSide.BUY,
        "quantity": Decimal("10"),
    }
    defaults.update(overrides)
    return Order(**defaults)  # ty: ignore[invalid-argument-type]


# Rule 1: notional set and order_type is not MARKET.
def test_validate_order_rejects_notional_on_non_market_order() -> None:
    order = make_order(
        quantity=None,
        notional=Decimal("100"),
        order_type=OrderType.LIMIT,
    )
    with pytest.raises(OrderValidationError, match="notional"):
        validate_order(order)


# Rule 2: fractional quantity and a TRAIL order, or a non-DAY limit/stop order.
_PRICES: dict[OrderType, dict[str, Decimal]] = {
    OrderType.LIMIT: {"limit_price": Decimal("100")},
    OrderType.STOP: {"stop_price": Decimal("90")},
    OrderType.STOP_LIMIT: {"stop_price": Decimal("90"), "stop_limit_price": Decimal("89")},
    OrderType.TRAIL: {"trail_percent": Decimal("5")},
}


def make_fractional_order(order_type: OrderType, time_in_force: TimeInForce) -> Order:
    return make_order(quantity=Decimal("1.5"), order_type=order_type, time_in_force=time_in_force, **_PRICES[order_type])


@pytest.mark.parametrize("order_type", [OrderType.LIMIT, OrderType.STOP, OrderType.STOP_LIMIT])
def test_validate_order_accepts_fractional_limit_and_stop_orders_with_day_tif(order_type: OrderType) -> None:
    validate_order(make_fractional_order(order_type, TimeInForce.DAY))


@pytest.mark.parametrize("order_type", [OrderType.LIMIT, OrderType.STOP, OrderType.STOP_LIMIT])
def test_validate_order_rejects_fractional_limit_and_stop_orders_with_gtc(order_type: OrderType) -> None:
    with pytest.raises(OrderValidationError, match="quantity"):
        validate_order(make_fractional_order(order_type, TimeInForce.GTC))


def test_validate_order_rejects_fractional_trailing_stop() -> None:
    with pytest.raises(OrderValidationError, match="quantity"):
        validate_order(make_fractional_order(OrderType.TRAIL, TimeInForce.DAY))


# Rule 3: fractional quantity and time_in_force is not DAY.
def test_validate_order_rejects_fractional_quantity_with_non_day_tif() -> None:
    order = make_order(
        quantity=Decimal("1.5"),
        order_type=OrderType.MARKET,
        time_in_force=TimeInForce.GTC,
    )
    with pytest.raises(OrderValidationError, match="quantity"):
        validate_order(order)


# Rule 4: time_in_force in {OPG, CLS} and order_type not in {MARKET, LIMIT}.
def test_validate_order_rejects_opg_cls_tif_with_non_market_limit_order_type() -> None:
    order = make_order(
        quantity=Decimal("1"),
        order_type=OrderType.STOP,
        time_in_force=TimeInForce.OPG,
    )
    with pytest.raises(OrderValidationError, match="time_in_force"):
        validate_order(order)


def test_validate_order_passes_for_plain_market_day_whole_quantity_order() -> None:
    order = make_order(
        quantity=Decimal("10"),
        order_type=OrderType.MARKET,
        time_in_force=TimeInForce.DAY,
    )
    validate_order(order)  # must not raise
