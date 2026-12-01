"""Order-event logging for the strategies that want it: the base `Strategy` hooks and the executor stay silent."""

from __future__ import annotations

from decimal import Decimal

from trading_agent_framework.core import Strategy
from trading_agent_framework.entities.order import Order
from trading_agent_framework.entities.position import Position


def _size(quantity: Decimal | None) -> str:
    """A share count for a log line: `10`, `7.842749`; `?` for a notional order, which has none."""
    return "?" if quantity is None else f"{quantity.normalize():f}"


class OrderLoggingStrategy(Strategy):
    """A `Strategy` that logs new, partially filled and filled orders, so a run shows what each rebalance did."""

    def on_new_order(self, order: Order) -> None:
        """Log a newly accepted order.

        Args:
            order: The order the broker accepted.
        """
        self.log_info(f"new order: {order.side.value} {_size(order.quantity)} {order.asset.symbol} ({order.order_type.value}, id {order.identifier})")

    def on_partially_filled_order(self, position: Position | None, order: Order, price: Decimal, quantity: Decimal, multiplier: int) -> None:
        """Log a partial fill.

        Args:
            position: The position after the fill, or None if there is none.
            order: The order that was partially filled.
            price: Price of this fill.
            quantity: Quantity of this fill.
            multiplier: Contract multiplier (1 for stocks).
        """
        self.log_info(f"order partially filled: {order.side.value} {_size(quantity)} of {_size(order.quantity)} {order.asset.symbol} @ ${price:.2f} (id {order.identifier})")

    def on_filled_order(self, position: Position | None, order: Order, price: Decimal, quantity: Decimal, multiplier: int) -> None:
        """Log a complete fill.

        Args:
            position: The position after the fill, or None if there is none.
            order: The order that was filled.
            price: Price of the last fill.
            quantity: Quantity of the last fill.
            multiplier: Contract multiplier (1 for stocks).
        """
        self.log_info(f"order filled: {order.side.value} {_size(quantity)} of {_size(order.quantity)} {order.asset.symbol} @ ${price:.2f} (id {order.identifier})")
