"""The pure rules of short selling, shared by `Strategy`, the backtest broker and Janus.

Every order opens or closes, never both: a position is never taken across zero.
"""

from __future__ import annotations

from collections.abc import Mapping
from decimal import Decimal

from trading_agent_framework.entities.enums import OrderIntent, OrderSide, PositionSide
from trading_agent_framework.entities.order import Order
from trading_agent_framework.entities.position import Position


def signed_quantity(position: Position | None) -> Decimal:
    """Shares held: negative for a short, 0 without a position, whatever sign the venue puts on `quantity`."""
    if position is None:
        return Decimal(0)
    quantity = abs(position.quantity)
    return -quantity if position.side is PositionSide.SHORT else quantity


def short_value(quantities: Mapping[str, Decimal], prices: Mapping[str, Decimal]) -> Decimal:
    """Value of the shorts, as a positive amount.

    Args:
        quantities: Signed shares per symbol.
        prices: Price per share; needed for the short symbols only.
    """
    return sum((-quantity * prices[symbol] for symbol, quantity in quantities.items() if quantity < 0), Decimal(0))


def is_opening(order: Order) -> bool:
    """Whether `order` opens a position: its intent when given, else a buy opens and a sell closes."""
    if order.intent is None:
        return order.side is OrderSide.BUY
    return order.intent is OrderIntent.OPEN


def free_cash(cash: Decimal, shorts: Decimal) -> Decimal:
    """Money that may be spent: a short's proceeds sit in cash, so its value is taken off twice."""
    return cash - 2 * shorts


def refusal(order: Order, held: Decimal, open_closing: Decimal, *, allow_short: bool) -> str | None:
    """Why `order` must not be sent, or None when it may.

    Args:
        order: The order about to be sent.
        held: Signed shares held in its stock (negative for a short).
        open_closing: Unfilled quantity of the closing orders already open in that stock.
        allow_short: Whether shorting is allowed; only opening a short needs it.
    """
    symbol = order.asset.symbol
    # What is held on the side this order trades against: a buy against a short, a sell against a long.
    opposite = -held if order.side is OrderSide.BUY else held
    if is_opening(order):
        sells_short = order.side is OrderSide.SELL
        if sells_short and not allow_short:
            return f"cannot sell {symbol} short: short selling is off"
        if opposite > 0:
            return f"an opening {order.side} of {symbol} would cross zero: {opposite} shares are held on the other side"
        if sells_short and (order.quantity is None or order.quantity % 1 != 0):
            return f"a short of {symbol} takes a quantity of whole shares"
        return None
    if order.quantity is None:
        return f"an order closing {symbol} needs a share quantity, not a notional amount"
    if opposite <= 0:
        return f"nothing to close in {symbol} with a {order.side}"
    closable = opposite - open_closing
    if order.quantity > closable:
        return f"cannot close {order.quantity} shares of {symbol}: only {closable} are left to close"
    return None
