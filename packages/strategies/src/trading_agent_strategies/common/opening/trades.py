"""One opening trade: what the desk knows about a stock, from its entry order to its last closed share."""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import date
from decimal import Decimal

from trading_agent_framework.entities.enums import OrderSide, OrderType, PositionSide


@dataclass(kw_only=True)
class OpeningTrade:
    """One stock's trade of the day, updated in place.

    `entry_price` is set once the entry's fills are booked. `stop_order_id` and `exit_order_id` are the closing order at
    work, None once it has ended. An `exit_reason` means that the trade must be closed at market, no longer protected.
    """

    symbol: str
    side: PositionSide
    entry_level: Decimal
    stop_price: Decimal
    quantity: Decimal  # planned shares
    entry_order_id: str
    entry_type: OrderType = OrderType.STOP
    stop_order_id: str | None = None
    exit_order_id: str | None = None
    entered: Decimal = Decimal(0)  # shares the entry filled
    entry_price: Decimal | None = None
    exits: dict[str, tuple[Decimal, Decimal]] = field(default_factory=dict)  # shares and dollars closed by each stop or close sent
    exit_reason: str | None = None
    close_refusals: int = 0  # in this exit
    skip_passes: int = 0  # of the exit, after a refused close
    day: date

    @property
    def exited(self) -> Decimal:
        """Shares already closed."""
        return sum((shares for shares, _ in self.exits.values()), Decimal(0))

    @property
    def held(self) -> Decimal:
        """Shares still to close."""
        return self.entered - self.exited


def too_many_closed(trade: OpeningTrade, name: str) -> str:
    """What to do about a trade closed twice. Not closed by the desk: at the broker its shares look like anybody's in this account."""
    side = "short" if trade.side is PositionSide.LONG else "long"
    return f"[{name}] {trade.symbol}: {-trade.held} shares too many were closed. The account is now {side} {-trade.held} shares of {trade.symbol} and nothing closes them: close them by hand"


def closing_side(trade: OpeningTrade) -> OrderSide:
    """The side of the orders that close the trade."""
    return OrderSide.SELL if trade.side is PositionSide.LONG else OrderSide.BUY
