"""ORB's orders without an answer: every order is remembered while it is sent, and looked for at the broker when its submit failed."""

from __future__ import annotations

from datetime import datetime, timedelta
from typing import TYPE_CHECKING, NamedTuple

from trading_agent_framework.entities.order import Order
from trading_agent_framework.utils.errors import OrderValidationError
from trading_agent_strategies.orb.signals import Pick

if TYPE_CHECKING:
    from trading_agent_framework.core.strategy import Strategy

# How long the broker's reads are not trusted: a new order may not show yet, Alpaca's `pending_cancel` reads as cancelled,
# a position can lag its fill.
SETTLE_TIME = timedelta(seconds=20)


class SentOrder(NamedTuple):
    """An order without an answer yet; `pick` is the trade an entry was sent for, None for a stop or a close."""

    order: Order
    at: datetime
    pick: Pick | None


class UnansweredOrders:
    """The orders whose fate is unknown. Any error, even a refusal, or an interruption may hide that one was accepted."""

    def __init__(self, strategy: Strategy) -> None:
        """Start without any.

        Args:
            strategy: Strategy whose broker receives the orders.
        """
        self.orders: list[SentOrder] = []
        self._strategy = strategy
        self._asked = False  # the broker, in this pass
        self._absent: list[SentOrder] = []  # those its answer of this pass does not show

    def __len__(self) -> int:
        """How many orders are without an answer."""
        return len(self.orders)

    def has(self, symbol: str) -> bool:
        """Whether an order in this stock is without an answer."""
        return any(sent.order.asset.symbol == symbol for sent in self.orders)

    def may_be_working(self, symbol: str) -> bool:
        """Whether the broker may have an order in this stock that this pass has not looked for, or not successfully."""
        return any(sent.order.asset.symbol == symbol and sent not in self._absent for sent in self.orders)

    def submit(self, order: Order, pick: Pick | None = None) -> Order:
        """Send an order through the strategy, remembered until its fate is known."""
        if self._strategy.is_backtesting:
            return self._strategy.submit_order(order)
        sent = SentOrder(order, self._strategy.get_datetime(), pick)
        self.orders.append(sent)
        try:
            accepted = self._strategy.submit_order(order)
        except OrderValidationError:  # refused here, before it was sent
            self.orders.remove(sent)
            raise
        self.orders.remove(sent)
        return accepted

    def start_pass(self) -> None:
        """The broker may be asked again: `find` sends one request at most between two calls of this, whatever the number of orders."""
        self._asked, self._absent = False, []

    def find(self) -> list[SentOrder]:
        """The orders that the broker has after all, no longer remembered here.

        Those it still ignores 20 seconds after they were sent are forgotten. A stock is not blocked once its order was not
        found, so a lost stop or close can show after another was sent.

        Raises:
            BrokerError: The broker could not answer; it is not asked again in this pass.
        """
        if not self.orders or self._asked:
            return []
        self._asked = True
        found = self._strategy.broker.find_lost_orders([sent.order for sent in self.orders])
        now = self._strategy.get_datetime()
        taken = [sent for sent in self.orders if any(sent.order is order for order in found)]
        self._absent = [sent for sent in self.orders if sent not in taken and now - sent.at < SETTLE_TIME]
        self.orders = list(self._absent)
        return taken
