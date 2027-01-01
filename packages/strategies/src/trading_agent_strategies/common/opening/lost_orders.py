"""The orders without an answer: every order is remembered while it is sent, and looked for at the broker when its submit failed."""

from __future__ import annotations

from collections.abc import Callable
from datetime import datetime, timedelta
from typing import TYPE_CHECKING, NamedTuple

from trading_agent_framework.entities.enums import OrderIntent, OrderStatus, OrderType
from trading_agent_framework.entities.order import Order
from trading_agent_framework.utils.errors import BrokerRefusedError, OrderValidationError
from trading_agent_strategies.common.opening.bars import Pick

if TYPE_CHECKING:
    from trading_agent_framework.core.strategy import Strategy

# How long the broker's reads are not trusted: a new order may not show yet, Alpaca's `pending_cancel` reads as cancelled,
# a position can lag its fill.
SETTLE_TIME = timedelta(seconds=20)
# How long a market or limit entry without an answer is looked for: a market order fills unseen and leaves a position
# without a stop, and one that shows unfilled after the entry deadline must still be cancelled.
ENTRY_SEARCH_TIME = timedelta(minutes=10)


class SentOrder(NamedTuple):
    """An order without an answer yet; `pick` is the trade an entry was sent for, None for a stop or a close."""

    order: Order
    at: datetime
    pick: Pick | None


class UnansweredOrders:
    """The orders whose fate is unknown. An interruption, or any error but a clear refusal, may hide that one was accepted."""

    def __init__(self, strategy: Strategy, save: Callable[[], bool]) -> None:
        """Start without any.

        Args:
            strategy: Strategy whose broker receives the orders.
            save: Writes the state file; False when it could not.
        """
        self.orders: list[SentOrder] = []
        self._strategy = strategy
        self._save = save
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
        """Send an order through the strategy, remembered until its fate is known.

        It is in the state file before it leaves, under the id the broker will know it by: a process that dies here finds
        it again. An entry is not sent without that; a stop or a close is, as it only makes the position safer.
        """
        if self._strategy.is_backtesting:
            return self._strategy.submit_order(order)
        order.client_order_id = order.client_order_id or f"{self._strategy.name}:{order.identifier}"
        sent = SentOrder(order, self._strategy.get_datetime(), pick)
        self.orders.append(sent)
        if not self._save() and order.intent is OrderIntent.OPEN:
            self.orders.remove(sent)
            raise OrderValidationError("the state file cannot be written, no entry without it")
        try:
            accepted = self._strategy.submit_order(order)
        except OrderValidationError, BrokerRefusedError:  # refused here before it was sent, or by the broker
            self.orders.remove(sent)
            raise
        self.orders.remove(sent)
        return accepted

    def start_pass(self) -> None:
        """The broker may be asked again: `find` sends one request at most between two calls of this, whatever the number of orders."""
        self._asked, self._absent = False, []

    def find(self) -> list[SentOrder]:
        """The orders that the broker has after all, no longer remembered here.

        Those it still ignores 20 seconds after they were sent are forgotten, a market or limit entry after 10
        minutes. During these 20 seconds a stop blocks its stock: it may have filled unseen, and another order would
        reverse the position. A close does not, as the session is ending: it can show after another was sent. A broker that
        judges its lost orders itself (Tastytrade) counts them as open until then: they are kept, and block their stock, as long
        as it does.

        Raises:
            BrokerError: The broker could not answer; it is not asked again in this pass.
        """
        if not self.orders or self._asked:
            return []
        self._asked = True
        found = self._strategy.broker.find_lost_orders([sent.order for sent in self.orders])
        now = self._strategy.get_datetime()
        taken = [sent for sent in self.orders if any(sent.order is order for order in found)]
        missing = [sent for sent in self.orders if sent not in taken]
        undecided = [sent for sent in missing if self._broker_undecided(sent.order) or (_is_sent_stop(sent.order) and now - sent.at < SETTLE_TIME)]
        self._absent = [sent for sent in missing if sent not in undecided and now - sent.at < (ENTRY_SEARCH_TIME if _is_short_lived_entry(sent.order) else SETTLE_TIME)]
        self.orders = undecided + self._absent
        for sent in missing:
            if sent not in self.orders and _is_short_lived_entry(sent.order):
                self._report_forgotten(sent.order)
        return taken

    def _report_forgotten(self, order: Order) -> None:
        """Say that an entry is no longer looked for."""
        name, minutes = self._strategy.name, ENTRY_SEARCH_TIME.total_seconds() / 60
        self._strategy.log_error(
            f"[{name}] {order.asset.symbol}: the {order.order_type} {order.side} of {order.quantity} shares whose submit got no answer "
            f"was not found in {minutes:.0f} minutes and is no longer looked for: check the account"
        )

    def _broker_undecided(self, order: Order) -> bool:
        """Whether the broker still follows, as submitted, an order it does not find."""
        tracked = self._strategy.broker.get_tracked_order(order.identifier)
        return tracked is not None and tracked.status is OrderStatus.SUBMITTED


def _is_sent_stop(order: Order) -> bool:
    """Whether it is a stop that left, or may have."""
    return order.order_type is OrderType.STOP and order.status is not OrderStatus.UNPROCESSED


def _is_short_lived_entry(order: Order) -> bool:
    """Whether it is a market or limit entry. Its status says nothing: an interrupted one may have left although it reads as unprocessed."""
    return order.intent is OrderIntent.OPEN and order.order_type is not OrderType.STOP
