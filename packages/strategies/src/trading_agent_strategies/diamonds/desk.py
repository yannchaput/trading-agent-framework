"""The trader's order tools: the framework's orders, limited to the order sheet.

This module deliberately has NO `from __future__ import annotations`: the tool schemas are built from the real annotations.
"""

from collections.abc import Callable, Iterable
from decimal import ROUND_DOWN, Decimal
from typing import TYPE_CHECKING, Any

from trading_agent_framework.agents.tools import only, trading_tools
from trading_agent_framework.entities.order import Order
from trading_agent_framework.utils.errors import BrokerUncertainError, TradingFrameworkError
from trading_agent_strategies.common.rebalancer import submit_buy
from trading_agent_strategies.diamonds.sheet import SheetLine

if TYPE_CHECKING:
    from trading_agent_framework.core.strategy import Strategy

FILL_WAIT_SECONDS = 30
_LEAST_POSITION = Decimal("0.5")  # of a full one: a holding is never topped up, so a tiny one would keep its place for good
_SALES = ("sell", "trim")  # code places them when the trader does not
_SIDES = {"buy": "buy", "sell": "sell", "trim": "sell"}


class OrderDesk:
    """Places the orders of one session and remembers them, so that nothing is sent twice.

    `sent` holds the shares ordered per stock. An order whose outcome is unknown counts as sent.
    """

    def __init__(self, strategy: Strategy) -> None:
        """Create the desk for a strategy."""
        self._strategy = strategy
        self._sheet: dict[str, SheetLine] = {}
        self.sent: dict[str, Decimal] = {}
        self._tried: set[str] = set()
        self._sales: list[Order] = []

    def set_sheet(self, lines: Iterable[SheetLine]) -> None:
        """Work on a new sheet."""
        self._sheet = {line.symbol: line for line in lines}
        self.sent, self._tried = {}, set()  # `_sales` stays: a purchase also waits for the sales of the sheet before

    def place_required(self) -> None:
        """Place the sales the sheet requires and that were not sent yet. Never a purchase."""
        for line in self._sheet.values():
            if line.action not in _SALES:
                continue
            missing = line.shares - self.sent.get(line.symbol, Decimal(0))
            if missing > 0 and "error" in (answer := self._send(line, missing)):
                self._strategy.log_warning(f"required sale of {missing:f} {line.symbol} not placed: {answer['error']}")

    def tools(self) -> list[Callable[..., dict[str, Any]]]:
        """The trader's tools: `submit_order`, `close_position` and the framework's `get_orders`."""

        def submit_order(symbol: str, quantity: float, side: str) -> dict[str, Any]:
            """Submit a market order for a stock on the order sheet; quantity is in shares, side is buy or sell. A purchase always has the size on the sheet."""
            line = self._sheet.get(symbol.strip().upper())
            if line is None:
                return {"error": f"{symbol} is not on the order sheet; it lists {', '.join(self._sheet) or 'nothing'}"}
            if _SIDES.get(line.action) != side.strip().lower():
                return {"error": f"the order sheet says to {line.action} {line.symbol}, not to {side}"}
            left = line.shares - self.sent.get(line.symbol, Decimal(0))
            wanted = Decimal(str(quantity))
            if not wanted > 0:
                return {"error": "quantity must be above 0"}
            if line.action == "buy":
                if line.symbol in self.sent:
                    return {"error": f"the purchase of {line.symbol} was already sent"}
                return self._sales_first() or self._send(line, line.shares)
            if wanted > left + Decimal("0.000001"):
                return {"error": f"you can still {side} at most {left:f} shares of {line.symbol}"}
            return self._send(line, min(wanted, left))

        def close_position(symbol: str) -> dict[str, Any]:
            """Sell the whole position in a stock the order sheet says to sell."""
            line = self._sheet.get(symbol.strip().upper())
            if line is None or line.action != "sell":
                return {"error": f"the order sheet says to {line.action if line else 'do nothing with'} {symbol}; use submit_order for a trim"}
            left = line.shares - self.sent.get(line.symbol, Decimal(0))
            return self._send(line, left) if left > 0 else {"error": f"the sale of {line.symbol} was already sent"}

        for tool in (submit_order, close_position):
            vars(tool)["mutates_trading"] = True
        return [submit_order, close_position, *only(trading_tools(self._strategy), {"get_orders"})]

    def _sales_first(self) -> dict[str, Any] | None:
        """A refusal while a required sale was not tried yet; else None, once the sales had time to fill (they pay for the purchases)."""
        waiting = [line.symbol for line in self._sheet.values() if line.action in _SALES and line.symbol not in self._tried]
        if waiting:
            return {"error": f"sell first: {', '.join(waiting)}"}
        if self._sales and not self._strategy.is_backtesting:
            self._strategy.wait_for_orders_execution(self._sales, FILL_WAIT_SECONDS)
        self._sales = []
        return None

    def _send(self, line: SheetLine, quantity: Decimal) -> dict[str, Any]:
        """Place one order for the line and remember it."""
        strategy, symbol = self._strategy, line.symbol
        self._tried.add(symbol)
        try:
            if line.action == "buy":
                affordable = (strategy.spendable_cash() / line.price).quantize(Decimal("0.000001"), rounding=ROUND_DOWN)
                if affordable < line.shares * _LEAST_POSITION:
                    return {"error": f"not enough cash for half a position in {symbol}: it is not bought"}
                order, quantity = submit_buy(strategy, symbol, min(quantity, affordable), float(line.price))
            elif line.action == "sell" and ((position := strategy.get_position(symbol)) is None or position.quantity == quantity):
                order = strategy.close_position(symbol)  # not while a trim is open: it would sell those shares twice
            else:
                order = strategy.submit_order(strategy.create_order(symbol, quantity, "sell"))
        except BrokerUncertainError as exc:
            self.sent[symbol] = line.shares  # it may exist: never sent again
            return {"error": f"the outcome of this order is unknown ({exc}); do not send it again"}
        except TradingFrameworkError as exc:
            return {"error": str(exc)}
        if order is None:
            return {"error": f"there is no position in {symbol}"}
        self.sent[symbol] = self.sent.get(symbol, Decimal(0)) + quantity
        if line.action != "buy":
            self._sales.append(order)
        return {"identifier": order.identifier, "symbol": symbol, "side": order.side.value, "quantity": float(quantity), "status": order.status.value}
