"""Every order ORB sends: stop entries, protective stops, market closes.

The life of a trade: `enter` sends a stop entry; once it has filled a stop on the other side protects it; the stop
fills, or `flatten` cancels it and closes at market. At any moment a trade has at most one order working, so two orders
can never close the same shares.

Everything goes through `_advance`: it books what the ended orders filled, then sends the next order if none is
working. The order hooks, the check of every minute (`reconcile`, paper and live) and `flatten` all call it, so a step
that failed is simply tried again by the next caller.
"""

from __future__ import annotations

from collections.abc import Callable, Generator, Sequence
from contextlib import contextmanager
from dataclasses import dataclass
from datetime import date, datetime, timedelta
from decimal import Decimal
from pathlib import Path
from typing import TYPE_CHECKING

from trading_agent_framework.brokers.shorting import signed_quantity
from trading_agent_framework.entities.enums import OrderIntent, OrderSide, OrderStatus, PositionSide
from trading_agent_framework.entities.order import Order
from trading_agent_framework.utils.clock import MARKET_TZ
from trading_agent_framework.utils.errors import BacktestError, BrokerError
from trading_agent_strategies.common.run_log import RunLog
from trading_agent_strategies.orb.parameters import OrbParameters
from trading_agent_strategies.orb.signals import Pick

if TYPE_CHECKING:
    from trading_agent_framework.core.strategy import Strategy

# What one stock's failure may raise. `BrokerError` covers every refusal: `OrderValidationError`, `JanusRefusedError`.
_ERRORS = (BrokerError, BacktestError)
_ENDED = frozenset({OrderStatus.FILL, OrderStatus.CANCELED, OrderStatus.EXPIRED, OrderStatus.ERROR})
# Alpaca's `pending_cancel` reads as cancelled, so a cancelled order's status is not asked for before this long.
_REFRESH_AFTER = timedelta(seconds=20)
_DEADLINE_MARGIN = timedelta(seconds=10)


@dataclass(kw_only=True)
class OrbTrade:
    """One stock's trade of the day, updated in place.

    `held` and `entry_price` are set once the entry has ended. An order id is cleared once what it filled is booked.
    An `exit_reason` means that the trade must be closed at market, no longer protected.
    """

    symbol: str
    side: PositionSide
    entry_level: Decimal
    stop_price: Decimal
    quantity: Decimal  # planned shares
    entry_order_id: str
    stop_order_id: str | None = None
    exit_order_id: str | None = None
    held: Decimal = Decimal(0)
    entry_price: Decimal | None = None
    exit_value: Decimal = Decimal(0)  # dollars of the shares already closed
    exited: Decimal = Decimal(0)  # shares already closed
    exit_reason: str | None = None
    day: date


class Desk:
    """The order desk of one ORB run. `trades` holds the trades that are not finished, by symbol."""

    def __init__(self, strategy: Strategy, params: OrbParameters, trade_log: Callable[[], Path | None]) -> None:
        """Create the desk.

        Args:
            strategy: Strategy whose broker receives the orders; it forwards its order hooks here.
            params: Strategy values.
            trade_log: Returns the JSONL file closed trades are added to, or None to not log them.
        """
        self.trades: dict[str, OrbTrade] = {}
        self._strategy = strategy
        self._params = params
        self._trade_log = RunLog(trade_log, what="trade log")
        self._cancelled_at: dict[str, datetime] = {}  # when the cancel of an order was first sent

    # --- entries -------------------------------------------------------------------------

    def enter(self, picks: Sequence[Pick]) -> None:
        """Send a stop entry for each pick; one that is refused or cannot be borrowed is skipped, not replaced."""
        for pick in picks:
            if pick.symbol in self.trades:
                self._strategy.log_warning(f"[orb] {pick.symbol}: an earlier trade is not finished, no entry")
                continue
            with self._one_stock(pick.symbol):
                if pick.side is PositionSide.SHORT and not self._strategy.broker.is_shortable(pick.symbol):
                    self._strategy.log_info(f"[orb] {pick.symbol}: cannot be borrowed, no entry")
                    continue
                side = OrderSide.BUY if pick.side is PositionSide.LONG else OrderSide.SELL
                order = self._strategy.submit_order(self._strategy.create_order(pick.symbol, pick.quantity, side, stop_price=pick.entry, intent=OrderIntent.OPEN))
                self.trades[pick.symbol] = OrbTrade(
                    symbol=pick.symbol,
                    side=pick.side,
                    entry_level=pick.entry,
                    stop_price=pick.stop,
                    quantity=pick.quantity,
                    entry_order_id=order.identifier,
                    day=self._today(),
                )

    # --- order hooks ---------------------------------------------------------------------

    def on_filled(self, order: Order, price: Decimal, quantity: Decimal) -> None:
        """Protect a filled entry, or book a filled stop or close.

        Args:
            order: The filled order.
            price: Price of its last fill.
            quantity: Shares of its last fill.
        """
        trade = self._trade_of(order)
        if trade is None:
            return
        self._strategy.log_info(f"[orb] {trade.symbol}: {order.order_type} {order.side} filled, last {quantity} at {price}")
        with self._one_stock(trade.symbol):
            self._advance(trade)

    def on_canceled(self, order: Order) -> None:
        """Book an order that was cancelled or expired, and protect what a cancelled entry had filled.

        A lost stop or close is not sent again from here: a DAY order ends at the close too. `reconcile` does it.
        """
        trade = self._trade_of(order)
        if trade is None:
            return
        with self._one_stock(trade.symbol):
            if order.identifier == trade.entry_order_id:
                self._advance(trade)
            else:
                self._settle(trade)

    # --- the check of every minute, the exit, the next day ---------------------------------

    def reconcile(self) -> None:
        """Paper and live, every minute: book lost events, send a missing stop or close, stop a partly filled entry."""
        try:
            held = {position.asset.symbol for position in self._strategy.get_positions()}
        except _ERRORS as exc:
            self._strategy.log_error(f"[orb] positions unavailable, trades not checked: {exc}")
            return
        for trade in list(self.trades.values()):
            if trade.symbol not in self.trades:  # finished by a hook during a wait below
                continue
            with self._one_stock(trade.symbol):
                self._advance(trade)
                # Shares while the entry still works: Alpaca refuses a stop until the rest of the entry is cancelled.
                if trade.entry_price is None and trade.symbol in held:
                    self._cancel_and_advance(trade)

    def flatten(self, deadline: datetime) -> None:
        """Cancel every entry and stop, then close every position at market.

        Paper and live try again until everything is closed or 10 seconds before `deadline`. A backtest makes one
        pass: its cancels are immediate and its closes fill on the next bar.

        Args:
            deadline: The session's close.
        """
        for trade in self.trades.values():
            trade.exit_reason = trade.exit_reason or "close"  # from now on a filled entry is closed, not protected
        retry = self._params.close_retry_seconds
        while True:
            self._cancel(list(self.trades.values()))
            for trade in list(self.trades.values()):
                with self._one_stock(trade.symbol):
                    self._advance(trade)
            if self._strategy.is_backtesting:
                return
            out_of_time = self._strategy.get_datetime() + timedelta(seconds=retry) > deadline - _DEADLINE_MARGIN
            if not self.trades or out_of_time or self._strategy.executor.stopped:
                break
            self._strategy.sleep(retry)
        for trade in self.trades.values():
            self._strategy.log_error(f"[orb] {trade.symbol}: not closed before the market close, {trade.held} shares {trade.side}; to be closed at the next open")

    def close_leftovers(self) -> None:
        """Paper and live, at the open: close what a halt or an outage left from an earlier day."""
        for trade in [trade for trade in self.trades.values() if trade.day < self._today()]:
            self._strategy.log_error(f"[orb] {trade.symbol}: the trade of {trade.day} was not finished that day, closing it now")
            trade.exit_reason = trade.exit_reason or "leftover"
            with self._one_stock(trade.symbol):
                self._advance(trade)
                self._cancel_and_advance(trade)

    # --- one step of one trade -------------------------------------------------------------

    def _advance(self, trade: OrbTrade) -> None:
        """Book the orders that ended, then send the trade's next order unless one is still working."""
        working = self._working(trade)
        if working is not None:
            cancelled_at = self._cancelled_at.get(working.identifier)
            if cancelled_at is None or self._strategy.get_datetime() - cancelled_at >= _REFRESH_AFTER:
                self._strategy.broker.refresh_order(working)  # the event of its end may have been lost
        self._settle(trade)
        if trade.symbol not in self.trades or self._working(trade) is not None:
            return
        if trade.exit_reason is None:
            self._protect(trade)
        else:
            self._close(trade)

    def _settle(self, trade: OrbTrade) -> None:
        """Book what the trade's ended orders filled, and take the trade out of the book when no share is left."""
        if trade.entry_price is None:
            entry = self._strategy.get_order(trade.entry_order_id)
            if entry is not None and not _has_ended(entry):
                return
            if entry is not None and not entry.is_filled():  # the event of a part filled may have been lost
                entry = self._strategy.broker.pull_order(entry.identifier) or entry
            self._cancelled_at.pop(trade.entry_order_id, None)
            if entry is None or _filled(entry) == 0:
                self._strategy.log_info(f"[orb] {trade.symbol}: the entry ended without a fill")
                del self.trades[trade.symbol]
                return
            trade.held, trade.entry_price = _filled(entry), entry.avg_fill_price or trade.entry_level
        if trade.stop_order_id is not None:
            stop = self._strategy.get_order(trade.stop_order_id)
            if stop is None or _has_ended(stop):
                self._book_exit(trade, stop)
                trade.stop_order_id = None
                if trade.held <= 0:
                    trade.exit_reason = "stop"
                elif stop is not None and stop.status is OrderStatus.ERROR:
                    trade.exit_reason = trade.exit_reason or "stop_refused"
        if trade.exit_order_id is not None:
            close = self._strategy.get_order(trade.exit_order_id)
            if close is None or _has_ended(close):
                self._book_exit(trade, close)
                trade.exit_order_id = None
        if trade.held <= 0:
            self._finish(trade)

    def _book_exit(self, trade: OrbTrade, order: Order | None) -> None:
        """Take the shares an ended stop or close has traded out of the trade."""
        if order is None:
            return
        self._cancelled_at.pop(order.identifier, None)
        trade.held -= _filled(order)
        trade.exited += _filled(order)
        trade.exit_value += _filled(order) * (order.avg_fill_price or trade.stop_price)

    def _finish(self, trade: OrbTrade) -> None:
        """Log a trade that is out of the market, and forget it. The P&L leaves the fees out."""
        assert trade.entry_price is not None  # a trade is only finished after its entry was booked
        gain = trade.exit_value - trade.entry_price * trade.exited
        pnl = gain if trade.side is PositionSide.LONG else -gain
        self._trade_log.append(
            {
                "day": trade.day,
                "symbol": trade.symbol,
                "side": trade.side,
                "quantity": trade.exited,
                "entry_level": trade.entry_level,
                "entry_price": trade.entry_price,
                "exit_price": trade.exit_value / trade.exited,
                "stop_price": trade.stop_price,
                "exit_reason": trade.exit_reason,
                "pnl": pnl,
            }
        )
        self._strategy.log_info(f"[orb] {trade.symbol}: {trade.side} closed ({trade.exit_reason}), P&L {pnl:.2f}")
        del self.trades[trade.symbol]

    def _protect(self, trade: OrbTrade) -> None:
        """Send the protective stop; when it is refused (its price may be passed already), close at market instead."""
        try:
            order = self._strategy.create_order(trade.symbol, trade.held, _closing_side(trade), stop_price=trade.stop_price, intent=OrderIntent.CLOSE)
            trade.stop_order_id = self._strategy.submit_order(order).identifier
        except _ERRORS as exc:
            if self._shares_at_broker(trade) < trade.held:
                self._strategy.log_warning(f"[orb] {trade.symbol}: stop refused, the broker does not show the shares yet; to be sent again: {exc}")
                return
            self._strategy.log_error(f"[orb] {trade.symbol}: stop refused, closing at market: {exc}")
            trade.exit_reason = "stop_refused"
            self._close(trade)

    def _close(self, trade: OrbTrade) -> None:
        """Send the market close of what the broker holds now, never of the desk's own count."""
        shares = self._shares_at_broker(trade)
        if shares > 0:
            order = self._strategy.create_order(trade.symbol, shares, _closing_side(trade), intent=OrderIntent.CLOSE)
            trade.exit_order_id = self._strategy.submit_order(order).identifier
        elif trade.day < self._today():
            self._strategy.log_warning(f"[orb] {trade.symbol}: the position of {trade.day} is gone, trade dropped")
            del self.trades[trade.symbol]
        else:
            self._strategy.log_warning(f"[orb] {trade.symbol}: the broker shows no shares to close, to be tried again")

    def _cancel(self, trades: Sequence[OrbTrade]) -> None:
        """Cancel the working entry or stop of each trade, then wait for the broker to say they ended.

        An order still working after the wait blocks its trade, as nothing is sent while one works, until a later call.
        """
        sent = []
        for trade in trades:
            with self._one_stock(trade.symbol):
                order = self._working(trade)
                if order is None or order.identifier == trade.exit_order_id:
                    continue
                self._cancelled_at.setdefault(order.identifier, self._strategy.get_datetime())
                self._strategy.cancel_order(order)
                sent.append(order)
        if sent:
            self._strategy.wait_for_orders_execution(sent, self._params.cancel_wait_seconds)

    def _cancel_and_advance(self, trade: OrbTrade) -> None:
        """Cancel the entry or stop still working, if any, and send what comes after it."""
        if trade.symbol in self.trades:
            self._cancel([trade])
        if trade.symbol in self.trades:  # a hook may have finished it during the wait
            self._advance(trade)

    # --- reads -----------------------------------------------------------------------------

    def _working(self, trade: OrbTrade) -> Order | None:
        """The trade's order that can still fill: its entry, then its stop or its close."""
        entry_id = trade.entry_order_id if trade.entry_price is None else None
        for identifier in (entry_id, trade.stop_order_id, trade.exit_order_id):
            order = self._strategy.get_order(identifier) if identifier is not None else None
            if order is not None and not _has_ended(order):
                return order
        return None

    def _shares_at_broker(self, trade: OrbTrade) -> Decimal:
        """Shares the broker shows now on the trade's side, 0 when it shows none."""
        held = signed_quantity(self._strategy.get_position(trade.symbol))
        return max(held if trade.side is PositionSide.LONG else -held, Decimal(0))

    def _trade_of(self, order: Order) -> OrbTrade | None:
        """The trade an order belongs to, None for an order of no trade."""
        trade = self.trades.get(order.asset.symbol)
        if trade is None or order.identifier not in (trade.entry_order_id, trade.stop_order_id, trade.exit_order_id):
            return None
        return trade

    def _today(self) -> date:
        """The current date in market time."""
        return self._strategy.get_datetime().astimezone(MARKET_TZ).date()

    @contextmanager
    def _one_stock(self, symbol: str) -> Generator[None]:
        """Log what goes wrong with one stock instead of letting it stop the others."""
        try:
            yield
        except _ERRORS as exc:
            self._strategy.log_error(f"[orb] {symbol}: {exc}")


def _closing_side(trade: OrbTrade) -> OrderSide:
    """The side of the orders that close the trade."""
    return OrderSide.SELL if trade.side is PositionSide.LONG else OrderSide.BUY


def _has_ended(order: Order) -> bool:
    """Whether the order can no longer fill. An answer arriving after the fill can put an older status back on it."""
    return order.status in _ENDED or (order.quantity is not None and order.filled_quantity >= order.quantity)


def _filled(order: Order) -> Decimal:
    """Shares traded. A filled order traded all of them, even when the event of a part was lost."""
    return order.quantity if order.is_filled() and order.quantity is not None else order.filled_quantity
