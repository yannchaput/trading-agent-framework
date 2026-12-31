"""Every order ORB sends: stop entries, protective stops, market closes.

The life of a trade: `enter` sends a stop entry; once it has filled a stop on the other side protects it; the stop
fills, or `flatten` cancels it and closes at market. At any moment a trade has at most one stop or close working, so two
orders can never close the same shares. Its entry can work beside the stop: one whose cancel is rejected works again.

Everything goes through `_advance`: it books what the ended orders filled, then sends the next order if none is
working. The order hooks, the check of every minute (`reconcile`, paper and live) and `flatten` all call it, so a step
that failed is simply tried again by the next caller.

Order events can be lost or sent twice, so what an order filled is read at the broker, except for a complete fill;
an answer can be older than an event, so the larger fill of the two counts.
One rule covers the entry, the stop and the close: an order that reads as cancelled although no event said so may still
fill. The desk goes on without it, but reads it again before each new order, until its end is confirmed.

The answer to an order can be lost too: every order is remembered while it is sent, and one whose submit failed is looked
for at the broker before anything else is sent for its stock. One exception: that costs one request a pass, so a second
stop that fails in the same pass is followed by the market close at once, which the broker refuses if the stop works.
"""

from __future__ import annotations

import threading
from collections.abc import Callable, Generator, Sequence
from contextlib import contextmanager
from dataclasses import dataclass, field, replace
from datetime import date, datetime, timedelta
from decimal import Decimal
from pathlib import Path
from typing import TYPE_CHECKING, NamedTuple

from trading_agent_framework.brokers.shorting import signed_quantity
from trading_agent_framework.entities.enums import OrderIntent, OrderSide, OrderStatus, OrderType, PositionSide
from trading_agent_framework.entities.order import Order
from trading_agent_framework.entities.position import Position
from trading_agent_framework.utils.clock import MARKET_TZ
from trading_agent_framework.utils.errors import BacktestError, BrokerError, OrderValidationError
from trading_agent_strategies.common.run_log import RunLog
from trading_agent_strategies.orb.parameters import OrbParameters
from trading_agent_strategies.orb.signals import Pick

if TYPE_CHECKING:
    from trading_agent_framework.core.strategy import Strategy

# What one stock's failure may raise. `BrokerError` covers every refusal: `OrderValidationError`, `JanusRefusedError`.
_ERRORS = (BrokerError, BacktestError)
_ENDED = frozenset({OrderStatus.FILL, OrderStatus.CANCELED, OrderStatus.EXPIRED, OrderStatus.ERROR})
# How long the broker's reads are not trusted: Alpaca's `pending_cancel` reads as cancelled, a position can lag its fill.
_SETTLE_TIME = timedelta(seconds=20)
# The last pass of the exit starts this long before the close: an order sent after it would wait for the next open.
_DEADLINE_MARGIN = timedelta(seconds=5)
# A close refused again and again skips up to two passes of the exit, as the other strategies share the account's request
# limit, but none of the last 10 seconds. The first refusal skips none: the cancel of the stop is often just not over yet.
_PASSES_TO_SKIP = 2
_EVERY_PASS = 10.0
_LAST_ORDER = timedelta(seconds=2)  # before the close: sending an order takes two requests, and a late one would wait for the next open
_EXIT_CANCEL_WAIT = 2.0  # seconds; one slow cancel must not hold back the other stocks' closes


@dataclass(kw_only=True)
class OrbTrade:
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


class _Sent(NamedTuple):
    """An order without an answer yet; `pick` is the trade an entry was sent for, None for a stop or a close."""

    order: Order
    at: datetime
    pick: Pick | None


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
        self._unanswered: list[_Sent] = []
        self._deadline: datetime | None = None  # the close of the session whose exit began last
        self._not_found: list[_Sent] | None = None  # those the broker does not show; None until this pass has asked it
        self._positions: list[Position] | None = None  # read once for all the closes of one pass of the exit
        self._cancelled_at: dict[str, datetime] = {}  # orders cancelled, or read as such, whose end is not confirmed: since when
        self._fewer_since: dict[str, datetime] = {}  # when the broker first showed fewer shares than the desk counts

    # --- entries -------------------------------------------------------------------------

    def enter(self, picks: Sequence[Pick]) -> None:
        """Send a stop entry for each pick; one that is refused or cannot be borrowed is skipped, not replaced."""
        for pick in picks:
            if pick.symbol in self.trades or any(sent.order.asset.symbol == pick.symbol for sent in self._unanswered):
                self._strategy.log_warning(f"[orb] {pick.symbol}: an earlier trade is not finished, no entry")
                continue
            with self._one_stock(pick.symbol):
                if pick.side is PositionSide.SHORT and not self._strategy.broker.is_shortable(pick.symbol):
                    self._strategy.log_info(f"[orb] {pick.symbol}: cannot be borrowed, no entry")
                    continue
                side = OrderSide.BUY if pick.side is PositionSide.LONG else OrderSide.SELL
                order = self._strategy.create_order(pick.symbol, pick.quantity, side, stop_price=pick.entry, intent=OrderIntent.OPEN)
                self._add_trade(pick, self._submit(order, pick), self._today())

    def _add_trade(self, pick: Pick, entry: Order, day: date) -> None:
        """Follow the trade of an accepted entry."""
        self.trades[pick.symbol] = OrbTrade(
            symbol=pick.symbol,
            side=pick.side,
            entry_level=pick.entry,
            stop_price=pick.stop,
            quantity=pick.quantity,
            entry_order_id=entry.identifier,
            day=day,
        )
        self._fewer_since.pop(pick.symbol, None)

    # --- orders without an answer ----------------------------------------------------------

    def _submit(self, order: Order, pick: Pick | None = None) -> Order:
        """Send an order, remembered until its fate is known: any error, even a refusal, or an interruption may hide that it was accepted."""
        if self._strategy.is_backtesting:
            return self._strategy.submit_order(order)
        sent = _Sent(order, self._strategy.get_datetime(), pick)
        self._unanswered.append(sent)
        try:
            accepted = self._strategy.submit_order(order)
        except OrderValidationError:  # refused here, before it was sent
            self._unanswered.remove(sent)
            raise
        self._unanswered.remove(sent)
        return accepted

    def _start_pass(self) -> None:
        """Begin a check of every stock: the broker may be asked about the orders without an answer again."""
        self._not_found = self._positions = None
        self._find_unanswered()

    def _find_unanswered(self) -> bool:
        """Take over the orders that the broker has although their submit failed, and forget those it still ignores after 20 seconds.

        One request at most in a pass, whatever the number of orders. A stock is not blocked once its order was not
        found, so a lost stop or close can show after another was sent: it is cancelled and an error logged.

        Returns:
            False when the broker was asked and could not answer.
        """
        if not self._unanswered or self._not_found is not None:
            return True
        self._not_found = []  # also after a failure: no second request in this pass
        with self._one_stock("orders without an answer"):
            found = self._strategy.broker.find_lost_orders([sent.order for sent in self._unanswered])
            now = self._strategy.get_datetime()
            taken = [sent for sent in self._unanswered if any(sent.order is order for order in found)]
            self._not_found = [sent for sent in self._unanswered if sent not in taken and now - sent.at < _SETTLE_TIME]
            self._unanswered = list(self._not_found)
            for sent in taken:
                with self._one_stock(sent.order.asset.symbol):
                    self._take_over(sent)
            return True
        return False

    def _take_over(self, sent: _Sent) -> None:
        """Follow an order that was accepted although its submit failed, or cancel it when another one took its place."""
        order, symbol = sent.order, sent.order.asset.symbol
        trade = self.trades.get(symbol)
        what = f"[orb] {symbol}: the {order.order_type} {order.side} of {order.quantity} shares whose submit failed was accepted"
        if sent.pick is not None:
            self._strategy.log_warning(what)
            self._add_trade(sent.pick, order, sent.at.astimezone(MARKET_TZ).date())
        elif trade is not None and not (trade.stop_order_id or trade.exit_order_id) and order.quantity is not None and order.quantity <= trade.held:
            self._strategy.log_warning(what)
            self._add_exit(trade, order)
        else:
            self._strategy.log_error(f"{what}, but another order closed these shares since: {order.filled_quantity} filled, the position may be reversed, check it at the broker")
            if trade is not None:
                trade.exits[order.identifier] = (Decimal(0), Decimal(0))
                self._cancelled_at[order.identifier] = self._strategy.get_datetime()
            if order.status not in _ENDED:
                self._strategy.cancel_order(order)

    def _may_be_working(self, symbol: str) -> bool:
        """Whether the broker may have an order in this stock that this pass has not looked for, or not successfully."""
        return any(sent.order.asset.symbol == symbol and sent not in (self._not_found or ()) for sent in self._unanswered)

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
        self._start_pass()
        for trade in list(self.trades.values()):
            if trade.symbol not in self.trades:  # finished by a hook during a wait below
                continue
            with self._one_stock(trade.symbol):
                self._advance(trade)
            with self._one_stock(trade.symbol):  # also when the step above failed
                # Shares while the entry still works: Alpaca refuses a stop until the rest of the entry is cancelled.
                if (trade.entered > 0 and self._entry_is_open(trade)) or self._stop_is_to_cancel(trade):
                    self._cancel_and_advance(trade)

    def flatten(self, deadline: datetime) -> None:
        """Cancel every entry and stop, then close every position at market.

        Paper and live try again until everything is closed or 5 seconds before `deadline`, even once the run was asked
        to stop. Ctrl-C ends the run after that, a second one at once. A backtest makes one pass: its cancels are
        immediate and its closes fill on the next bar.

        Args:
            deadline: The session's close.
        """
        self._deadline = deadline
        for trade in self.trades.values():
            trade.close_refusals = trade.skip_passes = 0
        try:
            self._close_all(deadline)
        except KeyboardInterrupt:
            self._strategy.log_warning("[orb] interrupted during the exit: closing the positions first, interrupt again to leave them open")
            self._close_all(deadline)
            raise
        finally:
            if not self._strategy.is_backtesting:
                self._report_unfinished()

    def _report_unfinished(self) -> None:
        """Log what the exit leaves open."""
        for trade in self.trades.values():
            if trade.held < 0:
                self._strategy.log_error(_too_many_closed(trade))
                continue
            entry_note = ", the cancel of its entry was never confirmed" if trade.entry_order_id in self._cancelled_at else ""
            self._strategy.log_error(f"[orb] {trade.symbol}: not finished before the market close, {trade.held} shares {trade.side}{entry_note}; to be closed at the next open")
        for order, _, _ in self._unanswered:
            self._strategy.log_error(f"[orb] {order.asset.symbol}: nobody knows whether the {order.order_type} {order.side} of {order.quantity} was accepted, check the account")

    def _close_all(self, deadline: datetime) -> None:
        """The passes of `flatten`."""
        last_pass = deadline - _DEADLINE_MARGIN
        while True:
            self._start_pass()
            for trade in self.trades.values():
                trade.exit_reason = trade.exit_reason or "close"  # from now on a filled entry is closed, not protected
            self._cancel(list(self.trades.values()), _EXIT_CANCEL_WAIT)
            with self._one_stock("positions"):
                self._positions = self._strategy.get_positions()
            left = (last_pass - self._strategy.get_datetime()).total_seconds()
            for trade in list(self.trades.values()):
                if trade.skip_passes > 0 and left > _EVERY_PASS:
                    trade.skip_passes -= 1
                    continue
                with self._one_stock(trade.symbol):
                    self._advance(trade)
            self._positions = None
            if self._strategy.is_backtesting or left <= 0 or not (self.trades or self._unanswered):
                return
            pause = min(self._params.close_retry_seconds, left)
            if self._strategy.executor.stopped:  # `sleep` would return at once
                self._strategy.clock.wait(pause, threading.Event())
            else:
                self._strategy.sleep(pause)

    def close_leftovers(self) -> None:
        """Paper and live, at the open: close what a halt or an outage left from an earlier day."""
        self._start_pass()
        for trade in [trade for trade in self.trades.values() if trade.day < self._today()]:
            if trade.symbol not in self.trades:  # finished by a hook during a wait below
                continue
            self._strategy.log_error(f"[orb] {trade.symbol}: the trade of {trade.day} was not finished that day, closing it now")
            trade.exit_reason = trade.exit_reason or "leftover"
            with self._one_stock(trade.symbol):
                self._advance(trade)
                self._cancel_and_advance(trade)

    # --- one step of one trade -------------------------------------------------------------

    def _advance(self, trade: OrbTrade) -> None:
        """Book the orders that ended, then send the trade's next order unless one is still working."""
        self._find_unanswered()
        self._settle(trade)
        # Judged on what was booked: an order's status can change under us, on the stream's thread.
        # What stays open: an order that read as cancelled can still fill between the read above and the order below.
        if trade.entry_price is None or trade.held <= 0 or trade.stop_order_id or trade.exit_order_id or self._may_be_working(trade.symbol):
            return
        if trade.exit_reason is None:
            self._protect(trade, trade.held)
        else:
            self._close(trade)

    def _settle(self, trade: OrbTrade) -> None:
        """Book what the trade's orders filled, and take the trade out of the book when no share is left."""
        if trade.entry_price is None or trade.entry_order_id in self._cancelled_at:
            self._settle_entry(trade)
        if trade.entry_price is None:
            return
        for identifier in list(trade.exits):
            if identifier in (trade.stop_order_id, trade.exit_order_id) or identifier in self._cancelled_at:
                self._settle_exit(trade, identifier)
        if trade.held <= 0 and not (trade.stop_order_id or trade.exit_order_id or trade.entry_order_id in self._cancelled_at):
            self._finish(trade)

    def _settle_entry(self, trade: OrbTrade) -> None:
        """Book what the entry filled, or forget the trade when the entry ended without a fill.

        The trade is kept until the end of its entry is confirmed, or its day is over.
        """
        entry, ended = self._read(trade, trade.entry_order_id)
        if trade.day < self._today():
            self._confirm_end(trade.entry_order_id, entry)
            ended = True
        filled = max(entry.filled_quantity if entry is not None else Decimal(0), trade.entered)
        if not ended and trade.entry_price is None:
            trade.entered = filled  # `reconcile` cancels the rest
            return
        confirmed = trade.entry_order_id not in self._cancelled_at
        if filled == 0 and not confirmed:
            filled = min(self._shares_at_broker(trade), trade.quantity)
        if filled > 0:
            trade.entry_price = (entry.avg_fill_price if entry is not None else None) or trade.entry_price or trade.entry_level
            trade.entered = filled
        elif confirmed:
            self._strategy.log_info(f"[orb] {trade.symbol}: the entry ended without a fill")
            del self.trades[trade.symbol]

    def _settle_exit(self, trade: OrbTrade, identifier: str) -> None:
        """Book what a stop or a close filled; one that works again after it read as cancelled is the trade's order again."""
        order, ended = self._read(trade, identifier)
        if order is not None and order.filled_quantity >= trade.exits[identifier][0]:  # an older answer shows fewer
            trade.exits[identifier] = (order.filled_quantity, order.filled_quantity * (order.avg_fill_price or trade.stop_price))
        if ended:
            self._tell_tracker(identifier, order)  # even unconfirmed: the next closing order needs these shares
            if identifier == trade.stop_order_id:
                trade.stop_order_id = None
                if trade.held <= 0 or (order is not None and order.is_filled()):
                    trade.exit_reason = "stop"  # shares it did not cover are closed: the price is past the stop
                elif order is not None and order.status is OrderStatus.ERROR:
                    trade.exit_reason = trade.exit_reason or "stop_refused"
            elif identifier == trade.exit_order_id:
                trade.exit_order_id = None
        elif order is not None and order.status not in _ENDED and not (trade.stop_order_id or trade.exit_order_id):
            if order.order_type is OrderType.STOP:
                trade.stop_order_id = identifier
            else:
                trade.exit_order_id = identifier

    def _finish(self, trade: OrbTrade) -> None:
        """Log a trade that is out of the market, and forget it. The P&L leaves the fees out."""
        if trade.held < 0:
            self._strategy.log_error(_too_many_closed(trade))
        trade.exit_reason = trade.exit_reason or "stop"  # a stop that filled after it had read as cancelled
        for identifier in trade.exits:
            self._cancelled_at.pop(identifier, None)
        assert trade.entry_price is not None  # a trade is only finished after its entry was booked
        exit_value = sum((dollars for _, dollars in trade.exits.values()), Decimal(0))
        gain = exit_value - trade.entry_price * trade.exited
        pnl = gain if trade.side is PositionSide.LONG else -gain
        self._trade_log.append(
            {
                "day": trade.day,
                "symbol": trade.symbol,
                "side": trade.side,
                "quantity": trade.exited,
                "entry_level": trade.entry_level,
                "entry_price": trade.entry_price,
                "exit_price": exit_value / trade.exited,
                "stop_price": trade.stop_price,
                "exit_reason": trade.exit_reason,
                "pnl": pnl,
            }
        )
        self._strategy.log_info(f"[orb] {trade.symbol}: {trade.side} closed ({trade.exit_reason}), P&L {pnl:.2f}")
        del self.trades[trade.symbol]

    def _protect(self, trade: OrbTrade, quantity: Decimal) -> None:
        """Send the protective stop; when it is refused (its price may be passed already), close at market instead."""
        try:
            order = self._strategy.create_order(trade.symbol, quantity, _closing_side(trade), stop_price=trade.stop_price, intent=OrderIntent.CLOSE)
            self._add_exit(trade, self._submit(order))
            self._fewer_since.pop(trade.symbol, None)
        except _ERRORS as exc:
            if not self._find_unanswered() or trade.stop_order_id is not None:
                return
            shares = self._shares_to_close(trade)
            if shares >= quantity:
                self._strategy.log_error(f"[orb] {trade.symbol}: stop refused, closing at market: {exc}")
                trade.exit_reason = "stop_refused"
                self._close(trade)  # refused, should the stop work after all: the next pass looks for both
            elif not self._fewer_for_long(trade):
                self._strategy.log_warning(f"[orb] {trade.symbol}: stop refused, the broker shows {shares} of {quantity} shares; to be sent again: {exc}")
            elif shares == 0:
                self._nothing_to_close(trade)
            else:
                self._strategy.log_error(f"[orb] {trade.symbol}: the broker still shows {shares} shares instead of {quantity}, protecting those")
                self._protect(trade, shares)

    def _close(self, trade: OrbTrade) -> None:
        """Send the market close, unless the session ends; shares the broker does not show yet are closed by a later call."""
        end = self._deadline  # yesterday's, until today's exit
        if end is not None and end.astimezone(MARKET_TZ).date() == self._today() and self._strategy.get_datetime() >= end - _LAST_ORDER:
            return
        shares = self._shares_to_close(trade)
        if shares == 0:
            self._nothing_to_close(trade)
            return
        self._fewer_since.pop(trade.symbol, None)
        try:
            order = self._strategy.create_order(trade.symbol, shares, _closing_side(trade), intent=OrderIntent.CLOSE)
            self._add_exit(trade, self._submit(order))
        except _ERRORS as exc:  # caught here so that `reconcile` still cancels an entry that may be the reason
            trade.skip_passes = min(trade.close_refusals, _PASSES_TO_SKIP)
            trade.close_refusals += 1
            self._strategy.log_error(f"[orb] {trade.symbol}: close refused, to be tried again: {exc}")

    def _add_exit(self, trade: OrbTrade, order: Order) -> None:
        """Follow an accepted stop or close."""
        if order.order_type is OrderType.STOP:
            trade.stop_order_id = order.identifier
        else:
            trade.exit_order_id = order.identifier
        trade.exits[order.identifier] = (Decimal(0), Decimal(0))

    def _nothing_to_close(self, trade: OrbTrade) -> None:
        """The broker shows none of the shares the desk still counts: they show late, or they are gone."""
        over = trade.day < self._today()
        if trade.exited > 0 and trade.entry_order_id not in self._cancelled_at and (over or self._fewer_for_long(trade)):
            self._strategy.log_error(f"[orb] {trade.symbol}: the broker does not show the last {trade.held} shares, trade finished without them")
            self._finish(trade)
        elif over:
            self._strategy.log_warning(f"[orb] {trade.symbol}: the position of {trade.day} is gone, trade dropped")
            del self.trades[trade.symbol]
        else:
            self._strategy.log_warning(f"[orb] {trade.symbol}: the broker shows no shares to close, to be tried again")

    def _cancel(self, trades: Sequence[OrbTrade], wait: float) -> None:
        """Cancel the working entry and stop of each trade, then wait up to `wait` seconds for the broker to say they ended.

        An order still working after the wait blocks its trade, as nothing is sent while one works, until a later call.
        """
        sent = []
        for trade in trades:
            with self._one_stock(trade.symbol):
                for order in self._entry_and_stop(trade):
                    with self._one_stock(trade.symbol):  # a refused cancel must not keep the other order alive
                        # The time of the first cancel, unless it was rejected: an order that works again gets 20 new seconds.
                        if order.identifier not in self._cancelled_at or self._works(order.identifier):
                            self._cancelled_at[order.identifier] = self._strategy.get_datetime()
                        self._strategy.cancel_order(order)
                        sent.append(order)
        if sent:
            self._strategy.wait_for_orders_execution(sent, wait)

    def _cancel_and_advance(self, trade: OrbTrade) -> None:
        """Cancel the entry or stop still working, if any, and send what comes after it."""
        if trade.symbol in self.trades:
            self._cancel([trade], self._params.cancel_wait_seconds)
        if trade.symbol in self.trades:  # a hook may have finished it during the wait
            self._advance(trade)

    # --- reads -----------------------------------------------------------------------------

    def _entry_and_stop(self, trade: OrbTrade) -> list[Order]:
        """The trade's entry and stop, those that can still fill."""
        identifiers = (trade.entry_order_id if self._entry_is_open(trade) else None, trade.stop_order_id)
        orders = [self._strategy.get_order(identifier) for identifier in identifiers if identifier is not None]
        return [order for order in orders if order is not None and order.status not in _ENDED]

    def _entry_is_open(self, trade: OrbTrade) -> bool:
        """Whether the entry is still to be cancelled: not booked yet, or working again after a cancel nobody confirmed."""
        return trade.entry_price is None or (trade.entry_order_id in self._cancelled_at and self._works(trade.entry_order_id))

    def _works(self, identifier: str) -> bool:
        """Whether the broker shows the order as working."""
        order = self._strategy.broker.pull_order(identifier)
        return order is not None and order.status not in _ENDED

    def _read(self, trade: OrbTrade, identifier: str) -> tuple[Order | None, bool]:
        """An order with the larger fill of the broker's answer and the events, and whether the desk may go on without it.

        An order that reads as cancelled with no event to confirm it stays in `_cancelled_at`: to be read again. A trade
        to close does not wait for it: the broker refuses the close while the order still works.
        """
        tracked = self._strategy.broker.get_tracked_order(identifier)
        if tracked is not None and tracked.status in _ENDED:  # the event of its end carries every share filled
            self._cancelled_at.pop(identifier, None)
            return tracked, True
        order = self._strategy.broker.pull_order(identifier) or tracked
        if order is not None and tracked is not None and tracked.filled_quantity > order.filled_quantity:
            order = replace(order, filled_quantity=tracked.filled_quantity, avg_fill_price=tracked.avg_fill_price)
        if order is None or order.status in _ENDED - {OrderStatus.CANCELED}:
            self._confirm_end(identifier, order)
            return order, True
        if order.status is not OrderStatus.CANCELED:
            return order, False
        ended = trade.exit_reason is not None or not self._just_cancelled(identifier)
        self._cancelled_at.setdefault(identifier, self._strategy.get_datetime())
        return order, ended

    def _confirm_end(self, identifier: str, order: Order | None) -> None:
        """The order can no longer fill: it needs no other read. The tracker comes first, so that a failure is tried again."""
        self._tell_tracker(identifier, order)
        self._cancelled_at.pop(identifier, None)

    def _tell_tracker(self, identifier: str, order: Order | None) -> None:
        """Give the tracker the end of an order whose event was lost: Janus and the money checks count from it."""
        tracked = self._strategy.broker.get_tracked_order(identifier)
        if tracked is not None and tracked.status not in _ENDED:
            self._strategy.broker.refresh_order(tracked, order)

    def _just_cancelled(self, identifier: str) -> bool:
        """Whether the desk cancelled this order too recently to believe a broker that calls it cancelled."""
        cancelled_at = self._cancelled_at.get(identifier)
        return cancelled_at is not None and self._strategy.get_datetime() - cancelled_at < _SETTLE_TIME

    def _stop_is_to_cancel(self, trade: OrbTrade) -> bool:
        """Whether the stop works although the trade must be closed, or covers fewer shares than now show at the broker."""
        stop = self._strategy.get_order(trade.stop_order_id) if trade.stop_order_id is not None else None
        if stop is None or stop.quantity is None:
            return False
        if trade.exit_reason is not None:
            return self._works(stop.identifier)
        covered = stop.quantity - trade.exits[stop.identifier][0]
        return covered < trade.held and covered < self._shares_to_close(trade)

    def _fewer_for_long(self, trade: OrbTrade) -> bool:
        """Whether the broker has shown fewer shares than the desk counts for too long to be a late read."""
        now = self._strategy.get_datetime()
        return now - self._fewer_since.setdefault(trade.symbol, now) >= _SETTLE_TIME

    def _shares_to_close(self, trade: OrbTrade) -> Decimal:
        """Shares an order may close. The broker's count and the desk's can each be late: the smaller never reverses."""
        return min(self._shares_at_broker(trade), trade.held)

    def _shares_at_broker(self, trade: OrbTrade) -> Decimal:
        """Shares the broker shows now on the trade's side, 0 when it shows none."""
        positions = self._strategy.get_positions() if self._positions is None else self._positions
        held = signed_quantity(next((position for position in positions if position.asset.symbol == trade.symbol), None))
        return max(held if trade.side is PositionSide.LONG else -held, Decimal(0))

    def _trade_of(self, order: Order) -> OrbTrade | None:
        """The trade an order belongs to, None for an order of no trade."""
        trade = self.trades.get(order.asset.symbol)
        if trade is None or order.identifier not in (trade.entry_order_id, *trade.exits):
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


def _too_many_closed(trade: OrbTrade) -> str:
    """What to do about a trade closed twice. Not closed by the desk: at the broker its shares look like anybody's in this account."""
    side = "short" if trade.side is PositionSide.LONG else "long"
    return f"[orb] {trade.symbol}: {-trade.held} shares too many were closed. The account is now {side} {-trade.held} shares of {trade.symbol} and nothing closes them: close them by hand"


def _closing_side(trade: OrbTrade) -> OrderSide:
    """The side of the orders that close the trade."""
    return OrderSide.SELL if trade.side is PositionSide.LONG else OrderSide.BUY
