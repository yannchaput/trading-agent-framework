"""Every order an opening strategy sends: entries, protective stops, market closes.

The life of a trade: `enter` sends its entry, a stop, market or limit order; once it has filled a stop on the other side
protects it; the stop fills, or `flatten` cancels it and closes at market. A market or limit entry ends at the entry
deadline (`cancel_late_entries`). At any moment a trade has at most one stop or close working, so two orders can never
close the same shares. Its entry can work beside the stop: one whose cancel is rejected works again.

Everything goes through `_advance`: it books what the ended orders filled, then sends the next order if none is
working. The order hooks, the check of every minute (`reconcile`, paper and live) and `flatten` all call it, so a step
that failed is simply tried again by the next caller.

Order events can be lost or sent twice, so what an order filled is read at the broker, except for a complete fill;
an answer can be older than an event, so the larger fill of the two counts.
One rule covers the entry, the stop and the close: an order that reads as cancelled although no event said so may still
fill. The desk goes on without it, but reads it again before each new order, until its end is confirmed.

The answer to an order can be lost too: every order is remembered while it is sent, and one whose submit failed without a
clear refusal is looked for at the broker before anything else is sent for its stock. A stop is waited for, up to 20 seconds.
"""

from __future__ import annotations

import threading
from collections.abc import Callable, Generator, Sequence
from contextlib import contextmanager
from dataclasses import replace
from datetime import date, datetime, timedelta
from decimal import Decimal
from pathlib import Path
from typing import TYPE_CHECKING

from trading_agent_framework.brokers.shorting import held_quantity
from trading_agent_framework.entities.enums import ENDED_ORDER_STATUSES, OrderIntent, OrderSide, OrderStatus, OrderType, PositionSide
from trading_agent_framework.entities.order import Order
from trading_agent_framework.entities.position import Position
from trading_agent_framework.utils.errors import BacktestError, BrokerError, BrokerUncertainError
from trading_agent_strategies.common.opening.bars import Pick
from trading_agent_strategies.common.opening.lost_orders import SETTLE_TIME, SentOrder, UnansweredOrders
from trading_agent_strategies.common.opening.parameters import OpeningParameters
from trading_agent_strategies.common.opening.trades import OpeningTrade, closing_side, too_many_closed
from trading_agent_strategies.common.run_log import RunLog
from trading_agent_strategies.common.universe_history import market_day

if TYPE_CHECKING:
    from trading_agent_framework.core.strategy import Strategy
    from trading_agent_strategies.common.opening.state import OpeningState

# What one stock's failure may raise. `BrokerError` covers every refusal: `OrderValidationError`, `JanusRefusedError`.
_ERRORS = (BrokerError, BacktestError)
# The last pass of the exit starts this long before the close: an order sent after it would wait for the next open.
_DEADLINE_MARGIN = timedelta(seconds=5)
# A close refused again and again skips up to two passes of the exit, as the other strategies share the account's request
# limit, but none of the last 10 seconds. The first refusal skips none: the cancel of the stop is often just not over yet.
_PASSES_TO_SKIP = 2
_EVERY_PASS = 10.0
_LAST_ORDER = timedelta(seconds=2)  # before the close: sending an order takes two requests, and a late one would wait for the next open
_CANCEL_AGAIN = timedelta(seconds=60)  # a cancel still under way after this long may be stuck: it is asked for again
_EXIT_CANCEL_WAIT = 2.0  # seconds; one slow cancel must not hold back the other stocks' closes


class Desk:
    """The order desk of one run. `trades` holds the trades that are not finished, by symbol."""

    def __init__(
        self, strategy: Strategy, params: OpeningParameters, trade_log: Callable[[], Path | None], *, save: Callable[[], bool] = lambda: True, market_is_open: Callable[[], bool] = lambda: True
    ) -> None:
        """Create the desk.

        Args:
            strategy: Strategy whose broker receives the orders; it forwards its order hooks here.
            params: Strategy values.
            trade_log: Returns the JSONL file closed trades are added to, or None to not log them.
            save: Writes the state file, after every step of a stock and before every order; False when it could not.
            market_is_open: Whether an order sent now can fill now, not at the next open.
        """
        self.trades: dict[str, OpeningTrade] = {}
        self._strategy = strategy
        self._params = params
        self._trade_log = RunLog(trade_log, what="trade log")
        self._save = save
        self._market_is_open = market_is_open
        self.given_up = False  # a second Ctrl-C ended the exit: nothing more is closed
        self._unanswered = UnansweredOrders(strategy, save)
        self._deadline: datetime | None = None  # the close of the session whose exit began last
        self._positions: list[Position] | None = None  # read once for all the closes of one pass of the exit
        self._cancelled_at: dict[str, datetime] = {}  # orders cancelled, or read as such, whose end is not confirmed: since when
        self._missing_since: dict[str, datetime] = {}  # when the broker first did not find an order this process does not track
        self._fewer_since: dict[str, datetime] = {}  # when the broker first showed fewer shares than the desk counts

    # --- the state file --------------------------------------------------------------------

    def restore(self, state: OpeningState) -> None:
        """Take over what an earlier process saved, and tell its orders, already adopted from the broker, what they are for.

        An order of the strategy that the state does not explain is reported and left alone.
        """
        self.trades, self._unanswered.orders, self._cancelled_at = state.trades, state.sent, state.cancelled_at
        intents = {sent.order.client_order_id: sent.order.intent for sent in state.sent}
        for sent in state.sent:
            sent.order.status = OrderStatus.SUBMITTED  # it may have left: only the broker can tell
        for trade in self.trades.values():
            intents |= {trade.entry_order_id: OrderIntent.OPEN, **dict.fromkeys(trade.exits, OrderIntent.CLOSE)}
        for order in self._strategy.broker.tracker.get_active_orders():
            order.intent = intents.get(order.identifier) or intents.get(order.client_order_id)
            if order.intent is None:
                self._strategy.log_error(
                    f"[{self._strategy.name}] {order.asset.symbol}: no saved trade explains the {order.order_type} {order.side} of {order.quantity} at work, left as it is: check it at the broker"
                )

    def write_to(self, state: OpeningState) -> None:
        """Put what must survive this process in `state`."""
        state.trades, state.sent, state.cancelled_at = self.trades, self._unanswered.orders, self._cancelled_at

    # --- entries -------------------------------------------------------------------------

    def enter(self, picks: Sequence[Pick], until: datetime | None = None) -> None:
        """Send the entry of each pick; one that is refused or cannot be borrowed is skipped, not replaced.

        Args:
            picks: The day's trades.
            until: No entry is sent from then on.
        """
        for pick in picks:
            if self._strategy.executor.stopped:
                self._strategy.log_warning(f"[{self._strategy.name}] asked to stop: no other entry is sent")
                return
            if until is not None and self._strategy.get_datetime() >= until:
                self._strategy.log_warning(f"[{self._strategy.name}] {pick.symbol}: too late for an entry")
                continue
            if pick.symbol in self.trades or self._unanswered.has(pick.symbol):
                self._strategy.log_warning(f"[{self._strategy.name}] {pick.symbol}: an earlier trade is not finished, no entry")
                continue
            with self._one_stock(pick.symbol):
                if pick.side is PositionSide.SHORT and not self._strategy.broker.is_shortable(pick.symbol):
                    self._strategy.log_info(f"[{self._strategy.name}] {pick.symbol}: cannot be borrowed, no entry")
                    continue
                self._add_trade(pick, self._unanswered.submit(self._entry_order(pick), pick), self._today())
            if not self._strategy.is_backtesting:
                self._strategy.sleep(0)  # runs the order hooks: a fill gets its stop now, not after the last entry

    def _entry_order(self, pick: Pick) -> Order:
        """The order that enters this trade."""
        side = OrderSide.BUY if pick.side is PositionSide.LONG else OrderSide.SELL
        limit = pick.entry if pick.entry_type is OrderType.LIMIT else None
        stop = pick.entry if pick.entry_type is OrderType.STOP else None
        return self._strategy.create_order(pick.symbol, pick.quantity, side, limit_price=limit, stop_price=stop, intent=OrderIntent.OPEN)

    def _add_trade(self, pick: Pick, entry: Order, day: date) -> None:
        """Follow the trade of an accepted entry."""
        self.trades[pick.symbol] = OpeningTrade(
            symbol=pick.symbol,
            side=pick.side,
            entry_level=pick.entry,
            stop_price=pick.stop,
            quantity=pick.quantity,
            entry_order_id=entry.identifier,
            entry_type=pick.entry_type,
            exit_reason=None if day == self._today() else "leftover",
            day=day,
        )
        self._fewer_since.pop(pick.symbol, None)

    # --- orders without an answer ----------------------------------------------------------

    def _start_pass(self) -> None:
        """Begin a check of every stock: the broker may be asked about the orders without an answer again."""
        self._unanswered.start_pass()
        self._positions = None
        self._find_unanswered()

    def _find_unanswered(self) -> bool:
        """Take over the orders that the broker has although their submit failed; False when it was asked and could not answer."""
        with self._one_stock("orders without an answer"):
            for sent in self._unanswered.find():
                with self._one_stock(sent.order.asset.symbol):
                    self._take_over(sent)
            return True
        return False

    def _take_over(self, sent: SentOrder) -> None:
        """Follow an order that was accepted although its submit failed, or cancel it when another one took its place."""
        order, symbol = sent.order, sent.order.asset.symbol
        trade = self.trades.get(symbol)
        what = f"[{self._strategy.name}] {symbol}: the {order.order_type} {order.side} of {order.quantity} shares whose submit failed was accepted"
        if sent.pick is not None:
            self._strategy.log_warning(what)
            self._add_trade(sent.pick, order, market_day(sent.at))
        elif trade is not None and not (trade.stop_order_id or trade.exit_order_id) and order.quantity is not None and order.quantity <= trade.held:
            self._strategy.log_warning(what)
            self._add_exit(trade, order)
        else:
            self._strategy.log_error(f"{what}, but another order closed these shares since: {order.filled_quantity} filled, the position may be reversed, check it at the broker")
            if trade is not None:
                trade.exits[order.identifier] = (Decimal(0), Decimal(0))
                self._cancelled_at[order.identifier] = self._strategy.get_datetime()
            if order.status not in ENDED_ORDER_STATUSES:
                self._strategy.cancel_order(order)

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
        self._strategy.log_info(f"[{self._strategy.name}] {trade.symbol}: {order.order_type} {order.side} filled, last {quantity} at {price}")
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

    def reconcile(self, until: datetime | None = None) -> None:
        """Paper and live, every minute: book lost events, send a missing stop or close, stop a partly filled entry.

        Args:
            until: The time of the exit: a slow check leaves the other stocks to it from then on.
        """
        self._start_pass()
        for trade in list(self.trades.values()):
            if until is not None and self._strategy.get_datetime() >= until:
                return
            if trade.symbol not in self.trades:  # finished by a hook during a wait below
                continue
            with self._one_stock(trade.symbol):
                self._advance(trade)
            with self._one_stock(trade.symbol):  # also when the step above failed
                # Shares while the entry still works: Alpaca refuses a stop until the rest of the entry is cancelled.
                if (trade.entered > 0 and self._entry_is_open(trade)) or self._stop_is_to_cancel(trade):
                    self._cancel_and_advance(trade)

    def cancel_late_entries(self) -> None:
        """Cancel the market and limit entries that still work, and protect what they filled.

        To be called from the entry deadline on. A market entry still works then when its stock is halted: a fill hours later
        would have no signal behind it. Stop entries wait for their level all day.

        In paper and live it comes after `reconcile`, which takes over an entry whose submit got no answer.
        """
        late = []
        for trade in [trade for trade in self.trades.values() if trade.entry_type is not OrderType.STOP]:
            with self._one_stock(trade.symbol):
                if self._entry_needs_cancel(trade):
                    late.append(trade)
        self._cancel(late, self._params.cancel_wait_seconds)
        for trade in late:
            if trade.symbol in self.trades:  # a hook may have finished it during the wait
                with self._one_stock(trade.symbol):
                    self._advance(trade)

    def flatten(self, deadline: datetime, *, interrupted: bool = False) -> None:
        """Cancel every entry and stop, then close every position at market.

        Paper and live try again until everything is closed or 5 seconds before `deadline`, even once the run was asked
        to stop. Ctrl-C ends the run after that, a second one at once. A backtest makes one pass: its cancels are
        immediate and its closes fill on the next bar.

        Args:
            deadline: The session's close.
            interrupted: A Ctrl-C is the reason of this exit: the next one is the second.
        """
        self._deadline = deadline
        interrupts = 1 if interrupted else 0
        for trade in self.trades.values():
            trade.close_refusals = trade.skip_passes = 0
        try:
            while True:
                try:
                    self._close_all(deadline)
                    break
                except KeyboardInterrupt:
                    interrupts += 1
                    if interrupts > 1:
                        self.given_up = True
                        raise
                    self._strategy.log_warning(f"[{self._strategy.name}] interrupted during the exit: closing the positions first, interrupt again to leave them open")
        finally:
            if not self._strategy.is_backtesting:
                self.report_unfinished()
        if interrupts and not interrupted:
            raise KeyboardInterrupt

    def report_unfinished(self, why: str = "not finished before the market close", then: str = "to be closed at the next open") -> None:
        """Log what is left open.

        Args:
            why: Why it is.
            then: What becomes of it.
        """
        for trade in self.trades.values():
            if trade.held < 0:
                self._strategy.log_error(too_many_closed(trade, self._strategy.name))
                continue
            entry_note = ", the cancel of its entry was never confirmed" if trade.entry_order_id in self._cancelled_at else ""
            self._strategy.log_error(f"[{self._strategy.name}] {trade.symbol}: {why}, {trade.held} shares {trade.side}{entry_note}; {then}")
        for order, _, _ in self._unanswered.orders:
            self._strategy.log_error(f"[{self._strategy.name}] {order.asset.symbol}: nobody knows whether the {order.order_type} {order.side} of {order.quantity} was accepted, check the account")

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
            self._strategy.log_error(f"[{self._strategy.name}] {trade.symbol}: the trade of {trade.day} was not finished that day, closing it now")
            trade.exit_reason = trade.exit_reason or "leftover"
            with self._one_stock(trade.symbol):
                self._advance(trade)
                self._cancel_and_advance(trade)

    # --- one step of one trade -------------------------------------------------------------

    def _advance(self, trade: OpeningTrade) -> None:
        """Book the orders that ended, then send the trade's next order unless one is still working."""
        self._find_unanswered()
        self._settle(trade)
        # Judged on what was booked: an order's status can change under us, on the stream's thread.
        # What stays open: an order that read as cancelled can still fill between the read above and the order below.
        if trade.entry_price is None or trade.held <= 0 or trade.stop_order_id or trade.exit_order_id or self._unanswered.may_be_working(trade.symbol):
            return
        if not self._market_is_open():  # an event read at night, by a machine that slept over the exit
            return
        if trade.exit_reason is None:
            self._protect(trade, trade.held)
        else:
            self._close(trade)

    def _settle(self, trade: OpeningTrade) -> None:
        """Book what the trade's orders filled, and take the trade out of the book when no share is left."""
        entry = self._strategy.broker.get_tracked_order(trade.entry_order_id)
        fills_came_late = entry is not None and entry.filled_quantity > trade.entered  # after its end was booked
        if trade.entry_price is None or trade.entry_order_id in self._cancelled_at or fills_came_late:
            self._settle_entry(trade)
        if trade.entry_price is None:
            return
        for identifier in list(trade.exits):
            if identifier in (trade.stop_order_id, trade.exit_order_id) or identifier in self._cancelled_at:
                self._settle_exit(trade, identifier)
        if trade.held <= 0 and not (trade.stop_order_id or trade.exit_order_id or trade.entry_order_id in self._cancelled_at):
            self._finish(trade)

    def _settle_entry(self, trade: OpeningTrade) -> None:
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
            self._strategy.log_info(f"[{self._strategy.name}] {trade.symbol}: the entry ended without a fill")
            del self.trades[trade.symbol]

    def _settle_exit(self, trade: OpeningTrade, identifier: str) -> None:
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
        elif order is not None and order.status not in ENDED_ORDER_STATUSES and not (trade.stop_order_id or trade.exit_order_id):
            if order.order_type is OrderType.STOP:
                trade.stop_order_id = identifier
            else:
                trade.exit_order_id = identifier

    def _finish(self, trade: OpeningTrade) -> None:
        """Log a trade that is out of the market, and forget it. The P&L leaves the fees out."""
        if trade.held < 0:
            self._strategy.log_error(too_many_closed(trade, self._strategy.name))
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
        self._strategy.log_info(f"[{self._strategy.name}] {trade.symbol}: {trade.side} closed ({trade.exit_reason}), P&L {pnl:.2f}")
        del self.trades[trade.symbol]

    def _protect(self, trade: OpeningTrade, quantity: Decimal, *, again: bool = True) -> None:
        """Send the protective stop; when it is refused (its price may be passed already), close at market instead.

        One that never left is tried `again` once: a check could not read the positions, or the shares showed just after it.
        After one that left without a clear answer nothing is sent: the broker may have accepted it, and it may have filled.
        """
        order = None
        try:
            order = self._strategy.create_order(trade.symbol, quantity, closing_side(trade), stop_price=trade.stop_price, intent=OrderIntent.CLOSE)
            self._add_exit(trade, self._unanswered.submit(order))
            self._fewer_since.pop(trade.symbol, None)
        except BrokerUncertainError:  # not refused: the broker looks for it, and it blocks the stock until then
            raise
        except _ERRORS as exc:
            if not self._find_unanswered() or trade.stop_order_id is not None:
                return
            never_left = order is not None and order.status is OrderStatus.UNPROCESSED
            if not never_left and self._unanswered.may_be_working(trade.symbol):
                self._strategy.log_error(f"[{self._strategy.name}] {trade.symbol}: nobody knows yet whether the stop was accepted, the position may have no stop until then: {exc}")
                return
            shares = self._shares_to_close(trade)
            if shares >= quantity and again and never_left:
                self._protect(trade, quantity, again=False)
            elif shares >= quantity:
                self._strategy.log_error(f"[{self._strategy.name}] {trade.symbol}: stop refused, closing at market: {exc}")
                trade.exit_reason = "stop_refused"
                self._close(trade)
            elif not self._fewer_for_long(trade):
                self._strategy.log_warning(f"[{self._strategy.name}] {trade.symbol}: stop refused, the broker shows {shares} of {quantity} shares; to be sent again: {exc}")
            elif shares == 0:
                self._nothing_to_close(trade)
            else:
                self._strategy.log_error(f"[{self._strategy.name}] {trade.symbol}: the broker still shows {shares} shares instead of {quantity}, protecting those")
                self._protect(trade, shares)

    def _close(self, trade: OpeningTrade) -> None:
        """Send the market close, unless the session ends; shares the broker does not show yet are closed by a later call."""
        end = self._deadline  # yesterday's, until today's exit
        if end is not None and market_day(end) == self._today() and self._strategy.get_datetime() >= end - _LAST_ORDER:
            return
        shares = self._shares_to_close(trade)
        if shares == 0:
            self._nothing_to_close(trade)
            return
        self._fewer_since.pop(trade.symbol, None)
        try:
            order = self._strategy.create_order(trade.symbol, shares, closing_side(trade), intent=OrderIntent.CLOSE)
            self._add_exit(trade, self._unanswered.submit(order))
        except BrokerUncertainError:  # not refused, as in `_protect`
            raise
        except _ERRORS as exc:  # caught here so that `reconcile` still cancels an entry that may be the reason
            trade.skip_passes = min(trade.close_refusals, _PASSES_TO_SKIP)
            trade.close_refusals += 1
            self._strategy.log_error(f"[{self._strategy.name}] {trade.symbol}: close refused, to be tried again: {exc}")

    def _add_exit(self, trade: OpeningTrade, order: Order) -> None:
        """Follow an accepted stop or close."""
        if order.order_type is OrderType.STOP:
            trade.stop_order_id = order.identifier
        else:
            trade.exit_order_id = order.identifier
        trade.exits[order.identifier] = (Decimal(0), Decimal(0))

    def _nothing_to_close(self, trade: OpeningTrade) -> None:
        """The broker shows none of the shares the desk still counts: they show late, or they are gone."""
        over = trade.day < self._today()
        if trade.exited > 0 and trade.entry_order_id not in self._cancelled_at and (over or self._fewer_for_long(trade)):
            self._strategy.log_error(f"[{self._strategy.name}] {trade.symbol}: the broker does not show the last {trade.held} shares, trade finished without them")
            self._finish(trade)
        elif over:
            self._strategy.log_warning(f"[{self._strategy.name}] {trade.symbol}: the position of {trade.day} is gone, trade dropped")
            del self.trades[trade.symbol]
        else:
            self._strategy.log_warning(f"[{self._strategy.name}] {trade.symbol}: the broker shows no shares to close, to be tried again")

    def _cancel(self, trades: Sequence[OpeningTrade], wait: float) -> None:
        """Cancel the working entry and stop of each trade, then wait up to `wait` seconds for the broker to say they ended.

        An order still working after the wait blocks its trade, as nothing is sent while one works, until a later call.
        """
        sent = []
        for trade in trades:
            with self._one_stock(trade.symbol):
                for order in self._entry_and_stop(trade):
                    with self._one_stock(trade.symbol):  # a refused cancel must not keep the other order alive
                        self._send_cancel(order)
                        sent.append(order)
        if sent:
            self._strategy.wait_for_orders_execution(sent, wait)

    def _send_cancel(self, order: Order) -> None:
        """Ask the broker to cancel, unless it is already doing so: Tastytrade refuses a second cancel."""
        cancelled_at = self._cancelled_at.get(order.identifier)
        if cancelled_at is not None:
            shown = self._strategy.broker.pull_order(order.identifier)
            if shown is not None and shown.status is OrderStatus.CANCELLING and self._strategy.get_datetime() - cancelled_at < _CANCEL_AGAIN:
                return
            if shown is not None and shown.status not in ENDED_ORDER_STATUSES:
                cancelled_at = None  # it still shows as open: it gets 20 new seconds
        # Else the time of the first cancel stays, also when the broker did not show the order.
        if cancelled_at is None:
            self._cancelled_at[order.identifier] = self._strategy.get_datetime()
        self._strategy.cancel_order(order)

    def _cancel_and_advance(self, trade: OpeningTrade) -> None:
        """Cancel the entry or stop still working, if any, and send what comes after it."""
        if trade.symbol in self.trades:
            self._cancel([trade], self._params.cancel_wait_seconds)
        if trade.symbol in self.trades:  # a hook may have finished it during the wait
            self._advance(trade)

    # --- reads -----------------------------------------------------------------------------

    def _entry_and_stop(self, trade: OpeningTrade) -> list[Order]:
        """The trade's entry and stop, those that can still fill."""
        identifiers = (trade.entry_order_id if self._entry_is_open(trade) else None, trade.stop_order_id)
        orders = [self._strategy.get_order(identifier) for identifier in identifiers if identifier is not None]
        return [order for order in orders if order is not None and order.status not in ENDED_ORDER_STATUSES]

    def _entry_is_open(self, trade: OpeningTrade) -> bool:
        """Whether the entry is still to be cancelled: not booked yet, or working again after a cancel nobody confirmed."""
        return trade.entry_price is None or (trade.entry_order_id in self._cancelled_at and self._works(trade.entry_order_id))

    def _entry_needs_cancel(self, trade: OpeningTrade) -> bool:
        """Whether the entry may work and no cancel is already on its way."""
        identifier = trade.entry_order_id
        if identifier in self._cancelled_at:
            return not self._just_cancelled(identifier) and self._works(identifier)
        return trade.entry_price is None

    def _works(self, identifier: str) -> bool:
        """Whether the broker shows the order as working."""
        order = self._strategy.broker.pull_order(identifier)
        return order is not None and order.status not in ENDED_ORDER_STATUSES

    def _read(self, trade: OpeningTrade, identifier: str) -> tuple[Order | None, bool]:
        """An order with the larger fill of the broker's answer and the events, and whether the desk may go on without it.

        An order that reads as cancelled with no event to confirm it stays in `_cancelled_at`: to be read again. A trade
        to close does not wait for it: the broker refuses the close while the order still works.
        """
        tracked = self._strategy.broker.get_tracked_order(identifier)
        if tracked is not None and tracked.status in ENDED_ORDER_STATUSES:  # the event of its end carries every share filled
            self._cancelled_at.pop(identifier, None)
            return tracked, True
        order = self._strategy.broker.pull_order(identifier) or tracked
        if order is not None and tracked is not None and tracked.filled_quantity > order.filled_quantity:
            order = replace(order, filled_quantity=tracked.filled_quantity, avg_fill_price=tracked.avg_fill_price)
        if order is None and self._just_missing(identifier):
            return None, False
        if order is None or order.status in ENDED_ORDER_STATUSES - {OrderStatus.CANCELED}:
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
        if tracked is not None and tracked.status not in ENDED_ORDER_STATUSES:
            self._strategy.broker.refresh_order(tracked, order)

    def _just_cancelled(self, identifier: str) -> bool:
        """Whether the desk cancelled this order too recently to believe a broker that calls it cancelled."""
        cancelled_at = self._cancelled_at.get(identifier)
        return cancelled_at is not None and self._strategy.get_datetime() - cancelled_at < SETTLE_TIME

    def _just_missing(self, identifier: str) -> bool:
        """Whether the broker may only be late to show this order: after a restart, one sent a moment ago can still be missing."""
        now = self._strategy.get_datetime()
        return now - self._missing_since.setdefault(identifier, now) < SETTLE_TIME

    def _stop_is_to_cancel(self, trade: OpeningTrade) -> bool:
        """Whether the stop works although the trade must be closed, or covers fewer shares than now show at the broker."""
        stop = self._strategy.get_order(trade.stop_order_id) if trade.stop_order_id is not None else None
        if stop is None or stop.quantity is None:
            return False
        if trade.exit_reason is not None:
            return self._works(stop.identifier)
        covered = stop.quantity - trade.exits[stop.identifier][0]
        return covered < trade.held and covered < self._shares_to_close(trade)

    def _fewer_for_long(self, trade: OpeningTrade) -> bool:
        """Whether the broker has shown fewer shares than the desk counts for too long to be a late read."""
        now = self._strategy.get_datetime()
        return now - self._fewer_since.setdefault(trade.symbol, now) >= SETTLE_TIME

    def _shares_to_close(self, trade: OpeningTrade) -> Decimal:
        """Shares an order may close. The broker's count and the desk's can each be late: the smaller never reverses."""
        return min(self._shares_at_broker(trade), trade.held)

    def _shares_at_broker(self, trade: OpeningTrade) -> Decimal:
        """Shares the broker shows now on the trade's side, 0 when it shows none."""
        positions = self._strategy.get_positions() if self._positions is None else self._positions
        held = held_quantity(positions, trade.symbol)
        return max(held if trade.side is PositionSide.LONG else -held, Decimal(0))

    def _trade_of(self, order: Order) -> OpeningTrade | None:
        """The trade an order belongs to, None for an order of no trade."""
        trade = self.trades.get(order.asset.symbol)
        if trade is None or order.identifier not in (trade.entry_order_id, *trade.exits):
            return None
        return trade

    def _today(self) -> date:
        """The current date in market time."""
        return market_day(self._strategy.get_datetime())

    @contextmanager
    def _one_stock(self, symbol: str) -> Generator[None]:
        """Log what goes wrong with one stock instead of letting it stop the others, and save what changed."""
        try:
            yield
        except _ERRORS as exc:
            self._strategy.log_error(f"[{self._strategy.name}] {symbol}: {exc}")
        finally:
            self._save()
