#!/usr/bin/env python3
"""Manual check of short selling on the LIVE Tastytrade account of ORB: REAL MONEY, one share of F at a time.

Run it by hand, during market hours, while ORB is stopped:

    uv run python scripts/tests/live_check_tastytrade_short.py

ORB must not run live on Tastytrade before it has exited with 0. It reads env/.env.orb.live and sends every order through
`TastytradeBroker`, as ORB does. Its name must never start with `smoke_`: `run_smoke_tests.sh` runs all of those.

It sends nothing before you type `yes`. It then checks, each with PASS, FAIL or NOT SEEN:

1. A closing order without a position is rejected (dry runs, nothing is placed). If not, it stops here.
2. A short sale stop far below the price is accepted, and can be cancelled.
3. It shorts one share at market and sends a buy stop 5% above at once. While that stop works, is a second closing order
   refused (dry run)?
4. The stop is cancelled, Tastytrade confirms it, the share is bought back and the account is flat.
5. The short shows as `Short`, quantity 1, and each fill counts once.

3 to 5 are then done again with a share bought first.

It also prints whether the first stop was refused because the position did not show yet, and how long the position took:
ORB has no stop during that time.

Every exit, Ctrl-C included, cancels this script's orders and closes its share, then waits until Tastytrade shows nothing
of either. A second Ctrl-C stops that and prints what is still open and how to close it.

Exit code: 0 when all is PASS, 3 when something is NOT SEEN and nothing failed (run it again), 1 on any failure.
"""

from __future__ import annotations

import io
import logging
import signal
import sys
import time
from collections.abc import Callable, Sequence
from contextlib import redirect_stderr, redirect_stdout
from datetime import timedelta
from decimal import Decimal
from pathlib import Path
from typing import Any, NoReturn, TextIO

from dotenv import dotenv_values

from trading_agent_framework.brokers.factory import build_broker
from trading_agent_framework.brokers.tastytrade.broker import TastytradeBroker
from trading_agent_framework.brokers.tastytrade.client import TastytradeHTTPError
from trading_agent_framework.brokers.tastytrade.orders import build_order_json
from trading_agent_framework.config.env import BrokerKind, BrokerSettings, TastytradeSettings
from trading_agent_framework.entities.asset import Asset
from trading_agent_framework.entities.enums import ENDED_ORDER_STATUSES, OrderIntent, OrderSide, OrderType, PositionSide
from trading_agent_framework.entities.order import Order
from trading_agent_framework.entities.position import Position
from trading_agent_framework.utils.errors import BrokerError, TradingFrameworkError

ENV_FILE = Path(__file__).resolve().parents[2] / "env" / ".env.orb.live"
F = Asset("F")
STOP_DISTANCE = Decimal("0.05")  # of the fill price
LAST_START = timedelta(minutes=10)  # before the close: a close sent too late waits for the next open
WAIT_SECONDS = 30.0
POLL_SECONDS = 0.25
CLEANUP_SECONDS = 180.0  # an order without an answer takes Tastytrade's resolver more than a minute to rule out
CLEANUP_POLL_SECONDS = 2.0
FLAT_SECONDS = 10.0  # a new order or a fill can show late: the account must look flat for this long
# Tastytrade's codes for the two refusals this script looks for.
NO_POSITION = "closing_with_no_position"
STOP_WORKS = "cannot_close_against_more_than_existing_position"

logger = logging.getLogger("live_check_tastytrade_short")


class LiveCheckFailure(TradingFrameworkError):
    """A step that did not reach the expected state."""


class _Masked(io.TextIOBase):
    """The terminal, without the account number: Tastytrade's errors and the logs name it. A closed terminal is ignored."""

    def __init__(self, terminal: TextIO, account_number: str) -> None:
        self._terminal, self._number = terminal, account_number

    def write(self, text: str) -> int:
        try:
            self._terminal.write(text.replace(self._number, f"...{self._number[-4:]}"))
        except OSError:  # the cleanup must go on
            pass
        return len(text)

    def flush(self) -> None:
        try:
            self._terminal.flush()
        except OSError:
            pass


# --- small helpers ------------------------------------------------------------------------


def _wait_until[T](read: Callable[[], T | None], what: str) -> T:
    """Poll `read` until its answer is truthy, and return it."""
    deadline = time.monotonic() + WAIT_SECONDS
    while time.monotonic() < deadline:
        if result := read():
            return result
        time.sleep(POLL_SECONDS)
    raise LiveCheckFailure(f"Timed out after {WAIT_SECONDS:.0f} s waiting for {what}")


def _wait_for_status(broker: TastytradeBroker, order: Order, status: str) -> None:
    """Wait until Tastytrade's own status of `order` is `status`; an order that ends in another way is a failure."""

    def read() -> bool:
        pulled = broker.pull_order(order.identifier)
        if pulled is None:
            return False
        now = pulled.raw.get("status")
        if now != status and pulled.status in ENDED_ORDER_STATUSES:
            raise LiveCheckFailure(f"The {order.order_type} {order.side} order is {now} instead of {status}: {pulled.error_message or 'no reason given'}")
        return now == status

    _wait_until(read, f"the {order.order_type} {order.side} order to be {status}")


def _wait_filled(broker: TastytradeBroker, order: Order) -> bool:
    """Wait until `order` is filled, as ORB learns it: from the stream, else by reading the order again.

    Returns:
        Whether the stream told it.
    """
    started = time.monotonic()

    def filled() -> bool:
        if order.is_active() and time.monotonic() - started >= 5:
            broker.refresh_order(order)
        if not order.is_active() and not order.is_filled():
            raise LiveCheckFailure(f"The {order.order_type} {order.side} order ended without a fill: {order.error_message or order.status}")
        return order.is_filled()

    _wait_until(filled, f"the {order.order_type} {order.side} order to fill")
    return broker.get_tracked_order(order.identifier) is order  # `refresh_order` stops tracking it


def _position(broker: TastytradeBroker) -> Position | None:
    return next((position for position in broker.pull_positions() if position.asset == F), None)


def _order(broker: TastytradeBroker, side: OrderSide, intent: OrderIntent, stop_price: Decimal | None = None) -> Order:
    """One share of F: at market, or a stop."""
    return Order(broker.strategy_name, F, side, OrderType.MARKET if stop_price is None else OrderType.STOP, quantity=Decimal(1), stop_price=stop_price, intent=intent)


def _dry_run(broker: TastytradeBroker, order: Order) -> str | None:
    """Ask Tastytrade to check `order` without placing it, and print its warnings.

    Returns:
        Its refusal, None when it accepts.
    """
    try:
        answer = broker._session.post(broker._path("/orders/dry-run"), json=build_order_json(order))
    except TastytradeHTTPError as exc:
        return str(exc)
    for warning in answer.get("warnings") or []:
        print(f"  warning of the dry run: {warning}")
    return None


def _verdict(what: str, verdict: str) -> str:
    print(f"{verdict}: {what}.")
    return verdict


def _judge(what: str, refusal: str | None, code: str) -> str:
    """PASS when Tastytrade refused for the expected reason, FAIL when it accepted, NOT SEEN when it refused for another one."""
    print(f"  Tastytrade's answer: {refusal or 'accepted'}")
    if refusal is None:
        return _verdict(what, "FAIL")
    return _verdict(what, "PASS" if code in refusal else "NOT SEEN")


# --- the checks ---------------------------------------------------------------------------


def _check_strict_closes(broker: TastytradeBroker) -> list[str]:
    """Check 1: dry runs only."""
    return [_judge(f"a closing {side} order without a position is rejected", _dry_run(broker, _order(broker, side, OrderIntent.CLOSE)), NO_POSITION) for side in (OrderSide.SELL, OrderSide.BUY)]


def _check_resting_entry(broker: TastytradeBroker) -> str:
    """Check 2: rest a short sale stop at half the price, and cancel it."""
    price = broker.get_last_price(F)
    if price is None:
        raise LiveCheckFailure("F has no last price.")
    entry = _order(broker, OrderSide.SELL, OrderIntent.OPEN, stop_price=price / 2)
    broker.submit_order(entry)
    _wait_for_status(broker, entry, "Live")
    _cancel(broker, entry)
    return _verdict("a short sale stop far below the price is accepted and can be cancelled", "PASS")


def _cancel(broker: TastytradeBroker, order: Order) -> None:
    """Cancel `order` and wait until the exchange has confirmed it."""
    started = time.monotonic()
    broker.cancel_order(order)
    _wait_for_status(broker, order, "Cancelled")
    print(f"  cancel of the stop confirmed after {time.monotonic() - started:.1f} s")


def _check_round_trip(broker: TastytradeBroker, side: OrderSide) -> list[str]:
    """Checks 3 to 5: open one share, protect it, cancel the stop, close it."""
    short = side is OrderSide.SELL
    name = "short" if short else "long"
    closing = OrderSide.BUY if short else OrderSide.SELL
    print(f"\n--- one share {name}")

    entry = _order(broker, side, OrderIntent.OPEN)
    if refusal := _dry_run(broker, entry):
        raise LiveCheckFailure(f"Tastytrade refuses the {side} order: {refusal}")
    broker.submit_order(entry)
    told_by_stream = _wait_filled(broker, entry)
    filled_at = time.monotonic()
    stop, position = _protect(broker, entry, closing, filled_at)

    refusal = _dry_run(broker, _order(broker, closing, OrderIntent.CLOSE))
    verdicts = [_judge(f"a second closing order of the {name} is refused while its stop works", refusal, STOP_WORKS)]

    _cancel(broker, stop)
    close = _order(broker, closing, OrderIntent.CLOSE)
    broker.submit_order(close)
    told_by_stream = _wait_filled(broker, close) and told_by_stream
    _wait_until(lambda: _position(broker) is None, "the position to be gone")
    verdicts.append(_verdict(f"the {name} is closed once the cancel of its stop is confirmed", "PASS"))

    expected = PositionSide.SHORT if short else PositionSide.LONG
    print(f"  position: {position.quantity} {position.side}; filled: {entry.filled_quantity} by the entry, {close.filled_quantity} by the close")
    right = position.side is expected and position.quantity == entry.filled_quantity == close.filled_quantity == 1
    if right and not told_by_stream:
        print("  the stream did not report a fill within 5 s")
    verdicts.append(_verdict(f"the position shows as {expected} of 1 share, and each fill counts once", "FAIL" if not right else "PASS" if told_by_stream else "NOT SEEN"))
    return verdicts


def _protect(broker: TastytradeBroker, entry: Order, closing: OrderSide, filled_at: float) -> tuple[Order, Position]:
    """Send the stop at once after the fill, then time the position; a stop refused for lack of a position is sent once more."""
    assert entry.avg_fill_price is not None, "a filled order has a price"
    print(f"  {entry.side} filled at {entry.avg_fill_price}")
    stop_price = entry.avg_fill_price * (1 + STOP_DISTANCE if closing is OrderSide.BUY else 1 - STOP_DISTANCE)
    stop = _order(broker, closing, OrderIntent.CLOSE, stop_price)
    refusal = _submit_stop(broker, stop)
    first_read = time.monotonic() - filled_at
    position = _wait_until(lambda: _position(broker), "the position to show")
    print(f"  The position showed {time.monotonic() - filled_at:.2f} s after the fill (looked for from {first_read:.2f} s on).")
    refusal = refusal or _rejection(broker, stop)
    if refusal is None:
        print("  The stop sent at once after the fill was accepted.")
        return stop, position
    if NO_POSITION not in refusal:
        raise LiveCheckFailure(f"The stop was refused: {refusal}")
    print(f"  The stop sent at once after the fill was refused, because the position does not show yet: {refusal}")
    stop = _order(broker, closing, OrderIntent.CLOSE, stop_price)
    if refusal := _submit_stop(broker, stop) or _rejection(broker, stop):
        raise LiveCheckFailure(f"The stop was refused again: {refusal}")
    print(f"  A second stop was accepted: the share had no stop for {time.monotonic() - filled_at:.1f} s.")
    return stop, position


def _submit_stop(broker: TastytradeBroker, stop: Order) -> str | None:
    """Send `stop`; returns Tastytrade's refusal, None when it took the order."""
    try:
        broker.submit_order(stop)
    except BrokerError as exc:
        if not isinstance(exc.__cause__, TastytradeHTTPError):
            raise  # nobody knows what became of the order: the cleanup finds out
        return str(exc)
    return None


def _rejection(broker: TastytradeBroker, stop: Order) -> str | None:
    """Wait until `stop` works; returns the reason when it was rejected after Tastytrade had taken it, None when it works."""
    try:
        _wait_for_status(broker, stop, "Live")
    except LiveCheckFailure as exc:
        pulled = broker.pull_order(stop.identifier)
        if pulled is not None and pulled.raw.get("status") == "Rejected":
            return str(exc)
        raise
    return None


# --- the cleanup --------------------------------------------------------------------------


def _own_orders(broker: TastytradeBroker) -> list[Order]:
    """This run's orders, as Tastytrade shows them: the strategy name holds the time of the start."""
    return [order for order in broker.pull_orders() if (order.client_order_id or "").startswith(f"{broker.strategy_name}:")]


def _action(order: Order) -> str:
    return str(order.raw["legs"][0]["action"])


def _shares_left(orders: Sequence[Order]) -> Decimal:
    """What this run's fills leave open: positive long, negative short."""
    return sum((order.filled_quantity * (1 if order.side is OrderSide.BUY else -1) for order in orders), Decimal(0))


def _take_a_step(broker: TastytradeBroker) -> bool:
    """One pass of the cleanup; True when nothing of this run is left.

    It never sends an order while another one works or has an unknown outcome, and closes no more than this run opened.
    """
    unsettled = broker.tracker.get_active_orders()
    if unsettled:
        broker.find_lost_orders(unsettled)
        for order in unsettled:
            broker.refresh_order(order)
    orders = _own_orders(broker)
    working = [order for order in orders if order.status not in ENDED_ORDER_STATUSES]
    for order in working:
        closes_now = order.order_type is OrderType.MARKET and _action(order).endswith("Close")
        if not closes_now and order.raw["status"] not in ("Filled", "Cancel Requested"):
            print(f"Cleanup: cancelling the {order.order_type} {order.side} order.")
            broker.cancel_order(order)
    if working or broker.tracker.get_active_orders():
        return False
    left, position = _shares_left(orders), _position(broker)
    if left == 0:
        return position is None
    if position is not None:
        print("Cleanup: closing the share.")
        broker.submit_order(_order(broker, OrderSide.SELL if left > 0 else OrderSide.BUY, OrderIntent.CLOSE))
    return False


def _clean_up(broker: TastytradeBroker) -> bool:
    """Cancel this run's orders and close its share; True once Tastytrade has shown nothing of either for some seconds."""
    print("\nChecking that nothing is left (do not press Ctrl-C) ...")
    deadline = time.monotonic() + CLEANUP_SECONDS
    flat_since: float | None = None
    while time.monotonic() < deadline:
        flat = False
        try:
            flat = _take_a_step(broker)
        except Exception as exc:  # whatever it is, the next pass tries again
            print(f"Cleanup, to be tried again: {type(exc).__name__}: {exc}")
        if not flat:
            flat_since = None
        elif flat_since is None:
            flat_since = time.monotonic()
        elif time.monotonic() - flat_since >= FLAT_SECONDS:
            return True
        time.sleep(CLEANUP_POLL_SECONDS)
    return False


def _print_what_is_open(broker: TastytradeBroker) -> None:
    """Say what is left on the account and how to close it by hand."""
    print("\n*** SOMETHING MAY BE STILL OPEN ON YOUR REAL ACCOUNT ***")
    try:
        orders, position = _own_orders(broker), _position(broker)
        for order in orders:
            if order.status not in ENDED_ORDER_STATUSES:
                print(f"  order at work: {order.raw['order-type']}, {_action(order)}, 1 share of F")
        print(f"  position in F: {f'{position.quantity} {position.side}' if position else 'none shown'}")
        left = _shares_left(orders)
        if left:
            print(f"  by its fills, this script left {abs(left)} share {'long' if left > 0 else 'short'}: {'SELL' if left > 0 else 'BUY'} 1 share of F to close it")
    except Exception as exc:  # the way to close it must be printed whatever happens
        print(f"  what is left cannot be read: {exc}")
    print("Close it now, before the market closes, in Tastytrade's own app or website:")
    print("  1. In the list of orders, cancel every order on F that still works. Wait until it reads Cancelled.")
    print("  2. In the list of positions, look at F. Short 1: buy 1 share to close. Long 1: sell 1 share to close.")
    print("  3. Look again after a minute: no order at work and no position on F.")


# --- the run ------------------------------------------------------------------------------


def _load_env() -> tuple[dict[str, str], str]:
    """ORB's live settings and the account number, refused unless they are those of a live Tastytrade account that may short."""
    if not ENV_FILE.is_file():
        raise LiveCheckFailure(f"{ENV_FILE} does not exist: it holds ORB's live settings.")
    env = {name: value for name, value in dotenv_values(ENV_FILE).items() if value is not None}
    settings = BrokerSettings.from_env(env)
    if settings.kind is not BrokerKind.TASTYTRADE or settings.is_paper or not settings.allow_short:
        raise LiveCheckFailure(f"{ENV_FILE.name} must hold BROKER=tastytrade, BROKER_API_IS_PAPER=false and BROKER_ALLOW_SHORT=true.")
    return env, TastytradeSettings.from_env(settings.is_paper, env).account_number


def _check_start(broker: TastytradeBroker) -> None:
    """Refuse to start when the market or the account is not ready. No order is sent."""
    session, now = broker.clock.next_session(), broker.clock.now()
    if session is None or now < session.open:
        raise LiveCheckFailure("The market is closed. Run this script during market hours.")
    if session.close - now < LAST_START:
        raise LiveCheckFailure("The market closes soon: this script does not start in the last 10 minutes of a session.")
    if _position(broker) or any(order.asset == F and order.status not in ENDED_ORDER_STATUSES for order in broker.pull_orders(limit=1000)):
        raise LiveCheckFailure("The account already holds F or has an order on it: this script needs F for itself.")
    if problem := broker.shorting_problem():
        raise LiveCheckFailure(problem)
    if not broker.is_shortable("F"):
        raise LiveCheckFailure("F is not easy to borrow today.")


def _trade(broker: TastytradeBroker) -> list[str]:
    """All the checks, then the cleanup; one more FAIL when the cleanup could not confirm that nothing is left."""
    verdicts = _check_strict_closes(broker)
    if verdicts != ["PASS", "PASS"]:
        raise LiveCheckFailure("Tastytrade did not clearly reject a closing order without a position. No real order was sent.")
    clean = False
    try:
        verdicts.append(_check_resting_entry(broker))
        verdicts += _check_round_trip(broker, OrderSide.SELL)
        verdicts += _check_round_trip(broker, OrderSide.BUY)
    except TradingFrameworkError as exc:
        print(f"\nFAIL: {exc}")
        verdicts.append("FAIL")
    finally:
        try:
            clean = _clean_up(broker)
        finally:  # after a second Ctrl-C too
            if clean:
                print("Nothing is left on F.")
            else:
                _print_what_is_open(broker)
    return verdicts if clean else [*verdicts, "FAIL"]


def _exit_code(verdicts: Sequence[str]) -> int:
    """0 when every answer is PASS, 3 when one is NOT SEEN, 1 when one is FAIL."""
    if "FAIL" in verdicts:
        print("\nORB must not run live on Tastytrade: show this output to the developer.")
        return 1
    if "NOT SEEN" in verdicts:
        print("\nA NOT SEEN is not a proof: run the script again. ORB must not run live on Tastytrade before it exits with 0.")
        return 3
    print("\nEvery check passed.")
    return 0


def _check_account(env: dict[str, str]) -> int:
    """Everything after the `yes`."""
    logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)-8s | %(name)s | %(message)s", stream=sys.stdout)
    logging.getLogger("httpx").setLevel(logging.WARNING)
    # The time makes the orders of this run different from those of an earlier one.
    broker = build_broker(f"live-check-{time.strftime('%m%d%H%M%S')}", env=env)
    assert isinstance(broker, TastytradeBroker), "`_load_env` accepts no other broker"
    try:
        _check_start(broker)
        broker.start_stream()
        if not broker.wait_for_stream(WAIT_SECONDS):
            raise LiveCheckFailure(f"The account stream does not work, and ORB needs it: {broker.stream_error}")
        return _exit_code(_trade(broker))
    finally:
        broker.stop_stream()


def _hang_up(signum: int, frame: Any) -> NoReturn:
    """A closed terminal: clean up as after a Ctrl-C. The signal often comes twice, and the second must not stop the cleanup."""
    signal.signal(signal.SIGHUP, signal.SIG_IGN)
    raise KeyboardInterrupt


def main() -> int:
    """Run the check on ORB's live account.

    Returns:
        The process exit code: 0 when every answer is PASS, 3 when one is NOT SEEN, 1 on failure.
    """
    if not sys.stdin.isatty():
        print("This script trades REAL MONEY and asks before it starts: run it in a terminal.")
        return 1
    try:
        env, number = _load_env()
    except TradingFrameworkError as exc:
        print(f"FAIL: {exc}")
        return 1
    before = {signal.SIGTERM: signal.signal(signal.SIGTERM, signal.default_int_handler), signal.SIGHUP: signal.signal(signal.SIGHUP, _hang_up)}
    terminal = _Masked(sys.stdout, number)
    try:
        with redirect_stdout(terminal), redirect_stderr(terminal):
            print(f"This uses REAL MONEY: the live Tastytrade account ...{number[-4:]}.")
            print("It shorts one share of F and buys it back, then buys one share and sells it. ORB must be stopped.")
            print("It takes a few minutes. Ctrl-C once closes everything.")
            print("Type yes to start: ", end="", flush=True)
            if sys.stdin.readline().strip() != "yes":
                print("Nothing was sent: the check is not started.")
                return 1
            try:
                return _check_account(env)
            except TradingFrameworkError as exc:
                print(f"\nFAIL: {exc}")
            except KeyboardInterrupt:
                print("\nInterrupted: the check is not complete.")
            except Exception:  # here, so that its text is masked too
                logger.exception("FAIL: an error of the script itself")
            return 1
    finally:
        for number_of_signal, handler in before.items():
            signal.signal(number_of_signal, handler)


if __name__ == "__main__":
    sys.exit(main())
