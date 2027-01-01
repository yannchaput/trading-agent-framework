#!/usr/bin/env python3
"""Manual check of short selling on the LIVE Tastytrade account of ORB: REAL MONEY, one share of F at a time.

Run it by hand, during market hours, while ORB and earnings_open are stopped:

    uv run python scripts/tests/live_check_tastytrade_short.py

Neither ORB nor earnings_open may run live on Tastytrade before it has exited with 0. It reads env/.env.orb.live and
sends every order through `TastytradeBroker`, as ORB does. Its name must never start with `smoke_`: `run_smoke_tests.sh` runs all of those.

It sends nothing before you type `yes`. It then checks, each with PASS, FAIL, NOT SEEN or LATE:

1. A closing order without a position is rejected (dry runs, nothing is placed). If not, it stops here.
2. A short sale stop far below the price is accepted, and can be cancelled. So is a short sale by limit 20% above the
   price, as earnings_open sends just above the bid: it shows as working with its limit price, and leaves no position.
   A clear refusal of this limit order, or a wrong limit price, is a FAIL and the other checks go on. No answer, an
   unconfirmed cancel, a fill or a position stop the run.
3. It shorts one share at market and sends a buy stop 5% above at once. While that stop works, is a second closing order
   refused (dry run)?
4. The stop is cancelled, Tastytrade confirms it, the share is bought back and the account is flat.
5. The short shows as `Short`, quantity 1, and each fill counts once.

3 to 5 are then done again with a share bought first.

LATE means that Tastytrade did not show the position in the first read after the fill, or refused the first stop for that
reason. ORB reads the positions before it sends its stop. When the share does not show it tries once more at once, then only
at its next check, up to a minute later: the trade has no stop until then. The script prints how long the position took.

Every exit, Ctrl-C included, cancels this script's orders and closes its share, then waits until the fills it knows and the
positions both say that nothing is left. A second Ctrl-C stops that. When something may be left, it prints how to close it.

Exit code: 0 when all is PASS; 3 when something is NOT SEEN (run it again) or LATE (tell the developer before running ORB
live) and nothing failed; 1 on any failure. One exception for ORB: when the only FAIL is the short sale by limit and
every other answer is PASS, ORB may run live.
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
from trading_agent_framework.brokers.shorting import signed_quantity
from trading_agent_framework.brokers.tastytrade.broker import TastytradeBroker
from trading_agent_framework.brokers.tastytrade.client import TastytradeHTTPError
from trading_agent_framework.config.env import BrokerKind, BrokerSettings, TastytradeSettings
from trading_agent_framework.entities.asset import Asset
from trading_agent_framework.entities.enums import ENDED_ORDER_STATUSES, OrderIntent, OrderSide, OrderStatus, OrderType, PositionSide
from trading_agent_framework.entities.order import Order
from trading_agent_framework.entities.position import Position
from trading_agent_framework.utils.errors import BrokerError, BrokerRefusedError, ConfigurationError, TradingFrameworkError

ENV_FILE = Path(__file__).resolve().parents[2] / "env" / ".env.orb.live"
F = Asset("F")
STOP_DISTANCE = Decimal("0.05")  # of the fill price
LIMIT_ABOVE = Decimal("1.2")  # times the last price: F does not get there in seconds, and Tastytrade is not known to refuse a sell limit that far
LAST_START = timedelta(minutes=10)  # before the close: a close sent too late waits for the next open
WAIT_SECONDS = 30.0
POLL_SECONDS = 0.25
CLEANUP_SECONDS = 180.0  # no new pass after that; an order without an answer takes Tastytrade's resolver more than a minute to rule out
CLEANUP_POLL_SECONDS = 2.0
CLEANUP_CLOSES = 3  # refused ones, then the person must look
REFUSED_PAUSE_SECONDS = 10.0  # Tastytrade's check of a close can be late, as its positions can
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
    """Wait until `order` is filled.

    Returns:
        Whether it was known without reading the order again: from the stream, or from the answer to the order itself.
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


def _order(broker: TastytradeBroker, side: OrderSide, intent: OrderIntent, stop_price: Decimal | None = None, limit_price: Decimal | None = None) -> Order:
    """One share of F: at market, a stop, or a limit."""
    order_type = OrderType.STOP if stop_price is not None else OrderType.LIMIT if limit_price is not None else OrderType.MARKET
    return Order(broker.strategy_name, F, side, order_type, quantity=Decimal(1), stop_price=stop_price, limit_price=limit_price, intent=intent)


def _submit(broker: TastytradeBroker, sent: list[Order], order: Order) -> None:
    """Send `order`. It is noted first: the cleanup must know of it whatever happens next."""
    sent.append(order)
    broker.submit_order(order)


def _dry_run(broker: TastytradeBroker, order: Order) -> str | None:
    """Ask Tastytrade to check `order` without placing it, and print its warnings.

    Returns:
        Its refusal, None when it accepts.
    """
    try:
        answer = broker.dry_run(order)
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


def _check_resting_entry(broker: TastytradeBroker, sent: list[Order]) -> str:
    """Check 2: rest a short sale stop at half the price, and cancel it."""
    price = broker.get_last_price(F)
    if price is None:
        raise LiveCheckFailure("F has no last price.")
    entry = _order(broker, OrderSide.SELL, OrderIntent.OPEN, stop_price=price / 2)
    _submit(broker, sent, entry)
    _wait_for_status(broker, entry, "Live")
    _cancel(broker, entry)
    return _verdict("a short sale stop far below the price is accepted and can be cancelled", "PASS")


def _check_short_by_limit(broker: TastytradeBroker, sent: list[Order]) -> str:
    """The rest of check 2: rest a short sale by limit far above the price, and cancel it.

    Only a definite refusal or a wrong limit price is a FAIL that lets the other checks go on. Anything uncertain and any
    position raise: the next check would sell short again.
    """
    what = "a short sale by limit far above the price is accepted, shows with its limit price and is cancelled without a position"
    price = broker.get_last_price(F)
    if price is None:
        raise LiveCheckFailure("F has no last price.")
    entry = _order(broker, OrderSide.SELL, OrderIntent.OPEN, limit_price=(price * LIMIT_ABOVE).quantize(Decimal("0.01")))
    try:
        _submit(broker, sent, entry)
        refusal = _rejection(broker, entry)
    except BrokerRefusedError as exc:  # no other error: it can hide an order that Tastytrade took
        refusal = str(exc)
    right = False
    if refusal:
        print(f"  short sale by limit at {entry.limit_price}: Tastytrade refused it: {refusal}")
    else:
        shown = broker.pull_order(entry.identifier)
        limit = None if shown is None else shown.limit_price
        print(f"  short sale by limit at {entry.limit_price} works; Tastytrade shows the limit price {limit}")
        _cancel(broker, entry)
        right = limit == entry.limit_price
    if _position(broker) is not None:
        raise LiveCheckFailure("The short sale by limit left a position on F.")
    return _verdict(what, "PASS" if right else "FAIL")


def _cancel(broker: TastytradeBroker, order: Order) -> None:
    """Cancel `order` and wait until the exchange has confirmed it."""
    started = time.monotonic()
    broker.cancel_order(order)
    _wait_for_status(broker, order, "Cancelled")
    print(f"  cancel of the {order.order_type} order confirmed after {time.monotonic() - started:.1f} s")


def _check_round_trip(broker: TastytradeBroker, sent: list[Order], side: OrderSide) -> list[str]:
    """Checks 3 to 5: open one share, protect it, cancel the stop, close it."""
    short = side is OrderSide.SELL
    name = "short" if short else "long"
    closing = OrderSide.BUY if short else OrderSide.SELL
    print(f"\n--- one share {name}")

    entry = _order(broker, side, OrderIntent.OPEN)
    if refusal := _dry_run(broker, entry):
        raise LiveCheckFailure(f"Tastytrade refuses the {side} order: {refusal}")
    _submit(broker, sent, entry)
    entry_told = _wait_filled(broker, entry)
    stop, position, late = _protect(broker, sent, entry, closing)
    verdicts = [_verdict(f"the {name} shows in the positions at once, so ORB can send its stop at once", "LATE" if late else "PASS")]

    refusal = _dry_run(broker, _order(broker, closing, OrderIntent.CLOSE))
    verdicts.append(_judge(f"a second closing order of the {name} is refused while its stop works", refusal, STOP_WORKS))

    _cancel(broker, stop)
    close = _order(broker, closing, OrderIntent.CLOSE)
    _submit(broker, sent, close)
    close_told = _wait_filled(broker, close)
    _wait_until(lambda: _position(broker) is None, "the position to be gone")
    verdicts.append(_verdict(f"the {name} is closed once the cancel of its stop is confirmed", "PASS"))

    expected = PositionSide.SHORT if short else PositionSide.LONG
    print(f"  position: {position.quantity} {position.side}; filled: {entry.filled_quantity} by the entry, {close.filled_quantity} by the close")
    right = position.side is expected and position.quantity == entry.filled_quantity == close.filled_quantity == 1
    if not right:
        verdict = "FAIL"
    elif entry_told and close_told:
        verdict = "PASS"
    else:
        verdict = "NOT SEEN"
        print("  a fill was known only after reading the order again: the stream did not tell it within 5 s")
    verdicts.append(_verdict(f"the position shows as {expected} of 1 share, and each fill counts once", verdict))
    return verdicts


def _protect(broker: TastytradeBroker, sent: list[Order], entry: Order, closing: OrderSide) -> tuple[Order, Position, bool]:
    """Read the positions, then send the stop, as ORB does, but also when the share does not show: Tastytrade may take it.

    Returns:
        The stop that works, the position, and whether the position was missing or the first stop refused for that reason.
    """
    filled_at = time.monotonic()
    assert entry.avg_fill_price is not None, "a filled order has a price"
    print(f"  {entry.side} filled at {entry.avg_fill_price}")
    position = _position(broker)
    late = position is None
    stop_price = entry.avg_fill_price * (1 + STOP_DISTANCE if closing is OrderSide.BUY else 1 - STOP_DISTANCE)
    stop = _order(broker, closing, OrderIntent.CLOSE, stop_price)
    refusal = _submit_stop(broker, sent, stop)
    position = position or _wait_until(lambda: _position(broker), "the position to show")
    if late:
        print(f"  The position showed {time.monotonic() - filled_at:.2f} s after the fill.")
    refusal = refusal or _rejection(broker, stop)
    if refusal is None:
        print("  The stop sent right after the fill was accepted.")
        return stop, position, late
    if NO_POSITION not in refusal:
        raise LiveCheckFailure(f"The stop was refused: {refusal}")
    print(f"  The stop sent right after the fill was refused, because Tastytrade does not see the position yet: {refusal}")
    stop = _order(broker, closing, OrderIntent.CLOSE, stop_price)
    if refusal := _submit_stop(broker, sent, stop) or _rejection(broker, stop):
        raise LiveCheckFailure(f"The stop was refused again: {refusal}")
    print(f"  A second stop was accepted: the share had no stop for {time.monotonic() - filled_at:.1f} s.")
    return stop, position, True


def _submit_stop(broker: TastytradeBroker, sent: list[Order], stop: Order) -> str | None:
    """Send `stop`; returns Tastytrade's refusal, None when it took the order."""
    try:
        _submit(broker, sent, stop)
    except BrokerError as exc:
        if not isinstance(exc.__cause__, TastytradeHTTPError):
            raise  # nobody knows what became of the order: the cleanup finds out
        return str(exc)
    return None


def _rejection(broker: TastytradeBroker, order: Order) -> str | None:
    """Wait until `order` works; returns the reason when it was rejected after Tastytrade had taken it, None when it works."""
    try:
        _wait_for_status(broker, order, "Live")
    except LiveCheckFailure as exc:
        pulled = broker.pull_order(order.identifier)
        if pulled is not None and pulled.raw.get("status") == "Rejected":
            return str(exc)
        raise
    return None


# --- the cleanup --------------------------------------------------------------------------


def _shares(order: Order, shown: Order | None = None) -> Decimal:
    """What `order` is known to have filled, negative for a sale: the larger of what we were told and what Tastytrade shows."""
    filled = min(max(order.filled_quantity, shown.filled_quantity if shown else Decimal(0)), Decimal(1))
    return filled if order.side is OrderSide.BUY else -filled


def _never_left(broker: TastytradeBroker, order: Order) -> bool:
    """Whether a Ctrl-C came before `order` was sent: the broker follows an order from just before it leaves."""
    return order.status is OrderStatus.UNPROCESSED and broker.get_tracked_order(order.identifier) is None


def _take_a_step(broker: TastytradeBroker, sent: list[Order]) -> bool:
    """One pass of the cleanup; True when the known fills and the positions both say that nothing is left.

    A close leaves only when every order sent has ended, their fills leave a share open and the positions show it.
    """
    orders = [order for order in sent if not _never_left(broker, order)]
    if unsettled := [order for order in orders if order.is_active()]:
        broker.find_lost_orders(unsettled)
    shown_orders, working = [], False
    for order in orders:
        shown = broker.pull_order(order.identifier)
        shown_orders.append(shown)
        if shown is not None and order.is_active():
            broker.refresh_order(order, shown)
        shown_at_work = shown is not None and shown.is_active()  # it can show after the broker has ruled `order` out
        if not order.is_active() and not shown_at_work:
            continue
        working = True
        is_close = order.order_type is OrderType.MARKET and order.intent is OrderIntent.CLOSE
        if shown is not None and not is_close and shown.raw["status"] not in ("Filled", "Cancel Requested"):
            print(f"Cleanup: cancelling the {order.order_type} {order.side} order.")
            broker.cancel_order(shown)  # not `order`: one that was ruled out has no Tastytrade id
    if working:
        return False
    # Counted now that every order has ended: a fill told during the reads above is in it.
    left = sum((_shares(order, shown) for order, shown in zip(orders, shown_orders, strict=True)), Decimal(0))
    held = signed_quantity(_position(broker))
    if left * held > 0:
        print("Cleanup: closing the share.")
        _submit(broker, sent, _order(broker, OrderSide.SELL if left > 0 else OrderSide.BUY, OrderIntent.CLOSE))
    return left == held == 0


def _clean_up(broker: TastytradeBroker, sent: list[Order]) -> bool:
    """Cancel this run's orders and close its share; True once nothing of either was left for some seconds."""
    signal.signal(signal.SIGHUP, signal.SIG_IGN)  # a closed terminal must not stop this
    print("\nChecking that nothing is left (do not press Ctrl-C) ...")
    deadline = time.monotonic() + CLEANUP_SECONDS
    first, refused = len(sent), 0
    flat_since: float | None = None
    while time.monotonic() < deadline:
        flat = False
        try:
            flat = _take_a_step(broker, sent)
        except Exception as exc:  # whatever it is, the next pass tries again
            print(f"Cleanup: {type(exc).__name__}: {exc}")
        if not flat:
            flat_since = None
        elif flat_since is None:
            flat_since = time.monotonic()
        elif time.monotonic() - flat_since >= FLAT_SECONDS:
            return True
        before, refused = refused, sum(order.status is OrderStatus.ERROR for order in sent[first:])
        if refused >= CLEANUP_CLOSES:
            print(f"Cleanup: {refused} closing orders failed, no other is sent.")
            return False
        time.sleep(REFUSED_PAUSE_SECONDS if refused > before else CLEANUP_POLL_SECONDS)
    return False


def _print_what_is_open(broker: TastytradeBroker, sent: list[Order]) -> None:
    """Say how to close by hand, then what this script knows, and only then what Tastytrade shows."""
    print("\n*** SOMETHING MAY BE STILL OPEN ON YOUR REAL ACCOUNT ***")
    print("Look now, before the market closes, in Tastytrade's own app or website:")
    print("  1. In the list of orders, cancel every order on F that still works. Wait until it reads Cancelled.")
    print("  2. In the list of positions, look at F. Short 1: buy 1 share to close. Long 1: sell 1 share to close.")
    print("  3. Look again after a minute: no order at work and no position on F. A position can show late.")
    left = sum((_shares(order) for order in sent), Decimal(0))
    if any(order.is_active() and not _never_left(broker, order) for order in sent):  # it may still fill: a trade by hand could reverse the position
        print("This script sent an order and its result is not known. Look at the position first: follow steps 1 to 3.")
    elif left:
        holding = "long 1 share: SELL" if left > 0 else "short 1 share: BUY"
        print(f"By the fills it knows, this script is {holding} 1 share of F to close it, once the position shows.")
    else:
        print("By the fills it knows, this script holds no share. It could not confirm it.")
    try:
        position = _position(broker)
        held = f"{position.quantity} {position.side}" if position else "none shown"
        print(f"Tastytrade shows: position in F: {held}")
        for order in sent:
            if (shown := broker.pull_order(order.identifier)) is not None and shown.is_active():  # also one that the broker had ruled out
                print(f"Tastytrade shows: order {shown.raw['status']}: {shown.raw['order-type']}, {shown.raw['legs'][0]['action']}, 1 share of F")
    except Exception as exc:  # the exit code must still be given
        print(f"What Tastytrade shows cannot be read: {exc}")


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


def _trade(broker: TastytradeBroker) -> tuple[list[str], str]:
    """All the checks, then the cleanup.

    Returns:
        ORB's answers, with one more FAIL when the run stopped or the cleanup could not confirm that nothing is left, and
        the answer about the short sale by limit, which only earnings_open needs.
    """
    verdicts = _check_strict_closes(broker)
    if verdicts != ["PASS", "PASS"]:
        raise LiveCheckFailure("Tastytrade did not clearly reject a closing order without a position. No real order was sent.")
    clean = False
    short_by_limit = "PASS"  # a run that stops before or in that check has a FAIL in `verdicts`
    sent: list[Order] = []  # every order of this run
    try:
        verdicts.append(_check_resting_entry(broker, sent))
        short_by_limit = _check_short_by_limit(broker, sent)  # before any position exists
        verdicts += _check_round_trip(broker, sent, OrderSide.SELL)
        verdicts += _check_round_trip(broker, sent, OrderSide.BUY)
    except TradingFrameworkError as exc:
        print(f"\nFAIL: {exc}")
        verdicts.append("FAIL")
    finally:
        try:
            clean = _clean_up(broker, sent)
        finally:  # after a second Ctrl-C too
            if clean:
                print("Nothing is left on F.")
            else:
                _print_what_is_open(broker, sent)
    return verdicts if clean else [*verdicts, "FAIL"], short_by_limit


def _exit_code(verdicts: Sequence[str], short_by_limit: str = "PASS") -> int:
    """0 when every answer is PASS, 3 when one is NOT SEEN or LATE, 1 when one is FAIL."""
    if "FAIL" in verdicts:
        print("\nORB must not run live on Tastytrade: show this output to the developer.")
        return 1
    if "LATE" in verdicts:
        print("\nLATE: ORB's trades could be without a stop for up to a minute. Show this output: tell the developer before running ORB live.")
    if "NOT SEEN" in verdicts:
        print("\nA NOT SEEN is not a proof: run the script again. ORB must not run live on Tastytrade before it exits with 0.")
    if short_by_limit == "FAIL":
        print("\nearnings_open must not run live on Tastytrade: show this output to the developer. ORB is not concerned by this failure.")
        return 1
    if "LATE" in verdicts or "NOT SEEN" in verdicts:
        return 3
    print("\nEvery check passed.")
    return 0


def _check_account(env: dict[str, str]) -> int:
    """Everything after the `yes`."""
    logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)-8s | %(name)s | %(message)s", stream=sys.stdout)
    logging.getLogger("httpx").setLevel(logging.WARNING)
    try:
        broker = build_broker("live-check", env=env)
    except ConfigurationError as exc:  # it can name every account of the login: they must not be in an output to send
        raise LiveCheckFailure(str(exc).partition(" (its accounts")[0]) from None
    assert isinstance(broker, TastytradeBroker), "`_load_env` accepts no other broker"
    try:
        _check_start(broker)
        broker.start_stream()
        if not broker.wait_for_stream(WAIT_SECONDS):
            raise LiveCheckFailure(f"The account stream does not work, and ORB needs it: {broker.stream_error}")
        return _exit_code(*_trade(broker))
    finally:
        broker.stop_stream()


def _hang_up(signum: int, frame: Any) -> NoReturn:
    """A closed terminal: clean up as after a Ctrl-C. The signal often comes twice, and the second must not stop the cleanup."""
    signal.signal(signal.SIGHUP, signal.SIG_IGN)
    raise KeyboardInterrupt


def main() -> int:
    """Run the check on ORB's live account.

    Returns:
        The process exit code: 0 when every answer is PASS, 3 when one is NOT SEEN or LATE, 1 on failure.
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
            print("It first rests a short sale stop at half the price and a short sale by limit 20% above it, and cancels both.")
            print("Then it shorts one share of F and buys it back, then buys one share and sells it. ORB and earnings_open must be stopped.")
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
