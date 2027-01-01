#!/usr/bin/env python3
"""Manual paper-trading check of short selling on Alpaca; never part of pytest.

Run it by hand, during market hours, with the paper credentials of
env/.env.alpaca.integration-tests:

    uv run python scripts/tests/smoke_alpaca_short.py

It switches shorting on with a margin multiplier of 1. First it sends a short sale
of 10 F by limit 20% above the price, as earnings_open does just above the bid: PASS
when Alpaca accepts it, shows it as working with its limit price and cancels it,
without a position. A clear refusal by Alpaca, or a wrong limit price, is a FAIL and
the other checks go on. No answer, an unconfirmed cancel, a fill or a position stop
the run. Then it shorts 10 shares of F at
market, rests a protective buy stop 5% above the fill, cancels it and covers
without waiting for the end of the cancel, as ORB's exit does. Then the same
with a long: buy, sell stop 5% below, cancel, sell.

Three more answers decide whether ORB may run on paper; each is PASS, FAIL or NOT SEEN:

1. and 2. Does Alpaca refuse the cover of the short, and the sale of the long,
   while the stop is still being cancelled? If it accepts one, both orders can
   fill and the position is reversed: ORB must wait again. NOT SEEN means that
   every cancel had ended before the close arrived.
3. Do the stream's messages give `filled_qty` as the total filled so far? Only
   an order that fills in several parts can tell.

earnings_open, too, may run on paper only after an exit code of 0. One exception for
ORB: when the only FAIL is the short sale by limit and the other three answers are
PASS, ORB may run on paper.

Exit code: 0 when all four are PASS, 3 when one is NOT SEEN and none failed
(run it again), 1 on any failure.

It also prints whether multiplier 1 is enough, how the short position is
reported (`qty`, `side`) and the `side` of the fill activity. On a refusal of any
other order it prints Alpaca's message and stops: it never tries another multiplier.
Every exit, Ctrl-C included, cancels the open F orders, closes F, confirms both
at Alpaca and switches shorting off again; a second Ctrl-C stops that and prints
what is still open.

Refuses to run against a live account, with the market closed or in its last 10
minutes, or with F already held or on order.
"""

from __future__ import annotations

import logging
import signal
import sys
import time
from collections.abc import Callable, Sequence
from datetime import timedelta
from decimal import Decimal
from pathlib import Path
from typing import Any, NamedTuple, cast

from dotenv import load_dotenv

from trading_agent_framework.brokers.alpaca import orders
from trading_agent_framework.brokers.alpaca.broker import AlpacaBroker
from trading_agent_framework.brokers.alpaca.client import build_trading_client
from trading_agent_framework.brokers.alpaca.clock import AlpacaMarketClock
from trading_agent_framework.config.env import AlpacaCredentials
from trading_agent_framework.entities.asset import Asset
from trading_agent_framework.entities.enums import OrderIntent, OrderSide, OrderType
from trading_agent_framework.entities.order import Order
from trading_agent_framework.utils.errors import BrokerError, BrokerRefusedError, TradingFrameworkError

PROJECT_ROOT = Path(__file__).resolve().parents[2]
ENV_FILE = PROJECT_ROOT / "env" / ".env.alpaca.integration-tests"

STRATEGY_NAME = "smoke-test"
SYMBOL = "F"
QUANTITY = Decimal(10)
ATTEMPTS = 3  # closes sent during a cancel, on each side, before the answer is NOT SEEN
STOP_DISTANCE = Decimal("0.05")  # of the fill price
LIMIT_ABOVE = Decimal("1.2")  # times the last price: F does not get there in seconds, and Alpaca is not known to refuse a sell limit that far
LAST_START = timedelta(minutes=10)  # before the close: a run takes a few minutes, and a close sent too late waits for the next open
NOT_SEEN_EXIT_CODE = 3
WAIT_TIMEOUT_SECONDS = 30.0
POLL_INTERVAL_SECONDS = 1.0
# Alpaca's own statuses of an order that can no longer fill; `pending_cancel` still reserves its share.
FINAL_STATUSES = frozenset({"filled", "canceled", "expired", "rejected", "replaced", "done_for_day"})

logger = logging.getLogger("smoke_alpaca_short")


class SmokeTestFailure(Exception):
    """Raised for any step that didn't reach the expected state."""


class FillMessage(NamedTuple):
    """What one fill message of the stream says: the shares of this fill, and the order's `filled_qty`."""

    order_id: str
    quantity: Decimal
    filled_qty: Decimal | None


def _load_credentials() -> AlpacaCredentials:
    if not ENV_FILE.is_file():
        raise SmokeTestFailure(f"Credentials file not found: {ENV_FILE} (see scripts/tests/smoke_alpaca_orders.py)")
    load_dotenv(ENV_FILE, override=True)
    creds = AlpacaCredentials.for_trading()
    if not creds.is_paper:
        raise SmokeTestFailure("BROKER_API_IS_PAPER is not true in the credentials file. Refusing to run this script against a live account.")
    return creds


def _wait_until[T](read: Callable[[], T | None], what: str) -> T:
    """Poll `read` until its answer is truthy, and return it."""
    deadline = time.monotonic() + WAIT_TIMEOUT_SECONDS
    while time.monotonic() < deadline:
        if result := read():
            return result
        time.sleep(POLL_INTERVAL_SECONDS)
    raise SmokeTestFailure(f"Timed out after {WAIT_TIMEOUT_SECONDS}s waiting for {what}")


def _raw_status(order: Order | None) -> object:
    """Alpaca's own status of a pulled order: ours reads `pending_cancel` as canceled already."""
    raw: object = None if order is None else getattr(order.raw, "status", None)
    return getattr(raw, "value", raw)


def _open_orders(broker: AlpacaBroker) -> list[Order]:
    return [order for order in broker.pull_orders() if order.asset.symbol == SYMBOL and _raw_status(order) not in FINAL_STATUSES]


def _is_held(broker: AlpacaBroker) -> bool:
    return any(position.asset.symbol == SYMBOL for position in broker.pull_positions())


def _wait_for_status(broker: AlpacaBroker, order: Order, status: str) -> Order:
    """Wait until Alpaca's own status of `order` is `status`."""

    def read() -> Order | None:
        pulled = broker.pull_order(order.identifier)
        return pulled if _raw_status(pulled) == status else None

    return _wait_until(read, f"the {order.side} order to be {status}")


def _market_order(side: OrderSide, intent: OrderIntent) -> Order:
    return Order(STRATEGY_NAME, Asset(SYMBOL), side, quantity=QUANTITY, intent=intent)


def _cancel_open_orders(broker: AlpacaBroker) -> None:
    for order in _open_orders(broker):
        try:
            broker.cancel_order(order)
        except TradingFrameworkError:  # already on its way out, or filled: the wait that follows decides
            logger.warning("cleanup: could not cancel order %s", order.identifier, exc_info=True)


def _clean_up(broker: AlpacaBroker) -> bool:
    """Cancel every open order on F, then close it, going by what Alpaca reports.

    The run started with nothing on F, so all that is there is this script's, including an order whose submit call
    failed after Alpaca accepted it.

    Returns:
        True when Alpaca confirmed that no order and no position are left.
    """
    steps: list[tuple[str, Callable[[], object]]] = [
        ("cancel the open orders", lambda: _cancel_open_orders(broker)),
        ("see the orders ended", lambda: _wait_until(lambda: not _open_orders(broker), "the open orders to end")),
        ("close the position", lambda: broker.close_position(Asset(SYMBOL))),
        ("see the position gone", lambda: _wait_until(lambda: not _is_held(broker), "the position to be gone")),
    ]
    clean = True
    for what, step in steps:
        try:
            step()
        except Exception:  # a later step must run whatever an earlier one raised
            logger.exception("cleanup: could not %s", what)
            clean = False
    return clean


def _print_what_is_open(broker: AlpacaBroker) -> None:
    """Say that F is still open, then what Alpaca shows of it."""
    print(f"\n{SYMBOL} is still open on the paper account: in the Alpaca paper dashboard, cancel every {SYMBOL} order, then close the {SYMBOL} position.")
    try:
        for position in broker.pull_positions():
            if position.asset.symbol == SYMBOL:
                print(f"  position: {position.quantity} shares {position.side}")
        for order in _open_orders(broker):
            print(f"  order: {order.side} {order.order_type} of {order.quantity}")
    except TradingFrameworkError as exc:
        print(f"  what is left cannot be read: {exc}")


def _switch_shorting_off(broker: AlpacaBroker) -> bool:
    off = False
    try:
        broker.configure_account()
        off = True
    except TradingFrameworkError as exc:
        print(f"\n{exc}")
    finally:  # after a Ctrl-C too
        if not off:
            print("\nShorting is still ON for the paper account: switch it off in the Alpaca paper dashboard.")
    return off


def _trade(broker: AlpacaBroker, client: orders.AlpacaTradingClient) -> list[str]:
    """Check that F is free, rest a short by limit, then open, protect, cancel and close F, short first, then long.

    Returns:
        The answers about the short entry by limit, the short's cover and the long's sale, and one more FAIL when the cleanup left something on F.
    """
    if _is_held(broker) or _open_orders(broker):
        raise SmokeTestFailure(f"The account already holds or has an order on {SYMBOL}; close it first, this script closes {SYMBOL} when it ends.")
    if problem := broker.shorting_problem():
        raise SmokeTestFailure(problem)
    if not broker.is_shortable(SYMBOL):
        raise SmokeTestFailure(f"{SYMBOL} is not easy to borrow today.")

    clean = False
    try:
        verdicts = [
            _check_short_by_limit(broker),  # first: it opens no position
            _try_to_see(broker, client, OrderSide.SELL, "the cover of a short sent while its stop is being cancelled is refused"),
            _try_to_see(broker, client, OrderSide.BUY, "the sale of a long sent while its stop is being cancelled is refused"),
        ]
    finally:
        try:
            clean = _clean_up(broker)
        finally:  # after a second Ctrl-C too
            if not clean:
                _print_what_is_open(broker)
    return verdicts if clean else [*verdicts, "FAIL"]


def _try_to_see(broker: AlpacaBroker, client: orders.AlpacaTradingClient, entry_side: OrderSide, what: str) -> str:
    """Open and close a position until a close arrives during the cancel of its stop; prints and returns the answer."""
    verdict = "NOT SEEN"
    for attempt in range(1, ATTEMPTS + 1):
        print(f"\nAttempt {attempt} of {ATTEMPTS}, opening with a {entry_side}")
        entry, stop = _open_protected(broker, entry_side)
        verdict = _close_during_the_cancel(broker, stop)
        if attempt == 1:
            print(f"Side of the entry's fill activity: {_fill_side(client, entry)!r}")
        if verdict != "NOT SEEN":
            break
    _print_verdict(what, verdict)
    return verdict


def _check_short_by_limit(broker: AlpacaBroker) -> str:
    """Rest a short sale by limit far above the price and cancel it; prints and returns the answer.

    Only a definite refusal or a wrong limit price is a FAIL that lets the other checks go on. Anything uncertain, any fill
    and any position raise: the next check would sell short again.
    """
    what = "a short sale by limit far above the price is accepted, shows with its limit price and is cancelled without a position"
    price = broker.get_last_price(Asset(SYMBOL))
    if price is None:
        raise SmokeTestFailure(f"{SYMBOL} has no last price.")
    limit = (price * LIMIT_ABOVE).quantize(Decimal("0.01"))
    order = Order(STRATEGY_NAME, Asset(SYMBOL), OrderSide.SELL, order_type=OrderType.LIMIT, quantity=QUANTITY, limit_price=limit, intent=OrderIntent.OPEN)
    try:
        entry = broker.submit_order(order)
    except BrokerRefusedError as exc:  # no other error: it can hide an order that Alpaca took
        print(f"Short sale by limit at {limit}: Alpaca refused it: {exc}")
        _print_verdict(what, "FAIL")
        return "FAIL"

    def read() -> Order | None:
        pulled = broker.pull_order(entry.identifier)
        return pulled if _raw_status(pulled) in FINAL_STATUSES | {"new"} else None

    shown = _wait_until(read, "the sell order to be new")
    status = _raw_status(shown)
    if status == "rejected":
        print(f"Short sale by limit at {limit}: Alpaca took it, then its status is {status}.")
        ended, right = shown, False
    elif status == "new":
        print(f"Short sale by limit at {limit} works; Alpaca shows the limit price {shown.limit_price}.")
        broker.cancel_order(entry)
        ended, right = _wait_for_status(broker, entry, "canceled"), shown.limit_price == limit
    else:
        raise SmokeTestFailure(f"The short sale by limit is {status} instead of new.")
    if ended.filled_quantity or _is_held(broker):
        raise SmokeTestFailure(f"The short sale by limit left something: {ended.filled_quantity} shares filled, or a position on {SYMBOL}.")
    verdict = "PASS" if right else "FAIL"
    _print_verdict(what, verdict)
    return verdict


def _open_protected(broker: AlpacaBroker, side: OrderSide) -> tuple[Order, Order]:
    """Buy or short F at market and rest a stop on the other side, both confirmed by Alpaca; returns the two orders."""
    short = side is OrderSide.SELL
    entry = broker.submit_order(_market_order(side, OrderIntent.OPEN))
    filled = _wait_for_status(broker, entry, "filled")
    print(f"Market {side} of {QUANTITY} {SYMBOL} filled at {filled.avg_fill_price}{': multiplier 1 is enough' if short else ''}.")
    position = _wait_until(lambda: next((p for p in broker.pull_positions() if p.asset.symbol == SYMBOL), None), "the position")
    print(f"Raw position: qty={getattr(position.raw, 'qty', None)!r} side={getattr(position.raw, 'side', None)!r}")

    assert filled.avg_fill_price is not None, "a filled order has a price"
    stop_price = (filled.avg_fill_price * (1 + STOP_DISTANCE if short else 1 - STOP_DISTANCE)).quantize(Decimal("0.01"))
    closing = OrderSide.BUY if short else OrderSide.SELL
    stop = broker.submit_order(Order(STRATEGY_NAME, Asset(SYMBOL), closing, order_type=OrderType.STOP, quantity=QUANTITY, stop_price=stop_price, intent=OrderIntent.CLOSE))
    _wait_for_status(broker, stop, "new")
    print(f"Protective {closing} stop works at {stop_price}.")
    return entry, stop


def _close_during_the_cancel(broker: AlpacaBroker, stop: Order) -> str:
    """Cancel the stop and close at market at once; the position is closed when this returns.

    Returns:
        PASS when Alpaca refused the close until the cancel had ended, FAIL when it took it before, by its own times, and
        NOT SEEN when the cancel had ended first.
    """
    broker.cancel_order(stop)
    refusal: BrokerError | None = None
    close = _market_order(stop.side, OrderIntent.CLOSE)
    try:
        broker.submit_order(close)
    except BrokerError as exc:
        if getattr(exc.__cause__, "status_code", None) not in (403, 422):
            raise  # not a refusal: nobody knows what became of the order, the cleanup decides
        refusal = exc
    ended = _wait_for_status(broker, stop, "canceled")
    if refusal is not None:
        print(f"Close refused while the stop was being cancelled: {refusal}")
        # Accepted now, so the stop was the reason.
        close = broker.submit_order(_market_order(stop.side, OrderIntent.CLOSE))
    closed = _wait_for_status(broker, close, "filled")
    _wait_until(lambda: not _is_held(broker), "the position to be gone")
    if refusal is not None:
        return "PASS"
    sent_at, ended_at = getattr(closed.raw, "submitted_at", None), getattr(ended.raw, "canceled_at", None)
    print(f"Close accepted. Alpaca received it at {sent_at}, the stop's cancel ended at {ended_at}.")
    if sent_at is None or ended_at is None:
        return "NOT SEEN"
    return "FAIL" if sent_at < ended_at else "NOT SEEN"


def _fill_side(client: orders.AlpacaTradingClient, order: Order) -> str:
    """The `side` of the order's fill in Alpaca's account activities."""

    def read() -> str | None:
        activities = client.get("/account/activities", {"activity_types": "FILL", "direction": "desc", "page_size": 100})
        return next((a["side"] for a in activities if isinstance(a, dict) and a["order_id"] == order.identifier), None)

    return _wait_until(read, "the fill activity")


def _watch_fills(broker: AlpacaBroker) -> list[FillMessage]:
    """Start the order stream; the list returned grows with every fill message."""
    messages: list[FillMessage] = []
    stream = broker._ensure_alpaca_stream()
    handle = stream.handle_trade_update

    async def note(trade_update: Any) -> bool:
        order = trade_update.order
        if trade_update.event in ("fill", "partial_fill"):
            total = None if order.filled_qty is None else Decimal(str(order.filled_qty))
            messages.append(FillMessage(str(order.id), Decimal(str(trade_update.qty)), total))
        return await handle(trade_update)

    stream.handle_trade_update = note
    broker.start_stream()
    return messages


def _total_verdict(messages: Sequence[FillMessage]) -> str:
    """Whether `filled_qty` is the total filled so far: PASS, FAIL, or NOT SEEN when no order filled in several parts."""
    several = False
    totals: dict[str, Decimal] = {}
    for message in messages:
        several = several or message.order_id in totals
        totals[message.order_id] = totals.get(message.order_id, Decimal(0)) + message.quantity
        if message.filled_qty != totals[message.order_id]:
            return "FAIL"
    return "PASS" if several else "NOT SEEN"


def _print_verdict(what: str, verdict: str) -> None:
    print(f"\n{verdict}: {what}.")


def main() -> int:
    """Run the check on the paper account.

    Returns:
        The process exit code: 0 when every answer is PASS, 3 when one is NOT SEEN, 1 on failure.
    """
    previous = signal.signal(signal.SIGTERM, signal.default_int_handler)  # a SIGTERM ends the script as Ctrl-C does, with its cleanup
    try:
        return _run()
    finally:
        signal.signal(signal.SIGTERM, previous)


def _run() -> int:
    """`main` once a SIGTERM is caught."""
    logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)-8s | %(name)s | %(message)s")

    creds = _load_credentials()
    client = cast("orders.AlpacaTradingClient", build_trading_client(creds))
    clock = AlpacaMarketClock(client)
    session = clock.next_session()
    if session is None or clock.now() < session.open:
        raise SmokeTestFailure("The market is closed. Run this script during market hours.")
    if session.close - clock.now() < LAST_START:
        raise SmokeTestFailure("The market closes soon: this script does not start in the last 10 minutes of a session.")

    print("Paper account, market open. Switching shorting on with margin multiplier 1 ...")
    broker = AlpacaBroker.from_credentials(STRATEGY_NAME, trading=creds, data=AlpacaCredentials.for_data(), allow_short=True)
    print("Alpaca accepted the account settings with multiplier 1.")

    messages: list[FillMessage] = []
    try:
        try:
            messages = _watch_fills(broker)
        except BrokerError as exc:
            print(f"The order stream did not start ({exc}): the third question gets no answer.")
        verdicts = _trade(broker, client)
    finally:
        restored = _switch_shorting_off(broker)
        broker.stop_stream()
    for message in messages:
        print(f"Fill message: {message.quantity} shares, filled_qty={message.filled_qty}, order {message.order_id}")
    verdicts.append(_total_verdict(messages))
    _print_verdict("a stream message's `filled_qty` is the total filled so far", verdicts[-1])
    short_by_limit, *orbs = verdicts
    if not restored or "FAIL" in orbs:
        print("\nORB must not run on paper: show this output to the developer.")
        return 1
    print("\nNothing is left on the account.")
    if short_by_limit == "FAIL":
        print("earnings_open must not run on paper: show this output to the developer. ORB is not concerned by this failure.")
    if "NOT SEEN" in orbs:
        print("A NOT SEEN is not a proof: run the script again, a few times if needed.")
    if short_by_limit == "FAIL":
        return 1
    return NOT_SEEN_EXIT_CODE if "NOT SEEN" in orbs else 0


if __name__ == "__main__":
    try:
        sys.exit(main())
    except (SmokeTestFailure, TradingFrameworkError) as exc:
        # A refusal by Alpaca lands here with its own message.
        print(f"\nFAIL: {exc}")
        sys.exit(1)
