#!/usr/bin/env python3
"""Manual paper-trading check of short selling on Alpaca; never part of pytest.

Run it by hand, during market hours, with the paper credentials of
env/.env.alpaca.integration-tests:

    uv run python scripts/tests/smoke_alpaca_short.py

It switches shorting on with a margin multiplier of 1, shorts 1 share of F at
market, rests a protective buy stop 5% above the fill, cancels it and covers.
It prints what only the real account can tell: whether multiplier 1 is enough,
how the short position is reported (`qty`, `side`) and the `side` of the fill
activity. On a refusal it prints Alpaca's message and stops: it never tries
another multiplier. Every exit cancels the open F orders, closes F, confirms
both at Alpaca and switches shorting off again.

Refuses to run against a live account, with the market closed, or with F already
held or on order.
"""

from __future__ import annotations

import logging
import sys
import time
from collections.abc import Callable
from decimal import Decimal
from pathlib import Path
from typing import cast

from dotenv import load_dotenv

from trading_agent_framework.brokers.alpaca import orders
from trading_agent_framework.brokers.alpaca.broker import AlpacaBroker
from trading_agent_framework.brokers.alpaca.client import build_trading_client
from trading_agent_framework.brokers.alpaca.clock import AlpacaMarketClock
from trading_agent_framework.config.env import AlpacaCredentials
from trading_agent_framework.entities.asset import Asset
from trading_agent_framework.entities.enums import OrderIntent, OrderSide, OrderType
from trading_agent_framework.entities.order import Order
from trading_agent_framework.utils.errors import TradingFrameworkError

PROJECT_ROOT = Path(__file__).resolve().parents[2]
ENV_FILE = PROJECT_ROOT / "env" / ".env.alpaca.integration-tests"

STRATEGY_NAME = "smoke-test"
SYMBOL = "F"
STOP_ABOVE_FILL = Decimal("1.05")
WAIT_TIMEOUT_SECONDS = 30.0
POLL_INTERVAL_SECONDS = 1.0
# Alpaca's own statuses of an order that can no longer fill; `pending_cancel` still reserves its share.
FINAL_STATUSES = frozenset({"filled", "canceled", "expired", "rejected", "replaced", "done_for_day"})

logger = logging.getLogger("smoke_alpaca_short")


class SmokeTestFailure(Exception):
    """Raised for any step that didn't reach the expected state."""


def _load_credentials() -> AlpacaCredentials:
    if not ENV_FILE.is_file():
        raise SmokeTestFailure(f"Credentials file not found: {ENV_FILE} (see scripts/tests/smoke_alpaca_orders.py)")
    load_dotenv(ENV_FILE, override=True)
    creds = AlpacaCredentials.for_trading()
    if not creds.is_paper:
        raise SmokeTestFailure("BROKER_API_IS_PAPER is not true in the credentials file. Refusing to run this script against a live account.")
    return creds


def _wait_until[T](read: Callable[[], T | None], what: str) -> T:
    """Poll `read` until it returns something."""
    deadline = time.monotonic() + WAIT_TIMEOUT_SECONDS
    while time.monotonic() < deadline:
        if (result := read()) is not None:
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
    return Order(STRATEGY_NAME, Asset(SYMBOL), side, quantity=Decimal(1), intent=intent)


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
        ("see the orders ended", lambda: _wait_until(lambda: None if _open_orders(broker) else True, "the open orders to end")),
        ("close the position", lambda: broker.close_position(Asset(SYMBOL))),
        ("see the position gone", lambda: _wait_until(lambda: None if _is_held(broker) else True, "the position to be gone")),
    ]
    clean = True
    for what, step in steps:
        try:
            step()
        except Exception:  # a later step must run whatever an earlier one raised
            logger.exception("cleanup: could not %s", what)
            clean = False
    return clean


def _switch_shorting_off(broker: AlpacaBroker) -> bool:
    try:
        broker.configure_account()
    except TradingFrameworkError as exc:
        print(f"\nShorting is still ON for the paper account ({exc}): switch it off in the Alpaca paper dashboard.")
        return False
    return True


def _trade(broker: AlpacaBroker, client: orders.AlpacaTradingClient) -> bool:
    """Check that F is free, then short, protect, cancel and cover it.

    Returns:
        True when the cleanup left nothing on F.
    """
    if _is_held(broker) or _open_orders(broker):
        raise SmokeTestFailure(f"The account already holds or has an order on {SYMBOL}; close it first, this script closes {SYMBOL} when it ends.")
    if problem := broker.shorting_problem():
        raise SmokeTestFailure(problem)
    if not broker.is_shortable(SYMBOL):
        raise SmokeTestFailure(f"{SYMBOL} is not easy to borrow today.")

    try:
        short = broker.submit_order(_market_order(OrderSide.SELL, OrderIntent.OPEN))
        filled = _wait_for_status(broker, short, "filled")
        print(f"Short of 1 {SYMBOL} filled at {filled.avg_fill_price}: multiplier 1 is enough.")

        position = _wait_until(lambda: next((p for p in broker.pull_positions() if p.asset.symbol == SYMBOL), None), "the position")
        print(f"Raw position: qty={getattr(position.raw, 'qty', None)!r} side={getattr(position.raw, 'side', None)!r}")

        assert filled.avg_fill_price is not None, "a filled order has a price"
        stop_price = (filled.avg_fill_price * STOP_ABOVE_FILL).quantize(Decimal("0.01"))
        stop = broker.submit_order(Order(STRATEGY_NAME, Asset(SYMBOL), OrderSide.BUY, order_type=OrderType.STOP, quantity=Decimal(1), stop_price=stop_price, intent=OrderIntent.CLOSE))
        print(f"Protective buy stop sent at {stop_price}; cancelling it ...")
        broker.cancel_order(stop)
        _wait_for_status(broker, stop, "canceled")
        print("Stop canceled. Covering ...")

        cover = broker.submit_order(_market_order(OrderSide.BUY, OrderIntent.CLOSE))
        _wait_for_status(broker, cover, "filled")

        def fill_side() -> str | None:
            activities = client.get("/account/activities", {"activity_types": "FILL", "direction": "desc", "page_size": 100})
            return next((a["side"] for a in activities if isinstance(a, dict) and a["order_id"] == short.identifier), None)

        print(f"Side of the short sale's fill activity: {_wait_until(fill_side, 'the fill activity')!r}")
    finally:
        clean = _clean_up(broker)
        if not clean:
            print(f"\n{SYMBOL} is still open on the paper account: in the Alpaca paper dashboard, cancel every {SYMBOL} order, then close the {SYMBOL} position.")
    return clean


def main() -> int:
    """Short, protect, cancel and cover 1 share of F on the paper account.

    Returns:
        The process exit code: 0 on success, 1 on failure.
    """
    logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)-8s | %(name)s | %(message)s")

    creds = _load_credentials()
    client = cast("orders.AlpacaTradingClient", build_trading_client(creds))
    clock = AlpacaMarketClock(client)
    session = clock.next_session()
    if session is None or clock.now() < session.open:
        raise SmokeTestFailure("The market is closed. Run this script during market hours.")

    print("Paper account, market open. Switching shorting on with margin multiplier 1 ...")
    broker = AlpacaBroker.from_credentials(STRATEGY_NAME, trading=creds, data=AlpacaCredentials.for_data(), with_stream=False, allow_short=True)
    print("Alpaca accepted the account settings with multiplier 1.")

    try:
        clean = _trade(broker, client)
    finally:
        restored = _switch_shorting_off(broker)
    if not (clean and restored):
        return 1

    print("\nPASS: shorted, protected, canceled and covered.")
    return 0


if __name__ == "__main__":
    try:
        sys.exit(main())
    except (SmokeTestFailure, TradingFrameworkError) as exc:
        # A refusal by Alpaca lands here with its own message.
        print(f"\nFAIL: {exc}")
        sys.exit(1)
