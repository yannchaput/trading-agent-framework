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
another multiplier. The account is left with shorting on until a broker without
`allow_short` starts on it.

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
from trading_agent_framework.entities.enums import OrderIntent, OrderSide, OrderStatus, OrderType
from trading_agent_framework.entities.order import Order
from trading_agent_framework.utils.errors import TradingFrameworkError

PROJECT_ROOT = Path(__file__).resolve().parents[2]
ENV_FILE = PROJECT_ROOT / "env" / ".env.alpaca.integration-tests"

STRATEGY_NAME = "smoke-test"
SYMBOL = "F"
STOP_ABOVE_FILL = Decimal("1.05")
WAIT_TIMEOUT_SECONDS = 30.0
POLL_INTERVAL_SECONDS = 1.0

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


def _wait_for_status(broker: AlpacaBroker, order: Order, status: str) -> Order:
    """Wait for Alpaca's own status: ours reads `pending_cancel` as canceled already."""

    def read() -> Order | None:
        pulled = broker.pull_order(order.identifier)
        raw: object = None if pulled is None else getattr(pulled.raw, "status", None)
        return pulled if getattr(raw, "value", raw) == status else None

    return _wait_until(read, f"the {order.side} order to be {status}")


def _market_order(side: OrderSide, intent: OrderIntent) -> Order:
    return Order(STRATEGY_NAME, Asset(SYMBOL), side, quantity=Decimal(1), intent=intent)


def _clean_up(broker: AlpacaBroker, sent: list[Order]) -> None:
    """Cancel what still rests, then close the position."""
    for order in sent:
        try:
            current = broker.pull_order(order.identifier)
            if current is not None and current.status not in (OrderStatus.FILL, OrderStatus.CANCELED, OrderStatus.EXPIRED, OrderStatus.ERROR):
                broker.cancel_order(current)
                _wait_for_status(broker, current, "canceled")
        except TradingFrameworkError, SmokeTestFailure:
            logger.exception("cleanup: could not cancel order %s; check the paper account", order.identifier)
    try:
        if broker.close_position(Asset(SYMBOL)) is not None:
            print(f"Cleanup: closing the {SYMBOL} position left on the account.")
    except TradingFrameworkError:
        logger.exception("cleanup: could not close %s; check the paper account", SYMBOL)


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

    if any(p.asset.symbol == SYMBOL for p in broker.pull_positions()) or any(o.asset.symbol == SYMBOL and o.is_active() for o in broker.pull_orders()):
        raise SmokeTestFailure(f"The account already holds or has an order on {SYMBOL}; close it first, this script closes {SYMBOL} when it ends.")
    if problem := broker.shorting_problem():
        raise SmokeTestFailure(problem)
    if not broker.is_shortable(SYMBOL):
        raise SmokeTestFailure(f"{SYMBOL} is not easy to borrow today.")

    sent: list[Order] = []
    try:
        short = broker.submit_order(_market_order(OrderSide.SELL, OrderIntent.OPEN))
        sent.append(short)
        filled = _wait_for_status(broker, short, "filled")
        print(f"Short of 1 {SYMBOL} filled at {filled.avg_fill_price}: multiplier 1 is enough.")

        position = _wait_until(lambda: next((p for p in broker.pull_positions() if p.asset.symbol == SYMBOL), None), "the position")
        print(f"Raw position: qty={getattr(position.raw, 'qty', None)!r} side={getattr(position.raw, 'side', None)!r}")

        assert filled.avg_fill_price is not None, "a filled order has a price"
        stop_price = (filled.avg_fill_price * STOP_ABOVE_FILL).quantize(Decimal("0.01"))
        stop = broker.submit_order(Order(STRATEGY_NAME, Asset(SYMBOL), OrderSide.BUY, order_type=OrderType.STOP, quantity=Decimal(1), stop_price=stop_price, intent=OrderIntent.CLOSE))
        sent.append(stop)
        print(f"Protective buy stop sent at {stop_price}; cancelling it ...")
        broker.cancel_order(stop)
        _wait_for_status(broker, stop, "canceled")
        print("Stop canceled. Covering ...")

        cover = broker.submit_order(_market_order(OrderSide.BUY, OrderIntent.CLOSE))
        sent.append(cover)
        _wait_for_status(broker, cover, "filled")

        def fill_side() -> str | None:
            activities = client.get("/account/activities", {"activity_types": "FILL", "direction": "desc", "page_size": 100})
            return next((a["side"] for a in activities if isinstance(a, dict) and a["order_id"] == short.identifier), None)

        print(f"Side of the short sale's fill activity: {_wait_until(fill_side, 'the fill activity')!r}")
    finally:
        _clean_up(broker, sent)

    print("\nPASS: shorted, protected, canceled and covered.")
    return 0


if __name__ == "__main__":
    try:
        sys.exit(main())
    except (SmokeTestFailure, TradingFrameworkError) as exc:
        # A refusal by Alpaca lands here with its own message.
        print(f"\nFAIL: {exc}")
        sys.exit(1)
