#!/usr/bin/env python3
"""Manual paper-trading check that Alpaca takes fractional limit and stop orders (DAY).

NOT part of the automated test suite: the suite never touches the network. Run by hand
during US market hours, with the same env/.env.alpaca.integration-tests as
smoke_alpaca_orders.py:

    uv run python scripts/tests/smoke_alpaca_fractional_limit_stop.py

The script:
  1. buys 0.5 SPY at market and waits for the fill
  2. sends a DAY buy limit for 0.5 SPY at 50% of the last price, prints its status, cancels it
  3. sends a DAY sell stop for 0.5 SPY at 50% of the last price, prints its status, cancels it
  4. sells the 0.5 SPY

The two resting orders are sent one after the other: with both open at once Alpaca's wash
trade protection could refuse the stop, which would say nothing about fractional stops.

Whatever happens, it then cancels every smoke-test order still open and sells what the buy
filled. Exits non-zero if either order is refused or the cleanup fails (it prints what to check
by hand). Outside market hours, or less than 5 minutes before the close, it prints SKIP and
sends nothing. Refuses to run against a live account.
"""

from __future__ import annotations

import logging
import sys
import time
from datetime import timedelta
from decimal import Decimal
from pathlib import Path

from dotenv import load_dotenv

from trading_agent_framework.brokers.alpaca.broker import AlpacaBroker
from trading_agent_framework.config.env import AlpacaCredentials
from trading_agent_framework.entities.asset import Asset
from trading_agent_framework.entities.enums import OrderSide, OrderType, TimeInForce
from trading_agent_framework.entities.order import Order
from trading_agent_framework.utils.errors import TradingFrameworkError

ENV_FILE = Path(__file__).resolve().parents[2] / "env" / ".env.alpaca.integration-tests"

STRATEGY_NAME = "smoke-test"
ASSET = Asset(symbol="SPY")
QUANTITY = Decimal("0.5")
ACCEPTED_STATUSES = {"new", "accepted", "pending_new"}
TERMINAL_STATUSES = {"filled", "canceled", "expired", "rejected"}
MIN_TIME_BEFORE_CLOSE = timedelta(minutes=5)
SETTLE_SECONDS = 3.0
WAIT_TIMEOUT_SECONDS = 30.0
POLL_INTERVAL_SECONDS = 0.5


def _order(side: OrderSide, order_type: OrderType = OrderType.MARKET, **prices: Decimal) -> Order:
    return Order(strategy_name=STRATEGY_NAME, asset=ASSET, side=side, order_type=order_type, quantity=QUANTITY, time_in_force=TimeInForce.DAY, **prices)


def _status(broker: AlpacaBroker, order: Order) -> str:
    """Alpaca's own status word: our mapped status reads `pending_cancel` as already canceled."""
    pulled = broker.pull_order(order.identifier)
    if pulled is None:
        return "not found"
    return str(getattr(pulled.raw.status, "value", pulled.raw.status))


def _wait_for(broker: AlpacaBroker, order: Order, targets: set[str]) -> None:
    """Poll until the order's status is in `targets`; a failed read is retried until the timeout."""
    deadline = time.monotonic() + WAIT_TIMEOUT_SECONDS
    while True:
        try:
            status = _status(broker, order)
        except Exception as exc:  # pull_order lets raw SDK errors through
            status = f"unreadable: {exc}"
        if status in targets:
            return
        if time.monotonic() >= deadline:
            raise TradingFrameworkError(f"order {order.identifier} did not reach {sorted(targets)} in {WAIT_TIMEOUT_SECONDS}s (status: {status})")
        time.sleep(POLL_INTERVAL_SECONDS)


def _is_terminal(broker: AlpacaBroker, order: Order) -> bool:
    try:
        return _status(broker, order) in TERMINAL_STATUSES
    except Exception as exc:  # unknown status: the caller tries the cancel anyway
        print(f"Cleanup: cannot read order {order.identifier}: {exc}")
        return False


def _cleanup(broker: AlpacaBroker, buy: Order) -> list[str]:
    """Cancel every open smoke-test order, then sell what `buy` filled; returns what to check by hand.

    Every step is attempted even when an earlier one fails.
    """
    problems: list[str] = []
    try:
        broker.sync_open_orders()  # adopts an order whose submit failed after Alpaca got it
    except Exception as exc:
        problems.append(f"could not list open orders ({exc}): check for open {ASSET.symbol} orders")

    for order in broker.tracker.get_all_tracked_orders():
        if _is_terminal(broker, order):
            continue
        try:
            broker.cancel_order(order)
        except Exception as exc:  # it may be ending anyway: the wait below decides
            print(f"Cleanup: cancel of {order.identifier} failed: {exc}")
        try:
            _wait_for(broker, order, TERMINAL_STATUSES)
        except Exception as exc:
            problems.append(f"order {order.identifier} may still be open: {exc}")

    try:
        bought = broker.pull_order(buy.identifier)
    except Exception as exc:
        print(f"Cleanup: cannot read the buy: {exc}")
        bought = None
    if bought is None:
        problems.append(f"outcome of the {QUANTITY} {ASSET.symbol} buy is unknown: check the {ASSET.symbol} position by hand")
    elif bought.filled_quantity > 0:
        sell = _order(OrderSide.SELL)
        sell.quantity = bought.filled_quantity
        try:
            broker.submit_order(sell)
            _wait_for(broker, sell, {"filled"})
            print(f"Sold {sell.quantity} {ASSET.symbol}.")
        except Exception as exc:
            problems.append(f"sale of {sell.quantity} {ASSET.symbol} not confirmed ({exc}): check the position by hand")
    return problems


def _check_resting_order(broker: AlpacaBroker, label: str, order: Order) -> bool:
    """Submit `order`, print the status Alpaca reports, cancel it; False when Alpaca refuses it."""
    try:
        broker.submit_order(order)
    except TradingFrameworkError as exc:
        print(f"{label}: REFUSED at submit: {exc}")
        return False
    time.sleep(SETTLE_SECONDS)  # a rejection can arrive after the submit answer
    status = _status(broker, order)
    print(f"{label}: status {status}")
    if status not in ACCEPTED_STATUSES:
        return False
    broker.cancel_order(order)
    _wait_for(broker, order, {"canceled"})
    return True


def main() -> int:
    """Send a fractional limit and a fractional stop order to the paper account.

    Returns:
        The process exit code: 0 on success or when skipped, 1 on failure.
    """
    logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)-8s | %(name)s | %(message)s")
    if not ENV_FILE.is_file():
        print(f"SKIP: credentials file not found: {ENV_FILE}")
        return 0
    load_dotenv(ENV_FILE, override=True)
    creds = AlpacaCredentials.for_trading()
    if not creds.is_paper:
        print("FAIL: BROKER_API_IS_PAPER is not true. Refusing to run against a live account.")
        return 1

    broker = AlpacaBroker.from_credentials(STRATEGY_NAME, trading=creds, data=AlpacaCredentials.for_data(), with_stream=False)
    session = broker.clock.next_session()
    now = broker.clock.now()
    if session is None or now < session.open or session.close - now < MIN_TIME_BEFORE_CLOSE:
        print(f"SKIP: market closed or about to close (session opening {session.open.isoformat() if session else 'none'}). Nothing sent.")
        return 0

    last_price = broker.get_last_price(ASSET)
    if last_price is None:
        print(f"FAIL: no last price for {ASSET.symbol}")
        return 1
    far_price = last_price / 2

    buy = _order(OrderSide.BUY)
    try:
        broker.submit_order(buy)
        _wait_for(broker, buy, {"filled"})
        print(f"Bought {QUANTITY} {ASSET.symbol} at market.")
        limit_ok = _check_resting_order(broker, "buy limit", _order(OrderSide.BUY, OrderType.LIMIT, limit_price=far_price))
        stop_ok = _check_resting_order(broker, "sell stop", _order(OrderSide.SELL, OrderType.STOP, stop_price=far_price))
    finally:
        problems = _cleanup(broker, buy)
        for problem in problems:
            print(f"CLEAN BY HAND: {problem}")

    if problems:
        print("FAIL: the cleanup did not complete (see above).")
        return 1
    if limit_ok and stop_ok:
        print("PASS: Alpaca accepted the fractional DAY limit and stop orders.")
        return 0
    print("FAIL: Alpaca refused a fractional order (see above).")
    return 1


if __name__ == "__main__":
    try:
        sys.exit(main())
    except TradingFrameworkError as exc:
        print(f"FAIL: {exc}")
        sys.exit(1)
