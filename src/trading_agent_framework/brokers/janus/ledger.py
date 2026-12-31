"""The Janus ledger: one SQLite file shared by every strategy process trading one account.

It books each strategy's orders, fills and dividend shares, so a process can rebuild its own slice
(cash flow and holdings) without trusting the account's mixed positions. Money is stored as TEXT
and read back as exact `Decimal`. Several processes open the same file: `write_lock()` is the one
place a write transaction starts (`BEGIN IMMEDIATE`), so the check-then-write of an order is atomic
across processes. Inside one process, one `RLock` guards the connection, because agent tools may read
from worker threads.
"""

from __future__ import annotations

import sqlite3
import threading
from collections.abc import Generator
from contextlib import contextmanager
from dataclasses import dataclass
from datetime import date, datetime
from decimal import Decimal
from pathlib import Path
from typing import Any

from trading_agent_framework.entities.enums import OrderSide, OrderStatus
from trading_agent_framework.entities.order import Order
from trading_agent_framework.utils.errors import BrokerError

BUSY_TIMEOUT_MS = 60_000
"""How long a process waits for another one's write transaction before giving up."""

_CLOSED_STATUSES = ("fill", "canceled", "expired", "error", "replaced")

_SCHEMA = """
CREATE TABLE IF NOT EXISTS orders (
    identifier TEXT PRIMARY KEY,
    strategy TEXT NOT NULL,
    client_order_id TEXT,
    symbol TEXT NOT NULL,
    side TEXT NOT NULL,
    quantity TEXT,
    notional TEXT,
    limit_price TEXT,
    status TEXT NOT NULL,
    filled_quantity TEXT NOT NULL,
    avg_fill_price TEXT,
    created_at TEXT NOT NULL,
    filled_at TEXT
);
CREATE INDEX IF NOT EXISTS idx_orders_strategy ON orders (strategy);
CREATE TABLE IF NOT EXISTS dividends (
    activity_id TEXT PRIMARY KEY,
    symbol TEXT NOT NULL,
    day TEXT NOT NULL,
    amount TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS dividend_shares (
    activity_id TEXT NOT NULL,
    strategy TEXT NOT NULL,
    amount TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS short_strategies (
    strategy TEXT PRIMARY KEY
);
"""

_ORDER_COLUMNS = "identifier, strategy, symbol, side, quantity, notional, limit_price, status, filled_quantity, avg_fill_price, created_at, filled_at"


@dataclass(frozen=True)
class Holding:
    """Shares a strategy holds in one symbol and what they cost on average."""

    quantity: Decimal
    average_cost: Decimal


@dataclass(frozen=True)
class LedgerOrder:
    """One row of the `orders` table. `status` is an `OrderStatus` value or `replaced`."""

    identifier: str
    strategy: str
    symbol: str
    side: str
    quantity: Decimal | None
    notional: Decimal | None
    limit_price: Decimal | None
    status: str
    filled_quantity: Decimal
    avg_fill_price: Decimal | None
    created_at: datetime
    filled_at: datetime | None


def _text(value: Decimal | None) -> str | None:
    """A Decimal as TEXT for SQLite, None kept as NULL."""
    return None if value is None else str(value)


def _decimal(text: str | None) -> Decimal | None:
    """A TEXT column back to an exact Decimal, NULL kept as None."""
    return None if text is None else Decimal(text)


def _to_ledger_order(row: tuple[Any, ...]) -> LedgerOrder:
    """Build a `LedgerOrder` from a row selected with `_ORDER_COLUMNS`."""
    (identifier, strategy, symbol, side, quantity, notional, limit_price) = row[:7]
    (status, filled_quantity, avg_fill_price, created_at, filled_at) = row[7:]
    return LedgerOrder(
        identifier=identifier,
        strategy=strategy,
        symbol=symbol,
        side=side,
        quantity=_decimal(quantity),
        notional=_decimal(notional),
        limit_price=_decimal(limit_price),
        status=status,
        filled_quantity=Decimal(filled_quantity),
        avg_fill_price=_decimal(avg_fill_price),
        created_at=datetime.fromisoformat(created_at),
        filled_at=None if filled_at is None else datetime.fromisoformat(filled_at),
    )


def _fill_price(order: LedgerOrder) -> Decimal:
    """The average fill price of a (partly) filled order; a fill without a price is a broken ledger."""
    if order.avg_fill_price is None:
        raise BrokerError(f"Janus ledger order {order.identifier} has filled shares but no fill price.")
    return order.avg_fill_price


class JanusLedger:
    """The shared SQLite ledger of one trading mode.

    Plain methods never start a transaction: they run inside the one `write_lock()` holds, or in
    autocommit when none is open. SQLite errors become `BrokerError`.
    """

    def __init__(self, path: Path) -> None:
        """Open the ledger, creating its folder and tables when missing.

        Args:
            path: The SQLite file (see `config.ledger_path`).

        Raises:
            BrokerError: If the folder or database cannot be prepared.
        """
        self.path = path
        self._lock = threading.RLock()
        try:
            path.parent.mkdir(parents=True, exist_ok=True)
            # check_same_thread=False: worker threads may read; `self._lock` serializes every use.
            self._conn = sqlite3.connect(path, isolation_level=None, check_same_thread=False)
            self._conn.execute(f"PRAGMA busy_timeout = {BUSY_TIMEOUT_MS}")
            self._conn.execute("PRAGMA journal_mode = WAL")
            self._conn.executescript(_SCHEMA)
        except (OSError, sqlite3.Error) as exc:
            raise BrokerError(f"Cannot open the Janus ledger {path}: {exc}") from exc

    def close(self) -> None:
        """Close the connection; the ledger cannot be used afterwards."""
        with self._lock:
            self._conn.close()

    def _execute(self, sql: str, params: tuple[Any, ...] = ()) -> list[tuple[Any, ...]]:
        """Run one statement under the lock and return its rows; SQLite errors become `BrokerError`."""
        with self._lock:
            try:
                return self._conn.execute(sql, params).fetchall()
            except sqlite3.Error as exc:
                raise BrokerError(f"Janus ledger {self.path} error: {exc}") from exc

    @contextmanager
    def write_lock(self) -> Generator[None]:
        """Hold the ledger's write lock: `BEGIN IMMEDIATE` ... `COMMIT`, `ROLLBACK` on any exception.

        Other processes wait up to `BUSY_TIMEOUT_MS` for it; threads of this process wait on the `RLock`.

        Raises:
            BrokerError: If another process holds the lock past the timeout ("Janus ledger is locked").
        """
        with self._lock:
            try:
                self._conn.execute("BEGIN IMMEDIATE")
            except sqlite3.OperationalError as exc:
                if exc.sqlite_errorcode == sqlite3.SQLITE_BUSY:
                    raise BrokerError(f"Janus ledger is locked: {self.path}: {exc}") from exc
                raise BrokerError(f"Janus ledger {self.path} error: {exc}") from exc
            try:
                yield
                self._execute("COMMIT")
            except BaseException:
                if self._conn.in_transaction:
                    self._conn.execute("ROLLBACK")
                raise

    def _require_write_lock(self, method: str) -> None:
        """Refuse a multi-statement write outside `write_lock()`: a crash half way would leave it half booked."""
        if not self._conn.in_transaction:
            raise BrokerError(f"JanusLedger.{method} must run inside write_lock().")

    def record_order(self, strategy: str, order: Order, now: datetime) -> None:
        """Insert a newly sent order, booked to `strategy`.

        Args:
            strategy: The strategy whose slice the order belongs to.
            order: The order as the broker accepted it (its `identifier` is the row key).
            now: Creation time (from the strategy clock); also the fill time if it already filled.
        """
        filled_at = now.isoformat() if order.filled_quantity > 0 else None
        self._execute(
            f"INSERT INTO orders (client_order_id, {_ORDER_COLUMNS}) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
            (
                order.client_order_id,
                order.identifier,
                strategy,
                order.asset.symbol,
                order.side.value,
                _text(order.quantity),
                _text(order.notional),
                _text(order.limit_price),
                order.status.value,
                str(order.filled_quantity),
                _text(order.avg_fill_price),
                now.isoformat(),
                filled_at,
            ),
        )

    def update_order(
        self,
        identifier: str,
        status: OrderStatus,
        filled_quantity: Decimal,
        avg_fill_price: Decimal | None,
        now: datetime,
    ) -> None:
        """Store an order's new status and fill; `filled_at` moves to `now` only when the fill grew.

        Args:
            identifier: The order's row key.
            status: Its new status.
            filled_quantity: Total shares filled so far.
            avg_fill_price: Average price of those shares (None while nothing filled).
            now: Time of this update (from the strategy clock).

        Raises:
            BrokerError: If called outside `write_lock()` (it reads then writes).
        """
        with self._lock:
            self._require_write_lock("update_order")
            rows = self._execute("SELECT filled_quantity FROM orders WHERE identifier = ?", (identifier,))
            grew = bool(rows) and filled_quantity > Decimal(rows[0][0])
            self._execute(
                "UPDATE orders SET status = ?, filled_quantity = ?, avg_fill_price = ?, filled_at = CASE WHEN ? THEN ? ELSE filled_at END WHERE identifier = ?",
                (status.value, str(filled_quantity), _text(avg_fill_price), grew, now.isoformat(), identifier),
            )

    def replace_order(self, old_identifier: str, new: Order, now: datetime) -> None:
        """Close the old row as `replaced` and insert the new order under the old row's strategy.

        Args:
            old_identifier: The replaced order's row key.
            new: The replacing order.
            now: Creation time of the new row (from the strategy clock).

        Raises:
            BrokerError: If the old order is not in the ledger, or if called outside `write_lock()`.
        """
        with self._lock:
            self._require_write_lock("replace_order")
            rows = self._execute("SELECT strategy FROM orders WHERE identifier = ?", (old_identifier,))
            if not rows:
                raise BrokerError(f"Janus ledger has no order {old_identifier} to replace.")
            self._execute("UPDATE orders SET status = 'replaced' WHERE identifier = ?", (old_identifier,))
            self.record_order(rows[0][0], new, now)

    def order(self, strategy: str, identifier: str) -> LedgerOrder | None:
        """One order of a strategy, or None when the ledger has none of that strategy under this identifier."""
        rows = self._execute(f"SELECT {_ORDER_COLUMNS} FROM orders WHERE identifier = ? AND strategy = ?", (identifier, strategy))
        return _to_ledger_order(rows[0]) if rows else None

    def open_orders(self, strategy: str) -> list[LedgerOrder]:
        """One strategy's orders that can still fill, oldest first."""
        placeholders = ", ".join("?" for _ in _CLOSED_STATUSES)
        sql = f"SELECT {_ORDER_COLUMNS} FROM orders WHERE status NOT IN ({placeholders}) AND strategy = ? ORDER BY rowid"
        return [_to_ledger_order(row) for row in self._execute(sql, (*_CLOSED_STATUSES, strategy))]

    def filled_orders(self, strategy: str) -> list[LedgerOrder]:
        """One strategy's orders with at least one filled share, in the order they were sent.

        Not by fill time: a buy's last fill may land after a sell of its first shares, and replaying that sell
        first would count the sold shares again.
        """
        rows = self._execute(f"SELECT {_ORDER_COLUMNS} FROM orders WHERE strategy = ? ORDER BY rowid", (strategy,))
        return [order for order in map(_to_ledger_order, rows) if order.filled_quantity > 0]

    def unpriced_orders(self) -> list[LedgerOrder]:
        """Every strategy's orders with filled shares but no price: `holdings` and `cash_flow` refuse them."""
        rows = self._execute(f"SELECT {_ORDER_COLUMNS} FROM orders WHERE avg_fill_price IS NULL AND CAST(filled_quantity AS REAL) > 0")
        return [_to_ledger_order(row) for row in rows]

    def book_missing_price(self, identifier: str, filled_quantity: Decimal, avg_fill_price: Decimal) -> None:
        """Give an unpriced order its fill, unless another process did; its status stays."""
        self._execute(
            "UPDATE orders SET filled_quantity = ?, avg_fill_price = ? WHERE identifier = ? AND avg_fill_price IS NULL",
            (str(filled_quantity), str(avg_fill_price), identifier),
        )

    def cash_flow(self, strategy: str) -> Decimal:
        """Money in minus money out of a slice: sell proceeds, minus buy costs, plus dividend shares."""
        total = sum((amount for _, amount in self.dividends(strategy)), Decimal(0))
        for order in self.filled_orders(strategy):
            value = order.filled_quantity * _fill_price(order)
            total += value if order.side == OrderSide.SELL else -value
        return total

    def record_short_strategy(self, strategy: str) -> None:
        """Remember for good that a strategy was allowed to short, so its past sales are always read as such."""
        self._execute("INSERT OR IGNORE INTO short_strategies (strategy) VALUES (?)", (strategy,))

    def is_short_strategy(self, strategy: str) -> bool:
        """Whether the strategy was ever allowed to short, whatever its config says today."""
        return bool(self._execute("SELECT 1 FROM short_strategies WHERE strategy = ?", (strategy,)))

    def holdings(self, strategy: str) -> dict[str, Holding]:
        """A slice's shares per symbol at average cost; a closing fill removes shares at the average cost.

        Symbols with no shares left are dropped. For a strategy that was ever allowed to short
        (`record_short_strategy`), a sale beyond the held shares opens a short, held as a negative quantity at a
        positive average cost (the average sale price); for any other, those shares are ignored.
        """
        short = self.is_short_strategy(strategy)
        quantities: dict[str, Decimal] = {}
        costs: dict[str, Decimal] = {}  # negative for a short, like the quantity
        for order in self.filled_orders(strategy):
            quantity = quantities.get(order.symbol, Decimal(0))
            cost = costs.get(order.symbol, Decimal(0))
            sign = 1 if order.side == OrderSide.BUY else -1
            rest = order.filled_quantity
            if quantity * sign < 0:  # close what is held on the other side first
                closed = min(rest, abs(quantity))
                cost = Decimal(0) if closed == abs(quantity) else cost - closed * cost / abs(quantity)
                quantity += sign * closed
                rest -= closed
            if sign > 0 or short:
                quantity += sign * rest
                cost += sign * rest * _fill_price(order)
            quantities[order.symbol] = quantity
            costs[order.symbol] = cost
        return {symbol: Holding(quantity, costs[symbol] / quantity) for symbol, quantity in quantities.items() if quantity}

    def record_dividend(
        self,
        activity_id: str,
        symbol: str,
        day: date,
        amount: Decimal,
        shares: dict[str, Decimal],
        *,
        total_shares: Decimal,
    ) -> None:
        """Book a dividend once and split it between strategies by the shares each held.

        `INSERT OR IGNORE` on the activity id, so N processes booking the same dividend book it once.

        Args:
            activity_id: Alpaca's account-activity id of the dividend.
            symbol: The paying stock.
            day: The payment day.
            amount: The whole cash amount.
            shares: Strategy -> shares held in `symbol`; nothing is booked when empty.
            total_shares: The divisor of the split: the account's whole position, so shares no strategy owns
                keep their part outside every slice.

        Raises:
            BrokerError: If called outside `write_lock()`: a crash between the two inserts would book the
                dividend with no shares, and the retry would then be ignored forever.
        """
        held = sum(shares.values(), Decimal(0))
        with self._lock:
            self._require_write_lock("record_dividend")
            if held <= 0:
                return
            self._execute(
                "INSERT OR IGNORE INTO dividends (activity_id, symbol, day, amount) VALUES (?, ?, ?, ?)",
                (activity_id, symbol, day.isoformat(), str(amount)),
            )
            if self._execute("SELECT changes()")[0][0] == 0:
                return  # already booked
            for strategy, quantity in shares.items():
                self._execute(
                    "INSERT INTO dividend_shares (activity_id, strategy, amount) VALUES (?, ?, ?)",
                    (activity_id, strategy, str(amount * quantity / total_shares)),
                )

    def dividends(self, strategy: str) -> list[tuple[date, Decimal]]:
        """One strategy's dividend shares as (payment day, amount), oldest first."""
        rows = self._execute(
            "SELECT d.day, s.amount FROM dividend_shares s JOIN dividends d ON d.activity_id = s.activity_id WHERE s.strategy = ? ORDER BY d.day, s.rowid",
            (strategy,),
        )
        return [(date.fromisoformat(day), Decimal(amount)) for day, amount in rows]

    def last_dividend_day(self) -> date | None:
        """The latest payment day booked, or None before the first dividend."""
        day = self._execute("SELECT MAX(day) FROM dividends")[0][0]
        return None if day is None else date.fromisoformat(day)

    def first_order_day(self) -> date | None:
        """The day of the ledger's oldest order, or None while it has none."""
        rows = self._execute("SELECT created_at FROM orders ORDER BY rowid LIMIT 1")
        return None if not rows else datetime.fromisoformat(rows[0][0]).date()

    def first_fill_day(self, strategy: str, symbol: str) -> date | None:
        """The day `strategy` first had a buy of `symbol` filled, or None if it never had."""
        days = [(order.filled_at or order.created_at).date() for order in self.filled_orders(strategy) if order.symbol == symbol and order.side == OrderSide.BUY]
        return min(days, default=None)

    def strategies(self) -> list[str]:
        """Every strategy with at least one order in the ledger, sorted."""
        return [row[0] for row in self._execute("SELECT DISTINCT strategy FROM orders ORDER BY strategy")]
