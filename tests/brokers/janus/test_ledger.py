from __future__ import annotations

from collections.abc import Callable, Iterator
from datetime import UTC, date, datetime
from decimal import Decimal
from pathlib import Path

import pytest

from trading_agent_framework.brokers.janus import ledger as ledger_module
from trading_agent_framework.brokers.janus.ledger import Holding, JanusLedger
from trading_agent_framework.entities.asset import Asset
from trading_agent_framework.entities.enums import OrderSide, OrderStatus
from trading_agent_framework.entities.order import Order
from trading_agent_framework.utils.errors import BrokerError

NOW = datetime(2026, 12, 9, 15, 0, tzinfo=UTC)


def _order(identifier: str, side: OrderSide, quantity: str) -> Order:
    return Order(strategy_name="a", asset=Asset("AAPL"), side=side, quantity=Decimal(quantity), identifier=identifier)


def _filled(ledger: JanusLedger, identifier: str, side: OrderSide, quantity: str, price: str) -> None:
    ledger.record_order("a", _order(identifier, side, quantity), NOW)
    with ledger.write_lock():
        ledger.update_order(identifier, OrderStatus.FILL, Decimal(quantity), Decimal(price), NOW)


@pytest.fixture
def ledger(tmp_path: Path) -> Iterator[JanusLedger]:
    ledger = JanusLedger(tmp_path / "sub" / "ledger.db")
    yield ledger
    ledger.close()


def test_record_dividend_divides_by_total_shares(ledger: JanusLedger) -> None:
    with ledger.write_lock():
        ledger.record_dividend("div1", "AAPL", date(2026, 12, 1), Decimal(25), {"a": Decimal(2)}, total_shares=Decimal(50))

    assert ledger.dividends("a") == [(date(2026, 12, 1), Decimal(1))]


def test_holdings_and_cash_flow_replay_fills(ledger: JanusLedger) -> None:
    _filled(ledger, "o1", OrderSide.BUY, "10", "100")
    _filled(ledger, "o2", OrderSide.BUY, "10", "110")
    assert ledger.holdings("a") == {"AAPL": Holding(Decimal(20), Decimal("105"))}

    _filled(ledger, "o3", OrderSide.SELL, "5", "120")
    assert ledger.holdings("a") == {"AAPL": Holding(Decimal(15), Decimal("105"))}
    assert ledger.cash_flow("a") == Decimal("-1500")
    assert [o.identifier for o in ledger.filled_orders("a")] == ["o1", "o2", "o3"]
    assert ledger.strategies() == ["a"]


def test_holdings_replay_in_order_of_creation_not_of_last_fill(ledger: JanusLedger) -> None:
    # A buy fills 60, a sell of those 60 fills, then the buy's last 40 fill: the slice holds 40, not 100.
    ledger.record_order("a", _order("buy", OrderSide.BUY, "100"), NOW)
    with ledger.write_lock():
        ledger.update_order("buy", OrderStatus.PARTIAL_FILL, Decimal(60), Decimal(10), NOW)
    ledger.record_order("a", _order("sell", OrderSide.SELL, "60"), NOW.replace(minute=2))
    with ledger.write_lock():
        ledger.update_order("sell", OrderStatus.FILL, Decimal(60), Decimal(11), NOW.replace(minute=3))
        ledger.update_order("buy", OrderStatus.FILL, Decimal(100), Decimal(10), NOW.replace(minute=4))

    assert ledger.holdings("a") == {"AAPL": Holding(Decimal(40), Decimal(10))}


def test_sold_out_symbol_is_dropped(ledger: JanusLedger) -> None:
    _filled(ledger, "o1", OrderSide.BUY, "10", "100")
    _filled(ledger, "o2", OrderSide.SELL, "10", "90")

    assert ledger.holdings("a") == {}
    assert ledger.cash_flow("a") == Decimal("-100")


def test_partial_fill_counts_only_the_filled_part(ledger: JanusLedger) -> None:
    ledger.record_order("a", _order("o1", OrderSide.BUY, "10"), NOW)
    with ledger.write_lock():
        ledger.update_order("o1", OrderStatus.PARTIAL_FILL, Decimal(4), Decimal(50), NOW)

    assert ledger.cash_flow("a") == Decimal("-200")
    [row] = ledger.open_orders("a")
    assert row.filled_quantity == Decimal(4)
    assert row.filled_at == NOW


def test_update_without_new_fill_keeps_filled_at(ledger: JanusLedger) -> None:
    later = datetime(2026, 12, 10, tzinfo=UTC)
    ledger.record_order("a", _order("o1", OrderSide.BUY, "10"), NOW)
    with ledger.write_lock():
        ledger.update_order("o1", OrderStatus.PARTIAL_FILL, Decimal(4), Decimal(50), NOW)
        ledger.update_order("o1", OrderStatus.CANCELED, Decimal(4), Decimal(50), later)

    [row] = ledger.filled_orders("a")
    assert row.status == "canceled"
    assert row.filled_at == NOW


def test_open_orders_excludes_final_and_replaced(ledger: JanusLedger) -> None:
    for identifier in ("open", "fill", "canceled", "expired", "error", "replaced"):
        ledger.record_order("a", _order(identifier, OrderSide.BUY, "1"), NOW)
    ledger.record_order("b", _order("other", OrderSide.BUY, "1"), NOW)
    with ledger.write_lock():
        ledger.update_order("fill", OrderStatus.FILL, Decimal(1), Decimal(1), NOW)
        ledger.update_order("canceled", OrderStatus.CANCELED, Decimal(0), None, NOW)
        ledger.update_order("expired", OrderStatus.EXPIRED, Decimal(0), None, NOW)
        ledger.update_order("error", OrderStatus.ERROR, Decimal(0), None, NOW)
        ledger.replace_order("replaced", _order("new", OrderSide.BUY, "1"), NOW)

    assert sorted(o.identifier for o in ledger.open_orders("a")) == ["new", "open"]
    assert [o.identifier for o in ledger.open_orders("b")] == ["other"]


def test_replace_order_keeps_strategy_and_closes_old_row(ledger: JanusLedger) -> None:
    ledger.record_order("b", _order("old", OrderSide.BUY, "1"), NOW)
    new = _order("new", OrderSide.BUY, "2")
    new.limit_price = Decimal("9.5")

    with ledger.write_lock():
        ledger.replace_order("old", new, NOW)

    [row] = ledger.open_orders("b")
    assert (row.identifier, row.strategy, row.quantity, row.limit_price) == ("new", "b", Decimal(2), Decimal("9.5"))
    assert row.created_at == NOW


def test_record_dividend_splits_pro_rata_and_ignores_duplicates(ledger: JanusLedger) -> None:
    day = date(2026, 12, 1)
    assert ledger.last_dividend_day() is None

    with ledger.write_lock():
        ledger.record_dividend("div1", "AAPL", day, Decimal(30), {"a": Decimal(10), "b": Decimal(20)}, total_shares=Decimal(30))
        ledger.record_dividend("div1", "AAPL", day, Decimal(30), {"a": Decimal(10), "b": Decimal(20)}, total_shares=Decimal(30))

    assert ledger.dividends("a") == [(day, Decimal(10))]
    assert ledger.dividends("b") == [(day, Decimal(20))]
    assert ledger.cash_flow("a") == Decimal(10)
    assert ledger.last_dividend_day() == day


def test_record_dividend_with_no_holders_inserts_nothing(ledger: JanusLedger) -> None:
    with ledger.write_lock():
        ledger.record_dividend("div1", "AAPL", date(2026, 12, 1), Decimal(30), {}, total_shares=Decimal(0))

    assert ledger.last_dividend_day() is None


def test_write_lock_rolls_back_on_error(ledger: JanusLedger) -> None:
    with pytest.raises(RuntimeError), ledger.write_lock():
        ledger.record_order("a", _order("o1", OrderSide.BUY, "1"), NOW)
        raise RuntimeError("boom")

    assert ledger.open_orders("a") == []


def test_two_ledgers_on_one_file_serialize_writes(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    path = tmp_path / "ledger.db"
    ledger_a = JanusLedger(path)
    monkeypatch.setattr(ledger_module, "BUSY_TIMEOUT_MS", 100)
    ledger_b = JanusLedger(path)

    with ledger_a.write_lock():
        ledger_a.record_order("a", _order("o1", OrderSide.BUY, "1"), NOW)
        with pytest.raises(BrokerError, match="locked"), ledger_b.write_lock():
            pass

    assert [o.identifier for o in ledger_b.open_orders("a")] == ["o1"]
    ledger_a.close()
    ledger_b.close()


def test_sqlite_errors_become_broker_errors(ledger: JanusLedger) -> None:
    ledger.record_order("a", _order("o1", OrderSide.BUY, "1"), NOW)

    with pytest.raises(BrokerError):
        ledger.record_order("a", _order("o1", OrderSide.BUY, "1"), NOW)


def test_oversold_symbol_restarts_from_zero_cost(ledger: JanusLedger) -> None:
    _filled(ledger, "o1", OrderSide.BUY, "5", "100")
    _filled(ledger, "o2", OrderSide.SELL, "10", "100")
    _filled(ledger, "o3", OrderSide.BUY, "5", "200")

    assert ledger.holdings("a") == {"AAPL": Holding(Decimal(5), Decimal(200))}


@pytest.mark.parametrize(
    "call",
    [
        lambda ledger: ledger.update_order("o1", OrderStatus.FILL, Decimal(1), Decimal(1), NOW),
        lambda ledger: ledger.replace_order("o1", _order("o2", OrderSide.BUY, "1"), NOW),
        lambda ledger: ledger.record_dividend("div1", "AAPL", date(2026, 12, 1), Decimal(30), {"a": Decimal(1)}, total_shares=Decimal(1)),
    ],
    ids=["update_order", "replace_order", "record_dividend"],
)
def test_multi_statement_writes_require_write_lock(ledger: JanusLedger, call: Callable[[JanusLedger], None]) -> None:
    ledger.record_order("a", _order("o1", OrderSide.BUY, "1"), NOW)

    with pytest.raises(BrokerError, match="must run inside write_lock"):
        call(ledger)
    with ledger.write_lock():
        call(ledger)


def test_short_holdings_are_negative_at_a_positive_average_cost(ledger: JanusLedger) -> None:
    ledger.record_short_strategy("a")
    _filled(ledger, "o1", OrderSide.SELL, "5", "100")
    assert ledger.holdings("a") == {"AAPL": Holding(Decimal(-5), Decimal(100))}

    _filled(ledger, "o2", OrderSide.SELL, "5", "110")
    assert ledger.holdings("a") == {"AAPL": Holding(Decimal(-10), Decimal(105))}

    _filled(ledger, "o3", OrderSide.BUY, "4", "90")
    assert ledger.holdings("a") == {"AAPL": Holding(Decimal(-6), Decimal(105))}

    _filled(ledger, "o4", OrderSide.BUY, "6", "120")
    assert ledger.holdings("a") == {}


@pytest.mark.parametrize(
    ("first", "second", "expected"),
    [(OrderSide.BUY, OrderSide.SELL, Holding(Decimal(-3), Decimal(120))), (OrderSide.SELL, OrderSide.BUY, Holding(Decimal(3), Decimal(120)))],
    ids=["long-to-short", "short-to-long"],
)
def test_fill_crossing_zero_closes_then_opens_at_the_fill_price(ledger: JanusLedger, first: OrderSide, second: OrderSide, expected: Holding) -> None:
    ledger.record_short_strategy("a")
    _filled(ledger, "o1", first, "5", "100")
    _filled(ledger, "o2", second, "8", "120")

    assert ledger.holdings("a") == {"AAPL": expected}


def test_holdings_without_short_ignore_a_sale_of_shares_not_held(ledger: JanusLedger) -> None:
    _filled(ledger, "o1", OrderSide.SELL, "5", "100")

    assert ledger.holdings("a") == {}


def test_short_strategies_are_recorded_once_and_kept(tmp_path: Path) -> None:
    path = tmp_path / "ledger.db"
    for _ in range(2):
        ledger = JanusLedger(path)
        ledger.record_short_strategy("a")
        assert (ledger.is_short_strategy("a"), ledger.is_short_strategy("b")) == (True, False)
        ledger.close()


def test_an_old_ledger_file_without_the_short_table_gives_the_same_holdings(tmp_path: Path) -> None:
    path = tmp_path / "ledger.db"
    old = JanusLedger(path)
    _filled(old, "o1", OrderSide.BUY, "5", "100")
    _filled(old, "o2", OrderSide.SELL, "10", "100")
    _filled(old, "o3", OrderSide.BUY, "5", "200")
    old._conn.execute("DROP TABLE short_strategies")
    old.close()

    ledger = JanusLedger(path)

    assert ledger.holdings("a") == {"AAPL": Holding(Decimal(5), Decimal(200))}
    ledger.close()
