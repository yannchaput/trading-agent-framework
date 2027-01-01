"""Janus with a slice that may short (`orb`) next to a long-only one (`bull_bear`), both with a budget of 1000 and AAPL at 100."""

from __future__ import annotations

import dataclasses
import json
from collections.abc import Callable, Iterator
from datetime import date
from decimal import Decimal
from pathlib import Path

import pytest
from tests.fakes import FakeBroker, FakeClock, et

from trading_agent_framework.brokers.janus.broker import JanusBroker, slice_values, unallocated
from trading_agent_framework.brokers.janus.ledger import JanusLedger
from trading_agent_framework.entities.account import AccountBalances, DividendActivity
from trading_agent_framework.entities.asset import Asset
from trading_agent_framework.entities.enums import OrderEvent, OrderIntent, OrderSide, OrderStatus, OrderType, PositionSide
from trading_agent_framework.entities.order import Order
from trading_agent_framework.entities.position import Position
from trading_agent_framework.utils.errors import BrokerError, JanusRefusedError

AAPL = Asset("AAPL")
MSFT = Asset("MSFT")
BUY, SELL = OrderSide.BUY, OrderSide.SELL
OPEN, CLOSE = OrderIntent.OPEN, OrderIntent.CLOSE
BUDGETS = {"orb": Decimal(1000), "bull_bear": Decimal(1000)}

type MakeBroker = Callable[..., JanusBroker]


@pytest.fixture
def ledger(tmp_path: Path) -> Iterator[JanusLedger]:
    ledger = JanusLedger(tmp_path / "janus_ledger-paper.db")
    yield ledger
    ledger.close()


@pytest.fixture
def config(tmp_path: Path) -> Path:
    path = tmp_path / "janus_config-paper.json"
    _write_config(path)
    return path


@pytest.fixture
def dividends() -> list[DividendActivity]:
    return []


@pytest.fixture
def make(ledger: JanusLedger, config: Path, dividends: list[DividendActivity]) -> MakeBroker:
    """Builds the broker of one strategy process; all of them share the ledger and the config."""

    def build(strategy: str) -> JanusBroker:
        real = FakeBroker(FakeClock(et(2026, 12, 9, 10, 0)), strategy)
        real.allow_short = True  # the account is open to shorts for every process
        real.last_prices = {"AAPL": Decimal(100), "MSFT": Decimal(50)}
        return JanusBroker(real, ledger, config, lambda _after: dividends)

    return build


@pytest.fixture
def orb(make: MakeBroker) -> JanusBroker:
    return make("orb")


@pytest.fixture
def bull_bear(make: MakeBroker) -> JanusBroker:
    return make("bull_bear")


def _write_config(path: Path, shorts: tuple[str, ...] = ("orb",), orb_budget: int = 1000) -> None:
    budgets = {"orb": orb_budget, "bull_bear": 1000, "other": 1000}
    entries = [{"name": name, "budget": budget, **({"allow_short": True} if name in shorts else {})} for name, budget in budgets.items()]
    path.write_text(json.dumps({"strategies": entries}))


def _real(broker: JanusBroker) -> FakeBroker:
    assert isinstance(broker.real, FakeBroker)
    return broker.real


def _order(side: OrderSide, quantity: int, intent: OrderIntent | None = None, *, asset: Asset = AAPL, stop: int | None = None, limit: int | None = None) -> Order:
    order_type = OrderType.STOP if stop is not None else OrderType.LIMIT if limit is not None else OrderType.MARKET
    return Order("any", asset, side, order_type, Decimal(quantity), stop_price=stop, limit_price=limit, intent=intent)


def _book(ledger: JanusLedger, strategy: str, side: OrderSide, quantity: int, price: int = 100, symbol: str = "AAPL") -> None:
    """Book an order of `strategy` filled on 2026-12-08 straight into the ledger."""
    order = Order(strategy, Asset(symbol), side, quantity=Decimal(quantity))
    ledger.record_order(strategy, order, et(2026, 12, 8, 10, 0))
    with ledger.write_lock():
        ledger.update_order(order.identifier, OrderStatus.FILL, Decimal(quantity), Decimal(price), et(2026, 12, 8, 10, 0))


def _account_holds(broker: JanusBroker, quantity: int, symbol: str = "AAPL") -> None:
    """Set the shared account's real position (negative: short)."""
    side = PositionSide.SHORT if quantity < 0 else PositionSide.LONG
    _real(broker).positions = [Position("any", Asset(symbol), Decimal(abs(quantity)), side, current_price=Decimal(100))] if quantity else []


def _short(broker: JanusBroker, ledger: JanusLedger, quantity: int) -> None:
    """The slice of `broker` is short `quantity` AAPL at 100, and so is the account."""
    _book(ledger, broker.strategy_name, SELL, quantity)
    _account_holds(broker, -quantity)


# --- the slice -------------------------------------------------------------------------


def test_short_slice_balances(orb: JanusBroker, ledger: JanusLedger) -> None:
    _short(orb, ledger, 5)

    assert orb.get_account() == AccountBalances(cash=Decimal(1500), portfolio_value=Decimal(1000), buying_power=Decimal(500))

    _real(orb).last_prices["AAPL"] = Decimal(110)  # the short loses 50
    assert orb.get_account() == AccountBalances(cash=Decimal(1500), portfolio_value=Decimal(950), buying_power=Decimal(400))


def test_short_position_is_reported_with_side_short(orb: JanusBroker, ledger: JanusLedger) -> None:
    _short(orb, ledger, 5)

    [position] = orb.pull_positions()

    assert (position.side, position.quantity, position.avg_fill_price, position.market_value) == (PositionSide.SHORT, Decimal(5), Decimal(100), Decimal(-500))


def test_short_within_the_slice_is_sent_and_recorded(orb: JanusBroker, ledger: JanusLedger) -> None:
    sent = orb.submit_order(_order(SELL, 10, OPEN))

    assert _real(orb).submitted == [sent]
    assert [(row.identifier, row.side) for row in ledger.open_orders("orb")] == [(sent.identifier, "sell")]


def test_short_above_the_slice_free_money_is_refused(orb: JanusBroker) -> None:
    with pytest.raises(JanusRefusedError, match=r"1100.*1000"):
        orb.submit_order(_order(SELL, 11, OPEN))
    assert _real(orb).submitted == []


def test_proceeds_of_a_short_cannot_be_spent(orb: JanusBroker, ledger: JanusLedger) -> None:
    _short(orb, ledger, 5)  # cash 1500, free 500

    with pytest.raises(JanusRefusedError, match="550"):
        orb.submit_order(_order(BUY, 11, OPEN, asset=MSFT))
    orb.submit_order(_order(BUY, 10, OPEN, asset=MSFT))


def test_open_entry_stops_of_both_sides_hold_money_at_their_stop_price(orb: JanusBroker) -> None:
    orb.submit_order(_order(SELL, 5, OPEN, stop=80))  # 400
    orb.submit_order(_order(BUY, 5, OPEN, asset=MSFT, stop=60))  # 300

    with pytest.raises(JanusRefusedError, match=r"has \$300"):
        orb.submit_order(_order(BUY, 4, OPEN, asset=MSFT, stop=80))


def test_an_open_entry_unknown_to_the_tracker_is_valued_at_the_last_price(orb: JanusBroker, ledger: JanusLedger) -> None:
    ledger.record_order("orb", _order(SELL, 8, OPEN, stop=50), et(2026, 12, 9, 9, 40))  # the ledger keeps no stop price

    with pytest.raises(JanusRefusedError, match=r"has \$200"):
        orb.submit_order(_order(BUY, 5, OPEN, asset=MSFT))


def test_protective_stops_hold_no_money(orb: JanusBroker, ledger: JanusLedger) -> None:
    _short(orb, ledger, 5)
    orb.submit_order(_order(BUY, 5, CLOSE, stop=110))

    orb.submit_order(_order(BUY, 10, OPEN, asset=MSFT))  # the 500 left free


def test_cover_is_sent_at_the_limit_of_the_money(orb: JanusBroker, ledger: JanusLedger, config: Path) -> None:
    _short(orb, ledger, 10)
    real = _real(orb)
    real.last_prices["AAPL"] = Decimal(300)  # far more than the slice is worth
    real.account = AccountBalances(Decimal(0), Decimal(0), Decimal(0))
    config.write_text("{")  # nor does a cover need the config

    assert orb.submit_order(_order(BUY, 10, CLOSE)) in real.submitted


def test_close_on_a_flat_slice_is_refused(orb: JanusBroker) -> None:
    _account_holds(orb, -5)
    for side in (BUY, SELL):
        with pytest.raises(JanusRefusedError, match="nothing to close"):
            orb.submit_order(_order(side, 1, CLOSE))


def test_a_sale_without_intent_never_opens_a_short(orb: JanusBroker) -> None:
    with pytest.raises(JanusRefusedError, match="nothing to close"):
        orb.submit_order(_order(SELL, 1))


def test_no_order_takes_a_position_through_zero(orb: JanusBroker, ledger: JanusLedger) -> None:
    _short(orb, ledger, 5)

    with pytest.raises(JanusRefusedError, match="only 5"):
        orb.submit_order(_order(BUY, 6, CLOSE))
    with pytest.raises(JanusRefusedError, match="cross zero"):
        orb.submit_order(_order(BUY, 1, OPEN))
    orb.submit_order(_order(BUY, 3, CLOSE, stop=110))
    with pytest.raises(JanusRefusedError, match="only 2"):
        orb.submit_order(_order(BUY, 3, CLOSE))


def test_opposite_entries_cannot_rest_together(orb: JanusBroker) -> None:
    orb.submit_order(_order(BUY, 2, OPEN, stop=110))

    with pytest.raises(JanusRefusedError, match="opposite"):  # once the buy fills, selling 5 would cross zero
        orb.submit_order(_order(SELL, 5, OPEN, stop=90))


def test_close_position_covers_a_fraction_of_a_short(orb: JanusBroker, ledger: JanusLedger) -> None:
    _short(orb, ledger, 4)

    cover = orb.close_position(AAPL, Decimal("0.5"))

    assert cover is not None
    assert (cover.side, cover.quantity, cover.intent) == (BUY, Decimal(2), CLOSE)


def test_close_all_covers_a_short_with_a_closing_buy(orb: JanusBroker, ledger: JanusLedger) -> None:
    _short(orb, ledger, 5)

    closed = orb.close_all_positions()

    assert [(o.side, o.quantity, o.intent) for o in closed] == [(BUY, Decimal(5), CLOSE)]
    assert _real(orb).submitted == closed


def test_slice_without_the_option_cannot_short(bull_bear: JanusBroker, orb: JanusBroker) -> None:
    with pytest.raises(JanusRefusedError, match="short selling is off"):
        bull_bear.submit_order(_order(SELL, 1, OPEN))

    assert (bull_bear.allow_short, bull_bear.is_shortable("AAPL")) == (False, False)
    assert "allow_short" in (bull_bear.shorting_problem() or "")
    assert (orb.allow_short, orb.is_shortable("AAPL"), orb.shorting_problem()) == (True, True, None)


def test_shorting_questions_are_forwarded_to_the_real_broker(orb: JanusBroker, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(orb.real, "is_shortable", lambda symbol: symbol == "MSFT")
    monkeypatch.setattr(orb.real, "shorting_problem", lambda: "needs $2,000")

    assert (orb.is_shortable("AAPL"), orb.is_shortable("MSFT")) == (False, True)
    assert orb.shorting_problem() == "needs $2,000"


def test_a_short_left_in_a_slice_without_the_option_is_warned_about(make: MakeBroker, ledger: JanusLedger, caplog: pytest.LogCaptureFixture) -> None:
    ledger.record_short_strategy("bull_bear")  # it had the option before
    _book(ledger, "bull_bear", SELL, 5)
    _book(ledger, "bull_bear", BUY, 5, symbol="MSFT")

    make("bull_bear")

    [record] = caplog.records
    assert "AAPL" in record.getMessage()
    assert "MSFT" not in record.getMessage()


def test_modify_of_an_opening_stop_must_fit_the_free_money(orb: JanusBroker) -> None:
    order = orb.submit_order(_order(BUY, 5, OPEN, stop=100))  # 500 held, 500 free

    with pytest.raises(JanusRefusedError, match=r"505.*500"):
        orb.modify_order(order, stop_price=Decimal(201))
    assert _real(orb).modified == []

    orb.modify_order(order, stop_price=Decimal(200))


def test_modify_of_a_cover_is_never_refused_for_money(orb: JanusBroker, ledger: JanusLedger) -> None:
    _short(orb, ledger, 10)
    cover = orb.submit_order(_order(BUY, 10, CLOSE, limit=100))

    orb.modify_order(cover, limit_price=Decimal(300))

    assert _real(orb).modified == [(cover, Decimal(300), None)]


# --- the shared account's money --------------------------------------------------------


def test_opening_must_fit_the_free_money_of_the_real_account(orb: JanusBroker) -> None:
    real = _real(orb)
    real.account = AccountBalances(cash=Decimal(3000), portfolio_value=Decimal(2000), buying_power=Decimal(3000))
    real.positions = [
        Position("any", MSFT, Decimal(10), PositionSide.LONG, current_price=Decimal(50)),
        Position("any", Asset("KO"), Decimal(10), PositionSide.SHORT, current_price=Decimal(100)),
    ]  # free: 2000 - 500 - 1000

    with pytest.raises(JanusRefusedError, match=r"account.*\$500"):
        orb.submit_order(_order(SELL, 6, OPEN))
    orb.submit_order(_order(SELL, 5, OPEN))


def test_opening_is_capped_by_the_real_buying_power(orb: JanusBroker) -> None:
    _real(orb).account = AccountBalances(cash=Decimal(5000), portfolio_value=Decimal(5000), buying_power=Decimal(400))

    with pytest.raises(JanusRefusedError, match=r"account.*\$400"):
        orb.submit_order(_order(SELL, 5, OPEN))


def test_the_account_is_read_before_the_positions(orb: JanusBroker, monkeypatch: pytest.MonkeyPatch) -> None:
    real = _real(orb)
    account = real.get_account

    def read() -> AccountBalances:
        real.calls.append("get_account")
        return account()

    monkeypatch.setattr(real, "get_account", read)
    orb.submit_order(_order(SELL, 1, OPEN))

    assert real.calls == ["get_account", "pull_positions"]


# --- one strategy per stock ------------------------------------------------------------


def test_orb_cannot_open_where_the_other_slice_holds_or_has_an_open_order(orb: JanusBroker, bull_bear: JanusBroker, ledger: JanusLedger) -> None:
    _book(ledger, "bull_bear", BUY, 2)
    _account_holds(orb, 2)
    for side in (BUY, SELL):
        with pytest.raises(JanusRefusedError, match="AAPL"):
            orb.submit_order(_order(side, 1, OPEN))

    resting = bull_bear.submit_order(_order(BUY, 1, asset=MSFT))
    _real(orb).remote_orders[resting.identifier] = resting
    with pytest.raises(JanusRefusedError, match="bull_bear"):
        orb.submit_order(_order(SELL, 1, OPEN, asset=MSFT))
    assert _real(orb).submitted == []


def test_other_slice_cannot_open_where_orb_is_in(orb: JanusBroker, bull_bear: JanusBroker, ledger: JanusLedger) -> None:
    entry = orb.submit_order(_order(SELL, 5, OPEN))
    _real(bull_bear).remote_orders[entry.identifier] = entry
    with pytest.raises(JanusRefusedError, match="orb"):
        bull_bear.submit_order(_order(BUY, 1))

    _real(orb).tracker.process_trade_event(entry, OrderEvent.FILLED, price=Decimal(100), filled_quantity=Decimal(5))
    orb.get_account()  # orb books its fill
    _account_holds(bull_bear, -5)
    with pytest.raises(JanusRefusedError, match="AAPL"):
        bull_bear.submit_order(_order(BUY, 1))
    bull_bear.submit_order(_order(BUY, 1, asset=MSFT))


def test_other_slice_can_always_close(orb: JanusBroker, bull_bear: JanusBroker, ledger: JanusLedger, monkeypatch: pytest.MonkeyPatch) -> None:
    _book(ledger, "bull_bear", BUY, 2)
    ledger.record_order("orb", _order(BUY, 5, OPEN, stop=110), et(2026, 12, 9, 9, 40))
    _account_holds(bull_bear, 2)

    def fail(identifier: str) -> Order | None:
        raise BrokerError("network down")

    monkeypatch.setattr(bull_bear.real, "pull_order", fail)

    assert bull_bear.submit_order(_order(SELL, 2)) in _real(bull_bear).submitted


def test_orb_cannot_open_where_the_account_holds_shares_outside_the_slices(orb: JanusBroker) -> None:
    _account_holds(orb, 3)

    with pytest.raises(JanusRefusedError, match="AAPL"):
        orb.submit_order(_order(BUY, 1, OPEN))


def test_orb_can_add_to_its_own_position(orb: JanusBroker, ledger: JanusLedger) -> None:
    _short(orb, ledger, 5)

    orb.submit_order(_order(SELL, 1, OPEN))


def test_two_long_only_slices_still_share_a_stock(bull_bear: JanusBroker, ledger: JanusLedger) -> None:
    _book(ledger, "other", BUY, 2)
    ledger.record_order("other", _order(BUY, 1), et(2026, 12, 9, 9, 40))
    _account_holds(bull_bear, 7)  # five more belong to no slice

    bull_bear.submit_order(_order(BUY, 1))


def test_stale_rows_of_a_stopped_process_do_not_block(bull_bear: JanusBroker, ledger: JanusLedger) -> None:
    _book(ledger, "orb", BUY, 5)  # its stop sold them after orb stopped
    stop = _order(SELL, 5, CLOSE, stop=90)
    ledger.record_order("orb", stop, et(2026, 12, 9, 9, 40))
    filled = dataclasses.replace(stop, status=OrderStatus.FILL, filled_quantity=Decimal(5), avg_fill_price=Decimal(90))
    _real(bull_bear).remote_orders[stop.identifier] = filled

    bull_bear.submit_order(_order(BUY, 1))

    [row] = ledger.open_orders("orb")
    assert (row.identifier, row.filled_quantity) == (stop.identifier, Decimal(0))  # read only


def test_a_position_really_left_open_still_blocks(bull_bear: JanusBroker, ledger: JanusLedger) -> None:
    entry = _order(SELL, 5, OPEN)
    ledger.record_order("orb", entry, et(2026, 12, 9, 9, 40))
    _real(bull_bear).remote_orders[entry.identifier] = dataclasses.replace(entry, status=OrderStatus.FILL, filled_quantity=Decimal(5), avg_fill_price=Decimal(100))
    _account_holds(bull_bear, -5)

    with pytest.raises(JanusRefusedError, match="AAPL"):
        bull_bear.submit_order(_order(BUY, 1))


def test_a_blocking_row_that_cannot_be_read_refuses_the_opening(bull_bear: JanusBroker, ledger: JanusLedger, monkeypatch: pytest.MonkeyPatch) -> None:
    ledger.record_order("orb", _order(SELL, 5, OPEN), et(2026, 12, 9, 9, 40))

    def fail(identifier: str) -> Order | None:
        raise BrokerError("network down")

    monkeypatch.setattr(bull_bear.real, "pull_order", fail)

    with pytest.raises(JanusRefusedError, match="network down"):
        bull_bear.submit_order(_order(BUY, 1))


def test_a_blocker_filling_during_the_check_is_seen_in_the_positions(bull_bear: JanusBroker, ledger: JanusLedger, monkeypatch: pytest.MonkeyPatch) -> None:
    entry = _order(SELL, 5, OPEN)
    ledger.record_order("orb", entry, et(2026, 12, 9, 9, 40))

    def fills_now(identifier: str) -> Order:
        _account_holds(bull_bear, -5)
        return dataclasses.replace(entry, status=OrderStatus.FILL, filled_quantity=Decimal(5), avg_fill_price=Decimal(100))

    monkeypatch.setattr(bull_bear.real, "pull_order", fills_now)

    with pytest.raises(JanusRefusedError, match="AAPL"):
        bull_bear.submit_order(_order(BUY, 1))


# --- the safety net --------------------------------------------------------------------


def test_long_only_sell_above_the_real_position_is_refused_when_a_slice_may_short(bull_bear: JanusBroker, ledger: JanusLedger) -> None:
    _book(ledger, "bull_bear", BUY, 5)
    _account_holds(bull_bear, 3)

    with pytest.raises(JanusRefusedError, match="account holds 3"):
        bull_bear.submit_order(_order(SELL, 4))
    bull_bear.submit_order(_order(SELL, 2, stop=90))
    with pytest.raises(JanusRefusedError, match="account holds 3"):  # with the resting stop it would sell 4
        bull_bear.submit_order(_order(SELL, 2))
    bull_bear.submit_order(_order(SELL, 1))


def test_cover_above_the_real_short_is_refused(orb: JanusBroker, ledger: JanusLedger) -> None:
    _short(orb, ledger, 5)
    _account_holds(orb, 5)  # long: nothing to cover

    with pytest.raises(JanusRefusedError, match="account holds 0"):
        orb.submit_order(_order(BUY, 5, CLOSE))


def test_no_extra_broker_read_when_no_slice_may_short(make: MakeBroker, ledger: JanusLedger, config: Path) -> None:
    _write_config(config, shorts=())
    broker = make("bull_bear")
    _book(ledger, "bull_bear", BUY, 5)
    ledger.record_order("orb", _order(BUY, 1), et(2026, 12, 9, 9, 40))

    broker.submit_order(_order(BUY, 1))
    broker.submit_order(_order(SELL, 5))  # the account's position is not checked, as before

    assert _real(broker).calls == []


def test_a_strategy_allowed_to_short_later_is_seen_at_the_next_opening_order(make: MakeBroker, ledger: JanusLedger, config: Path) -> None:
    _write_config(config, shorts=())
    broker = make("bull_bear")
    entry = _order(SELL, 5, OPEN)
    ledger.record_order("orb", entry, et(2026, 12, 9, 9, 40))
    _real(broker).remote_orders[entry.identifier] = entry
    broker.submit_order(_order(BUY, 1))

    _write_config(config)

    with pytest.raises(JanusRefusedError, match="orb"):
        broker.submit_order(_order(BUY, 1))


def test_an_invalid_option_refuses_openings_only(bull_bear: JanusBroker, ledger: JanusLedger, config: Path) -> None:
    _book(ledger, "bull_bear", BUY, 1)
    _account_holds(bull_bear, 1)
    config.write_text(config.read_text().replace("true", '"yes"'))

    with pytest.raises(JanusRefusedError, match="allow_short"):
        bull_bear.submit_order(_order(BUY, 1))
    bull_bear.submit_order(_order(SELL, 1))


def test_a_slice_keeps_its_own_option_until_restarted(orb: JanusBroker, ledger: JanusLedger, config: Path) -> None:
    _short(orb, ledger, 5)
    _write_config(config, shorts=())

    orb.submit_order(_order(BUY, 1, OPEN, asset=MSFT))
    orb.submit_order(_order(BUY, 5, CLOSE))


def test_a_changed_budget_counts_the_shorts(orb: JanusBroker, ledger: JanusLedger, config: Path) -> None:
    _short(orb, ledger, 5)
    real = _real(orb)
    real.last_prices["AAPL"] = Decimal(120)  # slice worth 900: 1000 + 500 - 600
    real.account = AccountBalances(cash=Decimal(3500), portfolio_value=Decimal(2950), buying_power=Decimal(3500))
    assert slice_values(real, ledger, BUDGETS) == {"orb": Decimal(900), "bull_bear": Decimal(1000)}
    assert unallocated(real, ledger, BUDGETS) == Decimal(1050)

    _write_config(config, orb_budget=1100)  # 1000 + 1000 + 1000 = 3000, 50 above the account
    with pytest.raises(JanusRefusedError, match=r"exceed the account by \$50"):
        orb.submit_order(_order(SELL, 1, OPEN, asset=MSFT))

    _write_config(config, orb_budget=1050)
    orb.submit_order(_order(SELL, 1, OPEN, asset=MSFT))


def test_dividend_is_split_between_longs_only_and_a_short_is_warned_about(bull_bear: JanusBroker, ledger: JanusLedger, dividends: list[DividendActivity], caplog: pytest.LogCaptureFixture) -> None:
    ledger.record_short_strategy("orb")
    _book(ledger, "bull_bear", BUY, 2)
    _book(ledger, "orb", BUY, 1)  # a first buy, so only its short keeps orb out of the split
    _book(ledger, "orb", SELL, 6)
    _account_holds(bull_bear, -3)  # reported as 3 shares, side short: not a divisor
    dividends.append(DividendActivity("div-1", "AAPL", date(2026, 12, 9), Decimal(4)))

    bull_bear.get_account()

    assert ledger.dividends("bull_bear") == [(date(2026, 12, 9), Decimal(4))]
    assert ledger.dividends("orb") == []
    [record] = caplog.records
    assert record.levelname == "WARNING"
    assert "orb" in record.getMessage()
    assert "AAPL" in record.getMessage()


# --- a strategy that shorted before ----------------------------------------------------


@pytest.mark.parametrize("removed", [False, True], ids=["option-off", "removed-from-config"])
def test_a_covered_short_leaves_no_phantom_shares(make: MakeBroker, ledger: JanusLedger, config: Path, dividends: list[DividendActivity], removed: bool) -> None:
    orb = make("orb")
    _book(ledger, "orb", SELL, 5)
    _book(ledger, "orb", BUY, 5)
    _book(ledger, "bull_bear", BUY, 5)
    _write_config(config, shorts=())
    if removed:  # the running process stays, a new one could not start
        entries = json.loads(config.read_text())["strategies"]
        config.write_text(json.dumps({"strategies": [entry for entry in entries if entry["name"] != "orb"]}))
    else:
        orb = make("orb")
    bull_bear = make("bull_bear")
    for broker in (orb, bull_bear):
        _account_holds(broker, 5)
    dividends.append(DividendActivity("div-1", "AAPL", date(2026, 12, 9), Decimal(10)))

    bull_bear.get_account()

    assert ledger.dividends("bull_bear") == [(date(2026, 12, 9), Decimal(10))]
    assert ledger.dividends("orb") == []
    assert ledger.holdings("orb") == {}
    assert orb.pull_positions() == []
    assert slice_values(_real(orb), ledger, BUDGETS)["orb"] == Decimal(1000)
    with pytest.raises(JanusRefusedError):
        orb.submit_order(_order(SELL, 5))
    assert _real(orb).submitted == []


def _orb_left_short(make: MakeBroker, ledger: JanusLedger, config: Path, quantity: int) -> JanusBroker:
    """orb restarted with its option off, no other strategy allowed to short, and `quantity` AAPL still short."""
    _short(make("orb"), ledger, quantity)
    _write_config(config, shorts=())
    orb = make("orb")
    _account_holds(orb, -quantity)
    return orb


def test_an_open_short_is_still_counted_with_the_option_off(make: MakeBroker, ledger: JanusLedger, config: Path) -> None:
    orb = _orb_left_short(make, ledger, config, 5)

    [position] = orb.pull_positions()
    assert (position.side, position.quantity) == (PositionSide.SHORT, Decimal(5))
    assert orb.get_account() == AccountBalances(cash=Decimal(1500), portfolio_value=Decimal(1000), buying_power=Decimal(500))
    with pytest.raises(JanusRefusedError, match="short selling is off"):
        orb.submit_order(_order(SELL, 1, OPEN))
    with pytest.raises(JanusRefusedError, match="550"):  # its proceeds are still not money to spend
        orb.submit_order(_order(BUY, 11, asset=MSFT))
    with pytest.raises(JanusRefusedError, match="cross zero"):
        orb.submit_order(_order(BUY, 8))


def test_an_open_short_can_be_covered_with_the_option_off(make: MakeBroker, ledger: JanusLedger, config: Path) -> None:
    orb = _orb_left_short(make, ledger, config, 10)
    _real(orb).last_prices["AAPL"] = Decimal(300)  # more than the slice is worth

    cover = orb.close_position(AAPL)

    assert cover is not None
    assert (cover.side, cover.quantity, cover.intent) == (BUY, Decimal(10), CLOSE)


def test_only_a_strategy_with_the_option_is_recorded_as_short(orb: JanusBroker, bull_bear: JanusBroker, ledger: JanusLedger) -> None:
    bull_bear.submit_order(_order(BUY, 1))

    assert ledger._execute("SELECT strategy FROM short_strategies") == [("orb",)]


def test_a_stock_shorted_by_a_slice_whose_option_is_off_stays_closed_to_the_others(make: MakeBroker, ledger: JanusLedger, config: Path) -> None:
    _orb_left_short(make, ledger, config, 5)
    bull_bear = make("bull_bear")
    _account_holds(bull_bear, -5)
    with pytest.raises(JanusRefusedError, match="of another strategy"):
        bull_bear.submit_order(_order(BUY, 2))
    bull_bear.submit_order(_order(BUY, 2, asset=MSFT))


def test_an_order_with_an_intent_follows_it_when_no_slice_may_short(make: MakeBroker, config: Path) -> None:
    _write_config(config, shorts=())
    bull_bear = make("bull_bear")
    with pytest.raises(JanusRefusedError, match="nothing to close"):
        bull_bear.submit_order(_order(BUY, 2, CLOSE))
    with pytest.raises(JanusRefusedError, match="short selling is off"):
        bull_bear.submit_order(_order(SELL, 2, OPEN))
    assert _real(bull_bear).submitted == []
    bull_bear.submit_order(_order(BUY, 2, OPEN))
