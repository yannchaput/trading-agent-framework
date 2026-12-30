"""The money checks of `Strategy` when its broker may sell short."""

from __future__ import annotations

from decimal import Decimal

import pytest
from tests.fakes import FakeBroker, FakeClock, et

from trading_agent_framework.core.strategy import Strategy
from trading_agent_framework.entities.account import AccountBalances
from trading_agent_framework.entities.asset import Asset
from trading_agent_framework.entities.enums import OrderIntent, PositionSide
from trading_agent_framework.entities.position import Position
from trading_agent_framework.utils.errors import InsufficientFundsError, OrderValidationError


def _strategy(*positions: Position, cash: int = 11000, allow_short: bool = True) -> tuple[Strategy, FakeBroker]:
    """A strategy on a broker with buying power = cash, a $10,000 book and AAA at $100, BBB at $200."""
    broker = FakeBroker(FakeClock(et(2026, 9, 14, 9, 0)))
    broker.allow_short = allow_short
    broker.account = AccountBalances(cash=Decimal(cash), portfolio_value=Decimal(10000), buying_power=Decimal(cash))
    broker.positions = list(positions)
    broker.last_prices.update({"AAA": Decimal(100), "BBB": Decimal(200)})
    return Strategy(broker), broker


def _position(symbol: str, quantity: int, current_price: int | None = 100) -> Position:
    return Position(
        strategy_name="momentum",
        asset=Asset(symbol),
        quantity=Decimal(quantity),
        side=PositionSide.SHORT if quantity < 0 else PositionSide.LONG,
        avg_fill_price=Decimal(90),
        current_price=None if current_price is None else Decimal(current_price),
    )


def _open(strategy: Strategy, symbol: str, quantity: int, side: str, stop_price: int, intent: OrderIntent | None = None) -> None:
    """Track an open order without going through the check."""
    strategy.broker.tracker.track_unprocessed(strategy.create_order(symbol, quantity, side, stop_price=stop_price, intent=intent))


def test_spendable_cash_excludes_short_proceeds() -> None:
    strategy, _ = _strategy(_position("AAA", -10))
    assert strategy.spendable_cash() == Decimal(8800)  # 11000 - 2 x 1000 - 2% x 10000


@pytest.mark.parametrize(("last_price", "expected"), [(110, 8600), (None, 9000)])
def test_a_short_without_a_current_price_is_valued_at_the_last_then_the_average_price(last_price: int | None, expected: int) -> None:
    strategy, broker = _strategy(_position("AAA", -10, current_price=None))
    broker.last_prices = {} if last_price is None else {"AAA": Decimal(last_price)}
    assert strategy.spendable_cash() == Decimal(expected)


def test_opening_orders_of_both_sides_are_debited_at_their_stop_price() -> None:
    strategy, _ = _strategy()
    _open(strategy, "AAA", 10, "buy", stop_price=110, intent=OrderIntent.OPEN)
    _open(strategy, "BBB", 5, "sell", stop_price=180, intent=OrderIntent.OPEN)
    assert strategy.spendable_cash() == Decimal(8800)  # 10800 - 1100 - 900


def test_protective_stops_are_neither_debited_nor_credited() -> None:
    strategy, _ = _strategy(_position("AAA", -10), _position("BBB", 5))
    # No intent, as for orders adopted after a restart: the held side makes them closing ones.
    _open(strategy, "AAA", 10, "buy", stop_price=110)
    _open(strategy, "BBB", 5, "sell", stop_price=180)
    assert strategy.spendable_cash() == Decimal(8800)


def test_short_above_the_money_raises_insufficient_funds() -> None:
    strategy, broker = _strategy()
    with pytest.raises(InsufficientFundsError, match="sell 111 AAA needs"):
        strategy.submit_order(strategy.create_order("AAA", 111, "sell", intent=OrderIntent.OPEN))
    assert broker.submitted == []


def test_a_short_entry_stop_is_checked_at_its_stop_price() -> None:
    strategy, broker = _strategy()
    strategy.submit_order(strategy.create_order("AAA", 120, "sell", stop_price=90, intent=OrderIntent.OPEN))  # $10,800
    assert len(broker.submitted) == 1


def test_cover_with_no_free_money_is_sent() -> None:
    strategy, broker = _strategy(_position("AAA", -10), cash=0)
    strategy.submit_order(strategy.create_order("AAA", 10, "buy", intent=OrderIntent.CLOSE))
    assert len(broker.submitted) == 1


def test_close_on_a_flat_position_is_refused_and_never_reaches_the_broker() -> None:
    strategy, broker = _strategy()
    with pytest.raises(OrderValidationError, match="nothing to close"):
        strategy.submit_order(strategy.create_order("AAA", 10, "sell", intent=OrderIntent.CLOSE))
    assert broker.submitted == []


def test_second_close_beside_a_resting_stop_is_refused() -> None:
    strategy, broker = _strategy(_position("AAA", 10))
    _open(strategy, "AAA", 10, "sell", stop_price=90)
    with pytest.raises(OrderValidationError, match="only 0 are left"):
        strategy.submit_order(strategy.create_order("AAA", 10, "sell", intent=OrderIntent.CLOSE))
    assert broker.submitted == []


def test_positions_are_read_once_per_submit() -> None:
    strategy, broker = _strategy()
    strategy.submit_order(strategy.create_order("AAA", 10, "buy", intent=OrderIntent.OPEN))
    assert broker.calls.count("pull_positions") == 1


def test_long_only_strategy_never_reads_positions_to_submit() -> None:
    strategy, broker = _strategy(allow_short=False)
    strategy.spendable_cash()
    strategy.submit_order(strategy.create_order("AAA", 10, "buy"))
    assert "pull_positions" not in broker.calls


def test_create_order_accepts_the_intent_as_a_string() -> None:
    strategy, _ = _strategy()
    assert strategy.create_order("AAA", 1, "buy", intent="open").intent is OrderIntent.OPEN


class _StopFillsAfterPositionsRead(FakeBroker):
    """A broker whose open orders fill (and leave the book) right after the positions are read."""

    def pull_positions(self) -> list[Position]:
        positions = super().pull_positions()
        for order in self.tracker.get_active_orders():
            self.tracker.untrack(order)
        return positions


def test_a_stop_filling_during_the_check_does_not_let_a_second_close_through() -> None:
    broker = _StopFillsAfterPositionsRead(FakeClock(et(2026, 9, 14, 9, 0)))
    broker.allow_short = True
    broker.positions = [_position("AAA", 10)]
    strategy = Strategy(broker)
    _open(strategy, "AAA", 10, "sell", stop_price=90)
    with pytest.raises(OrderValidationError, match="only 0 are left"):
        strategy.submit_order(strategy.create_order("AAA", 10, "sell", intent=OrderIntent.CLOSE))
    assert broker.submitted == []
