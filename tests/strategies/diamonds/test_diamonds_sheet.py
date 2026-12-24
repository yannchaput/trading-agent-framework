from __future__ import annotations

from collections.abc import Mapping
from decimal import Decimal

from trading_agent_strategies.diamonds.parameters import DiamondsParams
from trading_agent_strategies.diamonds.sheet import SheetLine, build_sheet

EQUITY = Decimal(10_000)


def _sheet(wanted: set[str], shares: Mapping[str, int], prices: Mapping[str, int] | None = None, *, cash: int = 10_000) -> dict[str, SheetLine]:
    """The sheet for a book where every stock costs $10 unless told otherwise."""
    quoted = {symbol: Decimal((prices or {}).get(symbol, 10)) for symbol in {*wanted, *shares} if (prices or {}).get(symbol) != 0}
    lines = build_sheet(wanted, {symbol: Decimal(quantity) for symbol, quantity in shares.items()}, quoted, EQUITY, Decimal(cash), DiamondsParams())
    assert [line.action in ("sell", "trim") for line in lines] == sorted((line.action in ("sell", "trim") for line in lines), reverse=True)
    return {line.symbol: line for line in lines}


def _trims(lines: Mapping[str, SheetLine]) -> dict[str, int]:
    return {symbol: round(line.shares) for symbol, line in lines.items() if line.action == "trim"}


def test_a_new_stock_gets_a_full_slot() -> None:
    line = _sheet({"AAA"}, {}, {"AAA": 3})["AAA"]

    assert (line.action, line.shares) == ("buy", Decimal("326.666666"))


def test_a_holding_is_left_alone_whatever_its_weight_up_to_the_band() -> None:
    lines = _sheet({"LOSER", "WINNER"}, {"LOSER": 20, "WINNER": 219})

    assert {line.action for line in lines.values()} == {"leave alone"}


def test_a_winner_above_the_band_is_trimmed_to_the_largest_weight() -> None:
    line = _sheet({"AAA"}, {"AAA": 250})["AAA"]

    assert (line.action, line.shares) == ("trim", 50)


def test_a_holding_no_longer_wanted_is_sold_whole_even_without_a_price() -> None:
    lines = _sheet(set(), {"AAA": 7, "BBB": 9}, {"BBB": 0})

    assert [(line.action, line.shares) for line in lines.values()] == [("sell", 7), ("sell", 9)]


def test_a_stock_without_a_price_is_not_bought() -> None:
    assert _sheet({"AAA"}, {}, {"AAA": 0}) == {}


def test_the_largest_holdings_pay_for_a_new_stock_down_to_a_common_level() -> None:
    lines = _sheet({"A", "B", "C", "NEW"}, {"A": 160, "B": 140, "C": 100}, cash=580)

    assert (_trims(lines), lines["NEW"].shares) == ({"A": 30, "B": 10}, 98)  # 400 are missing: both go to 13%


def test_nothing_is_trimmed_when_a_sale_pays() -> None:
    assert _trims(_sheet({"A", "NEW"}, {"A": 160, "OLD": 100}, cash=0)) == {}


def test_nothing_is_trimmed_without_a_purchase() -> None:
    assert _trims(_sheet({"A"}, {"A": 160}, cash=-300)) == {}


def test_a_holding_is_never_trimmed_below_a_full_position() -> None:
    lines = _sheet({"A", "B", "NEW"}, {"A": 120, "B": 50}, cash=0)

    assert _trims(lines) == {"A": 22}


def test_a_winner_above_the_band_is_trimmed_once_and_further_when_it_must_pay() -> None:
    assert _trims(_sheet({"A", "NEW"}, {"A": 250}, cash=0)) == {"A": 98}  # not 50, its trim to 20%


def test_the_trims_also_refill_the_cash_reserve() -> None:
    assert _trims(_sheet({"A", "NEW"}, {"A": 215}, cash=-100)) == {"A": 108}


def test_a_holding_without_a_price_does_not_pay() -> None:
    assert _trims(_sheet({"A", "HALTED", "NEW"}, {"A": 160, "HALTED": 200}, {"HALTED": 0}, cash=580)) == {"A": 40}
