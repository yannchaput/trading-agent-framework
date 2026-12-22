from __future__ import annotations

from collections.abc import Mapping
from decimal import Decimal

from trading_agent_strategies.diamonds.parameters import DiamondsParams
from trading_agent_strategies.diamonds.sheet import SheetLine, build_sheet

EQUITY = Decimal(10_000)


def _sheet(weights: Mapping[str, float], shares: Mapping[str, int], prices: Mapping[str, int] | None = None) -> dict[str, SheetLine]:
    """The sheet for a book where every stock costs $10 unless told otherwise."""
    quoted = {symbol: Decimal((prices or {}).get(symbol, 10)) for symbol in {*weights, *shares} if (prices or {}).get(symbol) != 0}
    lines = build_sheet(weights, {symbol: Decimal(quantity) for symbol, quantity in shares.items()}, quoted, EQUITY, DiamondsParams())
    assert [line.action in ("sell", "trim") for line in lines] == sorted((line.action in ("sell", "trim") for line in lines), reverse=True)
    return {line.symbol: line for line in lines}


def test_a_new_stock_is_bought_to_its_target() -> None:
    line = _sheet({"AAA": 0.1}, {}, {"AAA": 3})["AAA"]

    assert (line.action, line.shares, line.required_shares) == ("buy", Decimal("333.333333"), 0)


def test_a_holding_near_its_target_is_left_alone() -> None:
    lines = _sheet({"AAA": 0.10, "BBB": 0.10}, {"AAA": 118, "BBB": 82})

    assert {line.action for line in lines.values()} == {"leave alone"}


def test_a_holding_off_its_target_is_bought_or_trimmed_and_the_trim_can_be_refused() -> None:
    lines = _sheet({"AAA": 0.10, "BBB": 0.10}, {"AAA": 150, "BBB": 50})

    assert (lines["AAA"].action, lines["AAA"].shares, lines["AAA"].required_shares) == ("trim", 50, 0)
    assert (lines["BBB"].action, lines["BBB"].shares) == ("buy", 50)


def test_the_part_above_the_largest_weight_must_go() -> None:
    line = _sheet({"AAA": 0.15}, {"AAA": 250})["AAA"]

    assert (line.action, line.shares, line.required_shares) == ("trim", 100, 50)


def test_a_holding_without_target_is_sold_whole_even_without_a_price() -> None:
    lines = _sheet({}, {"AAA": 7, "BBB": 9}, {"BBB": 0})

    assert [(line.action, line.shares, line.required_shares) for line in lines.values()] == [("sell", 7, 7), ("sell", 9, 9)]


def test_a_stock_without_a_price_is_not_bought() -> None:
    assert _sheet({"AAA": 0.1}, {}, {"AAA": 0}) == {}
