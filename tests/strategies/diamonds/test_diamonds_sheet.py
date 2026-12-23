from __future__ import annotations

from collections.abc import Mapping
from decimal import Decimal

from trading_agent_strategies.diamonds.parameters import DiamondsParams
from trading_agent_strategies.diamonds.sheet import SheetLine, build_sheet

EQUITY = Decimal(10_000)


def _sheet(wanted: set[str], shares: Mapping[str, int], prices: Mapping[str, int] | None = None) -> dict[str, SheetLine]:
    """The sheet for a book where every stock costs $10 unless told otherwise."""
    quoted = {symbol: Decimal((prices or {}).get(symbol, 10)) for symbol in {*wanted, *shares} if (prices or {}).get(symbol) != 0}
    lines = build_sheet(wanted, {symbol: Decimal(quantity) for symbol, quantity in shares.items()}, quoted, EQUITY, DiamondsParams())
    assert [line.action in ("sell", "trim") for line in lines] == sorted((line.action in ("sell", "trim") for line in lines), reverse=True)
    return {line.symbol: line for line in lines}


def test_a_new_stock_gets_a_full_slot() -> None:
    line = _sheet({"AAA"}, {}, {"AAA": 3})["AAA"]

    assert (line.action, line.shares, line.required_shares) == ("buy", Decimal("326.666666"), 0)


def test_a_holding_is_left_alone_whatever_its_weight_up_to_the_band() -> None:
    lines = _sheet({"LOSER", "WINNER"}, {"LOSER": 20, "WINNER": 219})

    assert {line.action for line in lines.values()} == {"leave alone"}


def test_a_winner_above_the_band_is_trimmed_to_the_largest_weight() -> None:
    line = _sheet({"AAA"}, {"AAA": 250})["AAA"]

    assert (line.action, line.shares, line.required_shares) == ("trim", 50, 50)


def test_a_holding_no_longer_wanted_is_sold_whole_even_without_a_price() -> None:
    lines = _sheet(set(), {"AAA": 7, "BBB": 9}, {"BBB": 0})

    assert [(line.action, line.shares, line.required_shares) for line in lines.values()] == [("sell", 7, 7), ("sell", 9, 9)]


def test_a_stock_without_a_price_is_not_bought() -> None:
    assert _sheet({"AAA"}, {}, {"AAA": 0}) == {}
