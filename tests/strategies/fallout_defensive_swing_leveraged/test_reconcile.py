"""Account shares against the sleeves (`reconcile.py`)."""

from collections.abc import Set
from decimal import Decimal as D

import pytest

from trading_agent_strategies.fallout_defensive_swing_leveraged.reconcile import differences, is_split
from trading_agent_strategies.fallout_defensive_swing_leveraged.rule import Mode, Sleeve

FUNDS = {"spy": {"SPY", "SSO"}, "qqq": {"QQQ", "QLD"}}


def _differences(sleeves: dict[str, Sleeve], account: dict[str, D], busy: Set[str] = frozenset()):
    return differences(sleeves, account, FUNDS, busy)


def test_orders_not_yet_recorded_are_not_compared() -> None:
    sleeves = {"spy": Sleeve(), "qqq": Sleeve()}

    assert _differences(sleeves, {"SSO": D(1)}, busy={"spy"}) == []


def test_shares_the_sleeve_does_not_know_and_shares_it_lost_are_differences() -> None:
    sleeves = {"spy": Sleeve(), "qqq": Sleeve(mode=Mode.INVESTED, held="QLD", quantity=D(4))}

    assert _differences(sleeves, {"SSO": D(1), "QLD": D(3)}) == [("spy", "SSO", D(1)), ("qqq", "QLD", D(-1))]


@pytest.mark.parametrize(
    ("held", "split"),
    [("20", True), ("30", True), ("100", True), ("5", True), ("3.333333333", True), ("1", True), ("10", False), ("15", False), ("0", False), ("19.9", False)],
)
def test_only_clean_ratios_are_splits(held: str, split: bool) -> None:
    price_after_a_split = D(1000) / D(held) if D(held) else D(100)

    assert is_split(D(10), D(held), D(100), price_after_a_split) is split


@pytest.mark.parametrize("last", [D(100), None])
def test_a_split_needs_a_price_that_agrees(last: D | None) -> None:
    assert is_split(D(10), D(5), D(100), last) is False
