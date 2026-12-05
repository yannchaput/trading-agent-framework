"""Account shares against the sleeves (`reconcile.py`)."""

from collections.abc import Set
from decimal import Decimal as D

import pytest

from trading_agent_strategies.fallout_defensive_swing_leveraged.reconcile import differences, is_split
from trading_agent_strategies.fallout_defensive_swing_leveraged.rule import Mode, Sleeve

FUNDS = {"spy": {"SPY", "SSO", "UPRO"}, "qqq": {"QQQ", "QLD", "TQQQ"}}


def _differences(sleeves: dict[str, Sleeve], account: dict[str, D], busy: Set[str] = frozenset(), park_busy: bool = False):
    return differences(sleeves, account, FUNDS, "SHV", busy, park_busy)


def test_orders_not_yet_recorded_are_not_compared() -> None:
    sleeves = {"spy": Sleeve(), "qqq": Sleeve()}

    assert _differences(sleeves, {"UPRO": D(1), "SHV": D(2)}, busy={"spy"}, park_busy=True) == []


@pytest.mark.parametrize(
    ("qqq", "taker"),
    [
        (Sleeve(want="TQQQ"), "qqq"),  # the only sleeve free to hold them
        (Sleeve(mode=Mode.STOPPED, sale_price=D(1)), None),  # it waits for its buy-back
    ],
)
def test_orphan_park_shares_never_go_to_a_busy_sleeve(qqq: Sleeve, taker: str | None) -> None:
    sleeves = {"spy": Sleeve(want="SHV"), "qqq": qqq}

    assert _differences(sleeves, {"SHV": D(2)}, busy={"spy"}) == [(taker, "SHV", D(2))]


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
