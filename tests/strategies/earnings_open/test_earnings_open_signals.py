"""earnings_open's pure rules: the figures it reads, its setups, its sizes and its picks."""

from __future__ import annotations

from dataclasses import replace
from datetime import date, datetime, time, timedelta
from decimal import Decimal

import pandas as pd
import pytest

from trading_agent_framework.entities.asset import Asset
from trading_agent_framework.entities.enums import OrderType, PositionSide
from trading_agent_framework.utils.clock import MARKET_TZ
from trading_agent_strategies.common.opening.bars import Candidate, build_candidates, is_sound
from trading_agent_strategies.earnings_open.parameters import EarningsOpenParameters
from trading_agent_strategies.earnings_open.signals import cent_above, half_spread_bps, is_blocked_short, make_pick, setups, side_of, sizes

PARAMS = EarningsOpenParameters()
PORTFOLIO = Decimal("10000")
# A long: gap up 2%, rising bar, cheap to trade.
LONG = Candidate(open=102.0, high=104.0, low=101.0, close=103.0, relative_volume=6.0, atr=3.0, volume=2_000_000.0, previous_close=100.0, fall_before=0.0)
SHORT = replace(LONG, open=98.0, high=99.0, low=96.0, close=97.0)


@pytest.mark.parametrize(
    ("changes", "kept"),
    [
        ({}, True),
        ({"relative_volume": 5.0}, False),
        ({"relative_volume": 5.01}, True),
        ({"open": 150.0, "high": 153.0, "low": 149.0, "close": 152.0}, False),  # gap of 50%
        ({"open": 149.0, "high": 153.0, "low": 148.0, "close": 152.0}, True),
        ({"open": 50.0, "high": 51.0, "low": 48.0, "close": 49.0}, False),  # gap of 50% downwards
        ({"open": 51.0, "high": 51.5, "low": 48.0, "close": 49.0}, True),
        ({"close": 102.0}, False),  # no direction
        ({"volume": 0.0}, False),
        ({"previous_close": float("nan")}, False),
        ({"previous_close": 0.0}, False),
        ({"volume": float("inf")}, False),
        ({"fall_before": float("nan")}, False),
    ],
)
def test_each_setup_rule_at_its_limit(changes: dict[str, float], kept: bool) -> None:
    found = setups({"AAA": replace(LONG, **changes)}, PARAMS, check_cost=True)

    assert list(found) == (["AAA"] if kept else [])


@pytest.mark.parametrize(
    ("opening", "close", "atr", "kept"),
    [
        (80.0, 79.0, 0.624, False),  # a fall: 0.499 at today's open
        (80.0, 79.0, 0.625, False),  # exactly 0.50
        (80.0, 79.0, 0.626, True),
        (125.0, 126.0, 0.399, False),  # a jump: 0.499 at today's open
        (125.0, 126.0, 0.40, False),  # exactly 0.50
        (125.0, 126.0, 0.401, True),  # 0.501, though under 0.50 dollars at the previous close
    ],
)
def test_the_smallest_daily_range_is_read_at_todays_open(opening: float, close: float, atr: float, kept: bool) -> None:
    candidate = replace(LONG, open=opening, high=max(opening, close), low=min(opening, close), close=close, atr=atr)

    assert list(setups({"AAA": candidate}, PARAMS, check_cost=False)) == (["AAA"] if kept else [])


def test_a_half_spread_at_the_limit_is_out_unless_the_cost_is_not_checked() -> None:
    at_limit = replace(PARAMS, max_half_spread_bps=half_spread_bps(LONG))
    above = replace(PARAMS, max_half_spread_bps=half_spread_bps(LONG) + 1e-9)

    assert setups({"AAA": LONG}, at_limit, check_cost=True) == {}
    assert setups({"AAA": LONG}, at_limit, check_cost=False) == {"AAA": LONG}
    assert setups({"AAA": LONG}, above, check_cost=True) == {"AAA": LONG}


def test_setups_come_highest_relative_volume_first_then_by_symbol() -> None:
    candidates = {"CCC": LONG, "BBB": replace(SHORT, relative_volume=9.0), "AAA": LONG}

    assert list(setups(candidates, PARAMS, check_cost=True)) == ["BBB", "AAA", "CCC"]


@pytest.mark.parametrize(
    ("candidate", "side"),
    [
        (LONG, PositionSide.LONG),
        (SHORT, PositionSide.SHORT),
        (replace(LONG, close=101.5), None),  # gap up, bar down
        (replace(SHORT, close=98.5), None),  # gap down, bar up
        (replace(LONG, close=102.0), None),  # flat bar
        (replace(LONG, previous_close=102.0), None),  # no gap
    ],
)
def test_the_side_follows_the_gap_and_the_bar(candidate: Candidate, side: PositionSide | None) -> None:
    assert side_of(candidate) == side


@pytest.mark.parametrize(
    ("candidate", "blocked"),
    [
        (replace(SHORT, low=90.0), True),  # exactly 10% below: 90 / 100 - 1 is a hair above -0.10 in floats
        (replace(SHORT, low=90.01), False),
        (replace(SHORT, fall_before=-0.10), True),
        (replace(SHORT, fall_before=-0.0999), False),
        (replace(LONG, low=80.0, fall_before=-0.20), False),
    ],
)
def test_a_short_after_a_10_percent_fall_is_blocked(candidate: Candidate, blocked: bool) -> None:
    assert is_blocked_short(candidate, PARAMS) is blocked


def test_sizes_below_the_limit_are_not_touched() -> None:
    chosen = {"AAA": replace(LONG, relative_volume=12.0), "BBB": replace(LONG, relative_volume=6.0)}

    assert sizes(chosen, PARAMS) == {"AAA": Decimal("0.20"), "BBB": Decimal("0.10")}


@pytest.mark.parametrize("count", [7, 11])
def test_sizes_shrink_together_to_98_percent(count: int) -> None:
    chosen = {f"S{i:02}": replace(LONG, relative_volume=12.0) for i in range(count)}

    found = sizes(chosen, PARAMS)

    assert len(set(found.values())) == 1
    assert Decimal("0.9799") < sum(found.values()) <= Decimal("0.98")


def test_shrunk_sizes_keep_their_proportion() -> None:
    chosen = {f"S{i}": replace(LONG, relative_volume=12.0) for i in range(5)} | {"WEAK": LONG}

    found = sizes(chosen, PARAMS)

    assert found["S0"] == pytest.approx(2 * found["WEAK"], abs=Decimal("0.000002"))
    assert sum(found.values()) <= Decimal("0.98")


def test_exactly_10_times_is_a_normal_size() -> None:
    assert sizes({"AAA": replace(LONG, relative_volume=10.0)}, PARAMS) == {"AAA": Decimal("0.10")}


def test_pick_rounds_shares_down() -> None:
    candidate = replace(LONG, close=333.0)

    pick = make_pick("AAA", candidate, Decimal("0.20"), PORTFOLIO, None, PARAMS)

    assert pick is not None
    assert (pick.side, pick.entry_type, pick.entry, pick.stop, pick.quantity) == (PositionSide.LONG, OrderType.MARKET, Decimal("333.00"), Decimal("283.05"), Decimal(6))
    assert (pick.symbol, pick.relative_volume, pick.atr) == ("AAA", 6.0, 3.0)
    assert make_pick("AAA", replace(LONG, close=2001.0), Decimal("0.20"), PORTFOLIO, None, PARAMS) is None


def test_a_limit_pick_counts_shares_and_stop_from_the_limit_and_stops_a_short_above() -> None:
    pick = make_pick("AAA", SHORT, Decimal("0.10"), PORTFOLIO, Decimal("97.35"), PARAMS)

    assert pick is not None
    assert (pick.side, pick.entry_type, pick.entry, pick.stop, pick.quantity) == (PositionSide.SHORT, OrderType.LIMIT, Decimal("97.35"), Decimal("111.95"), Decimal(10))


@pytest.mark.parametrize(("price", "limit"), [("45.20", "45.21"), ("45.201", "45.22"), ("45.209", "45.22")])
def test_a_limit_is_one_cent_above_rounded_up(price: str, limit: str) -> None:
    assert cent_above(Decimal(price)) == Decimal(limit)


@pytest.mark.parametrize(
    ("close", "volume", "share", "cost"),
    [
        (12.0, 900_000.0, 0.06, 10.18746828485064),
        (48.5, 150_000.0, 0.035, 20.051356715405614),
        (310.0, 2_500_000.0, 0.02, 4.50040249661765),
        (72.0, 300_000.0, 0.05, 20.295670526189525),  # 28% below the previous close
        (119.0, 300_000.0, 0.05, 22.081966735422373),  # 19% above it
    ],
)
def test_half_spread_matches_the_research_script(close: float, volume: float, share: float, cost: float) -> None:
    # `cost` from the formula of `find_trades` in scripts/orb/earnings_quality.py, where the ATR is a share of the closes before today.
    candidate = replace(LONG, close=close, volume=volume, atr=share * LONG.previous_close)

    assert half_spread_bps(candidate) == pytest.approx(cost, abs=1e-6)


def test_the_entry_may_not_come_after_the_close() -> None:
    with pytest.raises(ValueError, match="exit_minutes_before_close"):
        EarningsOpenParameters(exit_minutes_before_close=0)


def _built(closes: list[float], lows: list[float], traded_closes: list[float], opening: float, split: float = 1.0) -> Candidate:
    """The candidate of one stock whose last daily bars are these, after 14 flat days."""
    days = [date(2026, 3, 2) + timedelta(days=i) for i in range(14 + len(closes))]
    index = pd.DatetimeIndex([datetime.combine(day, time(16), MARKET_TZ) for day in days])
    close, low, traded = [100.0] * 14 + closes, [99.0] * 14 + lows, [100.0] * 14 + traded_closes
    daily = pd.DataFrame({"open": close, "high": [101.0] * len(days), "low": low, "close": close, "volume": 1000.0, "traded_close": traded, "traded_volume": 1000.0}, index=index)
    bar = pd.DataFrame([{"open": opening, "high": opening + 1, "low": opening - 1, "close": opening, "volume": 20_000.0}])
    asset = Asset("AAA")
    past = {day: {asset: pd.DataFrame({"volume": [1000.0]})} for day in days[-14:]}
    return build_candidates({asset: bar}, past, {asset: daily}, lambda _: split, PARAMS)["AAA"]


def test_a_candidate_holds_the_volume_the_previous_close_and_the_fall_before() -> None:
    candidate = _built([100.0, 95.0], [99.0, 88.0], [200.0, 190.0], opening=195.0)

    assert (candidate.volume, candidate.previous_close) == (20_000.0, 190.0)
    assert candidate.fall_before == pytest.approx(-0.12)  # low 88 against the close of 100 before it


def test_the_previous_close_is_in_todays_shares() -> None:
    assert _built([100.0], [99.0], [100.0], opening=51.0, split=2.0).previous_close == 50.0


def test_an_unknown_fall_before_is_0_and_the_stock_stays_sound() -> None:
    candidate = _built([100.0, 95.0], [99.0, float("nan")], [100.0, 95.0], opening=96.0)

    assert candidate.fall_before == 0.0
    assert is_sound(candidate)
