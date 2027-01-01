"""ORB's pure calculations: ATR, relative volume, size, selection and the flat bars."""

from __future__ import annotations

from dataclasses import replace
from datetime import datetime, timedelta
from decimal import Decimal

import pandas as pd
import pytest

from trading_agent_framework.entities.enums import PositionSide
from trading_agent_framework.utils.clock import MARKET_TZ, MarketSession
from trading_agent_strategies.common.opening.bars import Candidate, Pick, add_flat_bars, relative_volume, wilder_atr
from trading_agent_strategies.orb.parameters import OrbParameters
from trading_agent_strategies.orb.signals import position_size, select

PARAMS = OrbParameters()
PORTFOLIO = Decimal("10000")
_UNREAD = {"volume": 1000.0, "previous_close": 10.0, "fall_before": 0.0}  # figures ORB does not read


def _daily(rows: list[tuple[float, float, float]]) -> pd.DataFrame:
    return pd.DataFrame(rows, columns=["high", "low", "close"])


def _long(volume: float = 2.0, atr: float = 2.0) -> Candidate:
    return Candidate(open=10.0, high=11.5, low=9.8, close=11.0, relative_volume=volume, atr=atr, **_UNREAD)


def test_atr_of_equal_ranges_needs_period_plus_one_bars() -> None:
    assert wilder_atr(_daily([(11.0, 9.0, 10.0)] * 15), 14) == pytest.approx(2.0)
    assert wilder_atr(_daily([(11.0, 9.0, 10.0)] * 14), 14) is None


def test_atr_counts_the_gap_from_the_previous_close_and_smooths_as_wilder() -> None:
    # True ranges: 2 (range), 6 (gap up: 16 - previous close 10), 1; mean of the first two is 4, then (4 x 1 + 1) / 2.
    daily = _daily([(11.0, 9.0, 10.0), (11.0, 9.0, 10.0), (16.0, 15.0, 15.0), (15.5, 14.5, 15.0)])

    assert wilder_atr(daily, 2) == pytest.approx(2.5)


def test_relative_volume() -> None:
    assert relative_volume(300.0, [100.0, 200.0], 2) == pytest.approx(2.0)
    assert relative_volume(300.0, [100.0], 2) is None
    assert relative_volume(300.0, [0.0, 0.0], 2) is None


@pytest.mark.parametrize(
    ("entry", "distance", "expected"),
    [
        ("100", "0.2", "4"),  # the cap: 490 / 100 (the risk would allow 25)
        ("100", "5", "1"),  # the risk: 5 / 5
        ("500", "0.2", "0"),  # one share is above the cap
        ("100", "0", "0"),  # no stop distance, no valid size
    ],
)
def test_position_size(entry: str, distance: str, expected: str) -> None:
    assert position_size(PORTFOLIO, Decimal(entry), Decimal(distance), PARAMS) == Decimal(expected)


def test_long_enters_at_the_high_and_short_at_the_low() -> None:
    short = Candidate(open=11.0, high=11.2, low=9.5, close=10.0, relative_volume=1.5, atr=2.0, **_UNREAD)

    picks = select({"UP": _long(), "DOWN": short}, PORTFOLIO, PARAMS)

    assert picks == [
        Pick("UP", PositionSide.LONG, Decimal("11.50"), Decimal("11.30"), Decimal("25"), 2.0, 2.0),
        Pick("DOWN", PositionSide.SHORT, Decimal("9.50"), Decimal("9.70"), Decimal("25"), 1.5, 2.0),
    ]


def test_prices_are_rounded_to_the_cent_and_the_stop_is_measured_from_the_rounded_entry() -> None:
    candidate = Candidate(open=10.0, high=11.504, low=9.8, close=11.0, relative_volume=2.0, atr=1.26, **_UNREAD)

    pick = select({"UP": candidate}, PORTFOLIO, PARAMS)[0]

    assert (pick.entry, pick.stop) == (Decimal("11.50"), Decimal("11.37"))  # 11.50 - 0.126 = 11.374


def test_a_stop_rounded_onto_the_entry_gives_no_pick() -> None:
    assert select({"UP": _long(atr=0.04)}, PORTFOLIO, replace(PARAMS, min_atr=0.0)) == []


def test_relative_volume_of_one_and_atr_of_half_a_dollar_are_left_out() -> None:
    assert select({"A": _long(volume=1.0), "B": _long(atr=0.50)}, PORTFOLIO, PARAMS) == []


def test_the_highest_relative_volumes_are_kept_ties_by_symbol() -> None:
    candidates = {f"S{i:02d}": _long(volume=100.0 - i) for i in range(19)}
    candidates |= {"TIEB": _long(volume=50.0), "TIEA": _long(volume=50.0)}

    symbols = [pick.symbol for pick in select(candidates, PORTFOLIO, PARAMS)]

    assert symbols == [f"S{i:02d}" for i in range(19)] + ["TIEA"]


@pytest.mark.parametrize(
    "unusable",
    [
        Candidate(open=10.0, high=11.0, low=9.0, close=10.0, relative_volume=99.0, atr=2.0, **_UNREAD),  # no direction
        Candidate(open=499.0, high=500.0, low=498.0, close=499.5, relative_volume=99.0, atr=2.0, **_UNREAD),  # size 0
    ],
)
def test_an_unusable_candidate_takes_a_place_that_nobody_else_gets(unusable: Candidate) -> None:
    candidates = {f"S{i:02d}": _long(volume=50.0 - i) for i in range(20)} | {"BAD": unusable}

    symbols = [pick.symbol for pick in select(candidates, PORTFOLIO, PARAMS)]

    assert symbols == [f"S{i:02d}" for i in range(19)]


@pytest.mark.parametrize("base", [_long(), Candidate(open=11.0, high=11.2, low=9.5, close=10.0, relative_volume=2.0, atr=2.0, **_UNREAD)], ids=["long", "short"])
@pytest.mark.parametrize("field", ["open", "high", "low", "close", "relative_volume", "atr"])
@pytest.mark.parametrize("bad", [float("nan"), float("inf"), 0.0, -1.0])
def test_bad_data_gives_no_pick(base: Candidate, field: str, bad: float) -> None:
    assert select({"BAD": replace(base, **{field: bad})}, PORTFOLIO, PARAMS) == []


@pytest.mark.parametrize("field", ["open", "high", "low", "close"])
def test_a_stock_with_bad_data_takes_no_place_and_the_next_one_moves_up(field: str) -> None:
    candidates = {f"S{i:02d}": _long(volume=50.0 - i) for i in range(20)} | {"BAD": replace(_long(volume=99.0), **{field: float("nan")})}

    symbols = [pick.symbol for pick in select(candidates, PORTFOLIO, PARAMS)]

    assert symbols == [f"S{i:02d}" for i in range(20)]


def _session(close_hour: int = 16) -> MarketSession:
    return MarketSession(datetime(2024, 3, 4, 9, 30, tzinfo=MARKET_TZ), datetime(2024, 3, 4, close_hour, 0, tzinfo=MARKET_TZ))


def _minutes(closes: dict[str, float]) -> pd.DataFrame:
    """Minute bars stamped at their close, one per `HH:MM`, with an extra price and an extra count column."""
    index = pd.DatetimeIndex([datetime.fromisoformat(f"2024-03-04 {stamp}").replace(tzinfo=MARKET_TZ) for stamp in closes])
    values = list(closes.values())
    return pd.DataFrame(
        {
            "open": values,
            "high": [v + 1 for v in values],
            "low": [v - 1 for v in values],
            "close": values,
            "volume": [1000.0] * len(values),
            "vwap": [v + 0.5 for v in values],
            "trade_count": [7] * len(values),
        },
        index=index,
    )


def _stamps(frame: pd.DataFrame) -> list[str]:
    return [f"{stamp:%H:%M}" for stamp in pd.DatetimeIndex(frame.index)]


def test_missing_bars_become_flat_bars_at_the_last_close_and_nothing_else_changes() -> None:
    minutes = _minutes({"09:31": 10.0, "09:33": 12.0, "14:10": 15.0})
    original = minutes.copy()

    filled = add_flat_bars(minutes, _session(), 1)

    assert _stamps(filled) == ["09:31", "09:33", "09:35", "14:10", "15:59", "16:00"]
    flat = filled.iloc[[2, 4, 5]]
    for column in ("open", "high", "low", "close", "vwap"):
        assert flat[column].tolist() == [12.0, 15.0, 15.0]
    assert flat["volume"].tolist() == [0.0, 0.0, 0.0]
    assert flat["trade_count"].tolist() == [0, 0, 0]
    pd.testing.assert_frame_equal(filled.loc[original.index], original)
    pd.testing.assert_frame_equal(minutes, original)
    assert filled.dtypes.equals(original.dtypes)


def test_an_existing_bar_is_never_changed() -> None:
    minutes = _minutes({"09:35": 10.0, "15:59": 11.0, "16:00": 12.0})

    pd.testing.assert_frame_equal(add_flat_bars(minutes, _session(), 1), minutes)


def test_nothing_is_added_before_the_first_bar() -> None:
    assert _stamps(add_flat_bars(_minutes({"09:36": 10.0}), _session(), 1)) == ["09:36", "15:59", "16:00"]


def test_every_minute_from_the_exit_to_the_close_gets_a_bar() -> None:
    filled = add_flat_bars(_minutes({"09:35": 10.0, "15:57": 11.0}), _session(), 5)

    assert _stamps(filled) == ["09:35", "15:55", "15:56", "15:57", "15:58", "15:59", "16:00"]
    assert filled["close"].tolist() == [10.0, 10.0, 10.0, 11.0, 11.0, 11.0, 11.0]


def test_an_early_close_fills_1259_and_1300() -> None:
    session = _session(close_hour=13)

    filled = add_flat_bars(_minutes({"09:35": 10.0}), session, 1)

    assert _stamps(filled) == ["09:35", "12:59", "13:00"]
    assert filled.index[-1] == session.close
    assert filled.index[-2] == session.close - timedelta(minutes=1)


def test_an_empty_frame_and_one_without_extra_columns_are_accepted() -> None:
    empty = _minutes({})
    pd.testing.assert_frame_equal(add_flat_bars(empty, _session(), 1), empty)
    plain = _minutes({"09:31": 10.0}).drop(columns=["vwap", "trade_count"])
    assert add_flat_bars(plain, _session(), 1).columns.tolist() == plain.columns.tolist()
