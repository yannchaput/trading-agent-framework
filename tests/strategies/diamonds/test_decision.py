from __future__ import annotations

from datetime import date
from typing import Any

import pandas as pd
import pytest
from scripts.diamonds import decision
from tests.strategies.common.all_stocks.all_stocks_helpers import market_sessions, weekdays

from trading_agent_strategies.diamonds.parameters import DiamondsParams

DAYS = weekdays(date(2024, 9, 2), date(2024, 9, 6))


@pytest.mark.parametrize(
    ("price", "dollars", "share"),
    [(100.0, 50e6, 0.0005), (100.0, 49e6, 0.0025), (100.0, 1e6, 0.0025), (100.0, 0.9e6, 0.01), (0.10, 0.9e6, 0.05), (2.0, 60e6, 0.0025)],
)
def test_thin_and_cheap_stocks_cost_more(price: float, dollars: float, share: float) -> None:
    assert decision.trade_cost(price, dollars) == pytest.approx(share)


def _fills(*rows: tuple[int, str, str, float, float, float]) -> pd.DataFrame:
    """Fills from (day number, key, side, quantity, price, dollars per day)."""
    frame = pd.DataFrame(rows, columns=["day", "key", "side", "quantity", "price", "dollars"])
    return frame.assign(day=[DAYS[day] for day in frame["day"]], traded_price=frame["price"], ended=False)


CLOSES = pd.DataFrame({"A": [10.0, 11, 12, 13, 14], "B": [5.0, 5, 5, None, None]}, index=DAYS)


def test_the_replay_follows_cash_and_closes() -> None:
    fills = _fills((1, "A", "buy", 50, 10.0, 60e6), (3, "A", "sell", 50, 12.0, 60e6))

    curve = decision.replay(fills, CLOSES, 1000.0, pd.Series([5.0, 3.0]))

    assert list(curve) == [1000.0, 1000 - 5 + 50, 1000 - 5 + 100, 1000 - 5 + 100 - 3, 1092.0]


def test_a_stock_without_a_close_keeps_its_last_one() -> None:
    curve = decision.replay(_fills((1, "B", "buy", 100, 5.0, 1e5)), CLOSES, 1000.0, pd.Series([0.0]))

    assert list(curve) == [1000.0] * 5


def test_strict_costs_come_from_the_price_and_volume_of_the_day() -> None:
    fills = _fills((1, "A", "buy", 50, 10.0, 60e6), (2, "B", "buy", 100, 5.0, 1e5), (3, "B", "sell", 100, 5.0, 1e5))
    fills.loc[2, "ended"] = True  # a delisted stock is paid out, not sold

    assert list(decision.strict_costs(fills)) == pytest.approx([0.25, 5.0, 0.0])


def test_thin_round_trips_are_dropped_whole() -> None:
    fills = _fills(
        (0, "A", "buy", 10, 10.0, 60e6),
        (0, "B", "buy", 10, 5.0, 5e5),
        (1, "B", "buy", 5, 5.0, 5e6),  # added to while thin at the first purchase
        (2, "B", "sell", 15, 5.0, 5e6),
        (3, "B", "buy", 10, 5.0, 5e6),  # a new round trip, no longer thin
        (4, "A", "sell", 10, 14.0, 5e5),
    )

    kept = decision.without_thin(fills)

    assert list(zip(kept["key"], kept["day"], strict=True)) == [("A", DAYS[0]), ("B", DAYS[3]), ("A", DAYS[4])]


def _frame(days: list[date], closes: list[float], volume: float) -> pd.DataFrame:
    frame = pd.DataFrame({"open": closes, "close": closes, "volume": volume}, index=pd.Index(days))
    return frame.assign(traded_close=frame["close"], traded_volume=volume)


def test_the_basket_buys_the_pool_at_each_months_first_open() -> None:
    """Two fallen and rising stocks, one thin and dying in September, and a flat one that never qualifies."""
    days = weekdays(date(2023, 9, 1), date(2024, 10, 31))
    before = sum(day < date(2024, 9, 2) for day in days)
    base = [100.0] * (before - 60) + [30 + i / 10 for i in range(60)]
    good = _frame(days, base + [40.0] * (len(days) - before), 1e7)
    dead_days = [day for day in days if day <= date(2024, 9, 10)]
    dead = _frame(dead_days, base + [40.0] * (len(dead_days) - before), 100.0)
    flat = _frame(days, [100.0] * len(days), 1e7)
    frames = {"GOOD": good, "DEAD@x": dead, "FLAT": flat}
    members = {"2024-09": set(frames), "2024-10": {"GOOD", "FLAT"}}
    window = [day for day in days if day >= date(2024, 9, 2)]

    both, sizes = decision.basket(frames, members, window, DiamondsParams(), lambda key: 0.0, cost=lambda price, dollars: 0.0)
    liquid, _ = decision.basket(frames, members, window, DiamondsParams(), lambda key: 0.0, cost=lambda price, dollars: 0.0, min_dollars=1e6)

    assert both.iloc[0] == 1.0 and both.index[0] < window[0]  # what was paid, before the first close
    assert sizes == [2, 0]  # in October GOOD no longer rises: the basket is in cash
    assert both[date(2024, 9, 10)] == pytest.approx(1.0)
    assert both.iloc[-1] == pytest.approx(0.5)  # DEAD paid nothing
    assert liquid.iloc[-1] == pytest.approx(1.0)


def test_the_basket_pays_for_what_it_changes() -> None:
    days = weekdays(date(2023, 9, 1), date(2024, 9, 30))
    before = sum(day < date(2024, 9, 2) for day in days)
    frame = _frame(days, [100.0] * (before - 60) + [30 + i / 10 for i in range(60)] + [40.0] * (len(days) - before), 1e7)

    curve, _ = decision.basket(
        {"GOOD": frame}, {"2024-09": {"GOOD", "NO_BARS_YET"}}, [day for day in days if day >= date(2024, 9, 2)], DiamondsParams(), lambda key: 1.0, cost=lambda price, dollars: 0.01
    )

    assert curve.iloc[-1] == pytest.approx(0.99)


def test_the_spy_mix_has_the_strategys_volatility() -> None:
    spy = pd.Series([100.0, 110, 99, 108.9])
    strategy = pd.Series([100.0, 105, 99.75, 104.7375])  # half as volatile

    weight, mix = decision.spy_mix(strategy, spy)

    assert weight == pytest.approx(0.5)
    assert mix.pct_change().std() == pytest.approx(strategy.pct_change().std())


def test_figures_of_a_curve() -> None:
    figures = decision.figures(pd.Series([100.0, 120, 90, 110]))

    assert (figures["return"], figures["drawdown"]) == (pytest.approx(0.10), pytest.approx(-0.25))


def test_half_years_chain_from_one_to_the_next() -> None:
    curve = pd.Series([100.0, 110, 121, 60.5], index=[date(2025, 5, 1), date(2025, 6, 30), date(2025, 7, 1), date(2025, 12, 31)])

    assert decision.by_half_year({"x": curve})["x"].to_dict() == pytest.approx({"2025 H1": 0.10, "2025 H2": -0.45})


def _figures(gain: float, drawdown: float) -> dict[str, float]:
    return {"return": gain, "drawdown": drawdown, "sharpe": 0.0}


@pytest.mark.parametrize(
    ("changes", "passed"),
    [
        ({}, [True, True, True, True]),
        ({"strategy": _figures(0.05, -0.2)}, [False, True, True, False]),  # below the basket and the mix
        ({"strategy": _figures(0.3, -0.5)}, [True, False, True, True]),  # a deeper fall than the basket
        ({"strategy_liquid": _figures(-0.1, -0.2)}, [True, True, False, True]),
        ({"mix": _figures(0.4, -0.2)}, [True, True, True, False]),
    ],
)
def test_the_verdict_checks_each_condition(changes: dict[str, Any], passed: list[bool]) -> None:
    run = {"strategy": _figures(0.3, -0.2), "basket": _figures(0.1, -0.4), "strategy_liquid": _figures(0.2, -0.2), "basket_liquid": _figures(0.0, -0.4), "mix": _figures(0.2, -0.2)}

    assert [ok for _, ok in decision.verdict(run | changes)] == passed


def test_a_run_with_too_many_broken_sessions_gets_no_verdict() -> None:
    good, broken = {"healthy": True}, {"ended": []}

    assert decision.broken_sessions([good] * 98 + [broken] * 2, 100) == 2
    with pytest.raises(SystemExit, match="3 of 100 sessions"):
        decision.broken_sessions([good] * 97 + [broken] * 3, 100)
    with pytest.raises(SystemExit, match="50 of 100 sessions"):
        decision.broken_sessions([good] * 50, 100)  # the run stopped: the other sessions were never written


def test_the_log_is_counted() -> None:
    records = [
        {"ended": [{"symbol": "A", "how": "met"}, {"symbol": "B", "how": "forced"}], "sheet": [{"symbol": "C", "action": "buy", "shares": 10, "sent": 0}]},
        {
            "ended": [],
            "sheet": [{"symbol": "C", "action": "buy", "shares": 10, "sent": 4}, {"symbol": "D", "action": "buy", "shares": 5, "sent": 5}, {"symbol": "E", "action": "trim", "shares": 5, "sent": 0}],
        },
        {"ended": [{"symbol": "F", "how": "forced"}]},
    ]

    ended, sheet = decision.count_log(records)

    assert ended == {"forced": 2, "met": 1}
    assert sheet == {"buy": {"followed": 1, "reduced": 1, "refused": 1}, "trim": {"followed": 0, "reduced": 0, "refused": 1}}


def test_fills_are_read_with_the_company_that_owned_the_ticker() -> None:
    from trading_agent_strategies.common.all_stocks.listings import Listing

    listings = [Listing("BBBY", "BBBY", "BBBY", "2", "Beyond", DAYS[3], DAYS[4]), Listing("BBBY@x", "BBBY@x", "BBBY", "1", "Bed Bath", DAYS[0], DAYS[2])]
    close = {session.open.date(): session.close for session in market_sessions(DAYS)}
    trades = pd.DataFrame(
        {
            "time": [close[DAYS[1]], close[DAYS[4]]], "symbol": "BBBY", "side": ["buy", "sell"], "filled_quantity": [10.0, 10.0], "price": [10.01, 9.99],
            "trade_cost": [0.5, 0.5], "trade_slippage": [0.01, 0.01], "event_kind": ["trade", "delisting: merger"],
        }
    )  # fmt: skip

    fills = decision.read_fills(trades, listings)

    assert list(fills["key"]) == ["BBBY@x", "BBBY@x"]  # paid out after another company took the ticker
    assert list(fills["price"]) == pytest.approx([10.0, 10.0])
    assert list(fills["own_cost"]) == pytest.approx([0.6, 0.6])
    assert list(fills["ended"]) == [False, True]
