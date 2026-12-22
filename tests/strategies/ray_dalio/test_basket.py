from __future__ import annotations

from datetime import date

import pytest

from trading_agent_strategies.ray_dalio.basket import average_basket, basket_problem, basket_tool, trade_due


def _ignore(message: str) -> None:
    pass


GOOD = {"SPY": 0.35, "GLD": 0.25, "TLT": 0.25, "SHV": 0.15}


def test_a_good_basket_passes():
    assert basket_problem(GOOD) is None


def test_shv_is_not_counted_in_the_98_percent():
    assert basket_problem({"SPY": 0.49, "GLD": 0.49, "SHV": 0.5}) is None


def test_refusals_say_why():
    assert "XYZ" in str(basket_problem({"XYZ": 0.3, "SPY": 0.3, "SHV": 0.3}))
    assert "above 0" in str(basket_problem({"SPY": 0.0, "GLD": 0.3, "SHV": 0.3}))
    assert "at least 3" in str(basket_problem({"SPY": 0.5, "SHV": 0.5}))
    assert "0.98" in str(basket_problem({"SPY": 0.5, "GLD": 0.5, "SHV": 0.0001}))


def test_an_old_leveraged_ticker_is_refused_by_name():
    assert "TQQQ" in str(basket_problem({"TQQQ": 0.4, "GLD": 0.3, "SHV": 0.3}))


def test_a_stock_weight_the_rebalancer_would_never_buy_is_refused():
    assert "0.03" in str(basket_problem({"SPY": 0.9, "GLD": 0.03, "TLT": 0.05}))  # at the rebalance band: never bought from an empty position
    assert basket_problem({"SPY": 0.9, "GLD": 0.05, "SHV": 0.01}) is None  # SHV is the remainder, so its own weight is free


def test_a_nan_weight_is_refused():
    assert "above 0" in str(basket_problem({"SPY": float("nan"), "GLD": 0.3, "SHV": 0.3}))


def test_percentages_are_refused_and_the_error_says_fractions():
    assert "fraction" in str(basket_problem({"SPY": 35, "GLD": 25, "SHV": 40}))


def test_an_accepted_basket_replaces_the_stored_one():
    store: dict[str, float] = {}
    submit = basket_tool(store, _ignore)
    assert submit(weights={"SPY": 0.4, "GLD": 0.4, "XLE": 0.1}, reason="first")["accepted"] is True
    assert submit(weights=GOOD, reason="second")["accepted"] is True
    assert store == GOOD


def test_a_refused_basket_leaves_the_store_alone():
    store = dict(GOOD)
    assert "error" in basket_tool(store, _ignore)(weights={"XYZ": 1.0}, reason="bad")
    assert store == GOOD


def test_the_tool_is_named_submit_basket():
    assert basket_tool({}, _ignore).__name__ == "submit_basket"


def test_the_tool_logs_an_accepted_basket_with_its_reason():
    lines: list[str] = []
    basket_tool({}, lines.append)(weights=GOOD, reason="rates are falling")
    assert len(lines) == 1 and "rates are falling" in lines[0] and "SPY" in lines[0]


def test_a_refused_basket_logs_nothing():
    lines: list[str] = []
    basket_tool({}, lines.append)(weights={"XYZ": 1.0}, reason="bad")
    assert lines == []


def test_two_calls_in_one_turn_are_serialized_by_the_agent_manager():
    assert vars(basket_tool({}, _ignore))["mutates_trading"] is True


def test_a_basket_that_is_all_stock_says_the_98_percent_limit_not_fractions():
    message = str(basket_problem({"SPY": 0.4, "GLD": 0.3, "TLT": 0.3}))
    assert "0.98" in message and "fraction" not in message


def test_the_average_leaves_shv_out_and_invests_98_percent():
    average = average_basket([{"SPY": 0.4, "SHV": 0.6}, {"SPY": 0.2, "GLD": 0.2, "SHV": 0.6}])
    assert average == pytest.approx({"SPY": 0.98 * 0.75, "GLD": 0.98 * 0.25})


def test_a_fund_too_small_to_buy_is_dropped_and_its_share_given_to_the_others():
    average = average_basket([{"SPY": 0.5, "GLD": 0.47}] * 9 + [{"SPY": 0.5, "GLD": 0.37, "XLE": 0.1}])  # XLE averages about 1%
    assert set(average) == {"SPY", "GLD"} and sum(average.values()) == pytest.approx(0.98)


def test_every_averaged_weight_is_one_the_rebalancer_buys():
    weights = {"SPY": 0.03055, "GLD": 0.9}  # 3.28% of the invested part
    assert all(weight > 0.03 for weight in average_basket([weights]).values())
    assert set(average_basket([{"SPY": 0.0305, "GLD": 0.9695}])) == {"GLD"}  # 3.05% before the 2% buffer, 2.99% after it: never bought


TUESDAY = date(2026, 9, 15)


@pytest.mark.parametrize(
    ("today", "last", "due"),
    [
        (date(2026, 9, 14), None, True),  # the first session trades at once, whatever the weekday
        (date(2026, 9, 14), date(2026, 9, 8), False),  # Monday: wait for Tuesday
        (TUESDAY, date(2026, 9, 8), True),
        (TUESDAY, date(2026, 9, 14), False),  # already traded this week
        (TUESDAY, TUESDAY, False),  # a restart on the trading day
        (date(2026, 9, 16), date(2026, 9, 8), True),  # Tuesday was missed (holiday, failed run)
        (date(2027, 1, 5), date(2026, 12, 29), True),  # across a year end
    ],
)
def test_the_book_trades_once_a_week_from_tuesday(today: date, last: date | None, due: bool):
    assert trade_due(today, last) is due
