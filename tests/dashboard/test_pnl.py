from __future__ import annotations

from datetime import UTC, date, datetime

import pytest

from trading_agent_framework.dashboard.pnl import AverageCostBook, BrokerPosition, Dividend, Fee, Fill, ReturnBases, daily_account_pnl, daily_returns_pct

T0 = datetime(2026, 10, 5, 14, tzinfo=UTC)


def _fill(symbol: str, side: str, qty: float, price: float, fee: float = 0.0) -> Fill:
    return Fill(time=T0, symbol=symbol, side=side, qty=qty, price=price, fee=fee)


# --- AverageCostBook ------------------------------------------------------------------------------


def test_a_buy_is_held_at_its_cost_with_the_fee() -> None:
    book = AverageCostBook()

    assert book.apply(_fill("AAA", "buy", 10, 100, fee=1)) is None
    assert book.holdings() == {"AAA": (10, 1001)}


def test_a_sale_leaves_at_the_average_cost_of_several_buys_net_of_its_fee() -> None:
    book = AverageCostBook()
    book.apply(_fill("AAA", "buy", 10, 100))
    book.apply(_fill("AAA", "buy", 10, 120))

    sale = book.apply(_fill("AAA", "sell", 5, 130, fee=2))

    assert sale is not None
    assert (sale.symbol, sale.qty, sale.gross, sale.fees, sale.basis) == ("AAA", 5, 650, 2, 550)
    assert sale.pnl == pytest.approx(98)
    assert book.holdings() == {"AAA": (15, pytest.approx(1650))}


def test_selling_everything_empties_the_holding() -> None:
    book = AverageCostBook()
    book.apply(_fill("AAA", "buy", 10, 100))
    book.apply(_fill("AAA", "sell", 10, 90))

    assert book.holdings() == {}
    assert book.unmatched == {}


def test_a_sale_with_no_held_shares_is_unmatched_and_books_nothing() -> None:
    book = AverageCostBook()

    assert book.apply(_fill("BBB", "sell", 5, 50)) is None
    assert book.unmatched == {"BBB": 5}
    assert book.holdings() == {}


def test_selling_more_than_held_closes_the_held_shares_and_counts_the_rest_unmatched() -> None:
    book = AverageCostBook()
    book.apply(_fill("AAA", "buy", 4, 100))

    sale = book.apply(_fill("AAA", "sell", 6, 110, fee=3))

    assert sale is not None
    assert (sale.qty, sale.fees, sale.basis) == (4, pytest.approx(2), 400)
    assert book.unmatched == {"AAA": pytest.approx(2)}
    assert book.holdings() == {}


# --- daily_account_pnl --------------------------------------------------------------------------

MON, TUE, WED, THU = date(2026, 10, 5), date(2026, 10, 6), date(2026, 10, 7), date(2026, 10, 8)


def _at(day: date, hour_utc: int = 15) -> datetime:
    return datetime(day.year, day.month, day.day, hour_utc, tzinfo=UTC)


def _position(symbol: str, qty: float, unrealized_pl: float) -> BrokerPosition:
    return BrokerPosition(symbol=symbol, qty=qty, avg_entry_price=100.0, current_price=None, market_value=None, unrealized_pl=unrealized_pl, unrealized_plpc=None)


def test_realized_is_booked_on_the_sale_day_net_of_fills_fees_and_fee_activities() -> None:
    fills = [
        Fill(_at(MON), "AAA", "buy", 10, 100, fee=1),
        Fill(_at(TUE), "AAA", "sell", 10, 110, fee=2),
    ]
    fees = [Fee(TUE, -0.05)]
    closes = {"AAA": {MON: 105.0, TUE: 111.0}}

    result = daily_account_pnl(fills, fees, closes, [], WED)

    assert result.days == [
        {"date": "2026-10-05", "realized": 0.0, "unrealized": 49.0, "change": 49.0},  # 10 * 105 - 1,001
        {"date": "2026-10-06", "realized": 96.95, "unrealized": 0.0, "change": 47.95},  # 1,100 - 2 - 1,001 - 0.05; the open 49 is realized
        {"date": "2026-10-07", "realized": 0.0, "unrealized": 0.0, "change": 0.0},
    ]
    assert result.realized_total == pytest.approx(96.95)


def test_today_unrealized_comes_from_the_positions_not_a_close() -> None:
    fills = [Fill(_at(MON), "AAA", "buy", 10, 100)]
    closes = {"AAA": {MON: 101.0, TUE: 999.0}}  # a partial bar for today must be ignored

    result = daily_account_pnl(fills, [], closes, [_position("AAA", 10, 42.0)], TUE)

    assert result.days[-1] == {"date": "2026-10-06", "realized": 0.0, "unrealized": 42.0, "change": 32.0}
    assert result.unrealized_now == 42.0


def test_a_fill_in_the_evening_utc_belongs_to_the_new_york_day() -> None:
    fills = [Fill(_at(MON), "AAA", "buy", 10, 100), Fill(datetime(2026, 10, 6, 1, 30, tzinfo=UTC), "AAA", "sell", 10, 110)]

    result = daily_account_pnl(fills, [], {"AAA": {MON: 100.0}}, [], WED)

    assert result.days[0] == {"date": "2026-10-05", "realized": 100.0, "unrealized": 0.0, "change": 100.0}


def test_a_missing_close_is_carried_forward_and_a_symbol_never_priced_is_named() -> None:
    fills = [Fill(_at(MON), "AAA", "buy", 10, 100), Fill(_at(MON), "ZZZ", "buy", 1, 50)]
    closes = {"AAA": {MON: 102.0}, "BBB": {TUE: 7.0}}  # AAA has no Tuesday bar; ZZZ has none at all

    result = daily_account_pnl(fills, [], closes, [_position("AAA", 10, 0.0), _position("ZZZ", 1, 0.0)], WED)

    assert result.days[1] == {"date": "2026-10-06", "realized": 0.0, "unrealized": 20.0, "change": 0.0}  # 10 * 102 - 1,000
    assert result.unpriced == ["ZZZ"]


def test_replayed_holdings_differing_from_the_broker_are_reported() -> None:
    fills = [Fill(_at(MON), "AAA", "buy", 10, 100), Fill(_at(MON), "BBB", "sell", 5, 50)]

    result = daily_account_pnl(fills, [], {}, [_position("AAA", 15, 0.0), _position("CCC", 3, 0.0)], TUE)

    assert result.mismatches == [("AAA", 10, 15), ("CCC", 0.0, 3)]
    assert result.unmatched_sales == {"BBB": 5}


def test_positions_without_fills_give_no_days_but_today_unrealized() -> None:
    result = daily_account_pnl([], [], {}, [_position("AAA", 10, -12.5)], TUE)

    assert result.days == []
    assert result.realized_total == 0.0
    assert result.unrealized_now == -12.5


def _priced_position(symbol: str, qty: float, current_price: float, unrealized_pl: float) -> BrokerPosition:
    return BrokerPosition(symbol=symbol, qty=qty, avg_entry_price=100.0, current_price=current_price, market_value=None, unrealized_pl=unrealized_pl, unrealized_plpc=None)


def test_today_unrealized_keeps_the_cost_basis_the_realized_pnl_uses_not_the_brokers_fifo_one() -> None:
    # Alpaca re-bases overnight positions to compressed FIFO: after selling 10 of 20 shares bought at 100 and 200,
    # it keeps the lot bought at 200 (loss of 500 at 150); the average cost kept by the replay is 150 (loss of 0).
    fills = [Fill(_at(MON), "AAA", "buy", 10, 100), Fill(_at(TUE), "AAA", "buy", 10, 200), Fill(_at(WED), "AAA", "sell", 10, 150)]
    closes = {"AAA": {MON: 100.0, TUE: 200.0, WED: 150.0}}

    result = daily_account_pnl(fills, [], closes, [_priced_position("AAA", 10, 150.0, -500.0)], THU)

    assert result.days[-1] == {"date": "2026-10-08", "realized": 0.0, "unrealized": 0.0, "change": 0.0}
    assert result.unrealized_now == 0.0
    assert result.broker_unrealized == -500.0


def test_today_unrealized_falls_back_to_the_brokers_when_the_fills_do_not_explain_the_position() -> None:
    fills = [Fill(_at(MON), "AAA", "buy", 10, 100)]  # the broker holds 15

    result = daily_account_pnl(fills, [], {"AAA": {MON: 100.0}}, [_priced_position("AAA", 15, 110.0, 99.0)], TUE)

    assert result.unrealized_now == 99.0
    assert result.broker_unrealized == 99.0


def test_an_open_loss_that_shrinks_is_a_positive_day_not_a_negative_one() -> None:
    # The level of the open P&L is -100, -90, -80 (always a loss); the days themselves are -100, +10, +10.
    fills = [Fill(_at(MON), "AAA", "buy", 10, 100)]
    closes = {"AAA": {MON: 90.0, TUE: 91.0}}

    result = daily_account_pnl(fills, [], closes, [_priced_position("AAA", 10, 92.0, -80.0)], WED)

    assert [(d["unrealized"], d["change"]) for d in result.days] == [(-100.0, -100.0), (-90.0, 10.0), (-80.0, 10.0)]


def test_dividends_net_of_withholding_are_realized_on_their_day() -> None:
    fills = [Fill(_at(MON), "AAA", "buy", 10, 100)]
    dividends = [Dividend(TUE, 0.43), Dividend(TUE, -0.06)]  # the credit, then its 15% withholding
    closes = {"AAA": {MON: 100.0, TUE: 100.0}}

    result = daily_account_pnl(fills, [], closes, [_priced_position("AAA", 10, 100.0, 0.0)], WED, dividends)

    assert result.days[1] == {"date": "2026-10-06", "realized": 0.37, "unrealized": 0.0, "change": 0.37}
    assert result.realized_total == pytest.approx(0.37)


def test_a_dividend_on_a_day_with_no_close_or_fill_still_makes_a_day() -> None:
    fills = [Fill(_at(MON), "AAA", "buy", 10, 100)]

    result = daily_account_pnl(fills, [], {"AAA": {MON: 100.0}}, [_priced_position("AAA", 10, 100.0, 0.0)], THU, [Dividend(WED, 1.0)])

    assert [(d["date"], d["realized"]) for d in result.days] == [("2026-10-05", 0.0), ("2026-10-07", 1.0), ("2026-10-08", 0.0)]


def test_days_between_keeps_the_days_inside_the_window_ends_included() -> None:
    from trading_agent_framework.dashboard.pnl import days_between

    days = [{"date": f"2026-10-{d:02d}", "realized": float(d), "unrealized": 0.0} for d in (5, 6, 7, 8)]

    kept = days_between(days, date(2026, 10, 6), date(2026, 10, 7))

    assert [d["date"] for d in kept] == ["2026-10-06", "2026-10-07"]
    assert days_between(days, date(2026, 10, 9), date(2026, 10, 20)) == []
    assert days_between(days, date(2026, 10, 7), date(2026, 10, 6)) == []


# --- daily_returns_pct -----------------------------------------------------------------------------

_DAYS = [
    {"date": "2026-10-12", "realized": 0.0, "unrealized": 20.0, "change": 20.0},
    {"date": "2026-10-13", "realized": 5.0, "unrealized": 30.0, "change": 15.0},
]


def test_returns_are_the_days_change_over_the_previous_closes_equity_and_the_benchmarks_close_over_close() -> None:
    bases = ReturnBases(
        equity={date(2026, 10, 9): 1000.0, date(2026, 10, 12): 1020.0},
        benchmark={date(2026, 10, 9): 100.0, date(2026, 10, 12): 101.0, date(2026, 10, 13): 100.5},
    )

    rows = daily_returns_pct(_DAYS, bases)

    assert [(r["date"], r["strategy"]) for r in rows] == [("2026-10-12", 2.0), ("2026-10-13", 1.4706)]  # 20/1000, 15/1020
    assert [r["benchmark"] for r in rows] == [1.0, -0.495]


def test_the_base_is_the_latest_close_before_the_day_across_a_weekend() -> None:
    bases = ReturnBases(equity={date(2026, 10, 9): 500.0}, benchmark={date(2026, 10, 9): 100.0, date(2026, 10, 12): 110.0})

    (row,) = daily_returns_pct([{"date": "2026-10-12", "realized": 0.0, "unrealized": 5.0, "change": 5.0}], bases)

    assert (row["strategy"], row["benchmark"]) == (1.0, 10.0)


@pytest.mark.parametrize("equity", [{}, {date(2026, 10, 9): 0.0}])
def test_no_equity_or_an_unfunded_account_leaves_the_strategys_return_missing(equity: dict[date, float]) -> None:
    bases = ReturnBases(equity=equity, benchmark={date(2026, 10, 9): 100.0, date(2026, 10, 12): 101.0})

    (row,) = daily_returns_pct(_DAYS[:1], bases)

    assert row["strategy"] is None and row["benchmark"] == 1.0


def test_a_benchmark_without_a_previous_or_a_current_close_is_missing() -> None:
    bases = ReturnBases(equity={date(2026, 10, 9): 1000.0}, benchmark={date(2026, 10, 12): 101.0})

    first, second = daily_returns_pct(_DAYS, bases)

    assert first["benchmark"] is None  # nothing before the 12th to compare with
    assert second["benchmark"] is None  # no close of the 13th


def test_a_benchmark_missing_the_previous_sessions_close_is_a_gap_not_a_two_day_move() -> None:
    bases = ReturnBases(equity={date(2026, 10, 9): 1000.0}, benchmark={date(2026, 10, 9): 100.0, date(2026, 10, 13): 102.0})

    first, second = daily_returns_pct(_DAYS, bases)

    assert first["benchmark"] is None  # no close of the 12th
    assert second["benchmark"] is None  # 102 / 100 would be the move of two sessions


def test_a_weekend_row_does_not_hide_mondays_benchmark_return() -> None:
    days = [{"date": day, "realized": 0.0, "unrealized": 0.0, "change": 0.0} for day in ("2026-10-09", "2026-10-10", "2026-10-12")]  # a fee dated Saturday
    bases = ReturnBases(equity={}, benchmark={date(2026, 10, 9): 100.0, date(2026, 10, 12): 101.0})

    assert daily_returns_pct(days, bases)[-1]["benchmark"] == 1.0


# --- short positions, only with `allow_short` -----------------------------------------------------


def test_short_profit_is_entry_minus_exit_minus_fees() -> None:
    book = AverageCostBook(allow_short=True)
    assert book.apply(_fill("AAA", "sell_short", 10, 100, fee=1)) is None

    sale = book.apply(_fill("AAA", "buy", 10, 90, fee=1))

    assert sale is not None
    assert (sale.side, sale.qty, sale.gross, sale.fees, sale.basis) == ("short", 10, 900, 1, 999)
    assert sale.pnl == pytest.approx(98)
    assert book.holdings() == {}
    assert book.unmatched == {}


def test_open_short_is_negative_shares_and_cost() -> None:
    book = AverageCostBook(allow_short=True)
    book.apply(_fill("AAA", "sell", 10, 100, fee=1))

    assert book.holdings() == {"AAA": (-10, -999)}


def test_a_partial_cover_splits_the_entry_and_the_exit_fee_pro_rata() -> None:
    book = AverageCostBook(allow_short=True)
    book.apply(_fill("AAA", "sell", 10, 100, fee=10))

    sale = book.apply(_fill("AAA", "buy", 4, 90, fee=2))

    assert sale is not None
    assert (sale.qty, sale.basis, sale.gross, sale.fees) == (4, pytest.approx(396), 360, 2)
    assert sale.pnl == pytest.approx(34)
    assert book.holdings() == {"AAA": (-6, pytest.approx(-594))}


@pytest.mark.parametrize(("first", "then", "closed_side", "left"), [("buy", "sell", "long", (-6, -654)), ("sell", "buy", "short", (6, 666))])
def test_a_fill_larger_than_the_position_closes_it_and_opens_the_rest(first: str, then: str, closed_side: str, left: tuple[float, float]) -> None:
    book = AverageCostBook(allow_short=True)
    book.apply(_fill("AAA", first, 4, 100))

    sale = book.apply(_fill("AAA", then, 10, 110, fee=10))

    assert sale is not None
    assert (sale.side, sale.qty, sale.fees) == (closed_side, 4, pytest.approx(4))
    assert book.holdings() == {"AAA": (left[0], pytest.approx(left[1]))}


def test_unrealized_of_a_short_falls_when_the_price_rises() -> None:
    fills = [Fill(_at(MON), "AAA", "sell_short", 10, 100)]
    closes = {"AAA": {MON: 95.0, TUE: 108.0}}

    result = daily_account_pnl(fills, [], closes, [_priced_position("AAA", -10, 110.0, -100.0)], WED, allow_short=True)

    assert [d["unrealized"] for d in result.days] == [50.0, -80.0, -100.0]
    assert result.mismatches == []


def test_without_allow_short_an_unmatched_sale_stays_unmatched() -> None:
    result = daily_account_pnl([Fill(_at(MON), "AAA", "sell", 10, 100), Fill(_at(TUE), "AAA", "buy", 10, 90)], [], {}, [], TUE)

    assert result.unmatched_sales == {"AAA": 10}
    assert result.realized_total == 0.0
