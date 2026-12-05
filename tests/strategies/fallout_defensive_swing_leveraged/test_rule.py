"""One sleeve's transitions (`rule.py`)."""

from dataclasses import replace
from datetime import date
from decimal import Decimal as D

import pytest

from trading_agent_strategies.fallout_defensive_swing_leveraged.rule import (
    Mode,
    Sleeve,
    SleeveParams,
    buyback_limit,
    on_entry_fill,
    on_exit_fill,
    on_stop_fill,
    plan_session,
    stop_crossed,
)

P = SleeveParams(funds={1: "SPY", 2: "SSO", 3: "UPRO"}, park="SHV", stop_atr=D("1.0"), buyback_dip=D("0.01"))
DAY = date(2026, 3, 2)
NEXT_DAY = date(2026, 3, 3)


@pytest.fixture
def invested() -> Sleeve:
    return on_entry_fill(Sleeve(want="SSO", tier=2), "SSO", D("10"), D("100"), D("2.5"), P)


@pytest.fixture
def stopped(invested: Sleeve) -> Sleeve:
    return on_stop_fill(invested, D("10"), D("97"), DAY)


def test_fresh_sleeve_wants_the_tier_fund():
    s = plan_session(Sleeve(), 3, DAY, P)
    assert (s.mode, s.want, s.tier, s.planned_session) == (Mode.FRESH, "UPRO", 3, DAY)


def test_tier_0_wants_the_park_fund():
    assert plan_session(Sleeve(), 0, DAY, P).want == "SHV"


def test_tier_change_keeps_an_invested_sleeve_until_the_switch(invested):
    s = plan_session(invested, 3, NEXT_DAY, P)
    assert (s.mode, s.held, s.want, s.stop_price) == (Mode.INVESTED, "SSO", "UPRO", D("97.5"))


def test_entry_fill_sets_a_stop_one_atr_under_the_fill(invested):
    s = invested
    assert (s.mode, s.held, s.quantity, s.stop_price) == (Mode.INVESTED, "SSO", D("10"), D("97.5"))
    assert (s.want, s.entry_price) == ("SSO", D("100"))


def test_second_entry_fill_adds_to_the_holding(invested):
    s = on_entry_fill(invested, "SSO", D("2.5"), D("101"), D("2.5"), P)
    assert (s.quantity, s.entry_price, s.stop_price) == (D("12.5"), D("101"), D("98.5"))


def test_entry_fill_without_atr_is_refused_for_a_leveraged_fund():
    with pytest.raises(ValueError, match="ATR"):
        on_entry_fill(Sleeve(want="SSO", tier=2), "SSO", D("10"), D("100"), None, P)


def test_park_fill_has_no_stop():
    s = on_entry_fill(Sleeve(want="SHV", tier=0), "SHV", D("5"), D("110"), None, P)
    assert (s.mode, s.held, s.stop_price) == (Mode.PARKED, "SHV", None)


def test_stop_fill_moves_to_stopped_with_a_buyback_one_percent_lower(stopped):
    s = stopped
    assert (s.mode, s.held, s.want, s.sale_price) == (Mode.STOPPED, None, None, D("97"))
    assert (s.quantity, s.tier, s.stop_session) == (D("0"), 2, DAY)
    assert (s.entry_price, s.stop_price, s.stop_order_id) == (None, None, None)
    assert buyback_limit(s, P) == D("96.03")


def test_partial_stop_fill_stays_invested_with_the_rest(invested):
    s = on_stop_fill(invested, D("4"), D("97"), DAY)
    assert (s.mode, s.quantity, s.stop_price) == (Mode.INVESTED, D("6"), D("97.5"))


def test_stopped_same_tier_keeps_waiting_for_the_buyback(stopped):
    s = plan_session(stopped, 2, NEXT_DAY, P)
    assert (s.mode, s.want, buyback_limit(s, P)) == (Mode.STOPPED, None, D("96.03"))
    assert s.planned_session == NEXT_DAY


@pytest.mark.parametrize(("tier", "want"), [(1, "SPY"), (0, "SHV")])
def test_stopped_new_tier_becomes_fresh_and_drops_the_buyback(stopped, tier, want):
    s = plan_session(stopped, tier, NEXT_DAY, P)
    assert (s.mode, s.want, s.tier) == (Mode.FRESH, want, tier)
    assert (s.sale_price, s.stop_session, buyback_limit(s, P)) == (None, None, None)


@pytest.mark.parametrize(("tier", "want"), [(3, "UPRO"), (0, "SHV")])
def test_stop_fill_during_a_switch_is_fresh_with_no_buyback(invested, tier, want):
    s = on_stop_fill(plan_session(invested, tier, NEXT_DAY, P), D("10"), D("97"), NEXT_DAY)
    assert (s.mode, s.held, s.quantity, s.want, s.tier) == (Mode.FRESH, None, D("0"), want, tier)
    assert (s.sale_price, s.stop_session, s.stop_price) == (None, None, None)
    assert buyback_limit(s, P) is None


def test_buyback_fill_reinvests_in_the_same_fund_with_a_new_stop(stopped):
    s = on_entry_fill(stopped, "SSO", D("10"), D("96.03"), D("2"), P)
    assert (s.mode, s.stop_price, s.sale_price) == (Mode.INVESTED, D("94.03"), None)
    assert (s.want, s.stop_session) == ("SSO", None)


def test_stop_crossed_only_at_or_under_the_stop(invested, stopped):
    assert stop_crossed(invested, D("97.5")) and not stop_crossed(invested, D("97.51"))
    assert not stop_crossed(stopped, D("1"))


def test_switch_sale_to_zero_clears_the_holding_and_is_fresh(invested):
    s = on_exit_fill(invested, D("10"))
    assert (s.mode, s.held, s.quantity, s.stop_price) == (Mode.FRESH, None, D("0"), None)
    assert (s.entry_price, s.stop_order_id) == (None, None)


def test_partial_switch_sale_keeps_the_rest(invested):
    s = on_exit_fill(invested, D("4"))
    assert (s.mode, s.held, s.quantity, s.stop_price) == (Mode.INVESTED, "SSO", D("6"), D("97.5"))


def test_entry_fill_of_another_fund_while_shares_remain_is_refused(invested):
    partly_sold = on_exit_fill(invested, D("6"))
    with pytest.raises(ValueError, match="UPRO.*SSO"):
        on_entry_fill(partly_sold, "UPRO", D("1"), D("80"), D("2"), P)


R = replace(P, recovery_reentry=True)


def test_recovery_reenters_when_the_fund_closed_above_the_sale(stopped):
    s = plan_session(stopped, 2, NEXT_DAY, R, fund_close=D("97.50"))
    assert (s.mode, s.want, s.tier, s.sale_price, s.stop_session) == (Mode.FRESH, "SSO", 2, None, None)
    assert buyback_limit(s, R) is None


@pytest.mark.parametrize("close", [D("97"), D("96"), None])
def test_recovery_keeps_waiting_at_or_under_the_sale_or_without_a_close(stopped, close):
    s = plan_session(stopped, 2, NEXT_DAY, R, fund_close=close)
    assert (s.mode, buyback_limit(s, R)) == (Mode.STOPPED, D("96.03"))


def test_recovery_is_off_by_default(stopped):
    assert plan_session(stopped, 2, NEXT_DAY, P, fund_close=D("120")).mode is Mode.STOPPED


def test_recovery_ignores_the_close_when_the_tier_changed(stopped):
    s = plan_session(stopped, 3, NEXT_DAY, R, fund_close=D("50"))
    assert (s.mode, s.want, s.tier) == (Mode.FRESH, "UPRO", 3)
