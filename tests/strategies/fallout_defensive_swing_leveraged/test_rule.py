"""One sleeve's transitions (`rule.py`)."""

from dataclasses import replace
from datetime import date, timedelta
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

P = SleeveParams(funds={1: "SPY", 2: "SSO"}, stop_atr=D("1.0"), buyback_dip=D("0.01"))
DAY = date(2026, 3, 2)
NEXT_DAY = date(2026, 3, 3)


@pytest.fixture
def invested() -> Sleeve:
    return on_entry_fill(Sleeve(want="SSO", tier=2), "SSO", D("10"), D("100"), D("2.5"), P)


@pytest.fixture
def stopped(invested: Sleeve) -> Sleeve:
    return on_stop_fill(invested, D("10"), D("97"), DAY)


def test_fresh_sleeve_wants_the_tier_fund():
    s = plan_session(Sleeve(), 2, DAY, P)
    assert (s.mode, s.want, s.tier, s.planned_session) == (Mode.FRESH, "SSO", 2, DAY)


def test_tier_change_keeps_an_invested_sleeve_until_the_switch(invested):
    s = plan_session(invested, 1, NEXT_DAY, P)
    assert (s.mode, s.held, s.want, s.stop_price) == (Mode.INVESTED, "SSO", "SPY", D("97.5"))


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


def test_stopped_new_tier_becomes_fresh_and_drops_the_buyback(stopped):
    s = plan_session(stopped, 1, NEXT_DAY, P)
    assert (s.mode, s.want, s.tier) == (Mode.FRESH, "SPY", 1)
    assert (s.sale_price, s.stop_session, buyback_limit(s, P)) == (None, None, None)


def test_stop_fill_during_a_switch_is_fresh_with_no_buyback(invested):
    s = on_stop_fill(plan_session(invested, 1, NEXT_DAY, P), D("10"), D("97"), NEXT_DAY)
    assert (s.mode, s.held, s.quantity, s.want, s.tier) == (Mode.FRESH, None, D("0"), "SPY", 1)
    assert (s.sale_price, s.stop_session, s.stop_price) == (None, None, None)
    assert buyback_limit(s, P) is None


P_WINDOW = replace(P, buyback_days=7)


def test_buyback_waits_forever_by_default(stopped):
    s = plan_session(stopped, 2, DAY + timedelta(days=400), P)
    assert s.mode is Mode.STOPPED


def test_buyback_keeps_waiting_inside_its_window(stopped):
    s = plan_session(stopped, 2, DAY + timedelta(days=6), P_WINDOW)
    assert (s.mode, buyback_limit(s, P_WINDOW)) == (Mode.STOPPED, D("96.03"))


def test_buyback_expires_into_a_fresh_entry_of_the_tier_fund(stopped):
    s = plan_session(stopped, 2, DAY + timedelta(days=7), P_WINDOW)
    assert (s.mode, s.want, s.tier, s.sale_price, s.stop_session) == (Mode.FRESH, "SSO", 2, None, None)
    assert buyback_limit(s, P_WINDOW) is None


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
    with pytest.raises(ValueError, match="SPY.*SSO"):
        on_entry_fill(partly_sold, "SPY", D("1"), D("80"), D("2"), P)


P_WIDE = replace(P, stop_atr_below_ema=D(3))
P_NONE = replace(P, stop_atr_below_ema=D(0))


def test_1x_bought_under_the_ema_gets_the_wide_stop():
    s = on_entry_fill(plan_session(Sleeve(), 1, DAY, P_WIDE, below_ema=True), "SPY", D(10), D(100), D(2), P_WIDE)
    assert (s.mode, s.stop_price) == (Mode.INVESTED, D(94))


def test_1x_bought_under_the_ema_with_zero_has_no_stop():
    s = on_entry_fill(plan_session(Sleeve(), 1, DAY, P_NONE, below_ema=True), "SPY", D(10), D(100), D(2), P_NONE)
    assert (s.mode, s.stop_price) == (Mode.INVESTED, None)
    assert not stop_crossed(s, D(1))


@pytest.mark.parametrize(("tier", "fund", "below"), [(1, "SPY", False), (2, "SSO", True)])
def test_other_buys_keep_stop_atr(tier, fund, below):
    s = on_entry_fill(plan_session(Sleeve(), tier, DAY, P_NONE, below_ema=below), fund, D(10), D(100), D(2), P_NONE)
    assert s.stop_price == D(98)


def test_stopped_sleeve_takes_today_s_ema_side(stopped):
    assert plan_session(stopped, 2, NEXT_DAY, P, below_ema=True).below_ema is True
