from __future__ import annotations

from trading_agent_strategies.ray_dalio.trends import NO_HISTORY, trend_label

RISING = [float(i) for i in range(1, 251)]


def test_a_rising_etf_is_above_its_average_and_up():
    assert trend_label(RISING) == "above its 200-day average, up over 3 months"


def test_a_falling_etf_is_below_its_average_and_down():
    assert trend_label(RISING[::-1]) == "below its 200-day average, down over 3 months"


def test_the_two_halves_of_the_label_are_independent():
    assert trend_label([*RISING[:-1], 180.0]) == "above its 200-day average, down over 3 months"  # average about 150, 187 three months ago


def test_fewer_than_200_closes_have_no_label():
    assert trend_label([]) == trend_label(RISING[:199]) == NO_HISTORY == "no price history"
    assert trend_label(RISING[:200]) != NO_HISTORY
