"""T+1 settlement of a cash account's sale proceeds."""

from __future__ import annotations

from datetime import date

import pytest

from trading_agent_strategies.common.settlement import settled


@pytest.mark.parametrize(
    ("sale", "session", "expected"),
    [
        (date(2026, 11, 30), date(2026, 11, 30), False),  # same day
        (date(2026, 11, 30), date(2026, 12, 1), True),
        (date(2026, 12, 4), date(2026, 12, 7), True),  # Friday sale, Monday
        (date(2026, 10, 9), date(2026, 10, 12), False),  # Columbus Day trades but does not settle
        (date(2026, 10, 9), date(2026, 10, 13), True),
        (date(2026, 11, 10), date(2026, 11, 11), False),  # Veterans Day
        (date(2026, 11, 10), date(2026, 11, 12), True),
    ],
)
def test_settled(sale: date, session: date, expected: bool) -> None:
    assert settled(sale, session) is expected
