"""The ticker a stock traded under on a past day."""

from __future__ import annotations

from datetime import date

import pytest
from tests.fakes import FakeCorporateActionsClient

from trading_agent_strategies.common.all_stocks.renames import read_renames, ticker_on

RENAMES = {
    "VIAC": [("CBS", date(2019, 12, 5))],
    "PARA": [("BNZI", date(2026, 8, 7)), ("VIAC", date(2022, 2, 17))],
    "IR": [("GDI", date(2020, 3, 2))],
    "TT": [("IR", date(2020, 3, 2))],
}
END = date(2026, 12, 21)


@pytest.mark.parametrize(
    ("ticker", "day", "last", "expected"),
    [
        ("PARA", date(2019, 1, 2), date(2025, 8, 6), "CBS"),
        ("PARA", date(2020, 1, 2), date(2025, 8, 6), "VIAC"),
        ("PARA", date(2022, 2, 17), date(2025, 8, 6), "PARA"),  # the day of the change
        ("PARA", date(2026, 8, 6), END, "BNZI"),  # the ticker's next owner
        ("IR", date(2020, 1, 2), END, "GDI"),
        ("TT", date(2020, 1, 2), END, "IR"),
        ("AAPL", date(2020, 1, 2), END, "AAPL"),
    ],
)
def test_the_ticker_of_a_past_day(ticker: str, day: date, last: date, expected: str) -> None:
    assert ticker_on(ticker, day, last, RENAMES) == expected


def test_only_changes_from_one_stock_ticker_to_another_are_read() -> None:
    client = FakeCorporateActionsClient()
    client.add_rename("SQ", "XYZ", date(2025, 1, 21))
    client.add_rename("VIAC", "PARA", date(2022, 2, 17))
    client.add_rename("BNZI", "PARA", date(2026, 8, 7))
    client.add_rename("PRG.WI", "PRG", date(2020, 12, 1))  # traded "when issued"
    client.add_rename("TEVA", "TEVA", date(2026, 3, 2))  # a new security number

    assert read_renames(date(2019, 1, 1), date(2026, 12, 21), client=client) == {"XYZ": [("SQ", date(2025, 1, 21))], "PARA": RENAMES["PARA"]}
