"""The newest earnings release public at the review, read from the SEC."""

from __future__ import annotations

from datetime import timedelta
from typing import Any

import pytest
from tests.fakes import et

from trading_agent_framework.utils.errors import FundamentalsError, FundamentalsNotFoundError
from trading_agent_strategies.release_rank.releases import ReleaseSource

NOW = et(2026, 10, 6, 12)


def _table(*rows: tuple[str, str, str]) -> dict[str, Any]:
    """Filing columns from (accepted, accession, items) rows of 8-Ks."""
    return {
        "form": ["8-K"] * len(rows),
        "acceptanceDateTime": [row[0] for row in rows],
        "accessionNumber": [row[1] for row in rows],
        "items": [row[2] for row in rows],
        "primaryDocument": ["a.htm"] * len(rows),
    }


class FakeEdgar:
    def __init__(self, *rows: tuple[str, str, str], older: tuple[tuple[str, str, str], ...] = (), text: str | None = "The release.") -> None:
        self.recent, self.older, self.text = rows, older, text
        self.fetched: list[tuple[str, str]] = []

    def ticker_to_cik(self, symbol: str) -> str:
        if symbol == "NEW":
            raise FundamentalsNotFoundError("no such ticker")
        return f"cik-{symbol}"

    def get_submissions_payload(self, cik: str, *, as_of: Any, max_age_days: int, fresh_only: bool) -> dict[str, Any]:
        if cik == "cik-DOWN":
            raise FundamentalsError("the SEC does not answer")
        files = [{"name": "older.json", "filingTo": "2026-09-01"}] if self.older else []
        return {"filings": {"recent": _table(*self.recent), "files": files}}

    def get_submissions_page(self, name: str) -> dict[str, Any]:
        return _table(*self.older)

    def get_press_release(self, cik: str, accession_number: str) -> str | None:
        self.fetched.append((cik, accession_number))
        return self.text


def _newest(edgar: FakeEdgar, symbol: str = "AAA", company_id: str | None = None) -> Any:
    return ReleaseSource(edgar, company_id=lambda _: company_id, max_age=timedelta(days=120)).newest(symbol, NOW)


def test_the_newest_earnings_release_public_at_the_review_is_returned_with_its_text() -> None:
    edgar = FakeEdgar(
        ("2026-10-06T16:30:00.000Z", "tomorrow", "2.02,9.01"),  # 12:30 ET, after the noon review
        ("2026-10-05T20:05:00.000Z", "other", "5.02"),
        ("2026-08-01T20:05:00.000Z", "summer", "2.02,9.01"),
        ("2026-05-01T20:05:00.000Z", "spring", "2.02"),
    )

    release = _newest(edgar)

    assert (release.accession, release.filed, release.text) == ("summer", "2026-08-01", "The release.")


def test_older_filing_pages_are_read_too() -> None:
    release = _newest(FakeEdgar(older=(("2026-08-15T20:05:00.000Z", "paged", "2.02"),)))

    assert release.accession == "paged"


def test_the_company_of_the_time_wins_over_todays_ticker() -> None:
    edgar = FakeEdgar(("2026-08-01T20:05:00.000Z", "summer", "2.02"))

    _newest(edgar, company_id="cik-then")

    assert edgar.fetched == [("cik-then", "summer")]


@pytest.mark.parametrize(
    "edgar",
    [
        FakeEdgar(),
        FakeEdgar(("2026-05-01T20:05:00.000Z", "too-old", "2.02")),
        FakeEdgar(("2026-08-01T20:05:00.000Z", "no-text", "2.02"), text=None),
    ],
)
def test_a_stock_without_a_recent_readable_release_has_none(edgar: FakeEdgar) -> None:
    assert _newest(edgar) is None


def test_a_company_unknown_to_the_sec_has_no_release_but_an_outage_is_an_error() -> None:
    assert _newest(FakeEdgar(), symbol="NEW") is None
    with pytest.raises(FundamentalsError):
        _newest(FakeEdgar(), symbol="DOWN")
