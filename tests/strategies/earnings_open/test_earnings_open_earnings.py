"""Who reported since the last close, on a real SEC client fed by a fake transport."""

from __future__ import annotations

import json
import os
import threading
from datetime import date, datetime
from pathlib import Path
from zoneinfo import ZoneInfo

import httpx
import pytest
from tests.fakes import et

from trading_agent_framework.fundamentals.edgar_client import SecEdgarClient
from trading_agent_strategies.earnings_open.earnings import reported

AAPL, MSFT, GOOG = "0000320193", "0000789019", "0001652044"
FRIDAY, MONDAY = date(2026, 6, 5), date(2026, 6, 8)
NOON = et(2026, 6, 8, 12)  # Monday, after the window has closed


def _filings(*accepted: datetime, items: str = "2.02,9.01") -> dict[str, list[str]]:
    """The columnar table of 8-Ks the SEC serves, accepted at the given New York times."""
    return {
        "form": ["8-K"] * len(accepted),
        "items": [items] * len(accepted),
        "acceptanceDateTime": [at.astimezone(ZoneInfo("UTC")).strftime("%Y-%m-%dT%H:%M:%S.000Z") for at in accepted],
        "accessionNumber": [f"0000000000-26-{index:06d}" for index in range(len(accepted))],
        "filingDate": [at.date().isoformat() for at in accepted],
    }


def _recent(*accepted: datetime, items: str = "2.02,9.01") -> dict[str, object]:
    return {"filings": {"recent": _filings(*accepted, items=items)}}


class _Sec:
    """A SEC that answers by file name: a payload, or an HTTP status."""

    def __init__(self, tmp_path: Path, answers: dict[str, object]) -> None:
        self.answers = answers
        self.asked: list[str] = []
        self._lock = threading.Lock()
        self.client = SecEdgarClient("tests", tmp_path, min_request_interval_seconds=0, transport=httpx.MockTransport(self._answer))

    def _answer(self, request: httpx.Request) -> httpx.Response:
        name = request.url.path.rsplit("/", 1)[-1]
        with self._lock:
            self.asked.append(name)
        answer = self.answers[name]
        return httpx.Response(answer) if isinstance(answer, int) else httpx.Response(200, json=answer)


def _file(cik: str) -> str:
    return f"CIK{cik}.json"


@pytest.mark.parametrize(
    ("accepted", "expected"),
    [
        (et(2026, 6, 5, 15, 59, 59), set()),
        (et(2026, 6, 5, 16, 0, 0), {"AAPL"}),
        (et(2026, 6, 6, 10), {"AAPL"}),  # a Saturday
        (et(2026, 6, 8, 9, 29, 59), {"AAPL"}),
        (et(2026, 6, 8, 9, 30, 0), set()),
    ],
)
def test_the_window_runs_from_the_last_close_to_the_open(tmp_path: Path, accepted: datetime, expected: set[str]) -> None:
    sec = _Sec(tmp_path, {_file(AAPL): _recent(accepted)})

    assert reported(sec.client, {"AAPL": AAPL}, previous_day=FRIDAY, now=NOON) == (expected, {})


def test_a_filing_accepted_after_now_is_not_seen(tmp_path: Path) -> None:
    sec = _Sec(tmp_path, {_file(AAPL): _recent(et(2026, 6, 8, 9, 20))})

    assert reported(sec.client, {"AAPL": AAPL}, previous_day=FRIDAY, now=et(2026, 6, 8, 9, 19, 59)) == (set(), {})


def test_a_filing_accepted_exactly_now_counts(tmp_path: Path) -> None:
    sec = _Sec(tmp_path, {_file(AAPL): _recent(et(2026, 6, 8, 9, 20))})

    assert reported(sec.client, {"AAPL": AAPL}, previous_day=FRIDAY, now=et(2026, 6, 8, 9, 20)) == ({"AAPL"}, {})


@pytest.mark.parametrize(("accepted", "expected"), [(et(2026, 12, 31, 15, 59, 59), set()), (et(2026, 12, 31, 16), {"AAPL"})])
def test_the_window_holds_in_winter_across_the_year_end(tmp_path: Path, accepted: datetime, expected: set[str]) -> None:
    sec = _Sec(tmp_path, {_file(AAPL): _recent(accepted)})

    assert reported(sec.client, {"AAPL": AAPL}, previous_day=date(2026, 12, 31), now=et(2027, 1, 4, 9, 35)) == (expected, {})


def test_today_is_the_new_york_day_of_now(tmp_path: Path) -> None:
    sec = _Sec(tmp_path, {_file(AAPL): _recent(et(2026, 6, 8, 12))})  # after today's open, before a "9 June" open
    utc_now = et(2026, 6, 8, 21).astimezone(ZoneInfo("UTC"))  # already the 9th in UTC

    assert reported(sec.client, {"AAPL": AAPL}, previous_day=FRIDAY, now=utc_now) == (set(), {})


def test_a_friday_evening_release_counts_on_a_tuesday_after_a_holiday(tmp_path: Path) -> None:
    sec = _Sec(tmp_path, {_file(AAPL): _recent(et(2026, 5, 22, 17))})

    assert reported(sec.client, {"AAPL": AAPL}, previous_day=date(2026, 5, 22), now=et(2026, 5, 26, 9, 35)) == ({"AAPL"}, {})


def test_a_release_moved_to_an_older_page_is_found(tmp_path: Path) -> None:
    page = "CIK0000320193-submissions-001.json"
    recent = {"filings": {"recent": _filings(), "files": [{"name": page, "filingTo": FRIDAY.isoformat()}]}}
    sec = _Sec(tmp_path, {_file(AAPL): recent, page: _filings(et(2026, 6, 5, 16, 30))})

    assert reported(sec.client, {"AAPL": AAPL}, previous_day=FRIDAY, now=NOON) == ({"AAPL"}, {})


def test_an_8k_without_results_does_not_count(tmp_path: Path) -> None:
    sec = _Sec(tmp_path, {_file(AAPL): _recent(et(2026, 6, 8, 8), items="7.01,9.01")})

    assert reported(sec.client, {"AAPL": AAPL}, previous_day=FRIDAY, now=NOON) == (set(), {})


def test_an_old_copy_that_cannot_be_refreshed_is_an_error(tmp_path: Path) -> None:
    path = tmp_path / "submissions" / _file(AAPL)
    path.parent.mkdir(parents=True)
    path.write_text(json.dumps(_recent(et(2026, 6, 8, 8))), encoding="utf-8")
    yesterday = et(2026, 6, 7).timestamp()
    os.utime(path, (yesterday, yesterday))
    sec = _Sec(tmp_path, {_file(AAPL): 503})

    found, errors = reported(sec.client, {"AAPL": AAPL}, previous_day=FRIDAY, now=NOON)

    assert found == set()
    assert list(errors) == ["AAPL"]
    assert "503" in errors["AAPL"]


def test_a_company_unknown_to_the_sec_is_neither(tmp_path: Path) -> None:
    sec = _Sec(tmp_path, {_file(AAPL): 404})

    assert reported(sec.client, {"AAPL": AAPL}, previous_day=FRIDAY, now=NOON) == (set(), {})


def test_one_failure_leaves_the_other_answers(tmp_path: Path) -> None:
    sec = _Sec(tmp_path, {_file(AAPL): 500, _file(MSFT): _recent(et(2026, 6, 8, 8))})

    found, errors = reported(sec.client, {"AAPL": AAPL, "MSFT": MSFT}, previous_day=FRIDAY, now=NOON)

    assert found == {"MSFT"}
    assert list(errors) == ["AAPL"]


@pytest.mark.parametrize(("answer", "found", "failed"), [(_recent(et(2026, 6, 8, 8)), {"GOOG", "GOOGL"}, set()), (500, set(), {"GOOG", "GOOGL"})])
def test_share_classes_read_their_company_once(tmp_path: Path, answer: object, found: set[str], failed: set[str]) -> None:
    sec = _Sec(tmp_path, {_file(GOOG): answer})

    symbols, errors = reported(sec.client, {"GOOG": GOOG, "GOOGL": GOOG}, previous_day=FRIDAY, now=NOON)

    assert (symbols, set(errors)) == (found, failed)
    assert sec.asked == [_file(GOOG)]


def test_no_company_asks_nothing(tmp_path: Path) -> None:
    sec = _Sec(tmp_path, {})

    assert reported(sec.client, {}, previous_day=MONDAY, now=NOON) == (set(), {})
    assert sec.asked == []
