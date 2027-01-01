from __future__ import annotations

import logging
from datetime import date
from decimal import Decimal
from pathlib import Path

import httpx
import pytest
from tests.fakes import FakeCorporateActionsClient
from tests.fundamentals.sec_pages import CIK as MOVED_CIK
from tests.fundamentals.sec_pages import PAGE_2, moved

from trading_agent_framework.backtesting.delistings import Ending, EndingLookup, judge_ending
from trading_agent_framework.brokers.alpaca.market_data import EndedSymbol
from trading_agent_framework.fundamentals.edgar_client import SecEdgarClient

LAST = date(2024, 9, 6)
MERGER = Ending("merger", Decimal(1))
BANKRUPTCY = Ending("bankruptcy", Decimal(0))
RENAME = Ending("rename", Decimal(1))
UNKNOWN = Ending("unknown", Decimal("0.45"))
FAILED = Ending("lookup failed", Decimal("0.45"))
CIK = "0000768835"


@pytest.mark.parametrize(
    ("ended", "bankruptcies", "buyouts", "expected"),
    [
        ([EndedSymbol("X", date(2024, 9, 9), "merger")], [], [], MERGER),
        ([], [date(2024, 9, 10)], [], BANKRUPTCY),
        ([EndedSymbol("X", date(2024, 9, 10), "worthless")], [], [], BANKRUPTCY),
        ([EndedSymbol("X", date(2024, 9, 10), "bankrupt_rename")], [], [], BANKRUPTCY),
        ([EndedSymbol("X", date(2024, 9, 9), "merger")], [date(2024, 9, 10)], [], BANKRUPTCY),
        ([], [date(2024, 8, 7)], [], BANKRUPTCY),  # 30 days before
        ([], [date(2024, 8, 6)], [], UNKNOWN),
        ([], [date(2024, 12, 5)], [], BANKRUPTCY),  # 90 days after
        ([], [date(2024, 12, 6)], [], UNKNOWN),
        ([EndedSymbol("X", date(2023, 9, 9), "merger")], [], [], UNKNOWN),  # another year's merger
        ([EndedSymbol("X", date(2024, 9, 9), "rename")], [], [], RENAME),
        ([EndedSymbol("X", date(2024, 9, 9), "rename")], [date(2024, 9, 10)], [], BANKRUPTCY),
        ([], [], [], UNKNOWN),
        ([], [], [date(2024, 9, 9)], MERGER),
        ([], [], [date(2024, 12, 6)], UNKNOWN),  # 91 days after
        ([], [date(2024, 9, 10)], [date(2024, 9, 9)], BANKRUPTCY),
        # Alpaca removes what is left of a bought-out stock as worthless, weeks after the merger.
        ([EndedSymbol("X", date(2024, 9, 9), "merger"), EndedSymbol("X", date(2024, 10, 20), "worthless")], [], [], MERGER),
        ([EndedSymbol("X", date(2024, 10, 20), "worthless")], [], [date(2024, 9, 9)], MERGER),
        ([EndedSymbol("X", date(2024, 9, 9), "merger"), EndedSymbol("X", date(2024, 9, 10), "bankrupt_rename")], [], [], BANKRUPTCY),
    ],
)
def test_judge_ending(ended: list[EndedSymbol], bankruptcies: list[date], buyouts: list[date], expected: Ending) -> None:
    assert judge_ending(LAST, ended, bankruptcies, buyouts) == expected


def _edgar(tmp_path: Path, *, filed_on: str | None = None, items: str = "1.03", tickers: dict[str, int] | None = None, status: int = 200) -> SecEdgarClient:
    """A real client over a fake SEC: one company's 8-K, and today's ticker list."""

    def handler(request: httpx.Request) -> httpx.Response:
        if "company_tickers" in request.url.path:
            return httpx.Response(status, json={str(i): {"cik_str": cik, "ticker": ticker} for i, (ticker, cik) in enumerate((tickers or {}).items())})
        filings = {"form": ["8-K"], "filingDate": [filed_on], "items": [items]} if filed_on and CIK in request.url.path else {}
        return httpx.Response(status, json={"filings": {"recent": filings, "files": []}})

    return SecEdgarClient("Test test@example.com", tmp_path / "sec", min_request_interval_seconds=0.0, transport=httpx.MockTransport(handler))


def test_a_merger_is_found_and_cached_on_disk(tmp_path: Path) -> None:
    actions = FakeCorporateActionsClient()
    actions.add_merger("ATVI", date(2024, 9, 9))

    assert EndingLookup(tmp_path, corporate_actions=actions, edgar=_edgar(tmp_path))("ATVI", LAST, CIK) == MERGER
    assert EndingLookup(tmp_path, corporate_actions=actions, edgar=_edgar(tmp_path))("ATVI", LAST, CIK) == MERGER
    assert len(actions.requests) == 1


def test_a_bankruptcy_is_found_in_the_sec_filings(tmp_path: Path) -> None:
    lookup = EndingLookup(tmp_path, corporate_actions=FakeCorporateActionsClient(), edgar=_edgar(tmp_path, filed_on="2024-09-10"))

    assert lookup("BIG", LAST, CIK) == BANKRUPTCY


def test_a_bankruptcy_that_moved_past_the_last_page_is_found(tmp_path: Path) -> None:
    sec = moved(tmp_path / "sec", items="7.01")
    sec.answers[PAGE_2]["items"][0] = "1.03"  # 2023-04-14
    sec.save(PAGE_2, sec.answers[PAGE_2], minutes_ago=60)

    assert EndingLookup(tmp_path, corporate_actions=FakeCorporateActionsClient(), edgar=sec.client)("X", date(2023, 5, 5), MOVED_CIK) == BANKRUPTCY


def test_a_buyout_alpaca_does_not_know_is_found_in_the_sec_filings(tmp_path: Path) -> None:
    lookup = EndingLookup(tmp_path, corporate_actions=FakeCorporateActionsClient(), edgar=_edgar(tmp_path, filed_on="2024-09-06", items="2.01,3.01,5.01,9.01"))

    assert lookup("JUNO", LAST, CIK) == MERGER


def test_cik_falls_back_to_the_current_ticker_list(tmp_path: Path) -> None:
    edgar = _edgar(tmp_path, filed_on="2024-09-10", tickers={"BIG": int(CIK)})

    assert EndingLookup(tmp_path, corporate_actions=FakeCorporateActionsClient(), edgar=edgar)("BIG", LAST, None) == BANKRUPTCY


def test_a_ticker_unknown_to_the_sec_uses_corporate_actions_only(tmp_path: Path, caplog: pytest.LogCaptureFixture) -> None:
    lookup = EndingLookup(tmp_path, corporate_actions=FakeCorporateActionsClient(), edgar=_edgar(tmp_path))

    assert lookup("BIG", LAST, None) == UNKNOWN
    assert not caplog.records


def test_a_failed_lookup_is_warned_and_asked_again(tmp_path: Path, caplog: pytest.LogCaptureFixture) -> None:
    actions = FakeCorporateActionsClient()
    actions.error = RuntimeError("alpaca is down")
    lookup = EndingLookup(tmp_path, corporate_actions=actions, edgar=_edgar(tmp_path))

    with caplog.at_level(logging.WARNING):
        assert lookup("BIG", LAST, CIK) == FAILED
    assert [record.levelno for record in caplog.records] == [logging.WARNING]
    assert "alpaca is down" in caplog.text

    actions.error = None
    actions.add_merger("BIG", date(2024, 9, 9))
    assert lookup("BIG", LAST, CIK) == MERGER


def test_an_unknown_ending_is_asked_again(tmp_path: Path) -> None:
    actions = FakeCorporateActionsClient()
    lookup = EndingLookup(tmp_path, corporate_actions=actions, edgar=_edgar(tmp_path))

    assert lookup("BIG", LAST, CIK) == UNKNOWN
    actions.add_merger("BIG", date(2024, 9, 9))
    assert lookup("BIG", LAST, CIK) == MERGER


def test_a_merger_where_the_stock_was_the_buyer_is_ignored(tmp_path: Path) -> None:
    actions = FakeCorporateActionsClient()
    actions.add_merger("TARGET", date(2024, 9, 9), acquirer_symbol="BIG")

    assert EndingLookup(tmp_path, corporate_actions=actions, edgar=_edgar(tmp_path))("BIG", LAST, CIK) == UNKNOWN
    assert len(actions.requests) == 1


def test_an_sec_outage_is_a_failed_lookup(tmp_path: Path) -> None:
    lookup = EndingLookup(tmp_path, corporate_actions=FakeCorporateActionsClient(), edgar=_edgar(tmp_path, status=500))

    assert lookup("BIG", LAST, CIK) == FAILED


def test_missing_credentials_is_a_failed_lookup(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    for name in ("ALPACA_DATA_API_KEY", "ALPACA_DATA_API_SECRET", "SEC_EDGAR_USER_AGENT"):
        monkeypatch.delenv(name, raising=False)

    assert EndingLookup(tmp_path)("BIG", LAST, CIK) == FAILED
