from __future__ import annotations

import io
import json
import logging
import os
import threading
import time
import zipfile
from datetime import UTC, date, datetime, timedelta
from pathlib import Path
from typing import Any

import httpx
import pytest
from tests.fundamentals.sec_pages import CIK, LIST, MONTH, PAGE_1, PAGE_2, SecPages, listing, moved, table

from trading_agent_framework.fundamentals.edgar_client import SecEdgarClient, default_client, read_earnings_events, read_filings, submission_pages
from trading_agent_framework.utils.errors import ConfigurationError, FundamentalsError, FundamentalsNotFoundError

_TICKERS = {"0": {"cik_str": 320193, "ticker": "AAPL"}}


def _client(tmp_path: Path, handler) -> SecEdgarClient:
    transport = httpx.MockTransport(handler)
    return SecEdgarClient("TestApp test@example.com", tmp_path, min_request_interval_seconds=0.0, transport=transport)


def test_blank_user_agent_raises_configuration_error(tmp_path: Path) -> None:
    with pytest.raises(ConfigurationError, match="SEC_EDGAR_USER_AGENT"):
        SecEdgarClient("  ", tmp_path)


def test_get_json_fetches_and_caches(tmp_path: Path) -> None:
    calls = []

    def handler(request: httpx.Request) -> httpx.Response:
        calls.append(request)
        assert request.headers["User-Agent"] == "TestApp test@example.com"
        return httpx.Response(200, json={"ok": True})

    client = _client(tmp_path, handler)

    first = client.get_json("https://data.sec.gov/x.json", ("x.json",))
    second = client.get_json("https://data.sec.gov/x.json", ("x.json",))

    assert first == second == {"ok": True}
    assert len(calls) == 1  # second call was a cache hit
    assert (tmp_path / "x.json").exists()


def test_get_json_wraps_http_errors_as_fundamentals_error(tmp_path: Path) -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(404)

    client = _client(tmp_path, handler)

    with pytest.raises(FundamentalsError):
        client.get_json("https://data.sec.gov/missing.json", ("missing.json",))


def test_get_text_fetches_and_caches(tmp_path: Path) -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, text="<html>filing</html>")

    client = _client(tmp_path, handler)

    text = client.get_text("https://www.sec.gov/f.htm", ("filings", "f.htm"))

    assert text == "<html>filing</html>"
    assert (tmp_path / "filings" / "f.htm").exists()


def test_ticker_to_cik_uses_sec_parse_company_tickers(tmp_path: Path) -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, json=_TICKERS)

    client = _client(tmp_path, handler)

    assert client.ticker_to_cik("AAPL") == "0000320193"


def test_ticker_to_cik_unknown_symbol_raises_fundamentals_error(tmp_path: Path) -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, json=_TICKERS)

    client = _client(tmp_path, handler)

    with pytest.raises(FundamentalsError, match="ZZZZ"):
        client.ticker_to_cik("ZZZZ")


def test_get_company_facts_payload_hits_the_xbrl_endpoint(tmp_path: Path) -> None:
    seen_urls = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen_urls.append(str(request.url))
        return httpx.Response(200, json={"facts": {}})

    client = _client(tmp_path, handler)

    client.get_company_facts_payload("0000320193")

    assert seen_urls == ["https://data.sec.gov/api/xbrl/companyfacts/CIK0000320193.json"]


def test_get_json_wraps_a_non_json_2xx_body_as_fundamentals_error(tmp_path: Path) -> None:
    """SEC's fair-access throttling sometimes serves an HTML block page with a 2xx status
    instead of JSON; `response.json()` then raises a raw `json.JSONDecodeError` (a
    `ValueError` subclass) that must not escape as a raw exception.
    """

    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, text="<html>Request Rate Threshold Exceeded</html>")

    client = _client(tmp_path, handler)

    with pytest.raises(FundamentalsError):
        client.get_json("https://data.sec.gov/x.json", ("x.json",))


def test_get_json_treats_a_corrupt_cache_file_as_a_miss_and_self_heals(tmp_path: Path) -> None:
    """A cache file truncated by an interrupted write must not permanently wedge the
    client -- it should be treated as a cache miss, re-fetched, and rewritten as valid.
    """
    calls = []

    def handler(request: httpx.Request) -> httpx.Response:
        calls.append(request)
        return httpx.Response(200, json={"ok": True})

    cache_path = tmp_path / "x.json"
    cache_path.write_text("{not valid json", encoding="utf-8")

    client = _client(tmp_path, handler)
    result = client.get_json("https://data.sec.gov/x.json", ("x.json",))

    assert result == {"ok": True}
    assert len(calls) == 1
    assert json.loads(cache_path.read_text(encoding="utf-8")) == {"ok": True}


def test_close_closes_the_underlying_httpx_client(tmp_path: Path) -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, json={"ok": True})

    client = _client(tmp_path, handler)

    client.close()

    assert client._client.is_closed


def test_context_manager_closes_the_underlying_httpx_client(tmp_path: Path) -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, json={"ok": True})

    with _client(tmp_path, handler) as client:
        assert not client._client.is_closed

    assert client._client.is_closed


def test_get_submissions_payload_hits_the_submissions_endpoint(tmp_path: Path) -> None:
    seen_urls = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen_urls.append(str(request.url))
        return httpx.Response(200, json={"filings": {}})

    client = _client(tmp_path, handler)

    client.get_submissions_payload("0000320193")

    assert seen_urls == ["https://data.sec.gov/submissions/CIK0000320193.json"]


def test_fetch_json_makes_a_request_every_time_and_writes_nothing(tmp_path: Path) -> None:
    calls = []

    def handler(request: httpx.Request) -> httpx.Response:
        calls.append(request)
        return httpx.Response(200, json={"ok": True})

    client = _client(tmp_path, handler)

    assert client.fetch_json("https://data.sec.gov/x.json") == {"ok": True}
    assert client.fetch_json("https://data.sec.gov/x.json") == {"ok": True}
    assert len(calls) == 2
    assert list(tmp_path.iterdir()) == []


def test_fetch_json_raises_not_found_on_a_404(tmp_path: Path) -> None:
    client = _client(tmp_path, lambda request: httpx.Response(404))

    with pytest.raises(FundamentalsNotFoundError):
        client.fetch_json("https://data.sec.gov/missing.json")


def test_fetch_json_raises_a_plain_fundamentals_error_on_a_server_error(tmp_path: Path) -> None:
    client = _client(tmp_path, lambda request: httpx.Response(500))

    with pytest.raises(FundamentalsError) as raised:
        client.fetch_json("https://data.sec.gov/x.json")
    assert not isinstance(raised.value, FundamentalsNotFoundError)


def test_fetch_json_raises_a_plain_fundamentals_error_on_a_throttle_page(tmp_path: Path) -> None:
    client = _client(tmp_path, lambda request: httpx.Response(200, text="<html>Request Rate Threshold Exceeded</html>"))

    with pytest.raises(FundamentalsError) as raised:
        client.fetch_json("https://data.sec.gov/x.json")
    assert not isinstance(raised.value, FundamentalsNotFoundError)


def test_get_json_also_raises_not_found_on_a_404(tmp_path: Path) -> None:
    client = _client(tmp_path, lambda request: httpx.Response(404))

    with pytest.raises(FundamentalsNotFoundError):
        client.get_json("https://data.sec.gov/missing.json", ("missing.json",))


def test_ticker_to_cik_raises_not_found_for_an_unknown_symbol(tmp_path: Path) -> None:
    client = _client(tmp_path, lambda request: httpx.Response(200, json=_TICKERS))

    with pytest.raises(FundamentalsNotFoundError, match="ZZZZ"):
        client.ticker_to_cik("ZZZZ")


def test_fetch_payload_methods_hit_the_sec_endpoints_without_caching(tmp_path: Path) -> None:
    seen_urls = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen_urls.append(str(request.url))
        return httpx.Response(200, json={})

    client = _client(tmp_path, handler)

    client.fetch_company_facts_payload("0000320193")
    client.fetch_submissions_payload("0000320193")

    assert seen_urls == [
        "https://data.sec.gov/api/xbrl/companyfacts/CIK0000320193.json",
        "https://data.sec.gov/submissions/CIK0000320193.json",
    ]
    assert list(tmp_path.iterdir()) == []


# --- freshness of the cached payloads (as_of / max_age_days) ---------------------------------------

_FACTS_FILE = ("companyfacts", "CIK0000320193.json")


def _age_file(path: Path, *, days: float) -> None:
    """Make `path` look like it was written `days` ago (its modification time is what the client reads)."""
    then = (datetime.now(UTC) - timedelta(days=days)).timestamp()
    os.utime(path, (then, then))


def _seed_facts(tmp_path: Path, payload: dict[str, object], *, age_days: float) -> Path:
    path = tmp_path.joinpath(*_FACTS_FILE)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload), encoding="utf-8")
    _age_file(path, days=age_days)
    return path


def test_a_fresh_cached_payload_is_served_without_a_request(tmp_path: Path) -> None:
    calls = []
    _seed_facts(tmp_path, {"v": "cached"}, age_days=5)
    client = _client(tmp_path, lambda request: calls.append(request) or httpx.Response(200, json={"v": "new"}))

    payload = client.get_company_facts_payload("0000320193", as_of=datetime.now(UTC), max_age_days=30)

    assert payload == {"v": "cached"}
    assert calls == []


def test_a_stale_cached_payload_is_refetched_and_rewritten(tmp_path: Path) -> None:
    calls = []
    path = _seed_facts(tmp_path, {"v": "cached"}, age_days=40)
    client = _client(tmp_path, lambda request: calls.append(request) or httpx.Response(200, json={"v": "new"}))

    payload = client.get_company_facts_payload("0000320193", as_of=datetime.now(UTC), max_age_days=30)

    assert payload == {"v": "new"}
    assert len(calls) == 1
    assert json.loads(path.read_text(encoding="utf-8")) == {"v": "new"}


def test_a_file_written_today_is_fresh_for_every_past_as_of(tmp_path: Path) -> None:
    # A backtest asks with a simulated, past `as_of`: the file's own date is today, so it never refetches.
    calls = []
    _seed_facts(tmp_path, {"v": "cached"}, age_days=0)
    client = _client(tmp_path, lambda request: calls.append(request) or httpx.Response(200, json={"v": "new"}))

    payload = client.get_company_facts_payload("0000320193", as_of=datetime(2024, 1, 2, tzinfo=UTC), max_age_days=30)

    assert payload == {"v": "cached"}
    assert calls == []


def test_a_stale_payload_survives_a_failed_refresh_with_a_warning(tmp_path: Path, caplog: pytest.LogCaptureFixture) -> None:
    _seed_facts(tmp_path, {"v": "cached"}, age_days=40)
    client = _client(tmp_path, lambda request: httpx.Response(500))

    with caplog.at_level(logging.WARNING):
        payload = client.get_company_facts_payload("0000320193", as_of=datetime.now(UTC), max_age_days=30)

    assert payload == {"v": "cached"}
    assert "could not be refreshed" in caplog.text


def test_without_as_of_and_max_age_an_old_cached_payload_is_still_served(tmp_path: Path) -> None:
    calls = []
    _seed_facts(tmp_path, {"v": "cached"}, age_days=400)
    client = _client(tmp_path, lambda request: calls.append(request) or httpx.Response(200, json={"v": "new"}))

    assert client.get_company_facts_payload("0000320193") == {"v": "cached"}
    assert calls == []


def test_a_naive_as_of_is_refused_when_a_cached_file_exists(tmp_path: Path) -> None:
    _seed_facts(tmp_path, {"v": "cached"}, age_days=1)
    client = _client(tmp_path, lambda request: httpx.Response(200, json={"v": "new"}))

    with pytest.raises(ValueError, match="timezone-aware"):
        client.get_company_facts_payload("0000320193", as_of=datetime(2026, 9, 14), max_age_days=30)


def test_a_corrupt_cached_file_is_refetched_even_with_freshness_arguments(tmp_path: Path) -> None:
    calls = []
    path = _seed_facts(tmp_path, {}, age_days=1)
    path.write_text("{not json", encoding="utf-8")
    client = _client(tmp_path, lambda request: calls.append(request) or httpx.Response(200, json={"v": "new"}))

    payload = client.get_company_facts_payload("0000320193", as_of=datetime.now(UTC), max_age_days=30)

    assert payload == {"v": "new"}
    assert len(calls) == 1


def test_the_submissions_payload_takes_the_same_freshness_arguments(tmp_path: Path) -> None:
    calls = []
    path = tmp_path / "submissions" / "CIK0000320193.json"
    path.parent.mkdir(parents=True)
    path.write_text(json.dumps({"filings": "old"}), encoding="utf-8")
    _age_file(path, days=40)
    client = _client(tmp_path, lambda request: calls.append(request) or httpx.Response(200, json={"filings": "new"}))

    payload = client.get_submissions_payload("0000320193", as_of=datetime.now(UTC), max_age_days=30)

    assert payload == {"filings": "new"}
    assert len(calls) == 1


def test_by_default_a_cached_payload_older_than_one_day_is_refetched(tmp_path: Path) -> None:
    calls = []
    path = _seed_facts(tmp_path, {"v": "cached"}, age_days=2)
    client = _client(tmp_path, lambda request: calls.append(request) or httpx.Response(200, json={"v": "new"}))

    payload = client.get_company_facts_payload("0000320193", as_of=datetime.now(UTC))

    assert payload == {"v": "new"}
    assert len(calls) == 1
    assert json.loads(path.read_text(encoding="utf-8")) == {"v": "new"}


def test_by_default_a_cached_payload_younger_than_one_day_is_served(tmp_path: Path) -> None:
    calls = []
    _seed_facts(tmp_path, {"v": "cached"}, age_days=0.5)
    client = _client(tmp_path, lambda request: calls.append(request) or httpx.Response(200, json={"v": "new"}))

    payload = client.get_company_facts_payload("0000320193", as_of=datetime.now(UTC))

    assert payload == {"v": "cached"}
    assert calls == []


def test_by_default_a_past_as_of_never_refetches(tmp_path: Path) -> None:
    calls = []
    _seed_facts(tmp_path, {"v": "cached"}, age_days=0)
    client = _client(tmp_path, lambda request: calls.append(request) or httpx.Response(200, json={"v": "new"}))

    payload = client.get_company_facts_payload("0000320193", as_of=datetime(2025, 1, 2, tzinfo=UTC))

    assert payload == {"v": "cached"}
    assert calls == []


def test_an_explicit_zero_max_age_still_refetches(tmp_path: Path) -> None:
    calls = []
    _seed_facts(tmp_path, {"v": "cached"}, age_days=1 / 1440)
    client = _client(tmp_path, lambda request: calls.append(request) or httpx.Response(200, json={"v": "new"}))

    payload = client.get_company_facts_payload("0000320193", as_of=datetime.now(UTC), max_age_days=0)

    assert payload == {"v": "new"}
    assert len(calls) == 1


def test_the_submissions_payload_is_refetched_after_one_day_by_default(tmp_path: Path) -> None:
    calls = []
    path = tmp_path / "submissions" / "CIK0000320193.json"
    path.parent.mkdir(parents=True)
    path.write_text(json.dumps({"filings": "old"}), encoding="utf-8")
    _age_file(path, days=2)
    client = _client(tmp_path, lambda request: calls.append(request) or httpx.Response(200, json={"filings": "new"}))

    payload = client.get_submissions_payload("0000320193", as_of=datetime.now(UTC))

    assert payload == {"filings": "new"}
    assert len(calls) == 1


def test_default_client_requires_the_user_agent(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    monkeypatch.setenv("SEC_EDGAR_USER_AGENT", "  ")

    with pytest.raises(ConfigurationError, match="SEC_EDGAR_USER_AGENT"):
        default_client(tmp_path)


def test_default_client_caches_under_the_project_root(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    monkeypatch.setenv("SEC_EDGAR_USER_AGENT", "TestApp test@example.com")

    with default_client(tmp_path) as client:
        assert client.cache_dir == tmp_path / "cache" / "sec"
        assert client.user_agent == "TestApp test@example.com"


def test_a_filing_that_moved_past_the_last_page_of_an_old_list_is_found(tmp_path: Path) -> None:
    sec = moved(tmp_path)

    assert "2023-04-14" in sec.days()
    assert sec.read(LIST) == sec.answers[LIST]


def test_a_list_and_pages_that_agree_cost_no_request(tmp_path: Path) -> None:
    sec = SecPages(tmp_path, {})
    sec.save(LIST, listing(table("2023-06-01"), (1, 2, "2023-05-10")), minutes_ago=MONTH)
    sec.save(PAGE_1, table("2023-05-10", "2023-04-14"), minutes_ago=60)

    assert sec.days() == ["2023-06-01", "2023-05-10", "2023-04-14"]
    assert sec.asked == []


def test_a_page_older_than_its_list_is_fetched_again_once(tmp_path: Path) -> None:
    """The SEC moved 2023-05-10 from the recent list to the page: it is on neither saved file."""
    sec = SecPages(tmp_path, {LIST: listing(table("2023-06-01"), (1, 2, "2023-05-10")), PAGE_1: table("2023-05-10", "2023-04-14")})
    sec.save(LIST, sec.answers[LIST], minutes_ago=60)
    sec.save(PAGE_1, sec.answers[PAGE_1], minutes_ago=MONTH)
    sec.days()
    assert sec.asked == []  # an old copy with the right number of filings is kept

    sec.save(PAGE_1, table("2023-04-14"), minutes_ago=MONTH)
    assert "2023-05-10" in sec.days()
    assert sec.asked.count(PAGE_1) == 1

    sec.days()
    assert sec.asked.count(PAGE_1) == 1


def test_a_wrong_count_of_the_sec_costs_one_refresh(tmp_path: Path) -> None:
    sec = SecPages(tmp_path, {LIST: listing(table("2023-06-01"), (1, 3, "2023-05-10")), PAGE_1: table("2023-05-10", "2023-04-14")})
    sec.save(LIST, sec.answers[LIST], minutes_ago=120)
    sec.save(PAGE_1, sec.answers[PAGE_1], minutes_ago=60)

    for _ in range(2):
        assert sec.days()[-2:] == ["2023-05-10", "2023-04-14"]
        assert sec.asked == [LIST, PAGE_1]


@pytest.mark.parametrize("failing", [LIST, PAGE_2])
def test_a_refresh_that_fails_halfway_keeps_the_saved_files(tmp_path: Path, caplog: pytest.LogCaptureFixture, failing: str) -> None:
    sec = moved(tmp_path)
    sec.answers[failing] = 503
    before = {path.name: (path.read_bytes(), path.stat().st_mtime) for path in sec.saved.iterdir()}

    with caplog.at_level(logging.WARNING):
        days = sec.days("2023-03-01")  # both pages

    assert sec.asked[-1] == failing
    assert {path.name: (path.read_bytes(), path.stat().st_mtime) for path in sec.saved.iterdir()} == before
    assert days == ["2023-06-01", "2023-05-20", "2023-06-01", "2023-05-20", "2023-05-10", "2023-04-14", "2023-04-01"]
    assert len([record for record in caplog.records if CIK in record.getMessage()]) == 1


def test_a_failed_refresh_is_not_tried_again_at_the_next_page(tmp_path: Path, caplog: pytest.LogCaptureFixture) -> None:
    sec = moved(tmp_path)
    sec.save(PAGE_2, table("2023-04-01"), minutes_ago=60)  # both pages disagree with the list
    sec.answers[PAGE_2] = 503

    with caplog.at_level(logging.WARNING):
        days = sec.days("2023-03-01")

    assert sec.asked == [LIST, PAGE_1, PAGE_2]
    assert days[-2:] == ["2023-05-10", "2023-04-01"]
    assert len([record for record in caplog.records if CIK in record.getMessage()]) == 1


def test_a_page_the_new_list_adds_is_refreshed_too(tmp_path: Path) -> None:
    sec = moved(tmp_path)
    sec.save(PAGE_2, table("2023-04-01"), minutes_ago=2 * MONTH)

    assert "2023-04-14" in sec.days()
    assert sec.asked == [LIST, PAGE_1, LIST, PAGE_1, PAGE_2]


def test_older_pages_are_read_only_when_asked_for(tmp_path: Path) -> None:
    sec = SecPages(tmp_path, {})
    recent = listing(table("2023-06-01"), (1, 2, "2023-05-10"))

    assert next(submission_pages(sec.client, CIK, recent, date(2023, 4, 10))) == recent
    assert sec.asked == []


@pytest.mark.parametrize(("count", "page"), [(None, table("2023-05-10")), (2, {"filingDate": ["2023-05-10"]})])
def test_a_page_without_a_count_is_read_as_it_is(tmp_path: Path, count: int | None, page: dict[str, list[str]]) -> None:
    sec = SecPages(tmp_path, {})
    sec.save(LIST, listing(table("2023-06-01"), (1, count, "2023-05-10")), minutes_ago=MONTH)
    sec.save(PAGE_1, page, minutes_ago=60)

    assert sec.days() == ["2023-06-01", "2023-05-10"]
    assert sec.asked == []


@pytest.mark.parametrize("recent", [{"filings": None}, {"filings": {"recent": table("2023-06-01"), "files": None}}])
def test_a_list_without_older_pages_is_read_alone(tmp_path: Path, recent: dict[str, Any]) -> None:
    assert list(submission_pages(SecPages(tmp_path, {}).client, CIK, recent, date(2023, 4, 10))) == [recent]


def test_a_refresh_never_shows_a_reader_a_half_written_file(tmp_path: Path) -> None:
    sec = moved(tmp_path)
    old = sec.read(LIST)

    with (sec.saved / LIST).open() as reader:
        sec.client.refresh_submissions(CIK, [PAGE_1, PAGE_2])
        assert json.load(reader) == old  # the new file took its place, the old one was not written over

    assert sec.read(LIST) == sec.answers[LIST]


def test_two_refreshes_of_one_company_at_the_same_time_both_succeed(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    sec = moved(tmp_path)
    write_text = Path.write_text
    other = threading.Thread(target=sec.client.refresh_submissions, args=(CIK, [PAGE_1]))

    def write_then_let_the_other_finish(path: Path, *args: Any, **kwargs: Any) -> int:
        written = write_text(path, *args, **kwargs)
        if other.ident is None:
            other.start()
            other.join()
        return written

    monkeypatch.setattr(Path, "write_text", write_then_let_the_other_finish)

    assert sec.client.refresh_submissions(CIK, [PAGE_1]) == sec.answers[LIST]
    assert sec.read(LIST) == sec.answers[LIST]
    assert sorted(path.name for path in sec.saved.iterdir()) == sorted([LIST, PAGE_1, PAGE_2])


def test_read_filings_gives_each_filing_once_after_a_refresh(tmp_path: Path) -> None:
    rows = [row["accession_number"] for row in read_filings(moved(tmp_path).client, CIK, as_of=datetime(2023, 6, 5, tzinfo=UTC), since=date(2023, 4, 10))]

    assert rows == ["2023-06-01", "2023-05-20", "2023-05-10", "2023-04-14", "2023-04-01"]


def test_read_earnings_events_finds_the_moved_release(tmp_path: Path) -> None:
    events = read_earnings_events(moved(tmp_path).client, "AAPL", CIK, as_of=datetime(2023, 4, 14, 13, tzinfo=UTC), since=date(2023, 4, 10))

    assert "2023-04-14" in [event.accession_number for event in events]


def test_get_submissions_page_hits_the_older_page_url_and_is_cached(tmp_path: Path) -> None:
    seen_urls = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen_urls.append(str(request.url))
        return httpx.Response(200, json={"form": ["4"]})

    client = _client(tmp_path, handler)

    first = client.get_submissions_page("CIK0000320193-submissions-001.json")
    second = client.get_submissions_page("CIK0000320193-submissions-001.json")

    assert first == second == {"form": ["4"]}
    assert seen_urls == ["https://data.sec.gov/submissions/CIK0000320193-submissions-001.json"]


def _filers_zip(text: str) -> bytes:
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w") as archive:
        archive.writestr("sub.txt", text)
    return buffer.getvalue()


def test_filers_table_is_read_from_the_zip_and_cached(tmp_path: Path) -> None:
    urls = []

    def handler(request: httpx.Request) -> httpx.Response:
        urls.append(str(request.url))
        return httpx.Response(200, content=_filers_zip("adsh\tcik\n"))

    client = _client(tmp_path, handler)

    assert client.get_filers_table(2022, 4) == client.get_filers_table(2022, 4) == "adsh\tcik\n"
    assert urls == ["https://www.sec.gov/files/dera/data/financial-statement-data-sets/2022q4.zip"]
    assert (tmp_path / "filers" / "2022q4.txt").exists()


def test_filers_table_missing_quarter_raises_not_found(tmp_path: Path) -> None:
    with pytest.raises(FundamentalsNotFoundError):
        _client(tmp_path, lambda request: httpx.Response(404)).get_filers_table(2027, 1)


def test_filers_table_that_is_not_a_zip_raises_fundamentals_error(tmp_path: Path) -> None:
    client = _client(tmp_path, lambda request: httpx.Response(200, text="<html>Request Rate Threshold Exceeded</html>"))

    with pytest.raises(FundamentalsError):
        client.get_filers_table(2022, 4)
    assert not (tmp_path / "filers" / "2022q4.txt").exists()


def test_the_ticker_list_is_fetched_again_when_a_day_older_than_asked(tmp_path: Path) -> None:
    lists = iter(["OLD", "NEW"])
    client = _client(tmp_path, lambda request: httpx.Response(200, json={"0": {"cik_str": 1, "ticker": next(lists)}}))
    client.tickers_by_cik()

    assert client.tickers_by_cik() == {"0000000001": {"OLD"}}
    assert client.tickers_by_cik(as_of=datetime.now(UTC) + timedelta(days=3)) == {"0000000001": {"NEW"}}


def test_tickers_by_cik_groups_share_classes(tmp_path: Path) -> None:
    payload = {"0": {"cik_str": 1067983, "ticker": "BRK-B"}, "1": {"cik_str": 1067983, "ticker": "BRK-A"}, "2": {"cik_str": 320193, "ticker": "aapl"}}

    assert _client(tmp_path, lambda request: httpx.Response(200, json=payload)).tickers_by_cik() == {"0001067983": {"BRK-A", "BRK-B"}, "0000320193": {"AAPL"}}


_INDEX = "Description:           Daily Index of EDGAR Dissemination Feed by Form Type\n8-K  X INC  1084869  20250508  edgar/data/1/a.txt\n"


def test_the_daily_index_is_read_once_from_its_quarters_folder(tmp_path: Path) -> None:
    urls: list[str] = []

    def handler(request: httpx.Request) -> httpx.Response:
        urls.append(str(request.url))
        return httpx.Response(200, text=_INDEX)

    client = _client(tmp_path, handler)

    assert client.get_daily_index(date(2025, 5, 8)) == client.get_daily_index(date(2025, 5, 8)) == _INDEX
    assert urls == ["https://www.sec.gov/Archives/edgar/daily-index/2025/QTR2/form.20250508.idx"]


@pytest.mark.parametrize("status", [403, 404])  # the SEC answers 403 for a day it has no index for
def test_a_day_without_index_is_not_found_and_asked_again(tmp_path: Path, status: int) -> None:
    calls: list[httpx.Request] = []

    def handler(request: httpx.Request) -> httpx.Response:
        calls.append(request)
        return httpx.Response(status)

    client = _client(tmp_path, handler)
    for _ in range(2):
        with pytest.raises(FundamentalsNotFoundError):
            client.get_daily_index(date(2025, 5, 10))

    assert len(calls) == 2


def test_a_throttle_page_is_never_cached_as_an_index_or_a_filing(tmp_path: Path) -> None:
    client = _client(tmp_path, lambda request: httpx.Response(200, text="<html>Request Rate Threshold Exceeded</html>"))

    with pytest.raises(FundamentalsError):
        client.get_daily_index(date(2025, 5, 8))
    with pytest.raises(FundamentalsError):
        client.get_press_release("0001084869", "0001437749-25-015520")

    assert [path for path in tmp_path.rglob("*") if path.is_file()] == []


@pytest.mark.parametrize(("kind", "release"), [("EX-99.1", "Revenue rose"), ("EX-10.1", None)])
def test_only_the_press_release_of_a_filing_is_kept(tmp_path: Path, kind: str, release: str | None) -> None:
    urls: list[str] = []

    def handler(request: httpx.Request) -> httpx.Response:
        urls.append(str(request.url))
        return httpx.Response(200, text=f"<SEC-DOCUMENT>\n<DOCUMENT>\n<TYPE>{kind}\n<TEXT>\n<p>Revenue rose</p>\n</TEXT>\n</DOCUMENT>" + "x" * 10_000)

    client = _client(tmp_path, handler)

    assert [client.get_press_release("0001084869", "0001437749-25-015520") for _ in range(2)] == [release, release]
    assert urls == ["https://www.sec.gov/Archives/edgar/data/1084869/000143774925015520/0001437749-25-015520.txt"]
    assert sum(path.stat().st_size for path in tmp_path.rglob("*") if path.is_file()) < 100


def _stale_copy(tmp_path: Path, status: int) -> tuple[SecEdgarClient, dict[str, object]]:
    """A client whose only cached submissions file is ten days old and whose requests answer `status`."""
    path = tmp_path / "submissions" / "CIK0000320193.json"
    path.parent.mkdir()
    path.write_text(json.dumps({"filings": {}}), encoding="utf-8")
    old = (datetime.now(UTC) - timedelta(days=10)).timestamp()
    os.utime(path, (old, old))
    return _client(tmp_path, lambda request: httpx.Response(status)), {"filings": {}}


def test_fresh_only_raises_when_the_refresh_fails(tmp_path: Path) -> None:
    client, _ = _stale_copy(tmp_path, 503)

    with pytest.raises(FundamentalsError):
        client.get_submissions_payload("0000320193", as_of=datetime.now(UTC), fresh_only=True)
    with pytest.raises(FundamentalsError):
        read_earnings_events(client, "AAPL", "0000320193", as_of=datetime.now(UTC), since=date(2025, 1, 1), fresh_only=True)


def test_without_fresh_only_the_old_copy_is_served_with_a_warning(tmp_path: Path, caplog: pytest.LogCaptureFixture) -> None:
    client, old = _stale_copy(tmp_path, 503)

    assert client.get_submissions_payload("0000320193", as_of=datetime.now(UTC)) == old
    assert "could not be refreshed, using the cached copy" in caplog.text


def test_fresh_only_serves_a_copy_that_is_fresh_for_the_date(tmp_path: Path) -> None:
    client, old = _stale_copy(tmp_path, 500)  # any request would raise

    assert client.get_submissions_payload("0000320193", as_of=datetime.now(UTC) - timedelta(days=10), fresh_only=True) == old


def test_threads_keep_the_spacing_between_requests(tmp_path: Path) -> None:
    starts: list[float] = []

    def handler(request: httpx.Request) -> httpx.Response:
        starts.append(time.monotonic())
        return httpx.Response(200, json={})

    client = SecEdgarClient("TestApp test@example.com", tmp_path, min_request_interval_seconds=0.02, transport=httpx.MockTransport(handler))
    threads = [threading.Thread(target=client.fetch_json, args=("https://data.sec.gov/x.json",)) for _ in range(4)]
    before = time.monotonic()
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()

    # Measured from before the threads start: a thread the scheduler holds back can only start later, never fail this.
    assert len(starts) == 4
    assert all(start - before >= index * 0.02 for index, start in enumerate(sorted(starts)))


def test_the_client_timeout_applies_unless_a_request_gives_its_own(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    timeouts: list[float] = []

    def handler(request: httpx.Request) -> httpx.Response:
        timeouts.append(request.extensions["timeout"]["read"])
        return httpx.Response(200, text="<DOCUMENT></DOCUMENT>")

    client = SecEdgarClient("TestApp test@example.com", tmp_path, min_request_interval_seconds=0.0, transport=httpx.MockTransport(handler), timeout=5.0)
    client.get_text("https://data.sec.gov/x.htm", ("x.htm",))
    client.get_press_release("0001084869", "0001437749-25-015520")
    monkeypatch.setenv("SEC_EDGAR_USER_AGENT", "TestApp test@example.com")
    with default_client(tmp_path, timeout=7.0) as built:
        assert built.timeout == 7.0

    assert timeouts == [5.0, 120.0]
