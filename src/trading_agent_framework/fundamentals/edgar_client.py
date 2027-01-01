"""SEC EDGAR I/O: `data.sec.gov` requests, cached to disk, rate-limited.

The only module allowed to import `httpx` for SEC access. Wraps every network failure as
`FundamentalsError` (repo rule: no raw library exception escapes) and requires a non-blank
`user_agent` (SEC's fair-access policy blocks generic/missing ones).
"""

from __future__ import annotations

import io
import json
import logging
import os
import re
import sys
import threading
import time
import zipfile
from collections.abc import Iterator, Sequence
from datetime import UTC, date, datetime
from pathlib import Path
from typing import Any

import httpx

from trading_agent_framework.fundamentals import sec
from trading_agent_framework.fundamentals.freshness import DEFAULT_MAX_AGE_DAYS, is_stale
from trading_agent_framework.utils.errors import ConfigurationError, FundamentalsError, FundamentalsNotFoundError
from trading_agent_framework.utils.log import ColorLogger

logger = ColorLogger(logging.getLogger(__name__), "SecEdgarClient")

SEC_DATA_BASE_URL = "https://data.sec.gov"
SEC_COMPANY_TICKERS_URL = "https://www.sec.gov/files/company_tickers.json"

SEC_FILERS_URL = "https://www.sec.gov/files/dera/data/financial-statement-data-sets/{year}q{quarter}.zip"
SEC_DAILY_INDEX_URL = "https://www.sec.gov/Archives/edgar/daily-index/{day:%Y}/QTR{quarter}/form.{day:%Y%m%d}.idx"
REQUEST_TIMEOUT_SECONDS = 30.0
SAVED_TOGETHER_SECONDS = 60.0  # `refresh_submissions` writes its files one right after the other
LARGE_FILE_TIMEOUT_SECONDS = 120.0  # a filers zip is about 110 MB, a complete submission about 8 MB

_SAFE_CHARS = re.compile(r"[^A-Za-z0-9_.=-]+")


def _company_facts_url(cik: str) -> str:
    """URL of a company's XBRL facts file."""
    return f"{SEC_DATA_BASE_URL}/api/xbrl/companyfacts/CIK{cik}.json"


def _submissions_url(cik: str) -> str:
    """URL of a company's filing submissions file."""
    return f"{SEC_DATA_BASE_URL}/submissions/CIK{cik}.json"


class SecEdgarClient:
    """Cached, rate-limited SEC EDGAR REST client."""

    def __init__(
        self,
        user_agent: str,
        cache_dir: Path,
        *,
        min_request_interval_seconds: float = 0.2,
        transport: httpx.BaseTransport | None = None,
        timeout: float = REQUEST_TIMEOUT_SECONDS,
    ) -> None:
        """Create the client.

        Args:
            user_agent: Contact string SEC requires on every request.
            cache_dir: Directory for cached responses.
            min_request_interval_seconds: Minimum spacing between requests, to respect SEC rate limits.
            transport: HTTP transport override, used by tests.
            timeout: Seconds a request may take; the large files keep their own, longer limit.
        """
        if not user_agent or not user_agent.strip():
            raise ConfigurationError("Missing or blank SEC_EDGAR_USER_AGENT environment variable")
        self.user_agent = user_agent
        self.cache_dir = cache_dir
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        self.min_request_interval_seconds = max(float(min_request_interval_seconds), 0.0)
        self._last_request_at = 0.0
        self._rate_limit_lock = threading.Lock()
        self.timeout = timeout
        self._client = httpx.Client(transport=transport, timeout=timeout)

    def close(self) -> None:
        """Close the underlying `httpx.Client` and its connection pool."""
        self._client.close()

    def __enter__(self) -> SecEdgarClient:
        """Return the client for use in a `with` block."""
        return self

    def __exit__(self, *exc_info: object) -> None:
        """Close the client on leaving a `with` block."""
        self.close()

    def _headers(self) -> dict[str, str]:
        """Request headers carrying the required User-Agent."""
        return {"User-Agent": self.user_agent, "Accept-Encoding": "gzip, deflate"}

    def _cache_path(self, *parts: str) -> Path:
        """Cache file path for `parts`, with unsafe characters replaced."""
        safe = [_SAFE_CHARS.sub("_", str(part)).strip("_") for part in parts]
        return self.cache_dir.joinpath(*safe)

    def _rate_limit(self) -> None:
        """Sleep long enough to keep the minimum spacing between requests, across threads."""
        with self._rate_limit_lock:  # held while waiting: threads leave one after the other, a full interval apart
            elapsed = time.monotonic() - self._last_request_at
            if elapsed < self.min_request_interval_seconds:
                time.sleep(self.min_request_interval_seconds - elapsed)
            self._last_request_at = time.monotonic()

    def _get(self, url: str, *, timeout: float | None = None) -> httpx.Response:
        """One rate-limited request. HTTP 404 raises `FundamentalsNotFoundError`, any other failure `FundamentalsError`."""
        self._rate_limit()
        try:
            response = self._client.get(url, headers=self._headers(), timeout=self.timeout if timeout is None else timeout)
            response.raise_for_status()
        except httpx.HTTPStatusError as exc:
            if exc.response.status_code == 404:
                raise FundamentalsNotFoundError(f"Not found: {url}") from exc
            raise FundamentalsError(f"Failed to fetch {url}: {exc}") from exc
        except httpx.HTTPError as exc:
            raise FundamentalsError(f"Failed to fetch {url}: {exc}") from exc
        return response

    def fetch_json(self, url: str) -> dict[str, Any]:
        """One uncached request. HTTP 404 raises `FundamentalsNotFoundError`, any other failure `FundamentalsError`."""
        response = self._get(url)
        try:
            return response.json()
        except ValueError as exc:
            # Also covers json.JSONDecodeError: SEC's fair-access throttling
            # sometimes serves an HTML block page with a 2xx status instead of JSON.
            raise FundamentalsError(f"Failed to fetch {url}: {exc}") from exc

    def get_json(self, url: str, cache_key: tuple[str, ...], *, as_of: datetime | None = None, max_age_days: int | None = None, fresh_only: bool = False) -> dict[str, Any]:
        """The payload at `url`, cached to disk.

        Without `as_of` and `max_age_days` a cached file is served forever (the original behaviour). With both,
        a cached file whose modification time is more than `max_age_days` before `as_of` is stale and is
        fetched again (`freshness.is_stale`, the screen's rule): in a backtest `as_of` is simulated, and a file
        written today is fresh for every past date. The cached payload getters pass `DEFAULT_MAX_AGE_DAYS` (one day)
        unless the caller gives its own. A stale file that cannot be refreshed is served with a warning rather
        than failing the caller, unless `fresh_only`: then the `FundamentalsError` is raised. Only `as_of` with
        `max_age_days` makes a copy stale, so `fresh_only` has no effect without them.
        """
        cache_path = self._cache_path(*cache_key)
        cached = self._read_cached_json(cache_path)
        if cached is not None and not self._cache_is_stale(cache_path, as_of, max_age_days):
            return cached
        try:
            payload = self.fetch_json(url)
        except FundamentalsError as exc:
            if cached is None or fresh_only:
                raise
            logger.log_warning(f"{url} could not be refreshed, using the cached copy: {exc}")
            return cached
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        cache_path.write_text(json.dumps(payload), encoding="utf-8")
        return payload

    @staticmethod
    def _read_cached_json(cache_path: Path) -> dict[str, Any] | None:
        """Read a cached JSON file; `None` when missing or unreadable."""
        if not cache_path.exists():
            return None
        try:
            return json.loads(cache_path.read_text(encoding="utf-8"))
        except ValueError:
            # A corrupt/truncated cache entry (e.g. from an interrupted write) is
            # treated as a cache miss so it self-heals on the next fetch, rather than
            # permanently wedging the tool until someone deletes the file by hand.
            return None

    @staticmethod
    def _cache_is_stale(cache_path: Path, as_of: datetime | None, max_age_days: int | None) -> bool:
        """Whether the cached file is older than `max_age_days` relative to `as_of`."""
        if as_of is None or max_age_days is None:
            return False
        if as_of.tzinfo is None:
            raise ValueError("as_of must be timezone-aware")
        return is_stale(datetime.fromtimestamp(cache_path.stat().st_mtime, tz=UTC), as_of, max_age_days)

    def get_text(self, url: str, cache_key: tuple[str, ...]) -> str:
        """Fetch a text document, using the cache when present."""
        cache_path = self._cache_path(*cache_key)
        if cache_path.exists():
            return cache_path.read_text(encoding="utf-8", errors="replace")
        text = self._get(url).text
        self._keep(cache_path, text)
        return text

    def ticker_to_cik(self, symbol: str) -> str:
        """Zero-padded CIK for `symbol`; raise when the ticker is unknown."""
        payload = self.get_json(SEC_COMPANY_TICKERS_URL, ("company_tickers.json",))
        try:
            return sec.parse_company_tickers(payload, symbol)
        except ValueError as exc:
            raise FundamentalsNotFoundError(str(exc)) from exc

    def tickers_by_cik(self, *, as_of: datetime | None = None, max_age_days: int = DEFAULT_MAX_AGE_DAYS) -> dict[str, set[str]]:
        """The tickers listed today, per zero-padded CIK (several for a company with share classes).

        The list is cached for good, unless `as_of` is given: then a copy more than `max_age_days` older than it is fetched again.
        """
        tickers: dict[str, set[str]] = {}
        for entry in self.get_json(SEC_COMPANY_TICKERS_URL, ("company_tickers.json",), as_of=as_of, max_age_days=max_age_days).values():
            tickers.setdefault(f"{int(entry['cik_str']):010d}", set()).add(str(entry["ticker"]).upper())
        return tickers

    def get_filers_table(self, year: int, quarter: int) -> str:
        """`sub.txt` of a quarter's Financial Statement Data Set: one row per filing of that quarter, cached for good.

        Raises `FundamentalsNotFoundError` for a quarter the SEC has not published.
        """
        cache_path = self._cache_path("filers", f"{year}q{quarter}.txt")
        if cache_path.exists():
            return cache_path.read_text(encoding="utf-8")
        url = SEC_FILERS_URL.format(year=year, quarter=quarter)
        response = self._get(url, timeout=LARGE_FILE_TIMEOUT_SECONDS)
        try:
            with zipfile.ZipFile(io.BytesIO(response.content)) as archive:
                text = archive.read("sub.txt").decode("utf-8", errors="replace")
        except (zipfile.BadZipFile, KeyError) as exc:
            raise FundamentalsError(f"Failed to fetch {url}: {exc}") from exc
        self._keep(cache_path, text)
        return text

    def _keep(self, cache_path: Path, text: str) -> None:
        """Cache a text in one step: a killed write leaves no short file behind, and another process never reads half of one."""
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        temporary = cache_path.with_name(f"{cache_path.name}.{os.getpid()}.{threading.get_ident()}.tmp")  # its own: two runs can save the same file
        temporary.write_text(text, encoding="utf-8")
        temporary.replace(cache_path)

    def get_daily_index(self, day: date) -> str:
        """The SEC's index of the filings of one past day, by form type, cached for good (see `sec.parse_daily_index`).

        Raises `FundamentalsNotFoundError` for a day without index, such as a weekend.
        """
        cache_path = self._cache_path("daily_index", f"{day.isoformat()}.idx")
        if cache_path.exists():
            return cache_path.read_text(encoding="utf-8")
        url = SEC_DAILY_INDEX_URL.format(day=day, quarter=(day.month - 1) // 3 + 1)
        try:
            text = self._get(url).text
        except FundamentalsError as exc:
            if isinstance(exc.__cause__, httpx.HTTPStatusError) and exc.__cause__.response.status_code == 403:  # its answer for a missing index
                raise FundamentalsNotFoundError(f"Not found: {url}") from exc
            raise
        if not text.startswith("Description:"):
            raise FundamentalsError(f"Failed to fetch {url}: not an index")  # a throttle page comes with a 2xx status
        self._keep(cache_path, text)
        return text

    def get_press_release(self, cik: str, accession_number: str) -> str | None:
        """Text of a filing's press release (exhibit 99), None when it has none. Only this text is cached, not the whole submission."""
        cache_path = self._cache_path("press_releases", cik, f"{accession_number}.txt")
        if cache_path.exists():
            return cache_path.read_text(encoding="utf-8") or None
        url = sec.filing_url(cik, accession_number, f"{accession_number}.txt")
        submission = self._get(url, timeout=LARGE_FILE_TIMEOUT_SECONDS).text
        if "<DOCUMENT>" not in submission:
            raise FundamentalsError(f"Failed to fetch {url}: not a filing")  # a throttle page comes with a 2xx status
        release = sec.press_release(submission)
        self._keep(cache_path, release or "")
        return release

    def get_company_facts_payload(self, cik: str, *, as_of: datetime | None = None, max_age_days: int | None = DEFAULT_MAX_AGE_DAYS) -> dict[str, Any]:
        """A company's XBRL facts, cached and refreshed when older than `max_age_days` at `as_of`."""
        return self.get_json(_company_facts_url(cik), ("companyfacts", f"CIK{cik}.json"), as_of=as_of, max_age_days=max_age_days)

    def fetch_company_facts_payload(self, cik: str) -> dict[str, Any]:
        """Uncached: the payload is about 4 MB, and the quality screen keeps only a reduced copy."""
        return self.fetch_json(_company_facts_url(cik))

    def get_submissions_payload(self, cik: str, *, as_of: datetime | None = None, max_age_days: int | None = DEFAULT_MAX_AGE_DAYS, fresh_only: bool = False) -> dict[str, Any]:
        """A company's filing submissions, cached and refreshed when older than `max_age_days` at `as_of` (see `get_json` for `fresh_only`)."""
        return self.get_json(_submissions_url(cik), ("submissions", f"CIK{cik}.json"), as_of=as_of, max_age_days=max_age_days, fresh_only=fresh_only)

    def get_submissions_page(self, name: str) -> dict[str, Any]:
        """The saved copy of an older submissions page (`filings.files[].name`); read it through `submission_pages`, which sees an old copy."""
        return self.get_json(f"{SEC_DATA_BASE_URL}/submissions/{name}", ("submissions", name))

    def saved_together(self, cik: str, page_name: str) -> bool:
        """Whether a company's recent list and this older page were saved at the same time, so that they describe the same state."""
        paths = self._cache_path("submissions", f"CIK{cik}.json"), self._cache_path("submissions", page_name)
        if not all(path.exists() for path in paths):
            return False
        first, second = (path.stat().st_mtime for path in paths)
        return abs(first - second) < SAVED_TOGETHER_SECONDS

    def refresh_submissions(self, cik: str, page_names: Sequence[str]) -> dict[str, Any] | None:
        """Download a company's recent list and these older pages again, and save them together.

        Returns:
            The new list, or None when a download failed: the saved files are then left as they were, with a warning.
        """
        list_name = f"CIK{cik}.json"
        try:
            payloads = {name: self.fetch_json(f"{SEC_DATA_BASE_URL}/submissions/{name}") for name in (list_name, *page_names)}
        except FundamentalsError as exc:
            logger.log_warning(f"the SEC filings of CIK {cik} could not be refreshed, some can be missing from the saved copies: {exc}")
            return None
        for name, payload in payloads.items():
            self._keep(self._cache_path("submissions", name), json.dumps(payload))
        return payloads[list_name]

    def fetch_submissions_payload(self, cik: str) -> dict[str, Any]:
        """Uncached, for a caller that needs one field of it."""
        return self.fetch_json(_submissions_url(cik))

    def get_filing_text(self, cik: str, accession_number: str, primary_document: str) -> str:
        """Text of a filing's primary document."""
        url = sec.filing_url(cik, accession_number, primary_document)
        return self.get_text(url, ("filings", cik, accession_number, primary_document))


def submission_pages(client: SecEdgarClient, cik: str, recent: dict[str, Any], since: date) -> Iterator[dict[str, Any]]:
    """A company's recent list, then its older pages back to `since`, each read only when the caller asks for it.

    New filings push older ones to the next page, while the list and the pages are saved at different times: a filing can
    then be on neither, or on a page after the last one the list gives. A page that does not hold the number of filings
    its list gives shows it: both are downloaded again, and the reading starts over.
    When that fails, the saved copies are read.

    Args:
        client: The SEC client.
        cik: The company.
        recent: Its recent list, from `get_submissions_payload`.
        since: The day the caller needs filings from.

    Yields:
        `recent`, then each older page, whose table is at the top level. A filing can come twice.
    """
    yield recent
    counts = {entry["name"]: entry.get("filingCount") for entry in (recent.get("filings") or {}).get("files") or [] if "name" in entry}
    names = sec.older_pages(recent, since)
    may_refresh = True
    for name in names:
        page = client.get_submissions_page(name)
        moved = "accessionNumber" in page and counts[name] not in (None, len(page["accessionNumber"]))
        if moved and may_refresh and not client.saved_together(cik, name):
            renewed = client.refresh_submissions(cik, names)
            if renewed is not None:
                yield from submission_pages(client, cik, renewed, since)
                return
            may_refresh = False  # a try downloads every page: once per read is enough while the SEC fails
        yield page


def read_filings(client: SecEdgarClient, cik: str, *, as_of: datetime, since: date, form: str | None = None) -> Iterator[dict[str, Any]]:
    """A company's filings public at `as_of`, newest first (see `sec.parse_filings`), optionally of one `form`.

    The SEC's recent list is the one of today: for a past `as_of`, the filings of the time are on the older pages. They
    are read back to `since`, each only when the caller asks for more rows. A row older than `since` can be returned.
    """
    recent = client.get_submissions_payload(cik, as_of=as_of)
    seen: set[str] = set()  # a filing can be on two pages
    for page in submission_pages(client, cik, recent, since):
        payload = page if "filings" in page else {"filings": {"recent": page}}
        for row in sec.parse_filings(payload, cik=cik, as_of=as_of, form=form, limit=sys.maxsize):
            if row["accession_number"] not in seen:
                seen.add(row["accession_number"])
                yield row


def read_earnings_events(client: SecEdgarClient, symbol: str, cik: str, *, as_of: datetime, since: date, fresh_only: bool = False) -> list[sec.EarningsEvent]:
    """A company's earnings releases, oldest first; the older pages are read back to `since`.

    `max_age_days=0`, so a release of this morning is never missed. As with `sec.earnings_events`, the caller drops
    the releases accepted after its clock. With `fresh_only`, a recent list that cannot be refreshed raises instead
    of being read from an old copy.
    """
    recent = client.get_submissions_payload(cik, as_of=as_of, max_age_days=0, fresh_only=fresh_only)
    return sec.earnings_events(symbol, submission_pages(client, cik, recent, since))


def default_client(project_root: Path, *, timeout: float = REQUEST_TIMEOUT_SECONDS) -> SecEdgarClient:
    """A `SecEdgarClient` from `SEC_EDGAR_USER_AGENT`, caching to `<project_root>/cache/sec`."""
    user_agent = os.environ.get("SEC_EDGAR_USER_AGENT", "")
    if not user_agent.strip():
        raise ConfigurationError("Missing or blank SEC_EDGAR_USER_AGENT environment variable")
    return SecEdgarClient(user_agent, project_root / "cache" / "sec", timeout=timeout)
