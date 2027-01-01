# SEC List and Older Pages That Disagree: Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** A backtest finds every filing the SEC has, also when a company's saved list is older than its saved older pages.

**Architecture:** One generator in the framework, `submission_pages`, reads the recent list and then the older pages. When a page does not hold the number of filings its list gives, it has the client download both again, and starts over. The four loops that exist today become calls to it.

**Tech Stack:** Python 3.14, httpx (`MockTransport` in tests), pytest.

**Spec:** `docs/superpowers/specs/2027-01-01-sec-page-shift-design.md`

## Global Constraints

- All shared code is in `src/trading_agent_framework/fundamentals/edgar_client.py`, the only module that imports `httpx` for the SEC. No strategy gets a loop of its own.
- The check is the number of filings only (`filingCount` against the length of `accessionNumber`), never the dates.
- A list and a page saved within **60 seconds** of each other are accepted as they are.
- New files are written only once **all** downloads have arrived. A failed refresh logs a warning and the saved copies are used.
- Older pages stay lazy: none is downloaded before the caller asks for it.
- Which filings a strategy may see does not change: each caller still drops what was accepted after its clock.
- No `# noqa`, `# type: ignore` or new `MagicMock`; no network in tests; Google docstrings; never weaken a test.
- Gate: `ruff check`, `ruff format --check`, `pyright` 0 errors, `pytest --cov` all pass and >= 80%, `interrogate -v` >= 80%.

## Review Focus

1. The new list names a page the old one did not, and its saved copy is old: a second refresh, then the end. Task 1, `test_a_page_the_new_list_adds_is_refreshed_too`.
2. The SEC fails on the third of four downloads: the old files stay as they were. Task 1, `test_a_refresh_that_fails_halfway_keeps_the_saved_files`.
3. The SEC's own count is wrong: one refresh, then none at the next reads. Task 1, `test_a_wrong_count_of_the_sec_costs_one_refresh`.
4. A filing given twice after a restart is counted twice. Task 1 (`read_filings`) and Task 2 (ignored insider forms).
5. A list without `filingCount`, or a page without `accessionNumber`: read as it is, no refresh. Task 1, `test_a_page_without_a_count_is_read_as_it_is`.

---

### Task 1: One reader of the list and its pages

**Files:**
- Modify: `src/trading_agent_framework/fundamentals/edgar_client.py` (`get_submissions_page`, `_page_has_changed`, `read_filings`, `read_earnings_events`)
- Test: `tests/fundamentals/test_edgar_client.py`

**Interfaces:**
- Consumes: `SecEdgarClient.get_submissions_payload`, `fetch_json`, `_cache_path`; `sec.older_pages(payload, since) -> list[str]`.
- Produces:
  - `submission_pages(client: SecEdgarClient, cik: str, recent: dict[str, Any], since: date) -> Iterator[dict[str, Any]]`: `recent` first, then the older pages (columns at the top level). The caller downloads `recent` itself, so it keeps its own freshness rules. A filing can come twice.
  - `SecEdgarClient.saved_together(cik: str, page_name: str) -> bool`
  - `SecEdgarClient.refresh_submissions(cik: str, page_names: Sequence[str]) -> dict[str, Any] | None`: the new list, None after a failure.
  - `get_submissions_page(name)` stays, as a plain cached read. `_page_has_changed` is deleted.

- [ ] **Step 1: Write the failing tests**

A helper in the test file builds a fake SEC and the saved files:

```python
CIK = "0000320193"


def _name(number: int) -> str:
    return f"CIK{CIK}-submissions-{number:03d}.json"


def _table(*days: str) -> dict[str, list[str]]:
    """One earnings release a day; its accession number is the day."""
    return {
        "form": ["8-K"] * len(days),
        "items": ["2.02"] * len(days),
        "filingDate": list(days),
        "acceptanceDateTime": [f"{day}T12:00:00.000Z" for day in days],
        "accessionNumber": list(days),
        "primaryDocument": ["a.htm"] * len(days),
    }


class _SecPages:
    """A SEC with one company, and what a client saved of it earlier. Files: a list is `_listing(...)`, a page `_table(...)`."""

    def __init__(self, tmp_path: Path, **now: Any) -> None: ...  # answers by file name; an int is an HTTP status; notes each request in `asked`
    def save(self, name: str, content: dict[str, Any], *, minutes_ago: float) -> None: ...  # writes the file and sets its modification time
    def days(self, since: str) -> list[str]: ...  # accession numbers of every payload `submission_pages` yields, recent list from `get_submissions_payload(CIK)`


def _listing(recent: dict[str, list[str]], *pages: tuple[int, int | None, str]) -> dict[str, Any]: ...  # pages: number, filingCount (None: left out), filingTo
```

Every test uses `since="2023-04-10"` unless it says otherwise.

```python
def test_a_filing_that_moved_past_the_last_page_of_an_old_list_is_found
    # saved list (a month ago): page 1 = 2 filings to 2023-05-10 | page 2 = 2 filings to 2023-04-01
    # saved pages (today): page 1 = 2023-06-01, 2023-05-20, 2023-05-10 | page 2 = 2023-04-14, 2023-04-01
    # SEC now: the same pages, and a list with page 1 = 3 to 2023-06-01, page 2 = 2 to 2023-04-14
    assert "2023-04-14" in sec.days("2023-04-10")
    assert the saved list on disk == the SEC's list of now

def test_a_list_and_pages_that_agree_cost_no_request
    assert sec.asked == []          # list a month old, pages of today, counts equal

def test_a_page_older_than_its_list_is_fetched_again_once
    # replaces test_an_older_page_the_sec_added_filings_to_is_fetched_again_once: keep its first two cases
    assert the added filing is found; a second read adds nothing to sec.asked

def test_a_wrong_count_of_the_sec_costs_one_refresh
    # the SEC's list says 3, its page holds 2, both saved an hour apart
    first read: sec.asked == [list, page 1]; second read: still the same
    both reads give the page's 2 filings

def test_a_refresh_that_fails_halfway_keeps_the_saved_files   # parametrized: the list fails, the second page fails (status 503)
    assert the three saved files are byte for byte as before, with their modification times
    assert the saved filings are still yielded, and one warning names the company

def test_a_page_the_new_list_adds_is_refreshed_too
    # the old list stops at page 1; the new one needs page 2, whose saved copy is two months old with another count
    assert the filing of the new page 2 is found; page 2 was asked for

def test_older_pages_are_read_only_when_asked_for
    assert next(submission_pages(...)) is the list, and no page was asked for

def test_a_page_without_a_count_is_read_as_it_is      # parametrized: no filingCount in the list, no accessionNumber in the page
    assert sec.asked == []

def test_read_filings_gives_each_filing_once_after_a_refresh
    # the first case above, with a filing that is on the old and on the new page 1
    rows = [row["accession_number"] for row in read_filings(client, CIK, as_of=..., since=date(2023, 4, 10))]
    assert len(rows) == len(set(rows)) and "2023-04-14" in rows

def test_read_earnings_events_finds_the_moved_release
    # the first case above; the saved list must be fresh for `as_of`, so use as_of = 2023-04-14 13:00 UTC
    assert "2023-04-14" in [event.accession_number for event in read_earnings_events(client, "AAPL", CIK, as_of=..., since=date(2023, 4, 10))]
```

- [ ] **Step 2: Run them, see them fail**

Run: `uv run --no-sync pytest tests/fundamentals/test_edgar_client.py -q`
Expected: FAIL, `cannot import name 'submission_pages'`.

- [ ] **Step 3: Implement**

`saved_together`: both files exist and their modification times differ by less than `SAVED_TOGETHER_SECONDS = 60.0`. `refresh_submissions`: `fetch_json` for the list and every page into a dict, a `FundamentalsError` logs a warning with the CIK and returns None, then write all files. The generator, whose restart the tests do not fully determine:

```python
yield recent
counts = {entry["name"]: entry.get("filingCount") for entry in recent.get("filings", {}).get("files", [])}
names = sec.older_pages(recent, since)
for name in names:
    page = client.get_submissions_page(name)
    moved = "accessionNumber" in page and counts[name] not in (None, len(page["accessionNumber"]))
    if moved and not client.saved_together(cik, name) and (renewed := client.refresh_submissions(cik, names)) is not None:
        yield from submission_pages(client, cik, renewed, since)
        return
    yield page
```

`read_filings` and `read_earnings_events` iterate over it. `read_filings` keeps dropping repeats through `seen`; `sec.parse_filings` must get an older page as `{"filings": {"recent": page}}`, as today.

- [ ] **Step 4: Run the tests**

Run: `uv run --no-sync pytest tests/fundamentals tests/agents tests/strategies/earnings_drift tests/strategies/earnings_open tests/strategies/release_rank tests/strategies/diamonds -q`
Expected: PASS, no new warning.

- [ ] **Step 5: Commit** `fix(fundamentals): read an SEC list and its older pages as one`

---

### Task 2: The two other readers

**Files:**
- Modify: `packages/strategies/src/trading_agent_strategies/insider_trades/form4/source.py` (`_ticker_filings`), `src/trading_agent_framework/backtesting/delistings.py` (`_sec_evidence`)
- Test: `tests/strategies/insider_trades/form4/test_form4_source.py`, `tests/backtesting/test_delistings.py`

**Interfaces:**
- Consumes: `submission_pages(client, cik, recent, since)` of Task 1.
- Produces: nothing new.

- [ ] **Step 1: Write the failing tests**, each with a real `SecEdgarClient` on a fake SEC and saved files, as in Task 1

```python
def test_a_filing_that_moved_past_the_last_page_is_read_and_counted_once    # form4
    # an old list, newer pages; the moved page holds a Form 4, and the page read before the restart holds a 4/A
    assert the moved Form 4 is in source.known(...)
    assert report.ignored_forms == 1

def test_a_bankruptcy_that_moved_past_the_last_page_is_found                 # delistings
    assert EndingLookup(...)("X", LAST, CIK) == BANKRUPTCY
```

- [ ] **Step 2: Run them, see them fail**

Run: `uv run --no-sync pytest tests/strategies/insider_trades tests/backtesting/test_delistings.py -q`
Expected: 2 failed: the moved filings are missing.

- [ ] **Step 3: Implement.** Both call `submission_pages` with the list they already download. In `_ticker_filings`, `seen.add(row.accession)` moves above the count of ignored forms. In `_sec_evidence` the pages are made a list, as they are read twice.

- [ ] **Step 4: Run the tests**: same command, expected PASS. Then `grep -rn "get_submissions_page(" src packages`: only the definition and `submission_pages`.

- [ ] **Step 5: Commit** `fix: insider trades and delistings read moved SEC filings`

---

### Task 3: Proof on the real files, documents, gate

**Files:**
- Modify: `README.md` (the row of the older pages in "SEC data cache"), `src/trading_agent_framework/fundamentals/CLAUDE.md` (the bullet "An older submissions page is not immutable"), the module docstrings of `earnings_drift/event_source.py` and `insider_trades/form4/source.py` (they describe the old check)
- No script is added to the repository: the check runs once, from the scratch folder.

- [ ] **Step 1: Real check.** Copy the lists and pages of CIK 0000895421, 0000019617, 0000886982, 0000070858 and 0000831001 to a scratch folder, modification times kept (`cp -p`), never the real cache. For each of the 29 unreachable releases, read the company's events since the day before with `submission_pages`. Report the releases found and the number of downloads.
Expected: 29 of 29 found; a second pass in a new process downloads nothing; the real cache is unchanged.

- [ ] **Step 2: Documents.** README row: the list and the pages are downloaded again together when a page does not hold the number of filings the list gives, whichever is older. CLAUDE.md bullet: why (a filing on neither, no error), that reading goes through `submission_pages` only, and that the dates are no check.

- [ ] **Step 3: Full gate** as in Global Constraints, test folders in parallel. Report the numbers.

- [ ] **Step 4: `/ponytail:ponytail-review`** on the staged changes; fix every "Must fix", list the "Should fix".

- [ ] **Step 5: Commit** `docs(fundamentals): how SEC lists and pages are kept together`
