# release_rank Ratings Replay Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Score 118 past weeks of earnings releases with five agents and decide, by rules fixed in advance, whether release_rank deserves to be built.

**Architecture:** One script with three commands: `prepare` (shortlists and release texts, CPU and SEC only), `run` (the agents, GPU, resumable), `score` (books, verdict, report, CPU). The agents' prompts and submit tools sit in their own module. The weekly book simulator moves out of a script that no longer imports.

**Tech Stack:** Python 3.14, uv, pandas, the repo's `AgentManager` / `SubmitRecorder`, `SecEdgarClient`.

**Spec:** `docs/superpowers/specs/2026-12-26-release-rank-replay-design.md` (local to the main checkout)

## Global Constraints

- Code lives in the worktree `.worktrees/research-release-rank` (branch `research/release-rank`). Data is read from the main checkout through `MAIN`, as the other replays do.
- **Never rebuild or write `cache/universe_history` or `data/universe`**: a 10-year backtest is reading them. Load them read-only (Task 3).
- **No agent call while that backtest runs.** Tasks 1-6 need no GPU.
- `docs/` is never `git add`ed. Results: `MAIN/docs/superpowers/replays/data/release_rank_*.jsonl`; report: `MAIN/docs/superpowers/replays/2026-12-26-release-rank.md`.
- Labels, worst to best: `poor, weak, mixed, good, excellent` = 1-5, mapped by code only. No prompt mentions the numbers, prices, or what is held.
- Release: newest 8-K with item 2.02 accepted before Tuesday 12:00 ET, at most 120 days old.
- Books: weight 0.098, rest in SHV, traded at the open of the first session after the review, cost 0.001 per dollar traded, 10 stocks, kept through rank 15.
- Script tests are not part of `uv run pytest`: run them by path. Gate on touched files: `uv run ruff check`, `uv run ruff format --check`, plus the repo's full gate before the last commit.
- Commit messages end with `Co-Authored-By: Claude Opus 5.6 <noreply@anthropic.com>`.

## Review Focus

1. A release accepted on Tuesday at 12:30 ET: invisible that week, visible the next (Task 3).
2. An 8-K without a readable exhibit 99: counted as "no text", never sent to an agent, never a failure (Task 3).
3. A true quote whose spacing, line breaks, curly quotes or dashes differ from the release: accepted (Task 2).
4. A ticker that belonged to two companies: each week uses the company of that day, for prices and filings (Task 3).
5. Fewer than 10 scored stocks: a smaller book, the rest in SHV, no crash (Task 2).

## Files

| File | Role |
|---|---|
| `scripts/bull_bear/book_sim.py` (new) | `rebalance_days`, `simulate`, `max_drawdown`, moved |
| `scripts/bull_bear/rank_only_stress.py` | imports them back |
| `scripts/replays/release_rank.py` (new) | pure rules, `prepare`, `run`, `score` |
| `scripts/replays/release_rank_agents.py` (new) | prompts, submit tools, one release through five agents |
| `scripts/replays/test_release_rank.py` (new) | all tests |

---

### Task 1: A reusable book simulator

**Files:** Create `scripts/bull_bear/book_sim.py`; modify `scripts/bull_bear/rank_only_stress.py`; create `scripts/replays/test_release_rank.py`.

**Interfaces — Produces:** `simulate(prices: dict[str, pd.DataFrame], sessions: list[date], picks: Callable[[date, set[str]], list[str]], weight: float, cost: float = 0.0005, trade_days: Collection[date] | None = None) -> pd.Series`; `max_drawdown(equity) -> tuple[float, date, date]`; `rebalance_days(sessions)`; `SLEEVE = "SHV"`.

- [ ] **Step 1: Set up.** In the worktree: `uv sync --all-packages --extra dashboard`, then `uv run pytest -q`. Expected: all pass. Report failures before going on.
- [ ] **Step 2: Write the failing test** (load modules by path with `importlib`, as `test_bull_bear_averaged_ratings.py` does)

```python
def test_simulate_trades_only_on_the_given_days():
    days = [date(2024, 1, d) for d in (2, 3, 4)]
    a = pd.DataFrame({"open": [10.0, 10.0, 20.0], "close": [10.0, 10.0, 20.0]}, index=days)
    asked = []
    def picks(day, held):
        asked.append(day)
        return ["A"]
    equity = sim.simulate({"A": a}, days, picks, weight=0.5, cost=0.0, trade_days=[days[1]])
    assert asked == [days[1]]
    assert list(equity) == [1.0, 1.0, 1.5]
```

- [ ] **Step 3:** `uv run pytest scripts/replays/test_release_rank.py -v`. Expected: FAIL, no `book_sim`.
- [ ] **Step 4: Move the three functions and `SLEEVE` unchanged** and add `trade_days`; `None` keeps `rebalance_days(sessions)`. `rank_only_stress.py` re-imports the four names, so its four importers keep working. Its own `load_data` stays broken (the Yahoo build it calls was deleted on purpose): do not repair it.
- [ ] **Step 5:** Same command. Expected: PASS.
- [ ] **Step 6: Commit** `refactor(scripts): move the weekly book simulator to its own file`

### Task 2: The rules

**Files:** Create `scripts/replays/release_rank.py`; extend the tests.

**Interfaces — Produces:**
- `LABELS = ("poor", "weak", "mixed", "good", "excellent")`, `RATERS = ("demand", "cash", "edge")`
- `quote_found(quote: str, release: str) -> bool`
- `after_skeptic(ratings: Mapping[str, str], cuts: Sequence[Mapping[str, str]], release: str) -> tuple[dict[str, str], int]` (final labels, number of refused cuts; a cut has `rater`, `label`, `quote`)
- `total(labels: Mapping[str, str]) -> int`
- `pick(scores: Mapping[str, float], order: Sequence[str], held: Collection[str], size: int = 10, keep: int = 15) -> list[str]` (`order` = momentum order, best first; a stock without a score is not eligible)

- [ ] **Step 1: Write the failing tests**

```python
RELEASE = "Revenue fell 12%\n to $3.1 billion.  We lowered our full\u2013year outlook, the company\u2019s second cut."
RATINGS = {"demand": "good", "cash": "mixed", "edge": "excellent"}

@pytest.mark.parametrize(("quote", "found"), [
    ("Revenue fell 12% to $3.1 billion", True),
    ("we lowered our full-year outlook, the company's second cut", True),
    ("Revenue fell 21% to $3.1 billion", False),
    ("Revenue", False),  # under 20 characters proves nothing
    ("", False),
])
def test_quote_found(quote, found): assert rr.quote_found(quote, RELEASE) is found

def cut(rater, label, quote="We lowered our full-year outlook"): return {"rater": rater, "label": label, "quote": quote}

def test_a_quoted_cut_lowers_the_label():
    assert rr.after_skeptic(RATINGS, [cut("demand", "poor")], RELEASE) == ({**RATINGS, "demand": "poor"}, 0)

@pytest.mark.parametrize("bad", [cut("demand", "weak", "an invented sentence, not there"), cut("cash", "good"), cut("edge", "excellent")])
def test_an_invented_quote_or_a_raise_changes_nothing(bad):
    assert rr.after_skeptic(RATINGS, [bad], RELEASE) == (RATINGS, 1)

def test_total(): assert rr.total(RATINGS) == 4 + 3 + 5

def test_pick_ranks_by_score_then_momentum():
    assert rr.pick({"A": 9, "B": 12, "C": 9}, ["C", "A", "B"], set(), size=2) == ["B", "C"]

def test_pick_keeps_a_holding_through_rank_15_only():
    order = [f"S{n:02d}" for n in range(1, 21)]
    scores = {s: 20 - n for n, s in enumerate(order)}
    assert "S15" in rr.pick(scores, order, {"S15"})
    assert "S16" not in rr.pick(scores, order, {"S16"})
    assert len(rr.pick(scores, order, {"S15"})) == 10

def test_pick_with_few_scored_stocks(): assert rr.pick({"A": 5}, ["B", "A"], {"B"}) == ["A"]
```

- [ ] **Step 2:** Run the test file. Expected: FAIL, names missing.
- [ ] **Step 3: Implement.** `quote_found` compares casefolded text with whitespace collapsed and curly quotes and dashes turned into plain ones.
- [ ] **Step 4:** Run. Expected: PASS.
- [ ] **Step 5: Commit** `feat(replays): add the release_rank scoring and holding rules`

### Task 3: `prepare` — weeks, shortlists, releases (no GPU)

**Files:** Modify `scripts/replays/release_rank.py` and the tests.

**Interfaces — Produces:**
- `newest_release(payloads: Sequence[dict], cik: str, now: datetime) -> dict | None` (keys of `sec.parse_filings`; None when older than 120 days)
- `shortlist(rows: Sequence[tuple[str, bool]], held: Collection[str], size: int = 30) -> list[str]`; a row is (listing key, too volatile for a new entry), in momentum order
- `release_rank_weeks.json`: `{"sessions_end": iso, "weeks": [{"date", "trade_day", "rows": [[key, volatile], ...first 60], "debates": {run: [key, ...]}, "books": {run: [key, ...]}, "bull": {run: {key: conviction}}, "releases": {key: accession}}]}`
- `release_rank_releases.jsonl`: `{"accession", "cik", "accepted_date", "chars", "text_ok"}`; texts stay in `MAIN/cache/sec/press_releases`

Stocks are identified by `Listing.key`, never by ticker.

- [ ] **Step 1: Write the failing tests.** Build payloads as `{"filings": {"recent": {...}}}` with `form`, `items`, `accessionNumber`, `filingDate`, `acceptanceDateTime`, `primaryDocument`.

```python
NOON = datetime(2025, 5, 6, 12, 0, tzinfo=ZoneInfo("America/New_York"))  # a Tuesday
# payload(...) helper: rows of (form, items, accession, acceptance in UTC)

def test_a_release_accepted_after_noon_waits_a_week():
    p = payload(("8-K", "2.02,9.01", "new", "2025-05-06T16:30:00.000Z"), ("8-K", "2.02", "old", "2025-02-04T21:05:00.000Z"))
    assert rr.newest_release([p], "1", NOON)["accession_number"] == "old"
    assert rr.newest_release([p], "1", NOON + timedelta(days=7))["accession_number"] == "new"

def test_only_results_filings_count(): # 8-K with item 5.02, and a 10-Q
    assert rr.newest_release([payload(("8-K", "5.02", "a", "2025-05-01T12:00:00.000Z"), ("10-Q", "", "b", "2025-05-01T12:00:00.000Z"))], "1", NOON) is None

def test_an_old_release_does_not_count():
    assert rr.newest_release([payload(("8-K", "2.02", "a", "2025-01-02T12:00:00.000Z"))], "1", NOON) is None  # 124 days

def test_older_pages_are_read():
    assert rr.newest_release([payload(), payload(("8-K", "2.02", "a", "2025-05-01T12:00:00.000Z"))], "1", NOON)["accession_number"] == "a"

def test_shortlist_lets_a_volatile_stock_stay_but_not_enter():
    rows = [("A", True), ("B", False), ("C", True), ("D", False)]
    assert rr.shortlist(rows, {"C"}, size=2) == ["B", "C"]
```

- [ ] **Step 2:** Run. Expected: FAIL.
- [ ] **Step 3: Implement the two functions,** on `sec.parse_filings(..., form="8-K", limit=1_000)`.
- [ ] **Step 4:** Run. Expected: PASS.
- [ ] **Step 5: Implement `prepare`:**
  - Environment: `v1._load_env()` from `bull_bear_bear_balance.py`, loaded by path as `bull_bear_averaged_ratings.py` does.
  - Universe, read-only: `build._load(build._load_usable(path, TOP_STOCKS), path, cache)` with `MAIN` paths. **Not** `ensure_universe_history`, which may rebuild. Stop if it returns None or a month is missing.
  - Weeks: `scored_reviews` of runs `2026-12-23_004740` and `2026-12-25_173734`; stop unless both give the same 118 dates.
  - Ranking: `month_universe`, `owner_at` for the company of the day, `read_bars` cut to that listing's own sessions, the last 300 bars before the review date with one on the previous session, `score_stock` with `max_volatility` set to infinity, then `rank`. The flag is `volatility > CONFIG["max_volatility"]`.
  - Company id: `past_records(edgar, start, end, stocks).company_id(listing, day)`.
  - Filings: `get_submissions_payload(cik, as_of=2026-12-24)` plus the pages named by `sec.older_pages(payload, since)`, read with `get_submissions_page`; wrap each page as `{"filings": {"recent": page}}`.
  - Releases are fetched with `get_press_release` for every stock that any book could need: each week's 60 rows and both debates. An empty text gives `text_ok: false`.
  - Print: weeks, distinct releases in the plain top 30 and in the debates, share without a release, share without text, length quartiles, and the plain top 10's overlap with the logged candidates.
- [ ] **Step 6: Limit the scoring work.** `needed(weeks) -> list[str]`: accessions of stocks that are in a week's `shortlist(rows, held=set())` or a debate, plus those of a volatile row that was in an earlier week's shortlist and still ranks in the first 60. Test: a volatile row never listed before is left out; the same row listed the week before is in.
- [ ] **Step 7: Run it:** `uv run python scripts/replays/release_rank.py prepare`. Expected: 118 weeks and roughly 650-800 needed releases. If the count is above 1,000, stop and tell the user.
- [ ] **Step 8: Commit** `feat(replays): prepare the weekly shortlists and releases for release_rank`

### Task 4: The five agents

**Files:** Create `scripts/replays/release_rank_agents.py` (NO `from __future__ import annotations`: tool schemas are read from real annotations); extend the tests.

**Interfaces — Consumes:** `LABELS`, `RATERS`, `after_skeptic`. **Produces:**
- `PROMPT_VERSION: str` (first 12 hex characters of the SHA-256 of all prompts and tasks)
- `class ReleaseRecorder(SubmitRecorder)` with `expect_facts()`, `expect_rating()`, `expect_cuts()`
- `submit_tools(recorder) -> dict[str, Callable]`: `submit_facts(facts: list[str])`, `submit_rating(label: str, reason: str)`, `submit_cuts(cuts: list[dict[str, str]])`
- `class Panel` with `rate(release: str, filed: str) -> dict`: `{"ok", "failed_stage", "facts", "ratings", "reasons", "cuts", "seconds"}`

- [ ] **Step 1: Write the failing tests** on the tools, no model:

```python
def test_a_rating_must_be_one_of_the_five_labels():
    recorder = agents.ReleaseRecorder(); tools = agents.submit_tools(recorder)
    recorder.expect_rating()
    assert "poor, weak, mixed, good, excellent" in tools["submit_rating"]("strong buy", "x")["error"]
    assert tools["submit_rating"]("Good", "Revenue up 20%.") == {"status": "recorded"}
    assert recorder.submission == {"label": "good", "reason": "Revenue up 20%."}

def test_no_cut_is_a_valid_answer():
    recorder = agents.ReleaseRecorder(); recorder.expect_cuts()
    assert agents.submit_tools(recorder)["submit_cuts"]([]) == {"status": "recorded"}

def test_two_cuts_of_one_rater_are_refused():
    recorder = agents.ReleaseRecorder(); recorder.expect_cuts()
    cut = {"rater": "cash", "label": "weak", "quote": "q"}
    assert "error" in agents.submit_tools(recorder)["submit_cuts"]([cut, cut])

def test_facts_need_at_least_one(): ...  # submit_facts([]) and submit_facts(["  "]) both return an error

def test_no_prompt_shows_numbers_for_labels_or_what_is_held():
    text = " ".join(agents.ALL_PROMPTS).lower()
    assert not any(word in text for word in ("held", "holding", "weight", "1 to 5", "score"))
```

- [ ] **Step 2:** Run. Expected: FAIL.
- [ ] **Step 3: Write tools and recorder.** `HandoffError` for a malformed payload only: an unknown rater or label, a duplicate rater, an empty list of facts. A raise or a bad quote is recorded as sent and settled by `after_skeptic`, so the model is not pushed into inventing. Lengths: ask for at most 20 facts of 250 characters and one-sentence reasons; accept up to 40 facts and cut longer texts. No `LengthGate`.
- [ ] **Step 4: Write the prompts.** English only. Each rater gets its own column of the spec's label table, word for word, and "mixed" also covers what the release does not state. Every label is a balance of the facts, never an absolute. Reader: facts with their period and the year-earlier figure, guidance, customers, cash, debt, share sales; no opinion; say when guidance is absent. Skeptic: may lower or leave, copies the quote exactly from the release, and submits an empty list when nothing in the release contradicts a label.
- [ ] **Step 5: Write `Panel`.** `AgentManager(LLMCredentials.from_env)`; agents `reader`, `demand`, `cash`, `edge`, `skeptic`; temperature, output cap, thinking budget and step limit from `BullBearParams()`; the submit tool in `final_tools`. Stage handling copies `_Debate.stage` of `bull_bear_anonymized.py`: one run, one forced retry, `AgentLoopError` ends the stage, `ServerDown` propagates. The reader and skeptic get the release cut at 60,000 characters; raters get only the facts and the filing date. The three raters run one after the other.
- [ ] **Step 6:** Run. Expected: PASS.
- [ ] **Step 7: Commit** `feat(replays): add the release_rank agents`

### Task 5: `run` — resumable scoring

**Files:** Modify `scripts/replays/release_rank.py` and the tests.

**Interfaces — Produces:**
- `todo(needed: Sequence[str], done: Sequence[Mapping], version: str) -> list[str]`
- `pilot_sample(needed: Sequence[str], size: int = 20) -> list[str]` (evenly spaced over the acceptance dates)
- `label_shares(lines) -> dict[str, dict[str, float]]` (per rater, over ok lines, before the skeptic)
- `release_rank_results.jsonl`: Panel's dict plus `accession`, `prompt_version`, `finished`, `labels` (after the skeptic), `refused_cuts`

- [ ] **Step 1: Write the failing tests:** `todo` skips an accession done under the same version, whether ok or failed, and repeats one done under another version; `pilot_sample` of 100 gives 20 distinct ones including the first and the last, and of 5 gives all 5; `label_shares` of labels good, good, mixed, poor gives 0.5, 0.25, 0.25 for that rater and leaves out a failed line.
- [ ] **Step 2:** Run. Expected: FAIL.
- [ ] **Step 3: Implement,** plus the command `run [--pilot] [--limit N]`: check the server before each release, append one line at a time, stop on `ServerDown` without recording. `--pilot` ends with the label shares, a warning above 70%, mean seconds per release, and the projected hours for the full run.
- [ ] **Step 4:** Run. Expected: PASS.
- [ ] **Step 5: Commit** `feat(replays): run the release_rank agents over the releases`

### Task 6: `score` — books, verdict, report

**Files:** Modify `scripts/replays/release_rank.py` and the tests.

**Interfaces — Produces:**
- `verdict(book, bull_bear, random_returns, skill) -> dict` with `beats_bull_bear`, `drop_ok`, `luck_beaten`, `skill`, `go` (rule changed 2026-12-26, see the spec)
- `average_curve(curves: Sequence[pd.Series]) -> pd.Series` (compounds the mean of the daily returns)

- [ ] **Step 1: Write the failing tests:**
  - Identical curves: `go` is False (a tie is a stop).
  - A book that meets the three conditions of the spec: `go` is True; each one missing alone: False.
  - The same book with a deeper fall than bull_bear: `drop_ok` and `go` are False.
  - `average_curve` of one curve is that curve; of +10% and -10% days it is flat.
- [ ] **Step 2:** Run. Expected: FAIL.
- [ ] **Step 3: Implement both.**
- [ ] **Step 4:** Run. Expected: PASS.
- [ ] **Step 5: Implement `score`:**
  - Refuse to run while a needed release has no result under the current `PROMPT_VERSION`. Declare the replay void when more than 5% are unscored.
  - Prices: `read_bars` per listing key cut to its own sessions, plus `SHV`; sessions are SPY's from the first trade day to 2026-12-24; `simulate(..., weight=0.098, cost=0.001, trade_days=...)`.
  - Books: (1) `pick` on `shortlist(rows, held)`; (2) `pick` on each run's debate, then `average_curve`; (3) each run's logged book, then `average_curve`; (4) `pick` on the shortlist with one equal score for all; (5) 1,000 draws of book 1 with one random score per release, seed 0.
  - Report: the verdict table for book 1, then return, CAGR and largest fall of every book. Then the non-deciding part: Spearman correlation per week at 5 and 20 sessions of the total and of the bull's conviction on the same debated stocks, with `newey_west_t` (0 and 3 lags); the same without the skeptic; by release age (up to 45 days, older); by half of the window; refused cuts; missing releases.
  - The first line says GO or STOP, for book 1 only.
- [ ] **Step 6: Prove the simulator before trusting it.** Book 3 needs no agent, so compute it now. It must land near the real runs (+81.6% and +130.2% to 2026-12-04, where cooldowns, bands and 5 bp cost differ). If either is off by more than 20 log points, stop and find out why.
- [ ] **Step 7: Full gate,** then **commit** `feat(replays): compare the release_rank books with bull_bear`

### Task 7: Pilot, full run, decision (GPU)

- [ ] **Step 1: Check that the 10-year backtest has ended** (`pgrep -af "bull_bear backtesting"` prints nothing). If it runs, stop here and tell the user.
- [ ] **Step 2: Pilot:** `uv run python scripts/replays/release_rank.py run --pilot`. Read all 20 answers against their releases: invented facts, labels that do not follow from the facts, quotes out of context.
- [ ] **Step 3: Fix prompts if needed** (a label above 70%, or errors found above) and pilot again. **Compute no return before the prompts are frozen.** Commit the final prompts.
- [ ] **Step 4: Report time and label shares to the user and get their go for the full run.** Above about 24 hours, ask before starting.
- [ ] **Step 5: Full run,** in the background: `uv run python scripts/replays/release_rank.py run`.
- [ ] **Step 6: Decide:** `uv run python scripts/replays/release_rank.py score`. Give the user the verdict as the rules produce it, luck comparison and limits included. No rule changes after this point.
- [ ] **Step 7:** Stage, run `/simplify` if the diff is over ~300 lines, then `/ponytail:ponytail-review`; fix, re-run the gate, commit. A push or PR waits for the user.
