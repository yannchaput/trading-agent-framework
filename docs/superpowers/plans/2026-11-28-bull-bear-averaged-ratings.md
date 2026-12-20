# bull_bear averaged ratings replay Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** A resumable replay script that reruns bull_bear's bull, bear and judge on the 2Y run's logged reviews in three arms (two single runs, one averaged) and scores them with the frozen KEEP/DROP rule.

**Architecture:** One throwaway script in `scripts/replays/`, built like `bull_bear_anonymized.py` and reusing its `_Debate` (agents built as the strategy builds them) and `bull_bear_bear_balance.py`'s `parse_log` / `_server_up` / `_load_env`. Pure averaging and gate helpers are unit-tested; the GPU part is checked by one live review before the full run.

**Tech Stack:** Python 3.14, uv, pytest; the project's `AgentManager`, `HandoffRecorder`, `prompts`, `batch/agent_scores`.

**Spec:** `docs/superpowers/specs/2026-11-28-bull-bear-averaged-ratings-design.md`

## Global Constraints

- Source run: `logs/bull_bear/backtesting/2026-11-14_075902_backtesting`, 109 reviews (`REVIEWS_EXPECTED = 109`), every review in `reviews.jsonl` with a `debate_set` and not abandoned.
- Rating values: low = 1, medium = 2, high = 3. Label: low if mean < 1.5, high if mean > 2.5, else medium.
- The judge sees labels only, never a number; no prompt is changed (today's `BULL_SYSTEM`, `BEAR_SYSTEM`, `JUDGE_SYSTEM`, `bull_task`, `bear_task`, `judge_task`).
- Argument (and bear `concern`) from the run whose rating is nearest the mean, ties to the earliest run.
- Rule: d = A(averaged) - mean(A(single-1), A(single-2)), noise = A(single-1) - A(single-2), A = mean 20-session forward return of the judge's `in` stocks. KEEP iff mean(d) > 0 AND Newey-West t(d, 3 lags) >= 1 AND mean(d) > |mean(noise)|.
- VOID if more than 5 reviews failed (`MAX_FAILED = 5`).
- Results `docs/superpowers/replays/data/averaged_ratings_results.jsonl`, report `docs/superpowers/replays/2026-11-28-bull-bear-averaged-ratings.md`, both under `v1.MAIN` (the main checkout; `docs/` is git-excluded).
- No new dependency, no change under `src/`.

## Review Focus

- A review where one arm's judge puts no stock in: A is None for that arm, the review is left out of d and the count of such reviews is printed (test in Task 3).
- A low/high split (e.g. low, low, high -> medium): no run carries the label; the argument comes from the nearest run (tie -> earliest) and the case is flagged `split` (test in Task 1).
- A stage failing after the forced retry: the review's line is written with `ok: False` and `failed_stage` (e.g. `bull-2`), is not retried on resume, and counts toward VOID (test in Task 3 on the failed count).
- The LLM server going down mid-review: nothing is written for that review and the run stops with a message naming it (kept from the anonymized script's `ServerDown` handling).
- Resuming after a stop: reviews already in the results file are skipped, so a half-finished run continues without redoing work.

---

### Task 1: Pure averaging helpers

**Files:**
- Create: `scripts/replays/bull_bear_averaged_ratings.py` (module docstring with the frozen rule copied from the spec, constants, the helpers below)
- Test: `scripts/replays/test_bull_bear_averaged_ratings.py` (loaded with `importlib.util` like `test_bull_bear_judge_vetoes.py`; run by hand)

**Interfaces:**
- Produces:
  - `VALUE: dict[str, int]` = `{"low": 1, "medium": 2, "high": 3}`
  - `average_label(ratings: Sequence[str]) -> str`
  - `representative(ratings: Sequence[str]) -> int`: index of the run nearest the mean, ties to the lowest index
  - `averaged_cases(runs: Sequence[Mapping[str, Mapping[str, Any]]], field: str) -> dict[str, dict[str, Any]]`: `runs` is one `{symbol: case dict}` per run (case dicts as `asdict` of the submission: `conviction`/`argument` for the bull, `risk`/`concern`/`argument` for the bear); returns `{symbol: {**representative case, field: averaged label, "split": bool}}`, `split` True when no run's rating equals the label

- [ ] **Step 1: Write the failing tests**

```python
@pytest.mark.parametrize(
    ("ratings", "label"),
    [
        (("low", "low", "low"), "low"),
        (("low", "low", "medium"), "low"),
        (("low", "medium", "medium"), "medium"),
        (("low", "low", "high"), "medium"),
        (("medium", "high", "high"), "high"),
        (("low", "high", "high"), "medium"),
        (("high", "high", "high"), "high"),
    ],
)
def test_average_label(ratings, label):
    assert ar.average_label(ratings) == label


def test_representative_is_nearest_the_mean_ties_to_earliest():
    assert ar.representative(("low", "medium", "medium")) == 1  # mean 1.67
    assert ar.representative(("low", "low", "high")) == 0  # mean 1.67: low is 0.67 away, high 1.33
    assert ar.representative(("low", "high", "medium")) == 2  # mean 2: exact
    assert ar.representative(("high", "low", "medium")) == 2


def test_averaged_cases_keeps_the_representative_text_and_flags_splits():
    runs = [
        {"A": {"risk": "low", "concern": "valuation", "argument": "a1"}},
        {"A": {"risk": "low", "concern": "valuation", "argument": "a2"}},
        {"A": {"risk": "high", "concern": "fundamentals", "argument": "a3"}},
    ]
    assert ar.averaged_cases(runs, "risk") == {"A": {"risk": "medium", "concern": "valuation", "argument": "a1", "split": True}}


def test_averaged_cases_needs_every_symbol_in_every_run():
    with pytest.raises(KeyError):
        ar.averaged_cases([{"A": {"conviction": "low", "argument": "x"}}, {}], "conviction")
```

- [ ] **Step 2: Run to verify they fail**

Run: `uv run pytest scripts/replays/test_bull_bear_averaged_ratings.py -v`
Expected: FAIL (module attributes missing)

- [ ] **Step 3: Implement the three helpers and constants** (`RUN_DIR`, `REVIEWS_EXPECTED = 109`, `RESULTS`, `REPORT`, `MAX_FAILED = 5`, `ARMS = ("single-1", "single-2", "averaged")`, `vars(v1)["REVIEWS_EXPECTED"] = 109` after loading `bull_bear_bear_balance.py` as `v1`). Load `bull_bear_anonymized.py` as `anon` the same way (for `_Debate`) and re-set `vars(v1)["REVIEWS_EXPECTED"] = 109` after it, since its import sets 115.

- [ ] **Step 4: Run tests, then `uv run ruff check scripts/replays/` and `uv run ruff format --check scripts/replays/`**

Expected: all PASS, ruff exit 0

- [ ] **Step 5: Commit** `research(bull_bear): averaged ratings replay helpers`

### Task 2: One review, nine stages

**Files:**
- Modify: `scripts/replays/bull_bear_averaged_ratings.py`

**Interfaces:**
- Consumes: `averaged_cases` (Task 1); `anon._Debate` (`.params`, `.recorder`, `.stage(name, tool, task, context) -> bool`); `v1.parse_log`, `v1._server_up`, `v1._load_env`, `v1.ServerDown`
- Produces:
  - `judge_context(logged: Mapping[str, Any], bull: Mapping[str, Mapping[str, Any]], bear: Mapping[str, Mapping[str, Any]], params) -> dict[str, Any]`: the judge context built exactly as `anon.replay` builds it (fact sheet, note, `bull` {conviction, argument}, `bear` {risk, concern, argument}, `previous_verdict` when logged, constraints `max_in`, `reason_max_chars`); keys like `split` never reach it
  - `replay_review(day: str, logged: Mapping[str, Any]) -> dict[str, Any]`: one results line `{"date", "ok", "failed_stage", "bull": [3 lists], "bear": [3 lists], "averaged": {"bull": [...], "bear": [...]}, "verdicts": {arm: [...]}, "seconds"}`
  - `run(args)`: every review of the sample not yet in `RESULTS`, in date order; `--limit N` stops after N new reviews (for the timing check)

- [ ] **Step 1: Write the failing test** `test_judge_context_shows_labels_and_text_only`: given a two-stock logged context and averaged cases carrying `split`, the context's `bull` / `bear` dicts have exactly the keys `{"conviction", "argument"}` / `{"risk", "concern", "argument"}`, the labels are strings in `VALUE`, `previous_verdict` appears only for the stock that had one.

- [ ] **Step 2: Run it, expect FAIL**

- [ ] **Step 3: Implement.** `replay_review` order: bull-1, bear-1, judge single-1, bull-2, bear-2, judge single-2, bull-3, bear-3, judge averaged; each a `debate.stage` call with `recorder.expect_*` armed first, as in `anon.replay`; the first stage that fails sets `failed_stage` (`"bull-2"`, `"judge-averaged"`, ...) and returns the line with `ok` False. `run` writes one line per review (failed ones too), prints the time, `ok`, `failed_stage`, seconds and each arm's `in` list; `ServerDown` stops with nothing written for that review.

- [ ] **Step 4: Run tests and ruff** (as Task 1 Step 4). Expected: PASS, exit 0.

- [ ] **Step 5: Commit** `research(bull_bear): averaged ratings replay runner`

### Task 3: Score and report

**Files:**
- Modify: `scripts/replays/bull_bear_averaged_ratings.py`
- Test: `scripts/replays/test_bull_bear_averaged_ratings.py`

**Interfaces:**
- Consumes: Task 2's results lines; `batch.agent_scores.forward_returns`, `newey_west_t`; `batch.scores_cli.fetch_opens`
- Produces:
  - `gate(d: Sequence[float], noise: Sequence[float], t: float | None) -> list[bool]`: `[mean(d) > 0, t is not None and t >= 1, mean(d) > abs(mean(noise))]`
  - `in_return(verdicts: Sequence[Mapping[str, Any]], rows: Mapping[str, Any]) -> float | None`: mean `raw` return of the `in` symbols present in `rows`, None when none
  - `score(args)`: prints and writes the report

- [ ] **Step 1: Write failing tests**

```python
def test_gate():
    assert ar.gate([0.01, 0.02], [0.001, -0.001], 1.2) == [True, True, True]
    assert ar.gate([0.01, 0.02], [0.03, 0.03], 1.2) == [True, True, False]
    assert ar.gate([-0.01, 0.0], [0.0, 0.0], None) == [False, False, False]


def test_in_return_is_none_without_an_in_stock():
    rows = {"A": SimpleNamespace(raw=0.05), "B": SimpleNamespace(raw=-0.01)}
    assert ar.in_return([{"symbol": "A", "verdict": "in"}, {"symbol": "B", "verdict": "in"}], rows) == pytest.approx(0.02)
    assert ar.in_return([{"symbol": "A", "verdict": "out"}], rows) is None
```

- [ ] **Step 2: Run, expect FAIL**

- [ ] **Step 3: Implement `gate`, `in_return`, `score`.** `score` reports: sample size, failed count and VOID when > `MAX_FAILED`, reviews left out for a None A; for 20 and 5 sessions per-arm mean A, mean d with its NW t (lags 3 at 20, 0 at 5) and mean noise; the gate line at 20 sessions -> **KEEP** / **DROP** / **VOID**; non-gating: in-count per arm, verdict agreement of each arm with `single-1`, compounded 5-session `in` book per arm, bull high - low and bear low - high spreads of `excess` return (each single run vs the averaged labels), label distribution (single runs vs averaged), split count.

- [ ] **Step 4: Run all tests of the file, ruff check, ruff format --check, `uv run pyright scripts/replays/bull_bear_averaged_ratings.py`.** Expected: PASS, exit 0, 0 errors.

- [ ] **Step 5: Commit** `research(bull_bear): averaged ratings replay scoring`

### Task 4: Live check and full run (manual, GPU)

- [ ] **Step 1:** Check the LLM server answers (`v1._server_up` via `run`), then `uv run python scripts/replays/bull_bear_averaged_ratings.py run --limit 1`. Expected: one line `ok=True`, three `in` lists, seconds printed. Read the line: averaged labels are strings, `split` flags present.
- [ ] **Step 2:** Report the measured seconds and the projected total for 109 reviews to the user; start the full run in the background only on their go.
- [ ] **Step 3:** When it ends, `... score`; report the gate result and the non-gating tables, and save the outcome to memory.
