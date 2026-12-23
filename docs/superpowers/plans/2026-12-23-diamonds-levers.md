# Diamonds: full positions, waiting for results, quiet SEC holidays Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Invest the whole account (38% stayed in cash), stop selling just before a company's results, and stop warning about SEC holidays.

**Architecture:** Code sizes every purchase at one full slot and the agents stop choosing weights. The deadline rule asks the SEC client whether results were published since the milestone was set. The daily filing index treats a missing day as normal, and warns only when every day is missing.

**Tech Stack:** Python 3.14, pandas, pytest, the repo's own `SecEdgarClient`.

**Spec:** `docs/superpowers/specs/2026-12-22-diamonds-in-the-rough-design.md`, changed by the decisions below (the user's, 2026-12-23). Task 4 updates it.

## Decisions

1. **Size.** A new stock is bought at `invested / max_positions` = 9.8% of the portfolio. It is then left alone, whatever its weight, and trimmed back to 20% only above 22% (`max_weight + rebalance_band`). That trim is required: the trader cannot refuse it. When cash is short, what `spendable_cash()` allows is bought, and nothing under half a slot (final review).
2. **Results date (option A).** Past its date, a holding without a verdict waits for the company's results: at most 20 sessions after the date. Once results are out, the usual 3 sessions of grace run from the later of the two dates. The researcher may still sell on any day.
3. **"Results"** means an 8-K with item 2.02 filed after the day the milestone was set. A 10-Q does not count: it often follows the previous results by a day. A company that files no such 8-K (most foreign ones) gets the full 20 sessions, as does an event that is not a results date, unless results were filed between the day it was set and its date (known limit, final review).
4. **A holding found without a record** keeps today's 3 sessions: it has no milestone to wait for.
5. **SEC holidays.** A day without index is skipped silently. If none of the last 5 has one, code warns: the SEC gives the same answer (403) when it refuses us.

Not included: cash in SHV, new selling rules, a list of SEC holidays, remembering missing days (about 30 seconds per two-year run).

## Global Constraints

- Every number in a prompt comes from `DiamondsParams`.
- No wall-clock time: "now" is `strategy.clock.now()`; filings are read with `as_of`.
- No `noqa`, `type: ignore` or `pragma: no cover`. Google docstrings. Simple functions.
- Gate: ruff check, ruff format --check, pyright 0 errors, all tests pass, coverage >= 80%, interrogate >= 80%.
- No backtest is started: the user runs it.
- Commits end with `Co-Authored-By: Claude Opus 5.6 <noreply@anthropic.com>`.

Paths: `D` = `packages/strategies/src/trading_agent_strategies/diamonds`, `T` = `tests/strategies/diamonds`.

## Review Focus

- SEC unreachable on the day a holding is overdue: it is kept and a warning is logged, never sold on a network error (Task 2).
- Results published before the milestone's date: the 3 sessions still run from the date (Task 2).
- Last purchase with too little cash for a full slot: a smaller one is sent, not an error (Task 1).
- A winner between 20% and 22%: left alone, no daily trimming (Task 1).
- SEC refuses every request: one warning per session, not silence (Task 3).

---

### Task 1: Full slots, winners run

**Files:** Modify `D/parameters.py`, `D/sheet.py`, `D/handoff.py`, `D/agent_diamonds.py`, `D/prompts.py`. Test `T/test_diamonds_sheet.py`, `T/test_diamonds_handoff.py`, `T/test_diamonds_strategy.py`, `T/test_diamonds_prompts.py`.

**Interfaces — produces:**
- `DiamondsParams.slot_weight -> float` (property): `invested / max_positions`.
- `build_sheet(wanted: Collection[str], positions, prices, equity, params) -> list[SheetLine]`.
- `Research` without `weights`: `Research.holdings` is the wanted book. `Review` and `Pick` without `target_weight`.

- [ ] **Step 1: Write the failing sheet tests** (replace the target-weight ones; `_sheet` takes a set of wanted tickers; equity $10,000, price $10)

```python
def test_a_new_stock_gets_a_full_slot() -> None:
    line = _sheet({"AAA"}, {}, {"AAA": 3})["AAA"]
    assert (line.action, line.shares, line.required_shares) == ("buy", Decimal("326.666666"), 0)

def test_a_holding_is_left_alone_whatever_its_weight_up_to_the_band() -> None:
    lines = _sheet({"LOSER", "WINNER"}, {"LOSER": 20, "WINNER": 219})
    assert {line.action for line in lines.values()} == {"leave alone"}

def test_a_winner_above_the_band_is_trimmed_to_the_largest_weight() -> None:
    line = _sheet({"AAA"}, {"AAA": 250})["AAA"]
    assert (line.action, line.shares, line.required_shares) == ("trim", 50, 50)
```

Keep the tests for a sale without a price and a purchase without a price, with sets.

- [ ] **Step 2: Write the failing hand-off and strategy tests**
  - Hand-off: remove `target_weight` from `_review` and `_pick`, the four weight cases and the "98%" case. `test_a_valid_answer_gives_the_new_book` asserts `list(research.holdings) == ["HELD", "NEW"]`; a sold holding gives `research.holdings == {}`. "At most 10" stays.
  - Strategy: a purchase in the $10,000 test account at $50 becomes `Decimal("19.6")` shares, so the sheet assertions change from 16 to 19.6. Add `test_a_purchase_is_cut_to_the_cash_that_is_left`: with $300 of buying power, asking for the sheet's shares sends an order worth at most $300 and opens the holding.
  - Prompts: `"target_weight" not in` either prompt, nor `"0.08"`.
- [ ] **Step 3:** Run `uv run pytest T -q`. Expected: the new tests FAIL.
- [ ] **Step 4: Implement**
  - `build_sheet`: held and not wanted → sell all; held and above `max_weight + rebalance_band` → trim to `max_weight`, all of it required; held → leave alone; wanted and not held → buy `slot_weight`. `target_weight` on a line is the slot for a buy, `max_weight` for a trim, the current weight when left alone.
  - `agent_diamonds.py`: pass `research.holdings`; in `_record`, sold means `symbol not in research.holdings`; log the picks and holdings without weights.
  - `handoff.py`: delete `_target_weight`, the total check and the `weight` import. "Already held" error: `"{symbol} is already held: review it instead"`.
  - Researcher prompt: replace the weight sentences with "Code gives every new stock the same share of the portfolio ({slot:.1%}) and lets winners grow up to {max_weight:.0%}: choose stocks, not sizes. Pick only what deserves a full position. When all {max_positions} slots are taken, a new stock needs a sale." Delete the last paragraph's weight sentence.
  - Trader prompt: trim is "You cannot refuse a trim: it brings a holding back to {max_weight:.0%}". Leave alone: "Do nothing."
- [ ] **Step 5:** Run `uv run pytest T -q`. Expected: PASS.
- [ ] **Step 6:** Commit `feat(diamonds): full positions sized by code, winners run`.

### Task 2: Wait for the results before the deadline rule sells

**Files:** Modify `D/parameters.py`, `D/milestones.py`, `D/tools.py`, `D/agent_diamonds.py`, `D/prompts.py`. Test `T/test_diamonds_milestones.py`, `T/test_diamonds_tools.py`, `T/test_diamonds_strategy.py`, `T/test_diamonds_parameters.py`, `T/test_diamonds_prompts.py`.

**Interfaces — produces:**
- `DiamondsParams.results_wait_sessions: int = 20` (not negative).
- `overdue(holding: Holding, today: date, params: DiamondsParams, results: date | None) -> bool`.
- `results_day(edgar: SecEdgarClient, cik: str, since: date, now: datetime) -> date | None` in `tools.py`: day of the newest results 8-K filed after `since`. It shares its lookup with `get_earnings_release`.

- [ ] **Step 1: Write the failing tests**

```python
# milestones: due Friday 2026-10-30
@pytest.mark.parametrize(("today", "results", "late"), [
    (date(2026, 11, 5), None, False),              # nothing published: wait
    (date(2026, 11, 27), None, False),             # 20 sessions after the date
    (date(2026, 11, 30), None, True),              # 21
    (date(2026, 11, 4), date(2026, 10, 20), False),  # published early: grace runs from the date
    (date(2026, 11, 5), date(2026, 10, 20), True),
    (date(2026, 11, 13), date(2026, 11, 10), False),  # published late: grace runs from the results
    (date(2026, 11, 17), date(2026, 11, 10), True),
])
def test_the_deadline_waits_for_the_results(today: date, results: date | None, late: bool) -> None: ...

# tools: 8-K 2.02 on 2025-02-01, 8-K 5.02 on 2025-05-06, 10-Q on 2025-05-07, 8-K 2.02 accepted tonight; now 2025-05-08 11:00
def test_only_results_published_since_the_milestone_count() -> None:
    assert results_day(edgar, CIK, date(2025, 1, 31), NOW) == date(2025, 2, 1)
    assert results_day(edgar, CIK, date(2025, 2, 1), NOW) is None
```

  Strategy (`_Edgar` gains `results: list[date]` and `get_submissions_payload`; the forced-sale tests that exist set `results = [date(2026, 10, 30)]`):
  - `test_a_holding_waits_for_late_results`: no results, session 2026-11-05 → no order, and the researcher sees ACME.
  - `test_a_holding_is_kept_when_the_sec_cannot_be_read`: `get_submissions_payload` raises `FundamentalsError`, session 2026-11-05 → no order, one warning naming ACME.
  - `test_a_position_without_a_record_must_be_judged_within_days` stays as it is.
- [ ] **Step 2:** Run `uv run pytest T -q`. Expected: FAIL (`overdue` takes 3 arguments, no `results_day`).
- [ ] **Step 3: Implement.** `overdue`: without results, `sessions_between(due, today) > results_wait_sessions`; with them, `sessions_between(max(due, results), today) > grace_sessions`. The strategy asks the SEC only for holdings already past `due + grace_sessions`. A holding with the milestone `_UNKNOWN_MILESTONE` passes its own `due` as `results`. A `FundamentalsError` warns and keeps the holding; a company unknown to the SEC counts as no results (final review).
- [ ] **Step 4: Prompt.** Pending: "the event has not happened yet, or its date passed and nothing is published: late results are not missed results." Automatic sale: "A holding without a verdict is sold automatically more than {grace_sessions} sessions after its results are published, or more than {results_wait_sessions} sessions after the milestone's date when none are." Add `results_wait_sessions=23` to `OTHER` and `"23"` to the numbers allowed in the prompt test.
- [ ] **Step 5:** Run `uv run pytest T -q`. Expected: PASS.
- [ ] **Step 6:** Commit `feat(diamonds): the deadline waits for the company's results`.

### Task 3: SEC holidays without warnings

**Files:** Modify `D/tools.py` (`recent_forms`). Test `T/test_diamonds_tools.py`.

- [ ] **Step 1: Write the failing tests**
  - `test_the_forms_of_the_last_sessions_exclude_today`: `len(warnings) == 0` (two days have an index, three do not).
  - `test_a_day_that_cannot_be_read_is_a_warning`: a `FundamentalsError` that is not `FundamentalsNotFoundError` for 2025-05-06 → one warning containing `2025-05-06`; the other days are returned.
  - `test_no_index_at_all_is_a_warning`: no day has an index → result `{}` and exactly one warning containing `none of the last 5 sessions`.
- [ ] **Step 2:** Run `uv run pytest T/test_diamonds_tools.py -q`. Expected: FAIL.
- [ ] **Step 3: Implement** in `recent_forms`: catch `FundamentalsNotFoundError` before `FundamentalsError` and count it; warn after the loop when every session was missing.
- [ ] **Step 4:** Run the same command. Expected: PASS.
- [ ] **Step 5:** Commit `fix(diamonds): a day the SEC is closed is not a warning`.

### Task 4: Documents and final checks

**Files:** Modify `D/CLAUDE.md`, `README.md` (the Diamonds paragraph), the spec.

- [ ] **Step 1:** `CLAUDE.md`, design rules only: code sizes positions (a model asked for weights kept them small and left cash idle); the deadline waits for results because the date is a guess; an SEC error never causes a sale.
- [ ] **Step 2:** `README.md`: "about 10% in each new stock, at most 20% as it grows, 98% in total" and the results rule in one sentence. Spec: sizing, deadline rule, settings table.
- [ ] **Step 3:** Run the whole gate, test suite in parallel parts. Expected: all green, no new warnings.
- [ ] **Step 4:** `/simplify` if the diff passes 300 lines or 10 files, then `/ponytail:ponytail-review` on the staged changes; fix every "Must fix"; run the gate again.
- [ ] **Step 5:** Commit `docs(diamonds): sizing and the results rule`. No push: that waits for the user.
