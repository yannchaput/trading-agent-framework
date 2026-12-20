# fallout_defensive_swing trailing exit Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Once the mix is up `take_profit` (+1%), keep it and sell it when its value falls `trail` under the highest
value seen, but only above the basis; check every 30 minutes.

**Architecture:** A new `peak` field in `SwingState` (store version 2, still reads 1), a pure `updated_peak` helper
and a `trail` argument in `rule.decide`; the strategy saves the peak, then decides. Then backtests of X = `trail` =
`buyback_dip` over four windows.

**Tech Stack:** Python 3.14, uv, pytest; backtests on `AlpacaBacktestData` minute bars (`ALPACA_DATA_*`).

**Spec:** `docs/superpowers/specs/2026-11-27-fallout-swing-trailing-exit-design.md`

## Global Constraints

- Paths are relative to `src/trading_agent_framework/strategies/fallout_defensive_swing/` unless they start with `tests/`.
- Values are after sell fees everywhere (`value - sell_fees`), like today's target; `basis` already holds the buy fees.
- Sell when armed and `net <= peak * (1 - trail)` and `net > basis`; `trail=None` = today's sell at the target.
- `parameters["trail"] = Decimal("0.01")`; `sleeptime = "30M"`, `iteration_start_time` stays 10:30.
- Store: `STATE_VERSION = 2`, `accepts={1, 2}`; a missing `peak` reads as `None`.
- Settlement guard first and `selling` retry unchanged; no stop-loss; cash reset unchanged.
- Project quality gate before each commit (root `CLAUDE.md`); branch `feat/fallout-trailing-exit`.

## Review Focus

- A live version-1 state file holding the mix must keep its basis (not be emptied and re-adopted at market value).
- A buy must clear `peak`, or the next cycle sells against the previous cycle's high on its first tick.
- `trail=None` must behave exactly like today (all existing rule and strategy tests unchanged).
- The peak is raised while the settlement guard holds; the sale then waits for settlement, as today.
- Value exactly at the basis holds (`>` basis, not `>=`).

---

### Task 1: The trailing rule, the saved peak, the 30-minute tick

**Files:**
- Modify: `rule.py` (`SwingState.peak`, `updated_peak`, `decide(trail=)`)
- Modify: `store.py` (version 2, accepts 1)
- Modify: `agent_fallout_defensive_swing.py` (`parameters`, `initialize`, tick, `_buy`, `_describe`)
- Modify: `CLAUDE.md` (one bullet), `README.md` (fallout rule: trailing exit, 30 minutes)
- Test: `tests/strategies/fallout_defensive_swing/test_rule.py`, `test_store.py`, `test_strategy.py`

**Interfaces:**
- Produces: `SwingState.peak: Decimal | None = None`;
  `updated_peak(state: SwingState, net_value: Decimal, take_profit: Decimal) -> Decimal | None` (HOLDING with a basis:
  `max(peak, net)` once `net >= sell_target`, else `state.peak`; other phases: `state.peak`);
  `decide(..., cash_reset_days: int | None, trail: Decimal | None) -> Action` (keyword-only).

- [ ] **Step 1: Write the failing rule tests** in `test_rule.py`. Add `"trail": None` to `_decide`'s defaults.
  Basis 768, so the target is 775.68. With `_holding()` plus `peak` (add a `peak` keyword to `_holding`):
  - `test_peak_stays_unset_below_the_target`: `updated_peak(_holding(), D("775"), D("0.01")) is None`
  - `test_peak_is_set_at_the_target`: `updated_peak(_holding(), D("776"), D("0.01")) == D("776")`
  - `test_peak_only_rises`: peak 780: net 778 -> 780, net 785 -> 785
  - `test_peak_is_untouched_in_cash`: `updated_peak(_cash(), D("900"), D("0.01")) is None`
  - `test_armed_above_the_trail_holds`: peak 780, `trail=D("0.01")`, value 773, fees 0 -> HOLD (trigger 772.20)
  - `test_armed_at_the_trail_sells`: same, value 772.20 -> SELL
  - `test_armed_under_the_trail_but_not_above_the_basis_holds`: peak 776, `trail=D("0.02")`, value 768 -> HOLD; 760 -> HOLD
  - `test_not_armed_never_sells_with_a_trail`: no peak, value 800, `trail=D("0.01")` -> HOLD
  - `test_armed_sale_still_waits_for_settlement`: peak 780, value 770, `last_sale=TODAY`, trail 1% -> HOLD
- [ ] **Step 2: Run** `uv run pytest tests/strategies/fallout_defensive_swing/test_rule.py -q`. Expected: new tests fail
  (ImportError `updated_peak` / unexpected keyword `peak`, `trail`).
- [ ] **Step 3: Implement** in `rule.py`: the field (docstring: highest value after sell fees since the mix reached
  the target, None before), `updated_peak`, and in `decide` HOLDING after the settlement guard and `selling`:
  `trail is None` -> today's rule; else SELL iff `peak is not None and net <= peak * (1 - trail) and net > basis`.
  Document `trail` in the docstring.
- [ ] **Step 4: Run** the rule tests. Expected: PASS.
- [ ] **Step 5: Write the failing store tests** in `test_store.py`: `test_round_trip` covers a state with
  `peak=D("780.5")`; `test_a_version_1_file_loads_without_a_peak`: write
  `{"version": 1, "phase": "holding", "basis": "768", "sale_prices": {}, "last_sale_session": null, "selling": false}`,
  load -> phase HOLDING, basis 768, `peak is None`. Run; expected: fail.
- [ ] **Step 6: Implement** in `store.py`: `STATE_VERSION = 2`, pass `accepts={1, 2}`, decode
  `peak=None if raw.get("peak") is None else _amount(raw["peak"])`. Run store tests; expected: PASS.
- [ ] **Step 7: Write the failing strategy tests** in `test_strategy.py` (`caplog.set_level(logging.INFO)` where logs are read):
  - rename `test_initialize_ticks_hourly_from_1030` -> `test_initialize_ticks_every_30_minutes_from_1030`, assert `"30M"`.
  - `test_a_tick_at_the_target_arms_and_saves_the_peak_without_selling`: holding, settled, value at the target ->
    no order, saved `peak` == net value, log contains `"peak"`.
  - `test_a_tick_under_the_trail_sells`: saved peak 2% above the current net value, above basis -> two sells.
  - `test_a_buy_clears_the_peak`: CASH state with a stale `peak`, dip reached -> after the buy, saved `peak is None`.
  - `test_at_the_target_on_a_later_session_sells_everything` keeps today's assertions: `_strategy` gets an optional
    `parameters: dict[str, Any] | None` passed to the strategy, and this test passes `{"trail": None}`.
  Run; expected: the new tests fail.
- [ ] **Step 8: Wire it** in `agent_fallout_defensive_swing.py`: `"trail": Decimal("0.01")` after `take_profit`
  (comment: fall under the peak that sells once the target is reached; None sells at the target);
  `sleeptime = "30M"` (docstring: every 30 minutes); in the tick, after `sell_fees`:
  `peak = updated_peak(state, value - sell_fees, take_profit)`; if it differs from `state.peak`, `state = replace(state, peak=peak)`
  and `self.store.save(state)`; pass `trail=` to `decide`; `_buy` saves `peak=None`; `_describe` in HOLDING with a
  peak: `, value after sell fees {net:.2f}, peak {peak:.2f}, sells at {peak*(1-trail):.2f} if above {basis:.2f}`
  (keep today's text when not armed or `trail` is None). Update `CLAUDE.md` (bullet: trailing exit, `peak`,
  version 2 reads 1, 30-minute tick) and the README rule paragraph.
- [ ] **Step 9: Run** the quality gate (`ruff check`, `ruff format --check`, `pyright`, `pytest --cov`,
  `interrogate -v`). Expected: green, fallout files covered.
- [ ] **Step 10: Commit** on `feat/fallout-trailing-exit`:
  `feat(fallout_defensive_swing): trailing exit after the target, 30-minute ticks`.

### Task 2: Backtests of X over four windows

**Files:**
- Create (not committed): `<scratchpad>/trail_backtests.py`, a copy of the cash-reset study script
  (`<scratchpad>/reset_backtests.py` if still there; else rebuild it from the plan
  `docs/superpowers/plans/2026-11-26-fallout-swing-cash-reset.md`, Task 2).

**Interfaces:**
- Consumes: `parameters` overrides `trail`, `buyback_dip`, `backtesting_start`, `backtesting_end`.

- [ ] **Step 1: Write the script**: arms `baseline` (`trail=None`, `buyback_dip=0.01`) and X in 0.005, 0.01, 0.015,
  0.02 (`trail = buyback_dip = X`); starts 2026-11-03, 2024-09-02, 2025-01-02, 2025-06-02, end 2026-11-25; same
  columns as the reset study (return, SPY, max DD, held at close, sales, worst sale, open at end, run) plus
  `best sale $`; `description.json` = `trail=<X|baseline> start=<date>`; write the CSV after each run.
- [ ] **Step 2: Run it** in the background (`uv run python <scratchpad>/trail_backtests.py`). Expected: 20 run
  directories, one table (about twice the old run time per run: 30-minute ticks).
- [ ] **Step 3: Report** the table to the user, one block per window, with November flagged as the window the +1% was
  picked on. The user picks X; set `trail` and `buyback_dip` defaults to it and commit that line on the same branch.
