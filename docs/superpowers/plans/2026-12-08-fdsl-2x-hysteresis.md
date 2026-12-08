# fdsl 2x hysteresis Implementation Plan

> **Superseded.** The optional settings described here were turned into fixed rules (commit 09f7507c): a 1x fund bought under its EMA100 has no stop, a sleeve enters 2x under 20% volatility and keeps it under 25%, `buyback_days` is always 7. Kept as a record of the experiment.

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:executing-plans to implement this plan task-by-task.

**Goal:** an optional `vol_x2_entry` cap for entering 2x, then two decade backtests on top of B.

**Spec:** `docs/superpowers/specs/2026-12-08-fdsl-2x-hysteresis-design.md`

## Global Constraints

- Off by default (`vol_x2_entry` None): the tier is exactly today's.
- `read_tier` stays pure: the previous tier is an argument, never read from state inside `signals.py`.

## Review Focus

- A sleeve never planned (tier None) uses the entry cap.
- A stopped sleeve that was at 2x keeps the exit cap for its next plan.

### Task 1: Signal and strategy

**Files:** `signals.py`, `agent_fallout_defensive_swing_leveraged.py`, strategy `CLAUDE.md` rule 2; tests `test_signals.py`, `test_strategy.py`.

**Interfaces:** `SignalParams.vol_x2_entry: float | None = None`; `read_tier(frame, params, previous: int | None = None) -> Reading | None`; parameter `"vol_x2_entry": None`.

- [ ] **Step 1: failing tests** — in `test_signals.py`, on `CHOPPY_RISE` with `v` its own reading's volatility:
  `read_tier(..., SignalParams(vol_x2=v + 0.01, vol_x2_entry=v - 0.01), previous=2).tier == 2`, and `== 1` for `previous=1`
  and `previous=None`; with `vol_x2_entry=None` and `previous=1` the tier is 2. In `test_strategy.py`: with
  `vol_x2_entry=0.0`, a fresh SPY sleeve buys SPY (1x), and a saved sleeve INVESTED in SSO at tier 2 stays at 2x.
- [ ] **Step 2:** `uv run pytest tests/strategies/fallout_defensive_swing_leveraged -q` — FAIL (unknown argument).
- [ ] **Step 3:** cap = `vol_x2` when `previous == 2` or `vol_x2_entry` is None, else `vol_x2_entry`; `_plan` passes `sleeve.tier`.
- [ ] **Step 4:** full gate green.
- [ ] **Step 5:** commit `feat: fdsl vol_x2_entry, a lower volatility cap to enter 2x (off by default)`.

### Task 2: Decade backtests

- [ ] `run_levers.py decade stop_atr_below_ema=0 vol_x2_entry=0.22`, 40 s later `... vol_x2_entry=0.2`; report total, drop, Sharpe, halves (split 2021-01-04), 2022, against W1 and B; record in memory.
