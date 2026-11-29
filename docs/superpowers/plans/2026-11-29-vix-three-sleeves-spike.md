# VIX three-sleeves spike Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** One throwaway research script that simulates the paper's three sleeves (SPY put credit spreads, RSI(2) dips, QQQ/RSP trend), alone and combined under a VIX regime, scores them against SPY on every 8% fall since 2008, and checks Sleeve A's modelled prices against real Alpaca option bars 2024-2026.

**Architecture:** One file, `scripts/regime/vix_three_sleeves_spike.py`, in the style of `qqq_csp_spike.py` (plain functions and dicts, a `check` mode of assert-based self-checks, no pytest file). Each sleeve is a Python generator that yields one session's `(return, exposure)` and receives the kill-switch scale for that close's decisions, so the combined portfolio can drive the three sleeves in lockstep.

**Tech Stack:** Python 3.14, pandas, numpy, yfinance (already a dependency), alpaca-py `OptionHistoricalDataClient`, `core/regime_scorecard.zigzag`, `core/regime.regime_by_session`, `utils/helpers.in_market_fall`.

**Spec:** `docs/superpowers/specs/2026-11-29-vix-three-sleeves-spike-design.md` (approved; every rule value below is copied from it, the spec wins on any conflict).

## Global Constraints

- No production code, no new dependency, nothing under `src/` changes.
- Run start 2008-01-02, end = last session in the data; Yahoo download from 2006-01-01, index series forward-filled at most 5 sessions.
- Cash earns `IRX(t-1) / 100 / 252` per session.
- B and C: decide at close t, fill at open t+1, 5 bps per side; the overnight move belongs to the old holding.
- A: new spreads decided at close t from the regime of close t-1; exits checked and filled at each close on that close's mark.
- Option costs per contract per leg: $0.05/share half spread on every open and early close, $1.00 commission on opens, $0.10 clearing on opens and closes.
- Rules, thresholds, costs and variants are frozen once `run` has executed; `run` executes once (guard file).
- No Python code blocks in the spec or the record (CI formats them); `docs/` files are force-added (`git add -f`).
- Lint: `uv run ruff check scripts/regime/vix_three_sleeves_spike.py` and `uv run ruff format --check scripts/regime/vix_three_sleeves_spike.py` exit 0.

## Review Focus

- A VIX3M or IRX gap longer than 5 sessions inside the run: the regime must not silently read NaN as CALM. Expect `load()` to raise naming the first gap date (check in Task 1).
- A spread whose long strike rounds onto the short strike (tiny SPY price, `W` rounds to 0): `W = max(1, ...)` must hold, and the spread value stays within `[0, W]` (check in Task 1).
- The kill switch flipping on and off every session around exactly -10%: the 5% recovery band must stop flip-flops (check in Task 4).
- A window whose trough + 63 sessions runs past the data end (the current fall): it must be reported, never scored, and never crash on a short slice (check in Task 4).
- An entry in `real` where Alpaca has no bar for one leg on the entry day: it is skipped and counted, never priced from the other leg or from the model (check in Task 6).

---

### Task 1: Data, regime and option pricing

**Files:**
- Create: `scripts/regime/vix_three_sleeves_spike.py`

**Interfaces:**
- Produces:
  - constants `START = date(2008, 1, 2)`, `CACHE = REPO / "cache" / "regime"`, `DATA = CACHE / "three_sleeves_yahoo.parquet"`, `K_ATM = None`, `SKEW = None` (set in Task 5), `Q = 0.013`, `FLOOR = 0.5`.
  - `load() -> pd.DataFrame`: index = SPY session `date`s from 2006; columns `SPY, SPY_open, SPY_high, SPY_low, QQQ, QQQ_open, RSP, RSP_open, SSO, SSO_open, VIX, VIX3M, IRX, VIXY`. Downloads once to `DATA`. Raises `ValueError(f"gap after {d}")` if VIX, VIX3M or IRX has a gap longer than 5 sessions on or after `START`.
  - `regime(vix: float, vix3m: float) -> str`: `"STRESS"` if `vix / vix3m > 1` or `vix > 30`; else `"CALM"` if `vix < 18` and ratio `< 0.9`; else `"ELEVATED"`.
  - `bs(spot, strike, sigma, years, rate, call=False) -> tuple[float, float]` (price, delta per share; copy of `qqq_csp_spike.bs` with `Q`).
  - `vol(spot, strike, vix, k_atm, skew) -> float`: `max(FLOOR * atm, atm + skew * ln(K / S))`, `atm = k_atm * vix / 100`.
  - `put_strike(delta, spot, vix, years, rate, k_atm, skew) -> float` (bisection, as `qqq_csp_spike.strike_for`).
  - `spread_mid(spot, short_k, width, vix, years, rate, k_atm, skew) -> tuple[float, float]`: (short put mid - long put mid, short delta - long delta).
  - `expiry_for(today: date) -> date`: the Friday nearest 38 calendar days ahead with 30 <= days <= 45.

- [ ] **Step 1: Write `check()` with `check_regime`, `check_spread`, `check_expiry`, `check_gap`, and a `main()` dispatching `check|anchor|run|real`**

  - `check_regime`: `regime(25, 24) == "STRESS"`, `regime(31, 35) == "STRESS"`, `regime(15, 17.5) == "CALM"` (ratio 0.857), `regime(17, 18) == "ELEVATED"` (ratio 0.944), `regime(22, 25) == "ELEVATED"`.
  - `check_spread` (k_atm 0.9, skew -1.0, rate 0.04, 38 days): for spot in 400..800 step 50, with `short_k = put_strike(-0.16, ...)` and `width = max(1, round(0.015 * spot))`, `0 <= value <= width`; value falls as spot rises (spot +5% gives a lower value, same strikes); `put_strike` delta is within 0.001 of -0.16; at spot 30 the width is 1.
  - `check_expiry`: `expiry_for(date(2026, 11, 27))` is a Friday 30-45 days ahead and the nearest to 38 days.
  - `check_gap`: a synthetic frame with a 6-session NaN run in VIX3M after `START` makes the gap validator raise `ValueError`; a 5-session run does not. (Put the validation in `validate_gaps(df: pd.DataFrame) -> None`, called by `load()`.)

- [ ] **Step 2: Run** `uv run python scripts/regime/vix_three_sleeves_spike.py check` — expected: FAIL (`NameError` on the first missing function).

- [ ] **Step 3: Implement the Task 1 functions** (copy `bs` from `qqq_csp_spike.py` with `Q = 0.013`; yfinance `auto_adjust=True`, `["Open", "High", "Low", "Close"]` for the ETFs, `Close` for `^VIX ^VIX3M ^IRX VIXY`).

- [ ] **Step 4: Run** `check` — expected: prints `check ok`, exit 0. Run ruff check/format on the file — exit 0.

- [ ] **Step 5: Commit** `git add scripts/regime/vix_three_sleeves_spike.py && git commit -m "Spike: three sleeves data, regime and put spread pricer"`

### Task 2: Sleeve A generator (put credit spreads)

**Files:**
- Modify: `scripts/regime/vix_three_sleeves_spike.py`

**Interfaces:**
- Consumes: Task 1 pricing, `regime`.
- Produces: `sleeve_a(df: pd.DataFrame, variant: str, k_atm: float, skew: float, prices=None) -> Generator[tuple[float, float], float, None]`, `variant in {"A1", "A2"}`.
  - **Generator protocol (all sleeves):** `r, x = next(g)` gives session 0 (the first session in `df`); then each `r, x = g.send(scale)` gives the next session, where `scale` (1.0 or 0.5) applies to the decisions taken at the close of the session just yielded. Inside, per session: mark and exit at this close, yield `(sleeve return over the session, SPY-equivalent exposure at this close)`, receive `scale`, then take this close's decisions. A spread opened at close t books its opening cost in session t+1's return (shortcut, one session late).
  - `prices` is `None` for model prices, or (Task 6) a callable `prices(day, short_k, long_k, expiry) -> float | None` giving the real spread close; `None` from it means skip the entry (count it) or, for an open spread, use the last real value.
  - Return also exposes trade counts: after exhaustion the generator `return`s a dict `{"opened", "stop", "take", "dte", "skipped", "max_open_risk"}` (`max_open_risk` = the highest total open max loss / sleeve equity seen) (read via `StopIteration.value`; `drive()` in Task 4 collects it).
- Rules (spec): new spread on the first session of each week, delta -0.16, `W = max(1, round(0.015 x SPY))`, `expiry_for`; max loss per spread 5% of sleeve equity in ELEVATED, 2.5% in CALM only if VIX's 252-session rank >= 25%, A2 also in STRESS at 5% when VIX(t-1) < max VIX of the 5 sessions ending t-1; total open max loss <= 20% of sleeve equity, cut to the room left, skipped at none; all budgets x `scale`; exits first match: mid >= 3 x sold mid, mid <= 0.5 x sold mid, <= 21 days to expiry. Exposure `-n x 100 x (delta_short - delta_long) x S / equity`.

- [ ] **Step 1: Add `check_sleeve_a` to `check()`** on a synthetic 300-session frame (`check_frame(spy, vix, vix3m)` helper builds every column; IRX 4.0):
  - flat SPY 500, VIX 20, VIX3M 23 (ELEVATED): at least one spread opens, the `take` count is > 0 and `stop` is 0; total open max loss never exceeds 20% of equity (assert inside via a debug list returned in the counts dict as `"max_open_risk"`, its max <= 0.2 + 1e-9).
  - VIX 40, VIX3M 35 every session (STRESS), A1: `opened == 0` and the cumulative return equals T-bills within 1e-12 (the never-trading row).
  - SPY falling 1.5% a session for 20 sessions after an entry: `stop >= 1`.
  - Causality: run A1 on the frame, then on a copy whose SPY after session 200 is doubled; returns of sessions 0..200 are identical.

- [ ] **Step 2: Run `check`** — expected FAIL (`sleeve_a` not defined).

- [ ] **Step 3: Implement `sleeve_a`.**

- [ ] **Step 4: Run `check`** — `check ok`; ruff exit 0.

- [ ] **Step 5: Commit** `git commit -am "Spike: three sleeves Sleeve A put credit spreads"`

### Task 3: Sleeves B and C generators

**Files:**
- Modify: `scripts/regime/vix_three_sleeves_spike.py`

**Interfaces:**
- Consumes: generator protocol (Task 2), `regime`.
- Produces:
  - `rsi2(close: pd.Series) -> pd.Series` (copy of `voltarget_dip_spike.rsi2`), `atr14(df) -> pd.Series` (Wilder, SPY high/low/close).
  - `sleeve_b(df, variant: str) -> Generator[...]`, `variant in {"B1", "B2", "B1-SSO", "B2-SSO"}`; returns counts `{"trades", "rsi_exit", "time_exit", "stop_exit"}`.
  - `sleeve_c(df, variant: str) -> Generator[...]`, `variant in {"C1", "C2"}`; returns counts `{"switches"}`.
  - `held_return(prev_close, open_, close, old_w, new_w, cash_r, cost=0.0005) -> float`: one session with an open fill: `old_w x (open_/prev_close - 1)` overnight, then `new_w x (close/open_ - 1)` for the day, plus `(1 - w) x` cash on each part's uninvested share, minus `cost x |new_w - old_w|`. Shared by B and C.
  - `two_x(r: float, irx: float) -> float`: `2 x r - (irx / 100 + 0.0095) / 252`.
- Rules (spec): B entry at close RSI(2) of SPY < 10; B1 needs RSP > SMA200(RSP); both need, in STRESS, VIX(t) < the highest VIX close of the 5 sessions ending t (the window includes t, so a new 5-day high blocks the entry). Whole sleeve x `scale` into SPY (SSO for `-SSO`) at next open. Exit at close: RSI(2) > 70, 5 sessions held, SPY close <= entry fill - 2 x ATR14 at entry; no re-entry on the exit session. C: leader = higher 63-session return of QQQ/RSP; C1 holds it if close > SMA200 and 20-session vol (annualized close-to-close) < 25%, C2 if close > SMA200 and regime != STRESS; 2x via `two_x` only in CALM; weight `scale`; trades only when target (asset, leverage, scale) changes. Exposure = weight x leverage (QQQ, RSP, SPY count as 1, SSO as 2).

- [ ] **Step 1: Add `check_held_return`, `check_two_x`, `check_sleeve_b`, `check_sleeve_c`:**
  - `held_return(100, 102, 101, 1, 0, cash_r=0, cost=0)` == 0.02; `held_return(100, 102, 103, 0, 1, 0, 0)` within 1e-12 of `103/102 - 1`; cost: `held_return(100, 100, 100, 0, 1, 0)` == -0.0005.
  - `two_x(0.01, 0.0)` == `0.02 - 0.0095/252` within 1e-15.
  - B: a synthetic SPY that rises 0.5%/session then drops 3 sessions by 2% (RSI(2) < 10) then rebounds: B2 enters at the next open after the signal and exits on `rsi_exit`; a variant that keeps falling exits on `stop_exit`; a flat-after-dip variant exits on `time_exit` after 5 sessions. With RSP below its SMA200, B1 never trades and B2 does.
  - C: QQQ trending up with 10% vol and VIX 15/VIX3M 18 (CALM): C1 holds at exposure 2.0; with VIX 25/VIX3M 28 (ELEVATED) exposure 1.0; with 40% vol C1 is in cash while C2 (ELEVATED) holds.

- [ ] **Step 2: Run `check`** — expected FAIL.
- [ ] **Step 3: Implement** the Task 3 functions.
- [ ] **Step 4: Run `check`** — `check ok`; ruff exit 0.
- [ ] **Step 5: Commit** `git commit -am "Spike: three sleeves Sleeves B and C"`

### Task 4: Combined portfolio, scoring and the `run` mode

**Files:**
- Modify: `scripts/regime/vix_three_sleeves_spike.py`

**Interfaces:**
- Consumes: the three sleeve generators.
- Produces:
  - `drive(gen) -> tuple[pd.DataFrame, dict]`: runs one sleeve alone at scale 1; frame columns `ret`, `exposure` indexed by session; the dict = the generator's counts.
  - `combined(df, variants: tuple[str, str, str], kill: bool, k_atm, skew) -> pd.DataFrame` (`ret`, `exposure`, `half` bool): weights 0.4/0.3/0.3 reset at the first session of each month (5 bps on money moved between B and C, shortcut: sleeves are scale-invariant, so A's open spreads scale with its money); kill switch: from the combined equity at close t, `half` turns on at drawdown <= -10% and off when drawdown > -5%; the scale sent to every sleeve for close-t decisions is 0.5 while on.
  - `metrics(ret: pd.Series) -> dict` (copy of `voltarget_dip_spike.metrics`).
  - `a_line(row: pd.DataFrame, spy_ret: pd.Series, cash_ret: pd.Series) -> pd.Series`: `w x spy + (1 - w) x cash`, `w = row.exposure.mean()`.
  - `windows(spy: pd.Series) -> list[dict]`: `zigzag(sessions, closes, 0.08)` over the run; each fall's window = peak - 20 sessions to trough + 63 (clipped); overlaps merged; dict keys `start, peak, trough, end, scored` (`trough` = lowest SPY close in the merged window; `scored` = trough + 63 sessions exists).
  - `score(ret: pd.Series, spy_ret: pd.Series, wins: list[dict]) -> dict`: per window `{"ret", "mdd", "spy_ret", "spy_mdd", "rebound"}` (rebound = row's trough-close-to-+63 return / SPY's), plus `"won"` (count of scored windows beating SPY on both), `"needed"` (`ceil(2/3 x scored)`), `"median_rebound"`, `"calm"` (compound return outside every window) and `"spy_calm"`.
  - `go(score, full, a_line_total) -> bool`: `won >= needed and median_rebound >= 0.5 and full["total"] > a_line_total`.
  - `regime_report(df, wins) -> dict`: paper STRESS share per state, flips/yr; per window first STRESS after peak / last STRESS after trough (sessions and SPY move), the same for the framework regime (`regime_by_session` on data from 2007-12-04, bearish = `reading.regime == -1`) and `market_fall` (`in_market_fall` on the 250 sessions before each session); the "enough" verdict per the spec rule on windows where all three read.
  - `run_mode()`: refuses to start if `CACHE / "three_sleeves_run.done"` exists or `K_ATM is None`; builds every row (A1, A2, B1, B2, B1-SSO, B2-SSO, C1, C2, P, P+K, R+K, R), SPY, T-bills, A lines; prints the full-period table, the per-window table, the calm row, GO per row, the regime report and Sleeve A counts; writes the guard file; raw stdout is tee'd by the operator to `logs/`.

- [ ] **Step 1: Add `check_kill_switch`, `check_windows`, `check_score`, `check_combined_never_trading`:**
  - kill switch: a synthetic equity path -9.9%, -10.1%, -9.0%, -6%, -4.9% from the high gives `half` = F, T, T, T, F (expose the state machine as `kill_states(equity: pd.Series) -> pd.Series` and check it directly).
  - windows: a synthetic SPY with two 10% falls 30 sessions apart merges into one window; a fall whose trough is 10 sessions before the end gives `scored == False` and `score` reports it without raising.
  - score: a row identical to SPY gives `rebound == 1.0` in every scored window and `won == 0` (ties do not win).
  - combined with every sleeve in its never-trading state (STRESS frame, A1/B1 with RSP below SMA200/C1 with 40% vol) equals T-bills within 1e-9 (the rebalance moves nothing at equal returns).

- [ ] **Step 2: Run `check`** — FAIL. **Step 3: Implement.** **Step 4: Run `check`** — `check ok`; ruff exit 0.
- [ ] **Step 5: Commit** `git commit -am "Spike: three sleeves combined portfolio, scoring and run mode"`

### Task 5: `anchor` mode (calibrate K_ATM and SKEW)

**Files:**
- Modify: `scripts/regime/vix_three_sleeves_spike.py`

**Interfaces:**
- Consumes: `bs`, `load()` (SPY, VIX, IRX closes of the snapshot session).
- Produces: `implied_vol(price, spot, strike, years, rate) -> float` (bisection on `bs`, put), `anchor_mode()`.
- Behaviour (spec): `OptionHistoricalDataClient` with `AlpacaCredentials.for_data()` keys (`trading_agent_framework.config.env`); `get_option_chain(OptionChainRequest(underlying_symbol="SPY", feed=OptionsFeed.OPRA, type="put", expiration_date=<the expiry nearest 38 days from the latest completed session>, strike_price_gte=0.8 x spot, strike_price_lte=spot))`; mids from `latest_quote` (bid and ask both > 0); stop with an error if no snapshot has a quote; IV per strike with `implied_vol`; least-squares line `iv = a + b x ln(K/S)`; print session date, spot, VIX, IRX, `K_ATM = a / (VIX/100)`, `SKEW = b`, RMSE in vol points, and the 16-delta put's model price vs its mid.

- [ ] **Step 1: Add `check_implied_vol`**: `implied_vol(bs(600, 570, 0.22, 38/365, 0.04)[0], 600, 570, 38/365, 0.04)` within 1e-6 of 0.22.
- [ ] **Step 2: Run `check`** — FAIL. **Step 3: Implement.** **Step 4: Run `check`** — `check ok`.
- [ ] **Step 5: Run `uv run --env-file <the user's env file with ALPACA_DATA_API_*> python scripts/regime/vix_three_sleeves_spike.py anchor | tee logs/three_sleeves_anchor.txt`** (ask the user which env file). Expected: RMSE under about 1 vol point; if higher, stop and report before going on.
- [ ] **Step 6: Type the printed `K_ATM` and `SKEW` (4 decimals) into the constants, with a one-line comment naming the snapshot date, and commit** `git commit -am "Spike: three sleeves anchor (K_ATM, SKEW from <date> SPY chain)"`

### Task 6: `real` mode (Sleeve A on real option bars)

**Files:**
- Modify: `scripts/regime/vix_three_sleeves_spike.py`

**Interfaces:**
- Consumes: `sleeve_a(..., prices=...)` (Task 2), `drive`, `metrics`.
- Produces:
  - `occ(expiry: date, strike: float) -> str`: `f"SPY{expiry:%y%m%d}P{round(strike * 1000):08d}"`.
  - `real_expiry(friday: date, sessions: set[date]) -> date`: the Friday, or the Thursday before when the Friday is not a session.
  - `option_bars(symbols, start, end) -> dict[str, pd.Series]`: daily bar closes per contract, cached per contract under `cache/regime/three_sleeves_options/` (pattern of `scripts/earnings/short_side_spike.option_bars`).
  - `real_prices(bars) -> Callable`: the `prices` callable for `sleeve_a`; strikes rounded to the $1 grid; returns `None` when a leg has no bar that day at entry; carries the last real value for an open spread.
  - `real_mode()`: from the first 2024-02 session to the last, A1 and A2 on real prices and on model prices with the same rounded strikes; prints per-entry real/model credit (median, quartiles, by regime), sleeve total, max DD and Sharpe, real vs model, and the skipped count; prints the gate: median real/model credit < 0.80 means every GO row with Sleeve A is "GO, unconfirmed".

- [ ] **Step 1: Add `check_occ`, `check_real_expiry`, `check_real_prices_skip`:** `occ(date(2025, 4, 17), 520.0) == "SPY250417P00520000"`; `real_expiry(date(2025, 4, 18), sessions_without_that_friday) == date(2025, 4, 17)`; a `real_prices` built from bars where the long leg has no bar on the entry day returns `None`, and `sleeve_a` on it counts `skipped == 1` and opens nothing that week.
- [ ] **Step 2: Run `check`** — FAIL. **Step 3: Implement.** **Step 4: Run `check`** — `check ok`; ruff exit 0.
- [ ] **Step 5: Commit** `git commit -am "Spike: three sleeves real-bar check mode"`

### Task 7: Run once, write the record

**Files:**
- Create: `docs/superpowers/replays/2026-11-29-vix-three-sleeves.md`
- Modify: `docs/superpowers/specs/2026-11-29-vix-three-sleeves-spike-design.md` (Status line and a "Results and verdict" section)

- [ ] **Step 1: Run** `uv run python scripts/regime/vix_three_sleeves_spike.py run | tee logs/three_sleeves_run.txt` (once; the guard file exists after it).
- [ ] **Step 2: Run** `uv run --env-file <same env file> python scripts/regime/vix_three_sleeves_spike.py real | tee logs/three_sleeves_real.txt`.
- [ ] **Step 3: Write the record**: the script commit hash, the full-period table (with A lines), the per-window table, calm row, rebound capture, GO per row (with "unconfirmed" when the real-bar gate trips), the winner per the spec's tie rule, the regime report and its "enough" verdict, the real-bar numbers, and the known biases from the spec. No Python code blocks.
- [ ] **Step 4: Update the spec's Status line and add the results section (as `2026-11-28-qqq-cash-secured-puts-spike-design.md` does).**
- [ ] **Step 5: Commit** `git add -f docs/superpowers/replays/2026-11-29-vix-three-sleeves.md docs/superpowers/specs/2026-11-29-vix-three-sleeves-spike-design.md && git commit -m "Research: three VIX-regime sleeves spike record"`
- [ ] **Step 6: Save a project memory** (`vix-three-sleeves-tested.md`) with the verdict, the key numbers and the "how to apply", and add its line to `MEMORY.md`.
