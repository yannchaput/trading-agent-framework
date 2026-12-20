# Spike: laddered re-entry after a fall -- price each false trough by rung size

Date: 2026-12-18. Status: **open, rules frozen before the dev run** (results and verdict are appended below after it; the 2008-2015 holdout stays unspent until they are).
Type: research spike (one throwaway script, no production code).
Branch: `research/fall-reentry-ladder`

## Intent

`bull_bear` and `ray_dalio` detect the *start* of a fall (VIX / VIX3M) but re-enter too late after the trough: VIX alone is back in SPY a median of 32 sessions after the low. The on/off exit variants (`2026-11-22-vix-exit-rule-spike-design.md`) failed on whipsaws because every false trough flipped 100% of the book back out.

This spike tests the opposite: a fixed ladder that buys the fall in rungs, each rung priced individually when a false trough shows through a reset, so a wrong trough costs the rung size and not the whole position.

## Goals, non-goals, anti-goals

- **Goal:** beat the fall-state baseline (see Rules) on Sharpe, total return, max drawdown, trough-to-full re-entry lag and false-rung rate, on the dev window only.
- **Goal:** keep the implementation one throwaway script, re-reading the framework's own fall signal.
- **Non-goal:** staging the exit (that was tested by `2026-11-22-vix-staged-exposure-spike.md`).
- **Non-goal:** touching `bull_bear`, `ray_dalio`, `core/regime.py` or `utils/helpers.py`. Integration is Stage 2 (see Left to the builder).
- **Anti-goal:** adding a rung, a band, a lookback or an exit rule after seeing the dev results. The rules below are frozen.

## Approaches considered

- **A -- fixed rung ladder (15 / 15 / 20 / remainder).** Primary. No parameters tuned: rung sizes and the RSI(2) threshold come from the standard mean-reversion template already used by the siblings.
- **B -- one volatility-targeted sizing arm.** Same triggers and reset, but each rung is sized to carry 20% target volatility on a 15%-of-capital nominal sleeve: `min(remaining, nominal x 0.20 / sigma20)`. The volatility of the trough usually rises, so a crash-sized rung is smaller.
- **C -- a third arm (spline-sized, A-line embedded).** Rejected: no evidence of an interaction worth a third arm, and the dev window is too short to fit one.
- **D -- no re-entry (fall state OR alone).** This is the *baseline* to beat, not a candidate. It is today's behavior: 100% out for the whole fall, back in when the fall ends.

Prior art to beat or cite:

| Study | Finding |
|---|---|
| VIX alone (`2026-11-22-vix-exit-rule-spike.md`) | +118.8% / CAGR +9.1% / max DD −14.2% / Sharpe 1.04, 11.1 switches·yr, 40% defensive (dev). Still a median 32 sessions late after the low. |
| Staged exit (`2026-11-22-vix-staged-exposure-spike.md`) | The A line at −18.9% DD was +184.0%; its 50% blend vs 25% / 75% stages is the useful finding. Staging the *way out* did not fix the *way back in*. |

The difference from every earlier sibling: here the signal is the **OR of the two framework fall signals** (not VIX alone), the rungs buy **RSI(2) dips** rather than price-reclaim tranches, the reset is anchored to the first rung's **fill price**, and one arm is **volatility sized**.

## Rules (fixed before running)

All inputs are known before the open of session t (closes up to t-1); all decisions act at t's open.

### The fall state

`fall[t] = in_market_fall(vix[:t], vix3m[:t], vixy[:t]) OR regime_by_session(sessions, spy, vix, vix3m)[t].regime == -1`.

- Both are replayed over the full loaded history (from 2003-01-01), as the framework does; a window slice therefore gets the uninterrupted reading.
- `regime_by_session` needs `RegimeParameters().min_bars = 503` sessions of warm-up; the loader guarantees it before 2008-01-02.
- Nothing chases the fall start: `fall[t]` true means the fall was already known at t's open. No intraday decision.
- `VIXY` NaN before 2011 counts as no VIXY stress (`in_market_fall` handles it).
- Why an OR: the bearish regime adds a structural signal (inverted term structure, VIX spike, below SMA, off high, +8% rebound), `in_market_fall` adds a fast-stress signal. A fall is on if either fires; the exit of the fall (for R4) is just `fall[t]` false (the framework's own "next open" answer).

### The rungs

| Rung | Trigger (in fall, closes up to t-1) | Arm A | Arm B |
|---|---|---|---|
| R1 | `rsi2(t) <= 10` and `recovered`, and no rung armed | 15% | `min(remaining, 0.15 x 0.20 / sigma20)` |
| R2 | `rsi2(t) <= 10` at position t - r1_pos >= 5, R1 held | 15% | `min(remaining, 0.15 x 0.20 / sigma20)` |
| R3 | E1 reclaim (`close(t-1) > max(close(t-6 .. t-2))`), R1 and R2 held | 20% | `min(remaining, 0.20 x 0.20 / sigma20)` |
| R4 | `fall[t]` false (fires even with zero rungs held) | remainder -> 100% | remainder -> 100% |

- `rsi2(t)` is Wilder RSI(2) (alpha 0.5) on SPY closes up to t-1.
- `sigma20(t)` is the 20-session sample standard deviation of SPY daily log returns, annualized x sqrt(252), up to t-1. Non-finite or zero sigma falls back to the nominal rung size.
- `remaining = 1 - weight`; a rung larger than `remaining` takes `remaining`.
- **One rung per session**, except R2 and R3 which may co-fire (R2 fires, then R3 is evaluated the same session). Priority on a session is R1 > R2 > R3.
- **R4 must fire even with zero rungs held**, otherwise an arm that never bought a rung stays in SHV forever after a no-rung fall.
- **The fall's first session sells everything at the open** (`e = 0` before that session's rung checks, so R1 may fire on it): the exit is the framework's fall state, the ladder is only the way back in.

### The reset

Only while at least one rung is held and `fall[t]` is true: if `close(t-1) < r1_fill`, sell **all** rungs at t's open and go back to SHV (weight 0), unarm every rung and set `recovered = False`.
- `rN_fill` is the SPY **open of the session that bought rung N** (the price the arm actually paid).
- A reset that sells rung N shows `close(t-1) < rN_fill` counts as one **false rung**.
- No rung may fire on the reset session itself (the arm waits for RSI(2) to lift back above 10).

### The recovered flag

- At the start of a fall: `recovered = True` (the first dip may be bought).
- After a reset: `recovered = False` until `rsi2 > 10` is seen again inside the fall. This blocks the churn of a reset followed by an immediate re-buy of the same dip.
- Falling out of the fall (R4) clears everything and re-arms at the next fall start.

### The book

`e[t]` in [0, 1] is the SPY weight, `1 - e[t]` held in SHV. Rebalance at the open; cost is 10 bps x `|e[t] - e[t-1]|` (the sibling spikes' `SWITCH_COST`). The overnight move is earned by the old weight, the open-to-close move by the new one, and the first session has neither overnight nor cost (the exact arithmetic of `vix_staged_spike.portfolio_exposure`).

## Evaluation (dev window only)

Rows, all on the same 10-bp cost and same window:

| Row | Exposure |
|---|---|
| SHV buy & hold | `e = 0` |
| SPY buy & hold | `e = 1` |
| VIX alone | `e = 1 - in_market_fall(...)` (the sibling's state machine) |
| Fall state (OR) alone | `e = 1 - fall` |
| Arm A | the ladder, fixed rungs |
| Arm B | the ladder, volatility-sized rungs |

Metrics: total, CAGR, max DD, Sharpe (no risk-free), Calmar, plus the trough -> 100% lag and false-rung rate.

**Drift stop before anything else:** the "VIX alone" row must reproduce +118.8% total, Sharpe 1.04, max DD −14.2% (tolerance: total ±1.0 pt, Sharpe ±0.03, drawdown ±0.5 pt). A drift means the loader no longer matches the research data; the script exits non-zero, before writing any dev pass flag.

**An arm passes only with all five:**
1. Sharpe strictly above the fall-state-OR baseline;
2. total return strictly above the fall-state-OR baseline;
3. max drawdown at least as good as −20%;
4. median trough -> 100% lag <= 10 sessions (a trough where the arm never reached 100% counts its sessions to the window end);
5. false-rung rate <= 25% (`false rungs / rungs fired`).

A trough is a `zigzag(sessions, closes, 0.08)` swing low inside the window. Lag is counted in sessions from the trough to the first session at `e = 1`.

**GO = any arm passes all five.** If both pass, take Arm A unless Arm B beats it by >= 0.05 Sharpe. On NO GO, the holdout stays unspent.

## Windows

| Window | Sessions |
|---|---|
| dev | 2016-01-04 -> 2024-12-31 |
| holdout (2008-2015, reserved) | 2008-01-02 -> 2015-12-31, run at most once, only after a GO |

The holdout is spent exactly once: guarded by a dev-pass flag and a "test done" flag written **before** the held-out run starts.

## Data and guards

- One cached parquet, `cache/regime/fall_reentry_yahoo.parquet`: Yahoo adjusted daily SPY (open/high/low/close), SHV, `^VIX`, `^VIX3M`, `VIXY`, from 2003-01-01 to 2026-11-21. Sessions are SPY sessions with a SPY close and a VIX / VIX3M close; VIXY NaN tolerant.
- `check` asserts the ladder, the RSI(2), the reset, the false-rung count, the R4-with-zero-rungs case and the 10-bp cost on synthetic sessions; it never touches the network.
- `dev` refuses to write `cache/regime/fall_reentry_dev.pass` unless GO. `test` refuses without that flag and refuses if `cache/regime/fall_reentry_test.done` exists; it writes that flag before running.

## Constraints

- Throws no production code and imports the framework read-only (`in_market_fall`, `regime_by_session`, `RegimeParameters`).
- No rule may be changed, no band added, after the dev run; the results section reports the frozen rules' output.
- No look-ahead: every series used to decide session t is a prefix or a shift of closes up to t-1. The script self-checks the E1 mask against a perturbation of later closes.
- Stage 1 only. Stage 2 (integration) is described below and not built.

## Left to the builder (Stage 2, not in scope)

If the result is a GO, integration is a separate decision:

- `packages/strategies/.../agent_bull_bear.py:206-215` and the weekday guard: the fall state must be evaluated daily, even though the strategy trades on Tuesdays. Hoisting the guard out of the fall check is a `core/`-adjacent change that needs its own design.
- `ray_dalio` would spawn a new fall/re-entry discussion; it is not implied by this spike.
- The framework's contract "nothing trades on `strategy.regime`" (`src/trading_agent_framework/core/CLAUDE.md`) must be re-opened by whoever wires the ladder: using the regime to size or gate a strategy is a new design decision, not a default.
- Sizing in production would be `spendable_cash()`-based, never a fixed fraction of paper equity, and would carry the rung logic as a state machine, not as a backtest loop.

## Results and verdict (dev, 2016-01-04 -> 2024-12-31, 2264 sessions)

**NO GO.** No arm clears the five bars; the 2008-2015 holdout stays unspent.

| Arm | Total | CAGR | Max DD | Sharpe | Calmar | Avg SPY |
|---|---|---|---|---|---|---|
| SPY | +240.9% | 14.6% | -33.7% | 0.86 | 0.43 | 100% |
| VIX alone (drift row) | +118.8% | 9.1% | -14.2% | 1.04 | 0.64 | 60.3% |
| Fall state alone (baseline) | +109.4% | 8.6% | -10.9% | 1.01 | 0.78 | 59.7% |
| Arm A (fixed rungs) | +112.1% | 8.7% | -11.7% | 1.01 | 0.75 | 61.7% |
| Arm B (volatility-targeted) | +104.4% | 8.3% | -11.8% | 0.97 | 0.70 | 61.9% |

- Drift check: VIX alone reproduces the published row exactly (+118.8% / 1.04 / -14.2%).
- Rungs (both arms, same triggers): 73 placed, 58 false (79.5%), 55 resets.
- Arm A: Sharpe and total pass (barely: +2.7 pts total, Sharpe tie at 2 decimals), MDD passes; lag (24) and false rate (79.5%) fail.
- Arm B: fails Sharpe, total, lag and false rate.
- Trough -> 100% lag (11 troughs >= 8%): 15, 63, 41, 59, 52, 4, 11, 24, 32, 7, 10; median 24, identical for both arms and the baseline.

### Reading

- **The lag bar could not move.** Only R4 (fall over) brings the weight to 100%, so "trough -> first `e = 1`" is the fall-end lag for every arm by construction. The partial rungs (at most 50%) are what the arms change, and this bar does not see them. A design flaw of the spec, noted, not fixed after the fact.
- **The dip is not the trough.** 55 resets out of 73 rungs: RSI(2) <= 10 inside a fall usually fires before the low, and the next close goes under the first rung's fill. The reset then sells at a loss.
- The ladder adds +2.7 points over 9 years against the baseline for +0.8 pt of drawdown: noise, not a fix for the late re-entry.

### Changes made during the run

- Before the first dev run: fall-start exit added to the rules (bullet in "The rungs"). Without it the arm stays 100% SPY into the fall and no rung can fire.
- After a first dev run that hit the drift stop (its table was printed): returns are now computed on the window only (first session: no overnight, no cost), as the book section already said. The script had computed them over the whole history and then sliced, which added the 2016-01-04 overnight gap (-1.6%) to every row. A bookkeeping fix that moves all rows alike; no rule changed.
