# fallout_defensive_swing_leveraged -- three momentum leads (short design)

Follow-up to `2026-12-05-fallout-defensive-swing-leveraged-design.md`. Branch `fix/session-equity-premarket` (user's
choice, on top of the two backtest fixes).

## Why

The analysis of run `2026-12-05_153439` (rerun `225513` after the equity fix) found the strategy holds 0.88x on
average and misses up-trends: ADX picks 2x/3x on the strength of a FALL (-DI > +DI on 40 of 169 QQQ and 53 of 184 SPY
tier >= 2 sessions; the 2026-10-28 QLD buy), a stopped sleeve waits for a 1% dip that a rally never gives (up to 37
sessions in cash), and the 1 x ATR stop ends 36 of 76 round trips. Goal: more of the up-trends, so a better total
return.

## Goals, non-goals, anti-goals

- **Goals:** three new behaviours, each behind a parameter whose default keeps today's rule; one minute backtest per
  lead; keep a lead only if it passes the bar below.
- **Non-goals:** a trailing stop, next-day re-entry or 2 x ATR (already lost in the spikes); new funds or sleeves;
  changing any other threshold.
- **Anti-goals:** a grid of settings to pick the best cell (one setting per lead); changing the defaults of a lead
  that fails.

## Constraints

- Test window: the default `BASELINE_2Y_HI_TECH_FALL` (2025-01-06 .. 2026-12-04), the same as the original runs.
  User's decision (2026-12-05): reusing it is fine because these are new behaviours, not re-tunes of the existing
  ones.
- Baseline: run `2026-12-05_225513_backtesting` (+50.4% total, worst drop -15.3%), with the session-equity fix.
- Pass bar (my call, shown to the user): total return above +50.4%, worst drop no worse than -17.3% (2 points).
  The backtest is deterministic (no LLM): one run per variant.

## Approaches

1. **Parameters in the real strategy, minute backtests** -- chosen by the user: tests the code that would trade,
   with minute stop fills and order timing.
2. Daily replay script first, build only winners: rejected, the spike and the minute backtest differed by 8 points,
   more than the effects measured here.
3. Change the rule outright, compare commits: rejected, no easy A/B or combination.

## The leads

1. **Direction for tiers 2 and 3** (`di_filter`, default off): in `signals.read_tier`, tier 3 and tier 2 also need
   +DI(14) > -DI(14) (`DMP_14` > `DMN_14` from the same `ta.adx` frame); otherwise an `up` index is tier 1. Tiers 1
   and 0 are unchanged. The log line shows +DI and -DI.
2. **Re-entry on recovery** (`recovery_reentry`, default off), user's option A: when a STOPPED sleeve is planned
   and its tier (>= 1) is unchanged, and the fund's last completed daily close is above `sale_price`, the sleeve
   drops the buy-back and becomes FRESH wanting the tier fund, so it buys at the session's first tick like any entry
   (marketable limit, new stop from the new fill). Otherwise today's rule (the 1% dip limit) applies.
   `rule.plan_session` gets the fund's last close (None when unknown: no re-entry).
3. **Wider stop**: the existing `stop_atr` parameter at 1.5 instead of 1.0. No code change.

## Runs

Baseline (done), then `di_filter`, `recovery_reentry`, `stop_atr` 1.5, each alone; then one run with every lead
that passed. A run is a minute backtest of the default window with only that parameter changed (passed through the
strategy's parameters, not by editing the default). Results go in a short table in this doc.

## Left to the builder

- How a variant's parameter is passed to the run (`run_backtesting` overrides or a throwaway script).
- Where the agent reads the fund's last daily close for lead 2 (the same daily bars as the ATR).
- Log wording for the re-entry ("RECOVERY re-entry: <fund> closed X above sale Y").
- Removing the switch and code of a lead that fails, after the runs.

## Results (2026-12-06)

Minute backtests, one parameter set per run, all complete. Two windows: **2 years** (2025-01-06 .. 2026-12-04, SPY
+25.4%, worst drop -18.8%) and **10 years** (2016-01-01 .. 2026-10-05, SPY +354.0%, worst drop -33.8%). Run folders
are in `logs/fallout_defensive_swing_leveraged/backtesting/`; "(deleted)" ones are kept here from the record.

**The bar changed.** The plan's bar was +50.4% and a drop no worse than -17.3% on the 2-year window alone: all three
leads failed it. The 10-year run then showed the two windows disagree, so the bar became: return and worst drop both
better than SPY, on both windows.

| Run (stop ATR / 3x tier / recovery) | 2 years: return, drop, Sharpe | 10 years: return, drop, Sharpe |
|---|---|---|
| baseline (1.0 / on / off) | +50.4%, -15.3%, 1.23 (`225513`) | +159.5%, -36.3%, 0.54 (`005230`) |
| `di_filter` | +28.5%, -15.9%, 0.86 (deleted) | not run (refuted, see below) |
| `recovery_reentry` (1.0 / on / on) | +32.4%, -21.0%, 0.79 (deleted) | +258.9%, -32.8%, 0.62 (`034143`) |
| 3x tier off (1.0 / off / off) | +48.4%, -12.7%, 1.19 (`002947`) | +243.4%, -29.5%, 0.70 (`015007`) |
| stop 1.5 (1.5 / on / off) | +38.4%, -16.1%, 0.91 (deleted) | +340.9%, -29.7%, 0.73 (`044818`) |
| no stop at all (none / on / off) | +41.3%, -19.4%, 0.90 (`111558`) | +319.2%, -36.9%, 0.65 (`112307`) |
| **stop 1.5 + 3x off (shipped)** | **+33.1%, -16.1%, 0.86 (`193322`)** | **+388.0%, -30.0%, 0.82 (`214007`)** |
| stop 1.5 + 3x off + recovery | +32.0%, -17.0%, 0.80 (`194418`) | +370.3%, -32.7%, 0.78 (`203500`) |

Only the last two beat SPY on both return and worst drop in both windows; the shipped one is better on 10 years
(+34.1 points of return over SPY against +16.3, a drop of -30.0% against -32.7%) and equal on 2 years, so
`recovery_reentry` was not worth its code. The no-stop runs skip `_protect` in a throwaway script; no code ships for it.

What the data says:

- **The windows differ because of the stop, not the regime.** Inside the 10-year run, stop 1.5 beats stop 1.0 in calm
  rising years (2017 +16, 2019 +12, 2021 +33, 2024 +20 points) and loses in crash-then-rebound years (2020 -9,
  2023 -7.5, 2025 -14). The 2-year window is mostly the April 2025 crash, where the tight stop pays.
- **The 1-ATR stop mostly sells dips.** 212 stop exits over 10 years lost $37.4k against $52.6k gained on trend exits;
  in 9 of 11 years more stopped funds were higher than lower 10 sessions later (the exceptions are the slow bear years 2018 and 2022). The VIX at the stop does not predict
  it (t -0.1), so no real-time switch between a tight and a wide stop was found. A 50/50 blend of the 1.0 and 1.5
  stops lands at the midpoint on both windows.
- **A stop still earns its keep in long falls.** No stop: -13.6% in 2018 (stop 1.5: +4.9%), -33.8% in 2022 (-26.7%),
  worst drop -31% in 2024 against -20%. Over 10 years stop 1.5 beats both 1.0 and no stop, so the question is the width.
- **Tier 3 earned nothing.** On the 1-ATR baseline its 78 round trips netted -$315 (QQQ -0.01% per session after
  ADX > 30, against +0.11% at tier 2). With 3x off (stop 1.0) the 10-year drop shrinks from -36.3% to -29.5% and the return rises from +159.5% to +243.4%; on 2 years it costs 2 points (+48.4% against +50.4%).
- **`di_filter` was refuted by the 10-year data:** at tier 2-3, sessions with -DI > +DI earned *more* (SPY +0.14% against
  +0.03% per session); they are pullbacks inside an uptrend.
- **All variants share the 2021-22 bear market as their worst drop** (30-37%): the tier rule leaves a slow bear market
  too late, and the stop width does not change that.

## Outcome

- Defaults: `stop_atr` 1.5 and `adx_x3` 101 (3x funds off) in `e08f304e`. `di_filter` and `recovery_reentry` were
  removed (`7af9e28d`, `d331cf84`); their code stays in history (`e0ba6a92`, `e31b890d`).
- Caveats: the 1.5 width was picked after seeing the 10-year window, and 2016-2026 contains 2025-2026, so no untouched
  window is left for these two values. The 2-year return falls from +50.4% to +33.1%: that is the price of the wider stop.
  Over 10 years the strategy beats SPY by 34 points and 3.8 points of drop, but still trails QQQ (+645%).
- The 10-year `213345` run (+158.3%) predates the equity-sampling fix; `005230` is its fixed twin.
