# Spike: bull_bear plus an independent QQQ vol-target + dip sleeve

Date: 2026-11-29. Status: **closed, NO** (COVID fails (a); 5Y and rank-only pass). Type: research spike (one script, no production code).
Branch: `research/bull-bear-qqq-sleeve` (local only, from `main` d41eef7d).

## Intent

The QQQ vol-target 15% + RSI(2) dip rule passed its bar on QQQ alone (`2026-11-28-voltarget-dip-qqq-spike-design.md`);
the dip alone as a 30% overlay next to bull_bear did not (`2026-11-28-bull-bear-dip-overlay-spike-design.md`). This
spike runs the **full** QQQ rule as an independent 30% sleeve with its own cash, next to 70% bull_bear: does it
diversify bull_bear better than plain QQQ or a same-exposure fixed mix?

## Curves and data

- bull_bear 5Y (2021-09-20 to 2026-10-05), COVID (2020-01-02 to 2021-05-26), and the rank-only book 2005-01-03 to
  2026-11-24 (`cache/stress_2005/equity.csv`, column `0.098`), loaded exactly as in `bull_bear_dip_overlay_spike.py`.
- QQQ, SHV and ^IRX from the QQQ spike's cache (`cache/regime/voltarget_dip_yahoo.parquet`). Cash ("T-bills" rows and
  the sleeve's own cash) = `voltarget_dip_spike.cash_returns`: SHV daily return, ^IRX / 252 before 2007-01-11. Yahoo
  values aligned on the curve's sessions (forward-filled).

## Sleeve (unchanged rule, the same functions)

On each curve's sessions: `w = max(c, dip)` with `c` the 15% vol-target core (20-session vol, 10-point band, starting
at vt on the curve's first session) and `dip` the RSI(2) < 10 flag (off at > 70 or after 5 sessions), from
`voltarget_dip_spike.core` / `dip` / `rsi2`; the weight at the close of t earns session t+1 (close-to-close); 5 bps on
the sleeve's traded weight (`voltarget_dip_spike.portfolio`). Indicators on the whole QQQ series, state machines
started on the curve's first session.

## Portfolios (all rows start at 1, initial allocation free)

Each leg grows with its own daily return; on the **first session of each calendar month** (after that day's returns,
at its close) the legs are reset to their target weights, paying 5 bps on the dollars traded.

- **P (judged)**: 70% bull_bear + 30% sleeve.
- References: bull_bear 100%; 70% bull_bear + 30% QQQ buy-and-hold; **A line** = 70% bull_bear + `30% x w_bar` QQQ +
  rest cash, `w_bar` = the sleeve's average QQQ weight over the curve's sessions; 70% bull_bear + 30% cash.
- Info only: P at 80/20 and 50/50; P with the sleeve one session later (weight from close t earns t+2); correlation
  of the sleeve's and bull_bear's daily returns; for each 15%+ drawdown trough of the curve
  (`core/regime_scorecard.zigzag`, 0.15) with 63 sessions after it, P's and bull_bear 100%'s return over them.

## Bar (fixed now, all three curves)

(a) P's total return > the A line's; (b) P's max drawdown smaller (less deep) than the 70% bull_bear + 30% QQQ
buy-and-hold row's. **GO needs both on all three curves.**

## Reported

Per row: total, CAGR, max DD, Sharpe, worst calendar year. Sleeve: average QQQ weight, turnover.

## Known biases

- No untouched window: 1999-2005 QQQ was spent by the QQQ spike and bull_bear has no holdout.
- The bull_bear curves are flattered (2Y flaw check; the rank-only book trades today's-listing pool).
- The sleeve rule was chosen and passed on 2006-2026 QQQ data, which overlaps all three curves.

## Constraints

- Script `scripts/regime/bull_bear_qqq_sleeve_spike.py`, modes `check` (a sleeve equal to cash gives the 70/30 cash
  row; a 0 sleeve weight gives bull_bear; the sleeve's lag asserted) and `run` (once). Imports
  `voltarget_dip_spike.py` and the curve loader of `bull_bear_dip_overlay_spike.py`. Ruff clean.
- Raw output to `logs/bull_bear_qqq_sleeve_run.txt` (git-ignored). `docs/` is git-ignored: spec and record are
  force-added on this local branch and untracked before any PR.

## Results and verdict (2026-11-29): NO

Record: `docs/superpowers/replays/2026-11-29-bull-bear-qqq-sleeve.md`. Run once, script at ef90dc79.

| Curve | P | A line | 70% bb + 30% QQQ | P max DD | 70/30 QQQ max DD | Bar |
|---|---|---|---|---|---|---|
| 5Y | +351.7% | +325.0% | +337.3% | -21.0% | -23.6% | PASS |
| COVID | +94.3% | +105.3% | +111.9% | -32.7% | -34.4% | FAIL (a) |
| rank-only | +984.4% | +944.6% | +1044.2% | -62.8% | -64.6% | PASS |

The sleeve is mostly QQQ (70-85% average weight, correlation 0.63-0.65 with bull_bear); in 2020 the sleeve (+14.8%) lagged
QQQ's rebound (+55.7%) and P fell 11 points behind the fixed mix. Plain 70/30 QQQ beats P on rank-only.
