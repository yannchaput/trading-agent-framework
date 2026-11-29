# bull_bear + independent QQQ vol-target + dip sleeve: replay record

Design: `docs/superpowers/specs/2026-11-29-bull-bear-qqq-sleeve-spike-design.md` (committed before the run,
b3827ea7). Script: `scripts/regime/bull_bear_qqq_sleeve_spike.py` (`check`, `run`; committed before the run,
ef90dc79). Raw output: `logs/bull_bear_qqq_sleeve_run.txt` (git-ignored). Run once.

## Question

70% bull_bear + 30% sleeve running the full QQQ rule (vol-target 15% core + RSI(2) dip to 100%, own cash), monthly
rebalanced with 5 bps on dollars traded. Does it beat the same-exposure fixed mix (A line: 70% bull_bear + 30% x the
sleeve's average QQQ weight in QQQ, rest cash) and draw down less than 70% bull_bear + 30% QQQ?

## The bar (fixed before the run, all three curves)

(a) P total > A line; (b) P max DD smaller than the 70% bull_bear + 30% QQQ row's. GO needs both on all three.

## Results (as printed)

Sanity: the 5Y 70/30 cash row (+273.7%) matches the canary record's monthly-rebalanced 70/30 SHV row (+273.5%).

| Curve | Row | Total | CAGR | Max DD | Sharpe | Worst year |
|---|---|---|---|---|---|---|
| **5Y** 2021-09-20 to 2026-10-05 (sleeve avg 81.0% QQQ) | bull_bear 100% | +468.5% | +41.2% | -25.2% | 1.05 | +1.6% (2021) |
| | **P: 70% bb + 30% sleeve** | **+351.7%** | +34.9% | **-21.0%** | 1.09 | -3.2% (2022) |
| | 70% bb + 30% QQQ | +337.3% | +34.0% | -23.6% | 1.05 | -8.7% (2022) |
| | A line (24.3% QQQ) | +325.0% | +33.3% | -22.4% | 1.05 | -6.5% (2022) |
| | 70% bb + 30% cash | +273.7% | +29.9% | -18.2% | 1.06 | +1.2% (2021) |
| **COVID** 2020-01-02 to 2021-05-26 (sleeve avg 70.0%) | bull_bear 100% | +136.9% | +85.5% | -37.7% | 1.49 | +13.4% (2021) |
| | **P** | **+94.3%** | +60.9% | **-32.7%** | 1.40 | +10.7% (2021) |
| | 70% bb + 30% QQQ | +111.9% | +71.2% | -34.4% | 1.48 | +12.3% (2021) |
| | A line (21.0% QQQ) | +105.3% | +67.4% | -32.1% | 1.49 | +11.7% (2021) |
| | 70% bb + 30% cash | +89.9% | +58.3% | -27.1% | 1.51 | +10.3% (2021) |
| **rank-only** 2005-01-03 to 2026-11-24 (sleeve avg 84.9%) | bull_bear 100% | +604.4% | +9.3% | -78.9% | 0.42 | -56.9% (2008) |
| | **P** | **+984.4%** | +11.5% | **-62.8%** | 0.50 | -47.2% (2008) |
| | 70% bb + 30% QQQ | +1044.2% | +11.8% | -64.6% | 0.51 | -52.4% (2008) |
| | A line (25.5% QQQ) | +944.6% | +11.3% | -64.5% | 0.50 | -51.0% (2008) |
| | 70% bb + 30% cash | +503.9% | +8.6% | -64.1% | 0.44 | -42.5% (2008) |

| Curve | (a) P > A line | (b) P DD < 70/30 QQQ's | Result |
|---|---|---|---|
| 5Y | PASS (+351.7 vs +325.0) | PASS (-21.0 vs -23.6) | PASS |
| COVID | **FAIL (+94.3 vs +105.3)** | PASS (-32.7 vs -34.4) | FAIL |
| rank-only | PASS (+984.4 vs +944.6) | PASS (-62.8 vs -64.6) | PASS |

Info rows (not judged):

| Curve | 80/20 | 50/50 | P, sleeve +1 lag | Sleeve alone | Corr. sleeve vs bull_bear |
|---|---|---|---|---|---|
| 5Y | +389.1% (DD -22.1%) | +282.0% (-19.9%) | +351.7% (-20.9%) | +138.4% (-21.9%) | 0.63 |
| COVID | +107.9% (-34.4%) | +68.8% (-29.6%) | +94.4% (-32.8%) | +14.8% (-22.8%) | 0.65 |
| rank-only | +857.7% (-69.1%) | +1212.3% (-51.5%) | +975.9% (-63.6%) | +1412.8% (-34.4%) | 0.65 |

63 sessions after each 15%+ trough of the curve: P trails bull_bear 100% after 8 of 10 (5Y), 4 of 4 (COVID; 2020-03:
+46.9% vs +66.0%) and most rank-only troughs; it is ahead mainly where bull_bear kept falling (2008, 2011-08, 2026-06/07) and after two small 5Y troughs (2022-05, 2025-04).

## Verdict: NO

COVID fails (a): the sleeve made only +14.8% over the window while QQQ made +55.7% (its vol core stayed light through
the 2020 rebound), so P (+94.3%) is 11 points behind the same-exposure fixed mix. On the two curves that pass, P beats the A
line by +27 points (5Y) and +40 points (rank-only, 22 years) with a 2-points-smaller drawdown than 70/30 QQQ.

- **It is mostly a QQQ allocation, not a hedge.** The sleeve holds 70-85% QQQ on average and its daily returns
  correlate 0.63-0.65 with bull_bear; on rank-only, plain 70/30 QQQ (+1044.2%) beats P (+984.4%) with a drawdown only
  1.8 points deeper.
- **The re-entry pattern is unchanged**: after most bull_bear troughs, P gives up more of the bounce than it saved.
- On rank-only the sleeve alone (+1412.8%, DD -34.4%) beats every bull_bear mix: the rank-only book is weak before
  2016, so more of any QQQ leg helps there (50/50: +1212.3%).
- Unlike the dip overlay, the extra session of lag costs nothing here (the core dominates the sleeve).

## Limits

- No untouched window (1999-2005 QQQ spent; bull_bear has no holdout); the sleeve rule was chosen on 2006-2026 QQQ,
  overlapping all three curves.
- Flattered bull_bear curves (2Y flaw check; today's-listing pool for rank-only).
- Monthly rebalance only; drift between rebalances is real here (unlike the earlier drift-free overlay).
