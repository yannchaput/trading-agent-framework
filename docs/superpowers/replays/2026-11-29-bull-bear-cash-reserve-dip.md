# bull_bear cash reserve spent on QQQ panic days into its own book: replay record

Design: `docs/superpowers/specs/2026-11-29-bull-bear-cash-reserve-dip-spike-design.md` (committed before the run,
dd9ec0fe). Script: `scripts/regime/bull_bear_cash_reserve_dip_spike.py` (`check`, `run`; committed before the run,
04014b45). Raw output: `logs/bull_bear_cash_reserve_dip_run.txt` (git-ignored). Run once.

## Question

The user's goal: does bull_bear + a rule give equivalent returns with less drawdown? The account holds 80% in
bull_bear's book and 20% in cash, and moves the reserve into the book (100%) while QQQ's RSI(2) dip is on (on < 10,
off > 70 or after 5 sessions; flag at close t decides t+1), 10 bps on the reserve moved. Drift-free daily weights.

## The bar (fixed before the run, judged on 5Y and rank-only; COVID reported only, the user's choice)

R = 20%: (a) total >= 90% of bull_bear 100%'s; (b) max DD at least 3 points smaller than bull_bear 100%'s; (c) total
> the A line (constant weight at the rule's average book weight, rest cash). GO needs all three on both.

## Results (as printed)

| Curve | Row | Total | CAGR | Max DD | Sharpe | Worst year |
|---|---|---|---|---|---|---|
| **5Y** 2021-09-20 to 2026-10-05 (judged) | bull_bear 100% | +468.5% | +41.2% | -25.2% | 1.05 | +1.6% (2021) |
| | **rule R = 20%** | **+448.9%** | +40.2% | **-21.6%** | 1.14 | +0.9% (2021) |
| | fixed 80/20 | +345.2% | +34.5% | -20.4% | 1.07 | +1.6% (2021) |
| | A line (84.0% bull_bear) | +368.5% | +35.9% | -21.4% | 1.07 | +1.7% (2021) |
| | info: R = 10% | +460.3% | +40.8% | -23.0% | 1.09 | +1.3% (2021) |
| | info: R = 30% (overlay B, seen) | +434.3% | +39.5% | -20.4% | 1.19 | +0.5% (2021) |
| | info: R = 20%, +1 session lag | +427.1% | +39.1% | -22.0% | 1.12 | -0.7% (2021) |
| **rank-only** 2005-01-03 to 2026-11-24 (judged) | bull_bear 100% | +604.4% | +9.3% | -78.9% | 0.42 | -56.9% (2008) |
| | **rule R = 20%** | **+722.3%** | +10.1% | **-71.6%** | 0.45 | -49.6% (2008) |
| | fixed 80/20 | +585.3% | +9.2% | -69.5% | 0.44 | -47.2% (2008) |
| | A line (83.7% bull_bear) | +596.2% | +9.3% | -71.4% | 0.43 | -49.1% (2008) |
| | info: R = 10% | +670.9% | +9.8% | -75.5% | 0.44 | -53.4% (2008) |
| | info: R = 30% (seen) | +754.7% | +10.3% | -67.3% | 0.47 | -45.7% (2008) |
| | info: R = 20%, +1 session lag | +861.5% | +10.9% | -70.4% | 0.47 | -51.0% (2008) |
| **COVID** 2020-01-02 to 2021-05-26 (not judged) | bull_bear 100% | +136.9% | +85.7% | -37.7% | 1.49 | +13.4% (2021) |
| | rule R = 20% | +93.6% | +60.7% | -34.3% | 1.34 | +10.1% (2021) |
| | fixed 80/20 | +105.4% | +67.6% | -31.1% | 1.49 | +11.5% (2021) |
| | A line (82.3% bull_bear) | +108.9% | +69.7% | -31.8% | 1.49 | +11.8% (2021) |

| Curve | At 100% book | Dip trades | Mean book return in a dip (after 20 bps) | (a) >= 90% | (b) DD 3 pts better | (c) > A line |
|---|---|---|---|---|---|---|
| 5Y | 250 of 1,265 sessions | 68 | +1.81% | PASS (+448.9 vs +421.6) | PASS (-21.6 vs -22.2) | PASS (+448.9 vs +368.5) |
| rank-only | 1,014 of 5,508 | 270 | +0.65% | PASS (+722.3 vs +544.0) | PASS (-71.6 vs -75.9) | PASS (+722.3 vs +596.2) |
| COVID (info) | 40 of 352 | 10 | -2.33% | fail | pass | fail |

The R = 30% rows differ slightly from overlay B's (+424.2% / +693.6%) because the move costs 10 bps here instead of
10 + 5 bps.

## Verdict: GO on the pre-registered bar (both judged curves), with caveats

- **On 5Y it is close to the user's goal**: 96% of bull_bear's return (+448.9% vs +468.5%) for a drawdown 3.6 points
  smaller (-21.6% vs -25.2%) and a higher Sharpe (1.14 vs 1.05); the timing adds +80 points over the same average
  exposure held fixed. bull_bear's own book rebounds after QQQ panic days (+2.0% on average over a dip, 68 times).
- **On rank-only it beats bull_bear outright** (+722.3% vs +604.4%), but the drawdown is still -71.6%: 7 points less
  than -78.9%, far from a usable book.
- **The size of the gain depends on the exact day.** One more session of lag moves the result -22 points on 5Y and
  +139 points on rank-only. The direction is stable (the lagged rows still pass (a) and (c) on both curves), the
  amount is noise.
- **COVID is the counter-example** (not judged, the user's choice): the dips bought a book that kept falling
  (10 trades, -2.33% each on average after costs) and the rule ends 12 points under the fixed 80/20 mix. A fast crash
  with several RSI(2) signals on the way down costs money; the rule has no protection against it.
- The pattern across R is monotone and plausible: more reserve = smaller drawdown, a little less return on 5Y.

## Limits

- R = 30% was seen first (overlay B); R = 20% sits between two information rows, so this is not a clean
  out-of-sample test. No untouched window exists for bull_bear.
- The curves are flattered (2Y flaw check; today's-listing pool for rank-only).
- Drift-free daily weights on a book curve: in the real strategy the reserve would buy the book's current holdings
  in proportion, about 68 extra in-and-out trades on 5Y; 10 bps per move is assumed, no extra slippage on the book's
  smaller names.
- One QQQ-based signal for a stock-momentum book; nothing in the rule checks the book's own condition.
