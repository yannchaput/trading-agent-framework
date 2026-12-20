# Spike: bull_bear keeps a cash reserve and spends it on QQQ panic days into its own book

Date: 2026-11-29. Status: **closed, GO on the bar** (R = 20% passes 5Y and rank-only; COVID, not judged, fails), with caveats. Type: research spike (one script, no production code).
Branch: `research/bull-bear-cash-reserve-dip` (local only, from `main` d41eef7d).

## Intent

The user's goal: "assess if bull_bear + [a rule] gives equivalent returns with less DD over the period". Here the
account holds `(1 - R)` in bull_bear's book and `R` in T-bills, and puts the reserve into the book itself while QQQ's
RSI(2) dip is on. This is overlay B of `2026-11-28-bull-bear-dip-overlay-spike-design.md` (seen there at R = 30%, as
information: +424.2% on 5Y, +693.6% on rank-only), now judged at a new R = 20%.

## Curves and data

- **Judged**: bull_bear 5Y (`2026-11-05_012455_backtesting`, 2021-09-20 to 2026-10-05) and the rank-only book
  2005-01-03 to 2026-11-24 (`cache/stress_2005/equity.csv`, column `0.098`).
- **Reported, not judged** (the user's choice: COVID is a particular period): bull_bear COVID 2020-01-02 to
  2021-05-26.
- Loaded with `bull_bear_dip_overlay_spike.curves`. QQQ and cash from the QQQ spike's cache; cash = SHV daily return,
  ^IRX / 252 before 2007-01-11 (`voltarget_dip_spike.cash_returns`), aligned on the curve's sessions.

## Rule (fixed now)

- Dip flag: QQQ RSI(2), Wilder alpha 1/2 (`voltarget_dip_spike.rsi2`), state machine `voltarget_dip_spike.dip` on the
  curve's sessions (on at < 10, off at > 70 or after 5 sessions held). The flag at the close of t decides session t+1.
- Daily return of session t+1: `(1 - R) x book + R x (book if flag(t) else cash) - 0.0010 x R x switched(t)`, where
  `switched(t)` = 1 when the flag changed at close t (the reserve moves in or out). Constant-weight daily returns
  (drift-free), as in the overlay spike; no other rebalance is charged. All rows start at 1, no opening cost.
- **Judged: R = 20%.** Info only: R = 10%, R = 30% (= overlay B, already seen), and R = 20% with one more session of
  lag (flag at t decides t+2).

## Reference rows

- bull_bear 100%.
- Fixed mix: `(1 - R)` bull_bear + `R` cash (the rule with the dip never on).
- **A line**: `w` bull_bear + `(1 - w)` cash with `w` = the rule's average book weight (`(1 - R) + R x` share of
  sessions at 100%), constant weight.

## Bar (fixed now, both judged curves, R = 20%)

(a) total return >= 90% of bull_bear 100%'s total return ("equivalent"); (b) max drawdown at least 3 points smaller
than bull_bear 100%'s (`mdd_rule >= mdd_bb + 0.03`); (c) total return > the A line's. **GO needs all three on both
judged curves.**

## Reported

Per row: total, CAGR, max DD, Sharpe, worst calendar year. Rule: sessions at 100%, dip trade count, mean book return
during dips (entry close to exit close, before and after the 20 bps round trip). A side-by-side table bull_bear 100%
vs the rule per curve.

## Known biases

- R = 30% was seen in the overlay spike (as information), which is why this test exists.
- No untouched window; the bull_bear curves are flattered (2Y flaw check; today's-listing pool for rank-only).

## Constraints

- Script `scripts/regime/bull_bear_cash_reserve_dip_spike.py`, modes `check` (R = 0 equals bull_bear; the dip never
  on equals the fixed mix; lag asserted) and `run` (once). Ruff clean. Raw output to
  `logs/bull_bear_cash_reserve_dip_run.txt`. `docs/` is git-ignored: spec and record force-added on this local branch,
  untracked before any PR, copied to the main checkout.

## Results and verdict (2026-11-29): GO on the bar, with caveats

Record: `docs/superpowers/replays/2026-11-29-bull-bear-cash-reserve-dip.md`. Run once, script at 04014b45.

| Curve | bull_bear 100% | Rule R = 20% | A line | bull_bear max DD | Rule max DD | Bar |
|---|---|---|---|---|---|---|
| 5Y (judged) | +468.5% | +448.9% | +368.5% | -25.2% | -21.6% | PASS (a, b, c) |
| rank-only (judged) | +604.4% | +722.3% | +596.2% | -78.9% | -71.6% | PASS (a, b, c) |
| COVID (not judged) | +136.9% | +93.6% | +108.9% | -37.7% | -34.3% | fails a, c |

Caveats: the gain's size swings with one session of lag (-22 points 5Y, +139 rank-only); COVID shows the loss in a
fast crash (10 dips, -2.33% each); R = 30% was seen first; no untouched window.
