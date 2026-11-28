# Spike: QQQ RSI(2) dip-buy sleeve as an overlay on bull_bear

Date: 2026-11-28. Status: **closed, NO** (COVID fails all three conditions; 5Y and rank-only pass by small margins). Type: research spike (one throwaway script, no
production code). Branch: `research/voltarget-dip-qqq` (local only).

## Intent

The QQQ spike (`2026-11-28-voltarget-dip-qqq-spike-design.md`) found that the RSI(2) dip carried the return and the
vol core the drawdown cut. This spike asks whether the dip alone, used as a sleeve next to bull_bear, earns more than
just holding more bull_bear, without deepening the drawdown of a 70/30 bull_bear/SHV account.

## Curves

- **5Y**: bull_bear `2026-11-05_012455_backtesting`, 2021-09-20 to 2026-10-05 (`portfolio_value`, as the canary spike).
- **COVID**: bull_bear `2026-11-09_224910_backtesting`, 2020-01-02 to 2021-05-26.
- **rank-only**: the no-LLM book 2005-01-03 to 2026-11-24, `cache/stress_2005/equity.csv`, column `0.098` (the
  weight that decided the rank-only stress verdict).

## Data

QQQ, SHV adjusted closes and `^IRX` from the QQQ spike's cache (`cache/regime/voltarget_dip_yahoo.parquet`, same
download). SHV daily return where it exists, else `^IRX(t-1) / 100 / 252` (before 2007-01-11, rank-only only). Yahoo
values are aligned on each curve's sessions (forward-filled if Yahoo lacks a session).

## Rule (fixed before running)

- **Dip signal** (unchanged from the QQQ spike, the same functions): QQQ RSI(2), Wilder, alpha 1/2, on the whole QQQ
  series; the on/off state machine (on at < 10, off at > 70 or after 5 sessions held, re-arms on the same close) runs
  on the curve's sessions starting off. The flag at the close of t decides session t+1.
- **Overlay A (judged)**: 70% bull_bear + 30% sleeve; the sleeve is QQQ over t+1 when the flag is on at t, else SHV.
  Weights are drift-free (constant-weight daily returns), so no bull_bear rebalance is charged. Each sleeve switch
  pays 5 bps per side on the sleeve: selling one ETF and buying the other = `2 x 0.0005 x 0.30` of the account.
- **Overlay B (info only)**: the sleeve goes into the bull_bear book instead of QQQ (book at 100% during a dip);
  a switch pays 10 bps on the book side and 5 bps on the SHV side, on 30% of the account.
- Info row: overlay A with one more session lag (flag at t decides t+2).
- All rows start at 1 with no opening cost.

## Reference rows

- bull_bear 100%; 70/30 bull_bear/SHV static (drift-free, so it differs slightly from the canary record's monthly
  rebalanced row, +273.5% on 5Y); **A line**: static `w` bull_bear + `(1 - w)` SHV with `w` = A's average risk weight
  (`0.7 + 0.3 x` share of sessions with the sleeve in QQQ); QQQ buy-and-hold.

## Bar (fixed now, must hold on all three curves)

(a) A's total return > the A line's; (b) A's max drawdown no more than 2 points deeper than the 70/30 static row's
(`mdd_A >= mdd_70/30 - 0.02`); (c) mean dip sleeve trade after costs > 0: QQQ return from the signal close to the exit
close minus 20 bps (four legs: sell SHV, buy QQQ, sell QQQ, buy SHV). **GO needs all three on all three curves.**

## Reported

Per row: total, CAGR, max DD, worst calendar year, average risk weight. Dip trades: count, win rate, mean. For each
15%+ drawdown trough of the bull_bear curve (`core/regime_scorecard.zigzag`, 0.15) with 63 sessions after it inside
the curve: return over those 63 sessions, overlay A vs bull_bear 100%.

## Known biases

- No held-out window exists for bull_bear: all three curves have been looked at before.
- The curves are flattered (2Y flaw check; the rank-only book trades today's-listing pool, survivorship).
- The dip rule was chosen after seeing the SPY and QQQ results (including the spent 1999-2005 QQQ window).
- The dip signal depends only on QQQ, so bar (c) is mostly the QQQ dip on three overlapping windows.

## Constraints

- Script `scripts/regime/bull_bear_dip_overlay_spike.py`, modes `check` (sleeve never on = 70/30 static, overlay B
  never on = 70/30 static, the lag asserted, the switch cost) and `run` (once). It imports the dip functions and the
  data loader from `voltarget_dip_spike.py`.
- Raw output to `logs/bull_bear_dip_overlay_run.txt` (git-ignored). `docs/` is excluded from git locally; spec and
  record are force-added on this local branch, as for the QQQ spike.

## Results and verdict (2026-11-29): NO

Record: `docs/superpowers/replays/2026-11-28-bull-bear-dip-overlay.md`. Run once, script at 126cd420.

| Curve | Overlay A | A line | 70/30 | bull_bear 100% | A max DD | 70/30 max DD | Dip trades (mean) | Bar |
|---|---|---|---|---|---|---|---|---|
| 5Y | +325.9% | +321.8% | +289.0% | +468.5% | -18.7% | -17.9% | 68 (+0.56%) | PASS |
| COVID | +80.6% | +95.3% | +90.2% | +136.9% | -31.3% | -27.6% | 10 (-1.44%) | FAIL (a, b, c) |
| rank-only | +577.1% | +567.9% | +540.8% | +604.4% | -63.7% | -63.7% | 270 (+0.19%) | PASS |

- In the 2020 crash the dip bought a falling QQQ and deepened the drawdown; where it passes, it is worth about the
  same as holding ~76% bull_bear (+4 points on 5Y, +9 points over 22 years).
- Overlay B (sleeve into the book, info only) is a different hypothesis and would need its own test.
