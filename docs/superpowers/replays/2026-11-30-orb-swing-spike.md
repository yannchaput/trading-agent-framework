# ORB swing spike: NO

Design and pass bar (fixed before the run): `docs/superpowers/specs/2026-11-30-orb-swing-spike-design.md`.
Scripts: `scripts/orb/orb_fetch.py` (universe, Alpaca SIP 09:30-10:30 five-minute bars, 2,737 sessions,
2016-01-04 to 2026-11-19, no retries) and `scripts/orb/orb_spike.py` (`check` = trade-path self-check).
Output: `cache/orb_spike/results.md`.

## Result

| run | total | CAGR | Sharpe | max DD | trades | win | avg R | SPY |
|---|---|---|---|---|---|---|---|---|
| development k=1 10bps | -73.7% | -17.6% | -0.66 | -75.7% | 1969 | 30% | -0.07 | +124.0% |
| development k=1 20bps | -85.8% | -24.6% | -1.02 | -86.6% | 1954 | 30% | -0.07 | +124.0% |
| development k=2 10bps | -5.2% | -0.8% | 0.02 | -38.1% | 639 | 35% | +0.03 | +124.0% |
| development k=2 20bps | -20.0% | -3.2% | -0.14 | -40.1% | 642 | 35% | +0.03 | +124.0% |
| development k=3 10bps | -13.8% | -2.1% | -0.18 | -25.0% | 308 | 37% | -0.05 | +124.0% |
| development k=3 20bps | -19.5% | -3.1% | -0.28 | -28.2% | 308 | 37% | -0.05 | +124.0% |
| holdout k=3 10bps | +43.3% | +12.8% | 1.16 | -7.5% | 159 | 38% | +0.25 | +86.3% |
| holdout k=3 20bps | +39.5% | +11.8% | 1.08 | -7.7% | 159 | 38% | +0.25 | +86.3% |
| regime Oct-Nov 2026 k=3 10bps | +3.2% | | | -4.1% | 10 | 30% | +0.47 | -6.3% |
| regime Oct-Nov 2026 k=3 20bps | +2.9% | | | -4.2% | 10 | 30% | +0.47 | -6.3% |

Correlation with bull_bear daily returns (`2026-11-05_012455`, 2021-09-20 to 2026-10-05): 0.31.

## Verdict

NO. Criterion 1 fails (development CAGR -3.1%, Sharpe -0.28 at the chosen k=3; no development row is positive
at 20 bps, and none at 10 bps either). Criterion 2 passes and 3 passes, but a rule that loses for seven years and
wins for three shows a period that suited it, not an edge; the holdout is spent and is not re-used to pick k.
The development result is flattered by the pool's survivorship (2016 lists hold about 1,400 names), so the true
figure is worse. Same conclusion as `vwap_pullback` (-43.9% 5Y): morning-breakout entries under this account's
rules (long only, whole shares, open slippage) carry no edge. Step two (stop raise frequency) is not run.

## Notes

- Quad-witching and index-rebalance days put index names at the top of the first-bar relative volume (the opening
  auction is in the 09:30 bar: IBOC 263,566 shares on 2016-03-18 against about 3,000 normally). Kept, as in the
  paper; a live scanner would see the same.
- Day 1 after 10:30 is seen through Yahoo's daily low only (see the design's known limits).
