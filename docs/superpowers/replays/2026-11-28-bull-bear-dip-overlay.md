# QQQ RSI(2) dip sleeve next to bull_bear: replay record

Design: `docs/superpowers/specs/2026-11-28-bull-bear-dip-overlay-spike-design.md` (committed before the run,
2755f588). Script: `scripts/regime/bull_bear_dip_overlay_spike.py` (`check`, `run`, 2026-11-29; committed before the
run, 126cd420). Raw output: `logs/bull_bear_dip_overlay_run.txt` (git-ignored). Run once.

## Question

70% bull_bear + 30% sleeve, the sleeve in QQQ over t+1 while QQQ's RSI(2) dip is on at the close of t (on < 10, off
> 70 or after 5 sessions), else SHV. Does it beat just holding more bull_bear (the A line, same average risk weight)
without a deeper drawdown than 70/30 bull_bear/SHV?

## The bar (fixed before the run, on all three curves)

(a) overlay A total > A line; (b) overlay A max DD >= 70/30 static's - 2 points; (c) mean dip trade (QQQ, entry to
exit close, less 20 bps) > 0. Drift-free daily weights, sleeve switches 2 x 5 bps on 30%, no opening cost.

## Results (as printed)

| Curve | Row | Total | CAGR | Max DD | Worst year |
|---|---|---|---|---|---|
| **5Y** 2021-09-20 to 2026-10-05 | bull_bear 100% | +468.5% | +41.2% | -25.2% | +1.6% (2021) |
| | 70/30 static | +289.0% | +30.9% | -17.9% | +1.6% (2021) |
| | A line (75.9% bull_bear) | +321.8% | +33.1% | -19.4% | +1.6% (2021) |
| | QQQ | +113.1% | +16.2% | -35.1% | -32.6% (2022) |
| | **overlay A** | **+325.9%** | +33.3% | **-18.7%** | +1.4% (2021) |
| | info: overlay B (book sleeve) | +424.2% | +38.9% | -20.5% | +0.4% (2021) |
| | info: overlay A, +1 lag | +319.3% | +32.9% | -18.8% | +1.2% (2021) |
| **COVID** 2020-01-02 to 2021-05-26 | bull_bear 100% | +136.9% | +85.7% | -37.7% | +13.4% (2021) |
| | 70/30 static | +90.2% | +58.6% | -27.6% | +10.4% (2021) |
| | A line (73.4% bull_bear) | +95.3% | +61.7% | -28.8% | +10.8% (2021) |
| | QQQ | +55.7% | +37.4% | -28.6% | +6.6% (2021) |
| | **overlay A** | **+80.6%** | +52.8% | **-31.3%** | +9.8% (2021) |
| | info: overlay B | +73.9% | +48.7% | -32.7% | +8.2% (2021) |
| | info: overlay A, +1 lag | +77.7% | +51.1% | -31.0% | +10.4% (2021) |
| **rank-only** 2005-01-03 to 2026-11-24 | bull_bear 100% | +604.4% | +9.3% | -78.9% | -56.9% (2008) |
| | 70/30 static | +540.8% | +8.9% | -63.7% | -41.9% (2008) |
| | A line (75.5% bull_bear) | +567.9% | +9.1% | -67.0% | -44.9% (2008) |
| | QQQ | +1800.2% | +14.4% | -53.4% | -41.7% (2008) |
| | **overlay A** | **+577.1%** | +9.1% | **-63.7%** | -42.0% (2008) |
| | info: overlay B | +693.6% | +9.9% | -67.7% | -46.0% (2008) |
| | info: overlay A, +1 lag | +575.0% | +9.1% | -64.6% | -46.8% (2008) |

| Curve | Sleeve in QQQ | Dip trades | Win rate | Mean trade | (a) | (b) | (c) |
|---|---|---|---|---|---|---|---|
| 5Y | 19.7% | 68 | 75% | +0.56% | PASS (+325.9 vs +321.8) | PASS (-18.7 vs -19.9 floor) | PASS |
| COVID | 11.3% | 10 | 50% | -1.44% | FAIL (+80.6 vs +95.3) | FAIL (-31.3 vs -29.6 floor) | FAIL |
| rank-only | 18.4% | 270 | 64% | +0.19% | PASS (+577.1 vs +567.9) | PASS (-63.7 vs -65.7 floor) | PASS |

After each 15%+ trough of the curve (63 sessions), overlay A trails bull_bear 100% after 10 of 10 troughs on 5Y,
4 of 4 on COVID (2020-03-18: +43.5% vs +66.0%) and most on rank-only; it is ahead only where bull_bear kept falling
(2006-06, 2008, 2011-08, 2026-06/07). That is the 30% out of the book, not the dip.

## Verdict: NO

COVID fails all three conditions: in the 2020 crash the dip fired into a falling QQQ (10 trades, half losers, mean
-1.44%) and the sleeve added drawdown (-31.3% vs -27.6% for 70/30). On the two curves that pass, the margin over the
A line is small: +4.1 points over 5 years and +9.2 points over 22 years (CAGR 9.1% both, to one decimal), i.e. the
QQQ dip sleeve is worth about the same as simply holding ~76% bull_bear.

- Information only, not judged: overlay B (the sleeve into the book) earns much more on 5Y (+424.2%) and rank-only
  (+693.6%) than the A line, but has a deeper drawdown than the bar allows on rank-only (-67.7%) and loses on COVID
  (+73.9%). It is a separate hypothesis (buy bull_bear on QQQ panics) and would need its own pre-registered test.
- The extra session of lag costs little here (-6.6, -2.9, -2.1 points): the sleeve is only 30%.

## Limits

- No held-out window for bull_bear; all three curves have been seen before, and they are flattered (2Y flaw check,
  today's-listing pool for rank-only).
- The dip rule was picked after the SPY and QQQ results.
- Drift-free weights imply a daily rebalance of the 70% that is not charged; the 70/30 row is therefore not the canary
  record's (+289.0% here vs +273.5% monthly rebalanced with costs on 5Y).
- The dip signal depends only on QQQ, so (c) is the QQQ dip over three overlapping windows; COVID's 10 trades are a
  small sample.
