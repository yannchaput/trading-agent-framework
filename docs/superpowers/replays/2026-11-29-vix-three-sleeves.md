# Replay record: three VIX-regime sleeves (premium, dip, trend)

Spec: `docs/superpowers/specs/2026-11-29-vix-three-sleeves-spike-design.md`. Script:
`scripts/regime/vix_three_sleeves_spike.py` (run at the commit that fixed the review findings). Run once, 2026-11-30,
sessions 2008-01-02 to 2026-11-27. Raw output: `logs/three_sleeves_{anchor,run,real}.txt`. Every window had been
seen by earlier studies: this is evidence on seen data, not an out-of-sample test.

## Verdict: NO for every row

No row beats SPY on both return and max drawdown in at least 10 of the 14 scored fall windows, and no row's median
rebound capture reaches 50%. The bar also needs a full-period return above the row's same-exposure SPY/T-bill mix
("A line"); only B2 and B2-SSO beat theirs.

## Full period

| Row | Total | CAGR | Max DD | Sharpe | Worst year | Exposure | A line total / max DD |
|---|---|---|---|---|---|---|---|
| SPY | +607.3% | +10.9% | -51.9% | 0.62 | -36.2% | 1.00 | |
| T-bills | +30.6% | +1.4% | 0.0% | | | 0 | |
| A1 (put spreads, paper) | -85.1% | -9.6% | -85.8% | -2.44 | -33.6% | 0.10 | +59.0% / -5.5% |
| A2 (also in STRESS) | -92.4% | -12.7% | -92.6% | -2.94 | -45.2% | 0.11 | +62.5% / -6.2% |
| B1 (RSI(2), RSP filter) | +52.1% | +2.2% | -12.2% | 0.47 | -4.5% | 0.09 | +58.0% / -5.3% |
| B2 (no filter) | +114.4% | +4.1% | -12.2% | 0.60 | -6.8% | 0.13 | +69.5% / -7.5% |
| B1-SSO | +88.3% | +3.4% | -22.8% | 0.39 | -8.9% | 0.19 | +90.0% / -11.0% |
| B2-SSO | +267.5% | +7.1% | -22.8% | 0.56 | -14.7% | 0.26 | +117.3% / -15.2% |
| C1 (trend, vol gate) | +229.2% | +6.5% | -34.0% | 0.42 | -23.6% | 1.17 | +776.7% / -58.5% |
| C2 (trend, not-STRESS gate) | +162.2% | +5.2% | -40.2% | 0.36 | -24.7% | 1.19 | +797.2% / -59.2% |
| P (A1+B1+C1) | -18.3% | -1.1% | -41.3% | -0.12 | -15.1% | 0.42 | +191.6% / -24.4% |
| P+K | -9.1% | -0.5% | -27.1% | -0.10 | -12.8% | 0.23 | +104.0% / -13.3% |
| R (A2+B2+C2) | -34.9% | -2.2% | -54.1% | -0.27 | -21.9% | 0.44 | +202.3% / -25.5% |
| R+K | -12.4% | -0.7% | -35.7% | -0.16 | -16.6% | 0.22 | +103.2% / -13.1% |

## The bar and the calm bonus

Windows won = beats SPY on return and max drawdown inside the window. Calm = compound return outside every window
(SPY: +695.5%).

| Row | Windows won (needs 10 of 14) | Median rebound capture | Calm | Verdict |
|---|---|---|---|---|
| A1 | 3 | -2% | -53.0% | NO |
| A2 | 2 | -3% | -53.6% | NO |
| B1 | 3 | 3% | +60.0% | NO |
| B2 | 5 | 18% | +69.7% | NO |
| B1-SSO | 3 | 5% | +138.7% | NO |
| B2-SSO | 4 | 35% | +169.8% | NO |
| C1 | 1 | 20% | +811.1% | NO |
| C2 | 2 | 25% | +555.7% | NO |
| P | 3 | 8% | +70.5% | NO |
| P+K | 3 | 6% | +39.0% | NO |
| R | 4 | 14% | +56.9% | NO |
| R+K | 3 | 7% | +33.4% | NO |

- Rebound capture is the weak point of every row: the best median is B2-SSO at 35%. In the COVID window B2-SSO
  captured 20% of the 63-session rebound, C1 11%, R 5%; in 2022 B2-SSO captured 202% and B2 100% (a slow bottom).
- Only C1 beats SPY in calm periods, with 1.17 average exposure (2x in CALM).
- The current fall (peak 2026-10-06, low 2026-11-20, not scored): SPY -4.7% / -11.5% DD; best row B1/B2 -1.1% / -6.7%;
  C1 -22.6% / -26.6%.
- Kill switch: P+K and R+K ran at half size 4,371 and 4,636 of 4,757 sessions. Sleeve A's steady loss keeps the
  drawdown beyond the 5% recovery line, so "half size" became the normal size.

## Why Sleeve A loses (exploratory, after the run; changes no verdict)

434 spreads (A1): 316 take-profit, 50 stop, 68 closed at 21 days. The frozen costs ($0.05 half spread per leg plus
Tastytrade fees, $12.20 to open and $10.20 to close per spread contract) are large next to the credit, because the
width rule (1.5% of SPY) gives narrow spreads while SPY was cheap:

| Period | Median SPY | Median width | Median credit per contract |
|---|---|---|---|
| 2008-2012 | $92 | 1 | $10 |
| 2013-2019 | $179 | 3 | $24 |
| 2020-2026 | $427 | 6 | $57 |

| A1 / A2 with | Total | Max DD |
|---|---|---|
| frozen costs | -85.1% / -92.4% | -85.8% / -92.6% |
| fees only (no half spread) | +21.0% / +19.4% | -11.0% / -18.4% |
| zero cost | +55.2% / +65.6% | -6.7% / -13.8% |

Even free, A1 (+55.2%) trails its A line (+59.0%), so costs do not decide the verdict: at this strike, width and exit
rule, selling puts earned little more than T-bills for 19 years.

## Real option bars 2024-02 to 2026-11 (Sleeve A)

| | Real bars | Model (same entries) |
|---|---|---|
| Total (A1; A2 opened the same 19) | +12.8% | +9.7% |
| Max DD | -0.9% | -1.4% |
| Sharpe | 3.61 | 2.49 |

- Entry credit real / model: median 0.83 (quartiles 0.45 to 1.01), all 19 priced entries ELEVATED. **Gate 0.80:
  passed** (narrowly; no GO row to confirm anyway).
- Coverage is poor: 19 of 58 attempted entries priced. Cause (checked on the cached bars): most skipped contracts are
  weekly expiries 39 days out that had not traded yet on the entry day (first bar days or weeks later, or never). The
  spec's "weekly Friday nearest 38 days" rule often picks contracts that are not yet listed or not yet liquid; a live
  version must pick from the listed expiries. The 19 priced entries are not a random sample, and last-trade closes of
  two legs are not simultaneous.

## Regime: is the paper's VIX regime enough?

**NO by the fixed rule, but only by one session.** On the 11 windows where all three signals have readings, medians in
sessions after the peak (first on) and after the low (last on):

| Signal | First on (median) | Last on after the low (median) |
|---|---|---|
| Paper STRESS | 14 | 11 |
| Framework `strategy.regime` bearish | 13 | 11 |
| `strategy.market_fall` | 3 | 47 |

- The paper's states: CALM 42%, ELEVATED 44%, STRESS 14% of sessions, 37.9 flips a year (very noisy).
- `market_fall` is far earlier into a fall (median 3 sessions, e.g. 1 session in 2020 at -0.4%) but stays on a median
  47 sessions after the low, which costs the rebound.
- Neither fixes the sleeves: the bar fails on returns and rebound capture, not only on timing.

## Anchor

29 SPY puts expiring 2026-12-31, strikes 585-725, bid/ask mids at the 2026-11-27 close from Tastytrade (Alpaca
refused the OPRA feed: "OPRA agreement is not signed", on both the bull_bear paper key and the live connector).
`K_ATM = 0.8433`, `SKEW = -0.8873`, RMSE 0.13 vol points; 16-delta put 675: model 5.13, mid 5.10.

## Deviations from the plan

- Anchor quotes from Tastytrade, not Alpaca (above; user's choice); expiry 12-31 because Friday 2027-01-01 is a
  holiday.
- Fixed before the run, from a branch review: Sleeve A's exposure now counts every session a spread is held (it was
  about 9% low, which lowered its A line); the run guard is written before any result prints; the `real` model run
  takes only the entries the real run could take; the credit gate uses only openable entries.
- Monthly rebalance applied at the previous close; the framework regime is compared at the same close (shifted one
  session); a signal that never turns on in a fall counts as late.
- Yahoo's ^VIX3M starts 2006-07, not 2007-12 as the spec says.

## Known biases

Modelled option prices for 2008-2026 from one anchor day; daily closes only (stops and gaps fill at the close);
weekly expiries assumed before they existed; fractional contracts; all windows seen by earlier studies.
