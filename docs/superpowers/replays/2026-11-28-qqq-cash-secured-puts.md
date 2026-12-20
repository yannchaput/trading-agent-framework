# QQQ cash-secured puts (the wheel): replay record

Design: `docs/superpowers/specs/2026-11-28-qqq-cash-secured-puts-spike-design.md` (committed before the run,
72bdfe1b). Script: `scripts/regime/qqq_csp_spike.py` (`check`, `dev`, `test`; committed before the run, 3124b876).
Raw output: `logs/qqq_csp_dev.txt` (git-ignored). Data: `cache/regime/qqq_csp_yahoo.parquet`. **Test not run**: no
variant passed dev, so `cache/regime/qqq_csp_dev.pass` was not written and 2016-2026 stays unused for this idea.

## Question

Does selling 0.25-delta QQQ puts (cash-secured, about 30-60 days, closed at 50% of the credit), taking assignment as
the re-entry and then selling 0.30-delta calls until called away, beat a static QQQ/T-bill blend at the same average
delta, with a smaller drawdown than QQQ and few losing years? Variant G sells new puts only when VXN >= 1.2 x its
252-session median; variant U always sells.

## The bar (fixed before the run)

Per variant: (a) total > its A line (QQQ weight = the variant's average delta exposure, rest T-bills); (b) max DD
smaller than QQQ buy-and-hold's; (c) at most 3 losing calendar years on dev, 2 on test. GO needs all three on dev,
then on test. Black-Scholes, IV = 0.866 x VXN at the money, skew -0.634 per unit of ln(K/S) (fitted on the
2026-11-27 OPRA put snapshot), $0.05 half spread per share each way, $1 + $0.10 per contract.

## Results, dev 2002-01-28 to 2015-12-31 (3,508 sessions; G's gate on 18% of sessions)

| Row | Total | CAGR | Max DD | Sharpe | Worst year | Losing years | Avg delta |
|---|---|---|---|---|---|---|---|
| QQQ buy-and-hold | +215.4% | +8.6% | -53.4% | 0.47 | -41.7% | 2 | 100% |
| T-bills | +19.5% | +1.3% | 0.0% | | 0.0% | 0 | 0% |
| **G (gated)** | **+27.2%** | +1.7% | -33.6% | 0.23 | -22.9% | 1 | 9% |
| A line G (9% QQQ) | +34.8% | +2.2% | -5.2% | 1.02 | -3.0% | 2 | 9% |
| G, IV x 0.85 (info) | +10.2% | +0.7% | -36.2% | 0.12 | -26.6% | 2 | 9% |
| **U (always)** | **+28.6%** | +1.8% | -40.8% | 0.20 | -31.7% | 2 | 39% |
| A line U (39% QQQ) | +90.6% | +4.7% | -23.6% | 0.56 | -16.8% | 2 | 39% |
| U, IV x 0.85 (info) | -18.0% | -1.4% | -46.2% | -0.04 | -35.3% | 5 | 39% |

| Variant | Puts sold | Assigned | Puts closed at 50% | Calls sold | Called away | Calls closed at 50% |
|---|---|---|---|---|---|---|
| G | 53 | 3 | 50 | 16 | 3 | 13 |
| U | 190 | 15 | 174 | 62 | 15 | 47 |

Bar: G (a) FAIL (+27.2% vs +34.8%), (b) PASS, (c) PASS; U (a) FAIL (+28.6% vs +90.6%), (b) PASS, (c) PASS.
**dev: passed none.**

Per calendar year (QQQ / G / U): 2002 -37.6 / +9.6 / -16.9; 2003 +49.7 / +1.0 / +20.3; 2008 -41.7 / -22.9 / -31.7;
2009 +54.7 / +0.8 / +10.5; 2013 +36.6 / +1.9 / +8.0 (all years in the raw output).

Re-entry check (63 sessions after each QQQ 15%+ trough): U trails buy-and-hold after 9 of 12 troughs (2002-10:
+16.1% vs +33.1%; 2009-03: +10.3% vs +42.7%), G after 9 of 12 too; both are ahead only where QQQ kept falling
(the 2002-02, 2008-10 and 2008-11 troughs).

## Verdict: NO

Both variants fail (a) by a wide margin; the test window was not run.

- **The wheel keeps the downside and caps the upside.** In 2008 U lost -31.7% (QQQ -41.7%) with an average delta of
  39%; in the rebounds (2003, 2009, 2013) the 0.30-delta calls got it called away and it made a fraction of QQQ's
  gain. The A line at the same delta gets the same drawdown cut for far less give-up: +90.6% at -23.6% vs U's +28.6%
  at -40.8%.
- **The premium does not pay for it at these costs.** Even at the snapshot-anchored IV (0.866 x VXN, rich relative to
  realised vol), U earns 1.8% a year; with IV 15% cheaper it loses money (-18.0%, 5 losing years). The fixed $0.05
  half spread is a large share of a 30-day premium on QQQ's (adjusted) $25-100 price of 2002-2015.
- **Assignment is not a good re-entry here.** Assigned in the fall, the account holds shares through the rest of the
  fall (2008), then caps the bounce with calls: it trails buy-and-hold over the 63 sessions after 9 of 12 troughs.
- G (only in high-VXN stretches) is mostly in T-bills (9% average delta) and still loses to its own A line: the
  high-VXN puts were sold into 2002 and 2008, where assignment came before the bottom.

## Real account size

One contract at today's 0.25-delta put (snapshot 2026-11-27: QQQ 650.99, VXN 33.34, January 2027 expiry): strike
about 607, so $60,700 of cash per contract. The script prints this line for the last dev session (2015-12-31,
adjusted price: $9,884), which is not today's size.

## Limits

- Modelled prices from one snapshot's IV-to-VXN ratio and skew, applied to 2002-2015; real QQQ option history (not
  used) would differ, notably in 2002 and 2008 skew.
- Fractional contracts, European options, no early assignment, settlement on the first session on or after expiry.
- Calls are priced about 7% rich against the snapshot (same skew line), which flatters the call side; puts match.
- Adjusted closes plus a 0.6% dividend yield count dividends twice in the pricer (small).
- Not tested: other deltas, no take-profit, longer expiries, test window (2016-2026), which stays unused.
