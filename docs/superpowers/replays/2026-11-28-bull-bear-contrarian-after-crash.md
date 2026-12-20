# Contrarian after a crash on the rank book (C1 HSE, C2 Daniel-Moskowitz): replay record

Spec: `docs/superpowers/specs/2026-11-28-bull-bear-contrarian-after-crash-design.md` (committed before the run,
146e291c). Script: `scripts/bull_bear/contrarian_after_crash.py` (committed before the run, a30b9992), importing
`score_variants.py`. Raw output: `logs/bull_bear_contrarian_after_crash.txt` (git-ignored). Run once.

## Question

Does the no-LLM weekly top-10 book do better if, after a crash, it ranks the same eligible stocks by the lowest
126-session return instead of today's score? C1: for 63 sessions after SPY closes 15% under its 252-session high
(re-armed by a new high). C2: while SPY's 504-session return is negative and SPY is 10%+ above its 20-session low.

## The bar (score_variants', fixed before the run)

Step 1 (top 10): higher CAGR than `today` and Sharpe no lower on development 2005-2015, then on the holdout
2016-2026 (only for development passers). Step 2 (real book rules, keep to rank 35, no cooldown) on both windows for
step-1 passers. Kept = all four.

## Results (as printed)

Sanity: `today` development CAGR -2.24%, stress curve -2.24% (match).

### Step 1, development 2005-2015

| Book | CAGR | Sharpe | Max DD | 2008-09 | 2015-16 | Ranked | Turnover | Contrarian sessions |
|---|---|---|---|---|---|---|---|---|
| today | -2.2% | 0.12 | -78.9% | -71.9% | -36.8% | 607 | 18.4% | 0 |
| C1 | -4.4% | 0.06 | -83.2% | -75.8% | -36.8% | 607 | 20.0% | 189 |
| C2 | -0.9% | 0.16 | -75.4% | -74.1% | -36.8% | 607 | 20.5% | 72 |

63 sessions after each SPY 15%+ trough (today / C1 / C2): 2008-10-27 +1.8 / +1.8 / -7.1; 2008-11-20 -7.4 / -7.4 /
+0.6; **2009-03-09 +8.1 / +8.1 / +33.4**; 2010-07-02 +22.3 / +18.1 / +22.3; 2011-10-03 +6.5 / +14.8 / +6.5.

C1 FAILS development (CAGR -4.4% vs -2.2%); C2 passes (-0.9% vs -2.2%, Sharpe 0.16 vs 0.12).

### Step 1, holdout 2016-2026 (C2 only)

| Book | CAGR | Sharpe | Max DD | 2015-16 | 2018 Q4 | 2020 | 2022 | 2026-07 | Contrarian sessions |
|---|---|---|---|---|---|---|---|---|---|
| today | 22.8% | 0.69 | -47.9% | -33.0% | -44.0% | -47.9% | -29.2% | -22.4% | 0 |
| C2 | 22.8% | 0.69 | -47.9% | -33.0% | -44.0% | -47.9% | -29.2% | -22.4% | 4 |

The 63-session returns after the 2018-12, 2020-03, 2022-06, 2022-10 and 2025-04 troughs are identical (+54.3%,
+67.3%, +6.4%, -8.0%, +65.8%). C2 FAILS the holdout: its CAGR equals today's, not higher. Step 2 was not run (no
step-1 passer).

## Verdict: NO, neither variant is kept

- **C1 (HSE) hurts.** It fired three times on development (crash closes 2008-01-18, 2010-07-01, 2011-08-08; 189
  sessions) and none was near the 2009 bottom: the 2008 crash close came early in the fall, the rule then stayed
  disarmed (no new SPY high until 2013), so it bought losers in early 2008 and missed the March 2009 rebound. Max DD
  worsens to -83.2%. (On the holdout it would have fired 2018-12-20, 2020-03-09, 2022-05-09, 2025-04-04; not run.)
- **C2 (Daniel-Moskowitz) catches the one textbook case and nothing else.** On development it is on 72 sessions
  (2008-10 to 2009-07, in short bursts); it loses in the 2008-10/11 bounces (-7.1% vs +1.8% after the 2008-10-27
  trough) and wins big on the March 2009 rebound (+33.4% vs +8.1%). In 2016-2026 it was on for 4 sessions (2020-03/04,
  2023-11) and the book is identical to `today` (no review changed its picks). It cannot help the 2022 or
  2026-07 falls, where SPY's 24-month return stayed positive, and touches 2020 for only a few sessions.
- So the momentum crash the rule is built for happened once in 22 years here (2009). One event, on a survivorship-
  flattered pool, is not evidence to change the ranking.

## Limits

- **Survivorship, loudly**: today's-listing pool. Buying the biggest 6-month losers is where missing dead companies
  flatter most; C2's 2009 gain is an upper bound.
- The holdout 2016-2026 was already used (score-variants study); it was barely exercised by C2 (4 sessions).
- No judge, rank-only book; step 2 not reached.
