# Spike: bull_bear's rank book buys the biggest losers for a while after a crash

Date: 2026-11-28. Status: **closed, NO** (C1 fails development; C2 passes development, ties `today` on the holdout; step 2 not reached). Type: research spike (one script importing
`scripts/bull_bear/score_variants.py`, no production code). Branch: `research/bull-bear-contrarian-after-crash`
(local only, from `main`).

## Intent

Momentum crashes happen when a bear market ends and the losers rebound hardest (Daniel & Moskowitz). Two published
fixes (`docs/papers/bearish search papers.md`, item 6): switch to the contrarian side for three months after a crash
(the HSE variant, C1), or switch while the market is in a bear state and rebounding (the Daniel-Moskowitz bear
indicator, C2). Both are tested as ranking variants of the no-LLM rank book, in the frame of the momentum score
variants study (`2026-11-28-momentum-score-variants-design.md`). `today` is not changed.

## Frame (unchanged from score_variants)

Same no-LLM weekly book (top 10 at 9.8% each, rest in SHV, 5 bps per dollar traded, rebalance at the open from
data strictly before the trade day), same point-in-time candidate pool (`month_universe`, today's-listing pool) and
filters (`rank_only_stress.eligible`), same cached bars (`cache/stress_2005`), same windows: development 2005-01-01 to
2015-12-31, holdout 2016-01-01 to 2026-11-24. Sanity: `today` on development must reproduce the stress curve's CAGR
(-2.24%).

## Variants (fixed now)

Both rank by `today`'s score outside contrarian mode. In contrarian mode the same eligible stocks are ranked by the
**lowest 126-session total return** (`close[-1] / close[-127] - 1`, from the stock's closes strictly before the trade
day; ties by today's score; a stock with fewer than 127 closes is left out). The mode of a trade day is read from SPY
closes strictly before it (the previous session's close is the latest one).

- **C1 (HSE, judged)**: a crash starts at the first SPY close at least 15% below the highest close of the last 252
  sessions (that close included); the rule is then disarmed until SPY closes at a new 252-session high (close >= the
  252-session max). Contrarian mode covers the crash close and the next 62 closes (63 closes), i.e. the 63 trade
  sessions that follow the crash close.
- **C2 (Daniel-Moskowitz, judged)**: contrarian while SPY's 504-session total return is negative
  (`close / close 504 sessions earlier - 1 < 0`) **and** SPY is at least 10% above the lowest close of its last 20
  sessions (`close >= 1.10 x min`). Off where SPY has fewer than 504 earlier closes (the cached bars start 2003-06, so
  C2 cannot be on before about 2005-06).

## Pass rule (score_variants', unchanged)

Step 1 (top 10, reset weekly): a variant passes development with a higher CAGR than `today` and a Sharpe no lower;
only those run the holdout once, same rule. Step 2 (bull_bear's real book rules: keep to rank 35, no cooldown,
`book_picks`), only for variants that passed step 1, on both windows, same rule. **Kept = passes step 1 (both windows)
and step 2 (both windows).**

## Reported

Per window and book: CAGR, Sharpe, max DD, the drawdown in each stress window (2008-09, 2015-16, 2018 Q4, 2020,
2022, plus **2026-07** = 2026-06-01 to 2026-09-30, the momentum-crash window), average ranked, turnover, sessions in
contrarian mode; the book's return over the 63 sessions after each 15%+ SPY trough (`core/regime_scorecard.zigzag`,
0.15, troughs inside the window with 63 sessions after), variant vs `today` (re-entry check). As in score_variants,
only the variants that pass development run the holdout.

## Known biases

- **Survivorship, loudly**: the candidate pool is today's listing (dead companies missing). Buying the biggest
  6-month losers is exactly where survivorship flatters most: the losers that went to zero are not in the pool, so
  the contrarian book only sees losers that survived. A positive result here is an upper bound.
- The holdout 2016-2026 was already used by the score-variants study (and others); it is not untouched.
- The rules come from papers, but the idea was picked after earlier looks at bull_bear's momentum crashes (2026-07).

## Constraints

- Script `scripts/bull_bear/contrarian_after_crash.py`, importing `score_variants.py` and `rank_only_stress.py`.
  Self-check: with the crash state forced off, each variant's ranking equals `today`'s exactly; the C1 and C2 state
  machines on synthetic SPY series; the mode reads only closes before the trade day. Ruff clean. Run once; raw output
  to `logs/bull_bear_contrarian_after_crash.txt` (git-ignored).
- `docs/` is excluded from git locally; spec and record are force-added on this local branch.

## Results and verdict (2026-11-29): NO

Record: `docs/superpowers/replays/2026-11-28-bull-bear-contrarian-after-crash.md`. Run once, script at a30b9992.
Sanity: `today` development CAGR -2.24% = stress curve.

| Window | Book | CAGR | Sharpe | Max DD | Contrarian sessions | Result |
|---|---|---|---|---|---|---|
| dev 2005-2015 | today | -2.2% | 0.12 | -78.9% | 0 | |
| | C1 | -4.4% | 0.06 | -83.2% | 189 | FAIL |
| | C2 | -0.9% | 0.16 | -75.4% | 72 | pass |
| holdout 2016-2026 | today | 22.8% | 0.69 | -47.9% | 0 | |
| | C2 | 22.8% | 0.69 | -47.9% | 4 | FAIL (CAGR not higher) |

C1 fired early in 2008 and then stayed disarmed through the 2009 bottom. C2's edge is the March 2009 rebound alone
(+33.4% vs +8.1% over 63 sessions); it never acts in 2016-2026. Step 2 (real book rules) not run.
