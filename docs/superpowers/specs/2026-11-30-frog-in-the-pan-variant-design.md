# Frog-in-the-pan momentum variant on the rank-only book

Date: 2026-11-30. Status: design, rule fixed before any result is run.

## Intent

The last untested score family from the 2026-11-28 variants spike (`2026-11-28-momentum-score-variants-design.md`):
**path quality**. Da, Gurun and Warachka (2014, "Frog in the Pan: Continuous Information and Momentum") show that
winners whose past return came from many small moves keep their momentum longer than winners whose return came from
a few jumps. Alpha Architect's Quantitative Momentum keeps the top momentum decile, then sorts it by the same
measure. Clenow's slope x R² rewards the same kind of smoothness. Neither `vol_scaled`, `residual`, `high_52w` nor
`r3_skip` measures it.

## Goal, non-goals

- Goal (same bar as the 2026-11-28 spike, the user's choice A): **higher CAGR than `today`, Sharpe no lower**, on
  both windows. Drawdown is reported, not judged.
- Non-goals: tuning the decile, the window or the tie rule; combining with another variant; judge replays; changing
  production code.

## Variant (as published, no tuning)

Information discreteness over the 12-1 window `today` already uses (`closes[-274:-21]`, 252 daily returns ending
21 sessions back):

    ID = sign(R(12-1)) x (share of negative days - share of positive days)

A zero-return day counts in neither share. Lower ID = smoother path. `R(12-1)` is `today`'s own `ret_12_1m`.

| Id | Ranking |
|---|---|
| `today` | 0.5 R(12-1) + 0.3 R(6-1) + 0.2 R(3), best first (unchanged) |
| `fip` | `today`'s ranking; its top 10% (rounded up) re-sorted by ID ascending (ties by `today`'s score); the rest follow in `today`'s order |

Filters, eligibility and no-look-ahead slicing are `rank_only_stress.eligible`'s, unchanged. A stock with too few
closes for the ID window sorts last inside the top decile.

## Method

Script `scripts/bull_bear/fip_variant.py`, reusing `score_variants.py` and `rank_only_stress.py` (no edit to either).

1. **Step 1, rank-only book** (top 10 weekly, 9.8% each, rest in SHV, 5 bps): development 2005-01-01 to
   2015-12-31 for `today` and `fip`. Sanity: `today`'s development CAGR must equal the stress test curve (within 1
   point), as in the 2026-11-28 run.
2. **Holdout** 2016-01-01 to 2026-11-24, **run once, only if `fip` passes development.**
3. **Step 2, bull_bear's real book rules** (holdings kept to rank 35, fill to 10, no cooldown: see the 2026-11-28
   correction), both windows, **only if `fip` passes step 1 on both.** Same pass rule.
4. **Kept** only if it passes step 1 on both windows and step 2 on both.

Report per window: CAGR, Sharpe, max DD, worst fall in each stress window covered, mean ranked count, turnover.

## Known limits

- Same as the 2026-11-28 spike: today's-listing candidate pool (dead companies missing), one market path per
  window, no significance test beyond the two-window rule.
- The re-sort inside the decile can raise turnover; the 5 bps cost is charged, slippage on small names is not.

## Left to the builder

Code layout inside the script, report formatting.
