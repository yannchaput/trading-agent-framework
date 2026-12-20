# Frog-in-the-pan variant on the rank-only book: result

Date: 2026-11-30. Spec: `docs/superpowers/specs/2026-11-30-frog-in-the-pan-variant-design.md` (rule fixed before
this run). Script: `scripts/bull_bear/fip_variant.py`.

## Verdict

**`fip`: FAILED holdout. Not kept.** Step 2 (bull_bear's real book rules) was not run, as the spec requires.

## Results

Sanity: `today`'s development CAGR is -2.24%, matching the stress-test curve (-2.24%).

### Development 2005-2015, rank-only

| Book | CAGR | Sharpe | Max DD | 2008-09 | 2015-16 | Ranked | Turnover |
|---|---|---|---|---|---|---|---|
| today | -2.2% | 0.12 | -78.9% | -71.9% | -36.8% | 607 | 18.4% |
| fip | 3.2% | 0.26 | -66.4% | -66.4% | -18.7% | 606 | 24.3% |

`fip` passes development: CAGR +5.4 points, Sharpe 0.26 against 0.12.

### Holdout 2016-2026, rank-only (run once)

| Book | CAGR | Sharpe | Max DD | 2015-16 | 2018 Q4 | 2020 | 2022 | Ranked | Turnover |
|---|---|---|---|---|---|---|---|---|---|
| today | 22.8% | 0.69 | -47.9% | -33.0% | -44.0% | -47.9% | -29.2% | 1033 | 16.8% |
| fip | 9.0% | 0.44 | -44.8% | -12.8% | -31.5% | -39.1% | -26.0% | 1032 | 22.4% |

`fip` fails the holdout: CAGR -13.8 points, Sharpe 0.44 against 0.69.

## Reading

- The development win did not carry over. This is the same pattern as the 2026-11-28 variants: a gain on 2005-2015
  that reverses on 2016-2026.
- `fip` had a smaller drawdown in every stress window, in both periods (for example 2015-16: -18.7% against -36.8%,
  then -12.8% against -33.0%). The cost was most of the return in the holdout. Taking that trade-off would mean
  changing the pass rule, which the spec does not allow. It is not a reason to keep `fip`.
- Turnover rose by about 6 points a week in both windows. The 5 bps cost is charged; slippage on small names is not.
- A guess, not tested: the holdout's biggest winners may have made their gains in jumps (discrete information),
  which is exactly what `fip` moves down the list.

## Not done (per spec)

No tuning of the decile, the window or the tie rule, and no re-run. The momentum score stays as it is.
