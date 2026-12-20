# fdsl: a wider or no stop for 1x below the EMA100 (design)

> **Superseded.** The optional settings described here were turned into fixed rules (commit 09f7507c): a 1x fund bought under its EMA100 has no stop, a sleeve enters 2x under 20% volatility and keeps it under 25%, `buyback_days` is always 7. Kept as a record of the experiment.

## Why

In 2022 the W1 baseline lost 35.1% against 25.9% for holding SPY and QQQ half and half. The largest cost is the stop, then
buy back, then stop again cycle at 1x: 23 stop exits from December 2021 to February 2023 cost $12,350, while the re-entries
won back $3,830. The 1.5 ATR stop is about 3% at 1x in 2022's volatility. The user wants the sleeve to stay invested (no
cash by signal) and to be stopped out less often in a slow fall.

## Goals, non-goals

- Goal: fewer 1x stop-outs while the index is under its EMA100, judged on the decade minute backtest against W1.
- Non-goal: the 1x/2x flip around the EMA (hysteresis): a separate lever, tested later on its own.
- Non-goal: cash in a downtrend (rejected: cash below the EMA lost 32-38 points over 2016-2026).
- Anti-goal: a change that only helps 2022. It must pass on the whole decade.

## Approaches

- **A, wider stop (picked):** 3 ATR instead of 1.5 for a 1x fund bought while the index is under its EMA100.
- **B, no stop (picked):** no stop for that same fund; the sleeve holds the index like buy-and-hold.
- C, hysteresis on the 1x/2x switch: not now (separate problem, would hide which change did what).

A and B are run side by side, one decade backtest each.

## Design

- One setting, `stop_atr_below_ema`, off by default (None: the stop stays `stop_atr` everywhere).
  - A number replaces `stop_atr` for a 1x buy planned while the index close is under its EMA100: A = 3.
  - 0 means no stop for that buy: B. A real absence of stop, not a far-away stop price (a stop at
    100 ATR still sells in a crash, which is not what B tests).
- Decided at the buy, like today's stop: the reading of the session that planned the buy says whether the index was
  under its EMA. The stop price is then fixed for the life of the position, as today (my call: it keeps rule 6 intact,
  "never moved"; a position bought under the EMA keeps its wide or absent stop if the index climbs back above while still
  at 1x, until the next switch).
- 2x funds and 1x funds bought above the EMA keep the 1.5 ATR stop.
- A sleeve with no stop has no buy-back either, since it is never stopped out.
- Live and paper behave the same; the setting stays off, so nothing changes until the user picks a result.

## Test

- Unit tests: the stop distance at the buy (1x under the EMA, 1x above, 2x), and no stop order for B.
- Decade minute backtests 2016-01-01 to 2026-10-05, two runs started 40 s apart with a per-run state file:
  `stop_atr_below_ema=3` and `stop_atr_below_ema=0`.
- Bar: above +684.2% with a worst drop no deeper than -37.1%, both halves held; 2022 is reported on its own.

## Left to the builder

- Where the "under the EMA" fact is carried from planning to the buy fill (the sleeve already saves its tier).
- How a no-stop INVESTED sleeve is saved and checked by the store.
