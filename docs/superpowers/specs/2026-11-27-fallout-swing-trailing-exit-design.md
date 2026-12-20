# fallout_defensive_swing: let gains run after +1% (trailing exit)

## Why
Today the mix is sold as soon as its value after sell fees reaches the basis + 1%, so a rise of 3% or 4% still earns
1%. The user wants the strategy to keep a rising mix and sell it once it turns down, to raise the gain per cycle.

## Rule
- **Arm:** nothing changes until the value after sell fees has reached `sell_target(basis, take_profit)` (+1%).
- **Trail:** from then on, the strategy saves the highest value after sell fees seen at an hourly check (`peak`).
- **Sell** (at market, both legs, as today) when, at an hourly check after arming:
  value after sell fees <= `peak` x (1 - `trail`) **and** value after sell fees > basis (basis already holds the buy fees).
  Below the basis it holds; no stop-loss, as before.
- **Buy back** when the mean price / sale price <= 1 - `buyback_dip` (unchanged rule); the backtests set
  `buyback_dip` = `trail` = X, so the buy-back is at least X under a sale that was itself X under the peak.
- **Checks every 30 minutes** (was hourly, still from 10:30), asked by the user to catch the start of a fall sooner.
  This applies to every rule, so the baseline (today's rule) is also run at 30 minutes in the backtests.
- Unchanged: first buy, cash reset (10 days), settlement guard (checked first), `selling` retry, reconcile rules.

## Approaches considered
- **A. Peak saved in the state (chosen):** `decide` stays pure; one new field, `STATE_VERSION` 2.
- B. Broker trailing stop: Tastytrade has none.
- C. Peak rebuilt from bars each tick: no state change but a data fetch per hour, a new failure path, and intra-hour
  highs the strategy never acted on.
- Trail from the buy (a stop-loss): rejected by the user; a 2% stop did worse in every earlier study.

## Calls left to the builder (mine, to check)
- `SwingState` gets `peak: Decimal | None`: set on the first tick at or above the target, raised on later ticks,
  cleared on a buy. Armed = `peak is not None`. The store writes version 2 and still reads version 1 (`accepts`),
  with `peak = None`: a live holding keeps its real basis and re-arms at the target. (Rejecting version 1 would
  empty the state, and reconcile would then adopt the mix with today's value as the basis.)
- New parameter `trail` (default `Decimal("0.01")`); `trail = None` keeps today's sell-at-target rule (the baseline).
- A pure helper `updated_peak` computes the new peak from the state and the value after sell fees; the strategy
  saves it when it changes, then calls `decide`, which reads `state.peak` and stays a function returning an Action.
- The hourly log line, while armed, shows the peak and the sell trigger.
- A gap between hourly checks can sell below `peak` x (1 - X); the basis check only blocks a sale seen below the basis.

## Test
- Unit tests: holds below the target; arms at the target without selling; raises the peak; sells X under the peak;
  holds when X under the peak but at or below the basis; `trail=None` sells at the target as today; settlement guard
  still blocks a sale; a version-1 state file loads; a buy clears the peak.
- Backtests (Alpaca minute data, same fees), X = 0.5%, 1%, 1.5%, 2% (`trail` = `buyback_dip` = X) plus today's rule:
  2026-11-03 -> 2026-11-25 and the three windows ending 2026-11-25 starting 2024-09-02, 2025-01-02, 2025-06-02.
  Report total return, SPY, max drawdown, sessions held, sales, worst sale. The user picks X from all four windows
  (the November window alone is three weeks and was used to pick the +1%).

## Outcome (2026-11-27)
Built, backtested (20 runs) and rejected: every X returned less than selling at +1% in all four windows. The user chose
to remove the trail code and keep only the 30-minute checks.
