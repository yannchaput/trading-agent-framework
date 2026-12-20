# fallout_defensive_swing: buy back at market after 5 days in cash

## Why
After a sale the strategy waits for the mix to fall 1% below the sale prices, with no limit on the wait. In the
2024-09 -> 2026-11 backtest it sold on 2025-04-22 and never bought back (19 months in cash, +11.5% vs SPY +33.3%).
The strategy stays a tool for turbulent stretches with daily human review; the reset only stops a wait from lasting
forever. It does not make the strategy fit for calm or rising markets.

## Rule (changes in `rule.decide`, phase CASH only)
- Buy back when the mean of price / sale price <= 1 - `buyback_dip` (unchanged), **or** when
  `cash_reset_days` trading days have passed since `last_sale_session`.
- The reset buy is a market order, like every other buy (limit orders dropped: Tastytrade rejects fractional limits).
- New parameter `cash_reset_days = 5`. Everything else unchanged: first buy, +1% take profit net of fees, settlement
  guard, no stop-loss, the saved state (no new field, no state version bump).

## Approaches considered
- **A. Time limit, buy at market (chosen):** guarantees the wait ends; one comparison, one parameter.
- B. Dip measured from a moving high: closer to the dip idea, but a new saved field and no guaranteed end.
- C. Dip shrinking over time to 0%: softer A, two parameters, harder to read in the log.
- Also dropped by the user: a limit price for the reset buy; a 1-week-low condition on the first and reset buys.

## Calls left to the builder (mine, to check)
- "Trading days" counts weekdays after the sale session, like `_settled` does; a market holiday counts as a day
  (at most one extra day early). Upgrade to the market calendar only if that matters.
- The reset fires on the first hourly tick once the count is reached. The log line says it is a reset buy and how
  many days in cash.
- The rule stays pure: `decide` gets `cash_reset_days` like `buyback_dip`.

## Test
- Unit tests in `test_rule.py`: no buy-back before N days without a dip; buy-back on day N without a dip; a dip still
  buys back earlier; weekend days are not counted.
- Backtests, `cash_reset_days` = 5 and 10, plus no reset as the baseline, on Alpaca minute data, same fees:
  2024-09-02 -> 2026-11-25, and the same end from two other start dates (2025-01-02, 2025-06-02).
  Compare total return, max drawdown, sessions invested, number of trades and the worst trade.
- 2026-11-03 -> 2026-11-25 is reported but does not decide (the 1% thresholds were picked on it).
- The user picks the default from the results; the code ships with 5 until then. **Picked 2026-11-26: 10.**
