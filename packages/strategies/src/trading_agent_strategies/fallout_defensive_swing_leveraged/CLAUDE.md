# fallout_defensive_swing_leveraged/ -- SPY and QQQ sleeves in 1x/2x ETFs (no LLM)

> Nested `CLAUDE.md`; project-wide rules are in the root `CLAUDE.md`.

`signals.py`, `rule.py` (`Sleeve` and its transitions) and `reconcile.py` are pure; `store.py` holds the sleeves JSON (wiped by backtests); the strategy file is the tick and the orders.

## Decisions

- **The tier uses daily bars through yesterday only** (no look-ahead); a sleeve is planned once per session, on the first tick that has its bars.
- **The 2x entry cap is below its exit cap**, chosen from the sleeve's saved `tier`: one cap flips a sleeve between 1x and 2x around it. A sleeve is never in cash by signal (user decision); a stopped sleeve waits in cash for its buy-back.
- **No stop for the 1x fund bought under its EMA** (the saved `below_ema`, decided at the buy and kept until the sleeve is sold): a stop there only churns in a slow fall. The cost is accepted: a fast crash from there is not limited.
- **Stops are DAY orders, re-placed each session and never moved** (only rescaled on a recognised fund split); a price already under the stop sells at once, recorded as a stop fill. A stop that fills while a switch is pending gives no buy-back.
- **A switch sells on one tick and buys on a later one**: an account read right after a fill may not show the proceeds yet.
- **Alpaca only**: `initialize` raises `ConfigurationError` when `BROKER` is not `alpaca`, in every mode (in a backtest it sets the fees), because only Alpaca takes fractional limit and stop orders.
- **The account is the truth, and it is not checked for strangers.** Positions in the sleeve funds are treated as this strategy's, other symbols are ignored. Unknown shares (seen on two reads) are adopted when a sleeve can take them, missing ones (two reads) are removed, and an active order of this strategy the state does not know is adopted (the stop) or canceled; one that cannot be canceled blocks its sleeve. Sizing uses the whole account's value.
- **No settlement guard** (user decision): Alpaca opens accounts as margin accounts, so the good-faith-violation rule very likely does not apply (inferred, not confirmed). It would apply on a real cash account.
- Daily bars (signals, ATR) are Alpaca SIP in every mode. Backtests read minute bars through `YearChunkedData`; daily history comes from `daily_assets`, so there is no `warmup_trading_days` and no `preload_assets`. Before Alpaca's first stock bar the daily source is `SplicedDailyData` (`backtesting/CLAUDE.md`).
- **The Alpaca stream does not replay lost order events**: stop and buy-back orders of an earlier session and switch orders of an earlier tick are re-read over REST (`Broker.refresh_order`). A fill lost on an order placed today is seen only at the next session; a sleeve with such an order is not reconciled.

## Known limits

- No stop while a switch sale keeps failing; a partly filled entry or buy-back is not topped up.
- A fund split is recognised only for an INVESTED sleeve whose price moved with it, against `seen_price`: after more than a 41% move on a 2:1 split, or with no price, the old stop may sell once; a reverse split is booked as shares gone with the stop unscaled.
- A backtest's daily indicators use ~283 sessions (the framework floor), live 300.
