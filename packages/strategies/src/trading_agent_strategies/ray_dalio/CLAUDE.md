# ray_dalio/ -- ray_dalio macro ETF team

An LLM team (growth, inflation and debt/liquidity analysts, then a thoughtful-disagreement round whose basket plain code trades) over 22 macro ETFs: a basket every session, traded once a week.

## Decisions

- **The agents decide daily, code trades weekly towards the average of the last ten baskets.** One day's basket is mostly noise (much of it is reversed the next day) and trading it daily cost more than the picks earned; the average keeps what the agents hold on to. Don't replace it with the latest basket on a weekly schedule: that saves the cost but keeps the noise.
- **From Tuesday 11:00 ET, once per ISO week** (`trade_due`): a missed or failed Tuesday is caught up at the next session, and the very first session trades at once. `traded_on` is saved only after the rebalance returned.
- **Baskets older than 30 days are ignored**, by the average and as `last_basket`: after a long stop, the first rebalance would otherwise trade on the views of another market.
- **Fully invested**: SHV's share of a basket is left out of the average and the rest scaled to 98%. A fund averaging 3% or less is dropped, because the `Rebalancer` would never buy it and its share would sit in cash.
- One graph run per daily session. Node names are the agent names (a node cannot share a name with a state slot); `rebalance` is plain code. Agents are created once in `initialize` (`AgentManager.create` rejects duplicate names), each with its own tool instances (`news_tools` keeps a per-instance run memo).
- **Macro ETFs, not stocks and not leveraged funds.** Growth, inflation and liquidity data move whole asset classes; they cannot separate one stock from another, and a stock book has no bonds, gold or dollar to hold when stocks fall. The reference is an equal-weight basket of the same ETFs, not SPY.
- **`UNIVERSE`** says what each fund holds and goes to every agent in the context, so they stop guessing funds from memory.
- **Trends are labels computed by code** (`trends.py`, completed sessions only): a local model gets arithmetic on bars wrong. An ETF without 200 closes reads "no price history" and never stops the session.
- **No agent sees the account.** The disagreement agent gets its own `last_basket`, because deciding blind every day made the baskets churn; the real holdings are an average it never submitted, and it would answer to that.
- **No agent can order; code trades the disagreement's basket.** (A trader agent did not follow the basket.) `submit_basket` refuses an unknown symbol, a weight not above 0 (NaN too), a stock weight of 0.03 or less (`MIN_STOCK_WEIGHT`, the rebalance band: the `Rebalancer` never buys into an empty position for a target that small, so the book would silently hold less than submitted), fewer than 3 symbols (SHV counts), and non-SHV weights above 0.98 (the framework keeps 2% cash). An accepted basket replaces the session's earlier one. The tool carries `mutates_trading`, so two `submit_basket` calls in one turn cannot interleave.
- **A session without an accepted basket** logs a warning and leaves the earlier baskets in the average.
- **`FRED_SERIES` is the closed list of series the agents may ask for**: they guess names that do not exist. A new one must also work at a past vintage date (`SP500` does not) and keep one unit over time (`WTREGEN` does not).
- **Threading**: the analysts run in parallel on worker threads with read-only tools; disagreement and `rebalance` run on the strategy thread through plain `graph.invoke`. Never add streaming, `subgraphs=True` or `step_timeout`.
- An agent error propagates out of `on_trading_iteration`: the executor logs it and the next session runs again.

## Gotchas

- **Run it on an account holding only this strategy**: the rebalance sells every position the average leaves out.
- Alpaca news before 2026-04-29 is empty in backtests unless GDELT news applies (`backtesting/CLAUDE.md`).
- **DBC, UUP and DBA are partnerships.** A non-US resident escapes the 10% US withholding on the whole sale amount only while the issuer renews its 92-day notice. Alpaca shows it as the asset attribute `ptp_with_exception`: check it before going live, and avoid any fund flagged `ptp_no_exception`.
