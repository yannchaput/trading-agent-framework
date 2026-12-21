# ray_dalio/ -- ray_dalio macro ETF team

An LLM team (growth, inflation and debt/liquidity analysts, then a thoughtful-disagreement round whose basket plain code trades) holding at least three macro ETFs (or SHV), decided once a session.

## Decisions

- One graph run per daily session. Node names are the agent names (a node cannot share a name with a state slot); `rebalance` is plain code. Agents are created once in `initialize` (`AgentManager.create` rejects duplicate names), each with its own tool instances (`news_tools` keeps a per-instance run memo).
- **Macro ETFs, not stocks and not leveraged funds.** Growth, inflation and liquidity data move whole asset classes; they cannot separate one stock from another, and a stock book has no bonds, gold or dollar to hold when stocks fall. The reference is an equal-weight basket of the same ETFs, not SPY.
- **`UNIVERSE`** says what each fund holds and goes to every agent in the context, so they stop guessing funds from memory.
- **Trends are labels computed by code** (`trends.py`, completed sessions only): a local model gets arithmetic on bars wrong. An ETF without 200 closes reads "no price history" and never stops the session.
- **Only the disagreement agent sees the holdings**, so the analysts' views are not biased by what is held. It needs them because deciding blind every day made the book churn.
- **No agent can order; code trades the disagreement's basket.** (A trader agent did not follow the basket.) `submit_basket` refuses an unknown symbol, a weight not above 0 (NaN too), a stock weight of 0.03 or less (`MIN_STOCK_WEIGHT`, the rebalance band: the `Rebalancer` never buys into an empty position for a target that small, so the book would silently hold less than submitted), fewer than 3 symbols (SHV counts), and non-SHV weights above 0.98 (the framework keeps 2% cash). An accepted basket replaces the earlier one. The tool carries `mutates_trading`, so two `submit_basket` calls in one turn cannot interleave.
- `rebalance` hands the basket to `target_portfolio` + `Rebalancer` (band 3%, smallest trade 0.5%): holdings the basket leaves out sell first, then buys, and **SHV is the remainder**. **No accepted basket = a warning and no order that session**; a basket never carries over.
- **Threading**: the analysts run in parallel on worker threads with read-only tools; disagreement and `rebalance` run on the strategy thread through plain `graph.invoke`. Never add streaming, `subgraphs=True` or `step_timeout`.
- An agent error propagates out of `on_trading_iteration`: the executor logs it and the next session runs again.

## Gotchas

- **Run it on an account holding only this strategy**: the rebalance sells every position the basket leaves out.
- Alpaca news before 2026-04-29 is empty in backtests unless GDELT news applies (`backtesting/CLAUDE.md`).
- **DBC, UUP and DBA are partnerships.** A non-US resident escapes the 10% US withholding on the whole sale amount only while the issuer renews its 92-day notice. Alpaca shows it as the asset attribute `ptp_with_exception`: check it before going live, and avoid any fund flagged `ptp_no_exception`.
