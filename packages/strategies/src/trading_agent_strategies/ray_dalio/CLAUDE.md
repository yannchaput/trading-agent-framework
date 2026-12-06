# ray_dalio/ -- ray_dalio leveraged ETF team

> Nested `CLAUDE.md`; project-wide rules are in the root `CLAUDE.md`. Paths are relative to `packages/strategies/src/trading_agent_strategies/` unless they start with `tests/`, `scripts/` or `docs/`; a core module is named by its path under `src/trading_agent_framework/` (`agents/submit.py`, `utils/errors.py`).

An LLM team (growth, inflation and debt/liquidity analysts, then a thoughtful-disagreement round whose basket plain code trades) holding at least three leveraged ETFs (or SHV) once a session. Adapted from LumiBot's `ai_trading_team_ray_dalio_idea_meritocracy_leveraged.py` (MIT, commit `38e23c72248dd1555387b1487ca7b676ef6e95ca`); not affiliated with Ray Dalio or Bridgewater. Specs: `docs/superpowers/specs/2026-11-20-ray-dalio-meritocracy-design.md` and `2026-11-22-ray-dalio-code-executes-basket-design.md`.

## Decisions

- Graph: `growth_agent | inflation_agent | debt_liquidity_agent -> thoughtful_disagreement -> rebalance`, one run per daily session. Node names are the agent names (a node cannot share a name with a state slot); `rebalance` is plain code. Agents are created once in `initialize` (`AgentManager.create` rejects duplicate names), each with its own tool instances (`news_tools` keeps a per-instance run memo).
- **`UNIVERSE`** (54 symbols, each mapped to its signed daily leverage, what it tracks and issuer) is handed to every agent in `CONTEXT["universe"]` so they stop guessing funds from memory. The 54 tickers come from lumibot and are not verified tradable.
- **No agent can order; code trades the disagreement's basket.** A trader agent ignored baskets (kept a fund the basket left out, filled orders on about half the sessions). `submit_basket` refuses an unknown symbol, a weight not above 0 (NaN too), a stock weight of 0.03 or less (`MIN_STOCK_WEIGHT`, the rebalance band: the `Rebalancer` never buys into an empty position for a target that small, so the book would silently hold less than submitted), fewer than 3 symbols (SHV counts), and non-SHV weights above 0.98 (the framework keeps 2% cash). An accepted basket replaces the earlier one. The tool carries `mutates_trading`, so two `submit_basket` calls in one turn cannot interleave.
- `rebalance` hands the basket to `target_portfolio` + `Rebalancer` (band 3%, smallest trade 0.5%): holdings the basket leaves out sell first, then buys, and **SHV is the remainder**. **No accepted basket = a warning and no order that session**; a basket never carries over.
- **Threading**: the analysts run in parallel on worker threads with read-only tools; disagreement and `rebalance` run on the strategy thread through plain `graph.invoke`. Never add streaming, `subgraphs=True` or `step_timeout`.
- An agent error propagates out of `on_trading_iteration`: the executor logs it and the next session runs again.
- **Env** `env/.env.ray_dalio.<mode>`: `LLM_*` (`LLM_REASONING_EFFORT=high`), `ALPACA_NEWS_*` (required: refuses to start without a news source), `FRED_API_KEY`, `SEC_EDGAR_USER_AGENT`, broker keys in paper/live.

## Gotchas

- **Run it on an account holding only this strategy**: the rebalance sells every position the basket leaves out.
- Alpaca news before 2026-04-29 is empty in backtests unless GDELT news applies (`backtesting/CLAUDE.md`).
- The fund table is wrong for windows before 2020 (ERX/ERY, GUSH/DRIP, NUGT/DUST were 3x).
