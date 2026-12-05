# trading_agent_strategies/ -- concrete strategies

> Nested `CLAUDE.md`; project-wide rules are in the root `CLAUDE.md`. Paths are relative to `packages/strategies/src/trading_agent_strategies/` unless they start with `tests/`, `scripts/` or `docs/`; a core module is named by its path under `src/trading_agent_framework/` (`agents/submit.py`, `utils/errors.py`).

## Architecture

- Concrete strategies, one directory each, in the optional `trading-agent-strategies` distribution (`packages/strategies/`); `builders.py` holds their builders and `packages/strategies/pyproject.toml` registers each one as a `trading_agent_framework.strategies` entry point.
- The core's `utils/strategy_factory.py` lists the installed names (`available_strategies()`) and `build_strategy(name, broker, mode)` loads the entry point and builds one (`Strategy | None`: `None`, with a warning, when a universe strategy has no universe file).

## Rules that live elsewhere (apply here too)

- **Agent buys are sized from `spendable`** (`get_account_balance`, `Strategy.spendable_cash()`): the smaller of `buying_power` and `cash` after open orders, less 2% of the book. Prompts say "never buy for more than `spendable`"; `Strategy.submit_order` refuses a bigger buy with `InsufficientFundsError` naming the max quantity. Why `buying_power` is netted in backtests: `backtesting/CLAUDE.md` ("In backtesting, `get_account()` nets only `buying_power`").
- **`Rebalancer`, `TradeDesk`, cross_momentum, earnings_drift (`Desk.max_quantity`) and vwap_pullback (`risk.plan_entry(spendable=...)`) size buys from `Strategy.spendable_cash()`** (account read first, open orders second, so no fill counts twice). cross_momentum, earnings_drift and vwap_pullback keep no cash buffer of their own on top of the framework's 2%. The Rebalancer, cross_momentum and earnings_drift send every buy through `common/rebalancer.submit_buy`: one refused after a price uptick is retried once at its `max_quantity`. The Rebalancer's invariant and its one gap: `common/CLAUDE.md`. A Rebalancer strategy's `cash_buffer` (bull_bear, bill_ackman, sector_pods) must be at least `BUY_BUFFER` (2%): it shrinks the target weights, and below the framework's buffer the targets would always be short of money and the trims would sell stocks to chase buys that cannot fit.
- **A strategy's own rules are in its directory's `CLAUDE.md`**: `bill_ackman/`, `bull_bear/`, `congress_trades/`, `cross_momentum/`, `earnings_drift/`, `fallout_defensive_swing/`, `fallout_defensive_swing_leveraged/`, `insider_trades/`, `news_builtin/`, `ray_dalio/`, `sector_pods/`, `vwap_pullback/`.
