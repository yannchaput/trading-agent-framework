# trading-agent-framework

A lean replacement for a `lumibot`-based trading agent, light enough for a local GPU-hosted LLM to drive. Modes: `live`, `paper`, `backtesting`. Package manager is `uv`, Python 3.14.

## Commands

```bash
uv sync --all-packages --extra dashboard  # development (what CI runs); plain `uv sync` installs the core only and REMOVES the strategies package
uv run agent [--janus] [--window W | --start D --end D] <strategy> <live|paper|backtesting>  # strategies are found through entry points: `trading-agent-strategies` must be installed; run from the repo root
uv run dashboard                          # Streamlit dashboard
uv run pytest --cov                       # gate: >= 80%
uv run ruff check && uv run ruff format --check && uv run pyright && uv run interrogate -v
uv run python scripts/tests/smoke_<name>.py   # manual smoke tests against real paper/sandbox accounts; never part of pytest
```

Other CLIs (`batch-universe`, `bull-bear-scores`, `regime`): `uv run <name> --help`.

## Architecture

Layered, broker-agnostic:

- `entities/` -- pure data, no I/O, no broker knowledge.
- `utils/clock.py` -- `MarketClock` is the executor's only source of time and waiting (the seam the backtest clock plugs into).
- Nested `CLAUDE.md` files hold the detail of each area (`brokers/`, `backtesting/`, `core/`, `agents/`, `memory/`, `fundamentals/`, `dashboard/`). Their paths are relative to `src/trading_agent_framework/`.
- The strategies are a separate optional uv workspace member, `packages/strategies/` (`trading_agent_strategies`). The core never imports it: `utils/strategy_factory.py` finds builders through the `trading_agent_framework.strategies` entry-point group. Entry points are written at install time, so re-run the `uv sync` above after editing them. Tests stay in the root `tests/` (shared `tests/fakes.py`).

## Key patterns / gotchas

- **Money is `Decimal`** everywhere except three float boundaries: `orders.py` (SDK request fields; `brokers/ibkr/orders.py` likewise), `Bars.df` (float64 OHLCV, built only in `market_data._bars_frame`) and the ledger-to-reporting seam (`backtesting/metrics.py`, `report.py`). Don't add a fourth.
- **Short selling is opt-in, and a position's quantity is always positive**: a filter on `quantity > 0` counts a short as a holding, so check `side` (`brokers/CLAUDE.md`).
- **Strategy code runs on one thread.** Order hooks are dispatched by the executor while it waits, never on the stream thread. Broker/stream code only feeds `OrderTracker`. LangGraph nodes and agent tool calls can run on worker threads: a tool that changes broker or order state must carry `mutates_trading` (`agents/CLAUDE.md`).
- **An exception in `on_trading_iteration` does NOT stop the run** (live must ride out a bad tick). To end a run on purpose, raise `FatalStrategyError` (`utils/errors.py`); only that hook honours it.
- **No `time.sleep` / `datetime.now` in strategy or executor code**: use `strategy.sleep()` / `strategy.clock`, so a simulated clock can drive backtests.
- **No data tool may use wall-clock time.** The no-look-ahead guarantee holds only through `BacktestDataSource.bars()`. Any other "now" (news, SEC, screeners) must come from `strategy.clock.now()`, or it leaks the future into a backtest (`agents/CLAUDE.md`).
- **Credential groups never fall back**: `ALPACA_API_*` (trading), `ALPACA_DATA_*` (market data and calendar for every broker), `ALPACA_NEWS_*`, `TASTYTRADE_*`. `ALPACA_IS_PAPER` is rejected (renamed `BROKER_API_IS_PAPER`). Env files: `env/.env.{strategy}.{mode}` (`README.md`).
- **ANSI colour codes stay in log files on purpose** (read with VS Code's "ANSI Colors" plugin). Don't strip them or switch to `termcolor`.
- `strategy.name` is `broker.strategy_name`: it prefixes every `client_order_id` and decides which open orders `sync_open_orders` adopts after a restart.
- **Tests** use hand-written fakes (`tests/fakes.py`) built from real SDK objects, and never touch the network. No new `MagicMock`: only a few Alpaca client and stream tests still use it. `tests/conftest.py` resets package logging after each test (`setup_strategy_logging` disables propagation).
