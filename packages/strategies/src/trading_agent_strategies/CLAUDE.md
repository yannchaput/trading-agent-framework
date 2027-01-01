# trading_agent_strategies/ -- concrete strategies

Paths in the nested `CLAUDE.md` files here are relative to `packages/strategies/src/trading_agent_strategies/`; a core module is named by its path under `src/trading_agent_framework/`. Each strategy's rules are in its own directory's `CLAUDE.md`.

- `builders.py` holds the builders; `packages/strategies/pyproject.toml` registers each as a `trading_agent_framework.strategies` entry point. `build_strategy` returns `None`, with a warning, when a universe strategy has no universe file.
- **Every strategy sizes buys from `Strategy.spendable_cash()`**, never its own cash formula, and keeps no cash buffer on top of the framework's 2% (`core/CLAUDE.md`). Exception: orb and earnings_open size on the portfolio value, with a cap that makes their positions fit. A Rebalancer strategy's `cash_buffer` must be at least `BUY_BUFFER` (2%): it shrinks the target weights, and below it the targets are always short of money and trims sell stocks to chase buys that cannot fit.
- **`handoff.py` files have no `from __future__ import annotations`**: the agent layer reads real annotations from the tool closures.
- **Backtests use today's universe file** (it holds today's winners) unless the strategy says it uses the point-in-time history (`common/CLAUDE.md`); results carry that bias.
- **State is wiped in backtests only**: `StateStore(self.state_file(...), fresh=self.is_backtesting)`.
- **State files sit in `data/<strategy>/`**, one per mode. Take the path from `Strategy.state_file()`: a state file that is not found means a fresh start, so moving or renaming one in live makes the strategy forget its book.
