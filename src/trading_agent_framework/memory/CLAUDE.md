# memory/ -- agent memory (SQLite)

> Nested `CLAUDE.md`; project-wide rules are in the root `CLAUDE.md`. Paths are relative to `src/trading_agent_framework/` unless they start with `tests/`, `scripts/`, `docs/` or `packages/`.

## Decisions

- **No LangChain here**: `MemoryStore` is the only SQLite code and the agent layer wraps `tools.py`. The tools deliberately have no `from __future__ import annotations` (the agent layer reads real annotations).
- **Memory tools are token-budgeted.** They return lean payloads and one-line docstrings because both reach the LLM on every call. Validation problems come back as `{"error": ...}`; database failures raise `MemoryStoreError`.
- **`MemoryStore` never knows `Strategy`.** It gets time from injected `now`/`wall_clock` callables (the strategy passes `clock.now`) and positions as `HeldPosition` arguments, so it stays testable and backtest-clock friendly.
- **Backtesting memory is wiped** at the first `strategy.memory` access of each run (`fresh=True`) so one run's lessons cannot leak into the next. Paper and live memory are never wiped.
