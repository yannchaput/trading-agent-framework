# Split `strategies/` into its own distribution (uv workspace)

Date: 2026-12-02. Status: awaiting approval.

## Intent and why

`trading_agent_framework` (the core: entities, brokers, backtesting, core, agents, memory, dashboard, CLI) should be usable
and installable without the concrete strategies. The strategies become a second, optional distribution that plugs into the
core. The "why" behind the split was not stated by the user; the working assumption is "the core is the product, the
strategies are optional content". Nothing below depends on a stronger reason.

## Goals

- `uv sync` at the repo root installs and imports the core only. `trading_agent_strategies` is not installed and nothing in
  the core imports it, directly or indirectly.
- Two packages, two `pyproject.toml`, one uv workspace (one `uv.lock`, one virtual environment).
- `uv run agent <name> <mode>` finds the installed strategies at run time through entry points, and prints a clear message
  when none are installed.
- Strategy behaviour is unchanged: same names, same parameters, same backtest numbers.

## Non-goals and anti-goals

- No publishing to PyPI, no versioning policy, no new optional extras.
- `pypdf` stays in the core's `dependencies` (the user's decision). No dependency moves between packages.
- No strategy logic changes. Anti-goal: a split that changes any backtest result or any strategy's `client_order_id`
  prefix (`strategy.name` comes from the CLI name, which must not change).

## Constraints

- Python 3.14, `uv`, the repo's quality gate (ruff, ruff format, pyright, pytest, coverage >= 80%, interrogate >= 80%).
- `find_project_root()` walks up from the current directory to the first `pyproject.toml`; `agent` must keep being run from
  the repo root so `env/` and `data/` resolve.
- 59 strategy test files import `tests.fakes` / `tests.backtesting.fakes` from the core's tests.
- Ruff formats Python blocks inside `docs/` in CI (not locally): keep code blocks in this repo's docs formatted.

## Approaches considered

- **A. New top-level package `trading_agent_strategies` in `packages/strategies/`, discovered by entry points. Chosen by the
  user.** Independent packages, one-way dependency (strategies depend on core). Cost: a large mechanical import rename.
- B. Keep the import path `trading_agent_framework.strategies` with a namespace package. No rename, but it needs the core's
  `trading_agent_framework/__init__.py` deleted and two wheels sharing one folder. Rejected as fragile.
- C. One package with a lazy registry (import a strategy only when built). Smallest change, but the strategy code still ships
  in the core wheel. Rejected: it does not meet the goal.

## Design

### Layout

```text
pyproject.toml                       core + [tool.uv.workspace] members = ["packages/*"]
uv.lock
src/trading_agent_framework/         core (strategies/ removed)
tests/                               all tests stay here (shared fakes, one pytest run)
packages/strategies/
  pyproject.toml                     name = "trading-agent-strategies"
  src/trading_agent_strategies/
    __init__.py                      __version__ = get_version("trading-agent-strategies")
    builders.py                      the 12 builders from today's strategy_factory.py
    common/ bill_ackman/ bull_bear/ congress_trades/ cross_momentum/ earnings_drift/
    fallout_defensive_swing/ insider_trades/ news_builtin/ ray_dalio/ sector_pods/ vwap_pullback/
```

The nested `CLAUDE.md` files move with their directories.

### Core changes

- `utils/strategy_factory.py` keeps the `StrategyBuilder` type and the `window` to `backtesting_start/end` handling. It loses
  the `Strategies` enum and all strategy imports. It gains discovery:

```python
from importlib.metadata import EntryPoint, entry_points

STRATEGY_ENTRY_POINT_GROUP = "trading_agent_framework.strategies"


def available_strategies() -> dict[str, EntryPoint]:
    """Map each installed strategy name to its entry point (nothing is imported yet)."""
    return {entry_point.name: entry_point for entry_point in entry_points(group=STRATEGY_ENTRY_POINT_GROUP)}
```

- `build_strategy(name: str, broker, mode, window)` looks the name up, calls `entry_point.load()`, and runs the builder with
  `(broker, mode, parameters)`. An unknown name or an empty group raises `ConfigurationError` (message for an empty group:
  `no strategies installed: run uv sync --package trading-agent-strategies`).
- `main.py` uses plain strings: the listing, the invalid-name check and `_run_strategy` read `available_strategies()`
  instead of `Strategies`. `strategy.value` becomes the name itself. The usage text and exit codes stay the same.
- `strategies/common/yahoo_daily_bars.py` moves to the core as `backtesting/data/yahoo_daily_bars.py` (it imports only core
  modules). The two dashboard readers import it from there.

### Strategies package

- Entry points, one per old `Strategies` member, group `trading_agent_framework.strategies`:
  `bill_ackman`, `bull_bear`, `congress_trades`, `cross_momentum`, `earnings_drift`, `earnings_drift_baseline`,
  `fallout_defensive_swing`, `insider_trades`, `news_binary`, `ray_dalio`, `sector_pods`,
  `vwap_pullback_continuation`. Each points at its builder in `trading_agent_strategies.builders`, same signature as today
  (`(broker, mode, parameters) -> Strategy | None`).
- `[project.scripts]` `batch-universe` and `bull-bear-scores` move to this package's `pyproject.toml`.
- `common/batch_us_stock_universe.py` has `PROJECT_ROOT = Path(__file__).resolve().parents[4]`. After the move that index
  points at the wrong folder and the universe file would be written to the wrong place without any error. It must use
  `find_project_root()`.
- All `trading_agent_framework.strategies.X` imports become `trading_agent_strategies.X`: source, `tests/` (about 126
  files), `scripts/` (about 20 files), the root and nested `CLAUDE.md`, `README.md`. Historical files under `docs/` are
  records and are left as they are.
- Dependencies: only `trading-agent-framework` (a workspace source). It already pins `pandas`, `numpy`, `httpx`, `yfinance`,
  `langgraph`, `rich` and `pypdf`.

### Root `pyproject.toml`

- Add `[tool.uv.workspace]`; remove the empty `strategies = []` extra.
- Add `packages/*/src` to ruff `src`, pyright `include`, coverage `source` and interrogate `paths`.
- The core's wheel keeps `packages = ["src/trading_agent_framework"]`, so strategy code is no longer in it.

### Tests and CI

- Strategy tests stay in `tests/strategies/`; the working tree runs them with `uv sync --all-packages`.
- New tests: (1) importing `trading_agent_framework` and `utils.strategy_factory` in a fresh interpreter does not put any
  `trading_agent_strategies` module in `sys.modules`; (2) `available_strategies()` returns exactly the 12 names above and
  each loads to a callable; (3) `build_strategy` with an empty group raises the message above. `test_main.py` and
  `test_strategy_factory.py` move from the enum to names.
- `tests/fundamentals/test_sec.py:324` imports `ANNUAL_FLOW_TAGS` from `bill_ackman`. That core test gets its own local value.
- `.github/workflows/ci.yml`: `uv sync --extra dashboard` becomes `uv sync --all-packages --extra dashboard`.

### Known traps

- Entry points are written at install time: after editing them, run `uv sync` again.
- `find_project_root()` returns the nearest `pyproject.toml`. Running `agent` from inside `packages/strategies/` would find
  the wrong root. Documented as "run from the repo root"; not changed here.
- The user's uncommitted work is `pyproject.toml`, `uv.lock` and the untracked `strategies/__init__.py`. The `strategies = []`
  line goes away and that `__init__.py` moves with the package.

## Left to the builder

- Order of steps so the tree is green after each commit (move `yahoo_daily_bars` first; discovery before the move).
- Exact `uv.lock` regeneration, and whether the strategies `pyproject.toml` needs `[tool.hatch]` settings beyond `packages`.
- Whether to guard `find_project_root()` against the workspace-member case.
