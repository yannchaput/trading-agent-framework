# Strategies package split Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Move `strategies/` out of the core into its own uv-workspace package, `trading_agent_strategies`, that the core finds through entry points, so the core installs and imports without any strategy.

**Architecture:** One repo, two distributions (core at the root, strategies in `packages/strategies/`), one `uv.lock`. The core's `strategy_factory` stops importing strategies and discovers builders through the `trading_agent_framework.strategies` entry-point group. Work is staged so every commit is green: shared Yahoo code to the core, workspace skeleton, mechanical move and rename, discovery, switch-over, docs.

**Tech Stack:** Python 3.14, uv 0.13 workspaces, hatchling, `importlib.metadata` entry points, pytest, ruff, pyright.

**Spec:** `docs/superpowers/specs/2026-12-02-strategies-package-split-design.md` (approved; the spec wins on any conflict).

## Global Constraints

- `uv sync` at the repo root installs and imports the core only; nothing in the core imports `trading_agent_strategies`.
- `pypdf` stays in the core's `dependencies`; no dependency moves between packages; no new extras; no PyPI publishing.
- Strategy names, parameters, backtest results and `client_order_id` prefixes are unchanged (the 12 CLI names stay exactly: `bill_ackman`, `bull_bear`, `congress_trades`, `cross_momentum`, `earnings_drift`, `earnings_drift_baseline`, `fallout_defensive_swing`, `insider_trades`, `news_binary`, `ray_dalio`, `sector_pods`, `vwap_pullback_continuation`).
- Entry-point group: `trading_agent_framework.strategies`. Builder signature: `(broker: Broker, mode: TradingMode, parameters: Mapping[str, Any]) -> Strategy | None`.
- Strategy tests stay in the root `tests/` (they use `tests.fakes`); the strategies package depends only on `trading-agent-framework`.
- Quality gate on every commit: `uv run ruff check`, `uv run ruff format --check`, `uv run pyright`, `uv run pytest`, `uv run interrogate -v` (coverage `uv run pytest --cov` >= 80% at the end). No `# noqa`, `# type: ignore`, `# pragma: no cover`. Google docstrings on every new public function.
- Work on branch `refactor/strategies-package` (never commit to `main`); no push, PR or merge without the user's go-ahead. Do not touch `TODO.md` or `.gitignore`.
- `docs/` is excluded locally: add docs with `git add -f`. Python code blocks in `docs/` are formatted by CI: keep them ruff-formatted.
- Commit messages end with the attribution trailer given by the session.

## Review Focus

- `agent` with no strategies installed prints an install hint and exits 1 (no traceback). Test in Task 5.
- `agent nope backtesting` with strategies installed still prints "Invalid strategy name" and the list, exit 1. Test in Task 5.
- Two distributions register one name with different targets: `ConfigurationError` naming the strategy (the same registration twice is fine). Test in Task 4.
- A strategy module that fails to import: listing still works, and building it raises `ConfigurationError` naming the strategy. Tests in Tasks 4 and 5.
- `batch-universe` writes to `<repo root>/data/universe` after the move (the old `parents[4]` would point at the wrong folder with no error). Test in Task 3.

---

### Task 1: Move `yahoo_daily_bars` into the core

**Files:**
- Move: `src/trading_agent_framework/strategies/common/yahoo_daily_bars.py` -> `src/trading_agent_framework/backtesting/data/yahoo_daily_bars.py`
- Move: `tests/strategies/common/test_yahoo_daily_bars_batch.py` -> `tests/backtesting/data/test_yahoo_daily_bars_batch.py`
- Modify (imports): `dashboard/account_reader.py`, `dashboard/reader.py`, `strategies/common/daily_bars.py`, `strategies/sector_pods/agent_sector_pods.py`, `strategies/bull_bear/agent_bull_bear.py`, `strategies/bull_bear/batch/scores_cli.py`, `strategies/cross_momentum/agent_cross_momentum.py`, `tests/strategies/test_cross_momentum_yahoo_bars.py`

**Interfaces:**
- Produces: `trading_agent_framework.backtesting.data.yahoo_daily_bars` with the same public names as today (`YahooDailyBars`, `BarsSource`, `HISTORY_BARS`).

- [ ] **Step 1:** `git switch -c refactor/strategies-package`; `git mv` the module and the test as listed.
- [ ] **Step 2:** In every `.py` under `src tests scripts`, replace `trading_agent_framework.strategies.common.yahoo_daily_bars` with `trading_agent_framework.backtesting.data.yahoo_daily_bars` (`grep -rl ... | xargs sed -i`). Then `uv run ruff check --fix --select I` and `uv run ruff format`.
- [ ] **Step 3:** Run `uv run pytest tests/backtesting/data tests/strategies tests/dashboard -q`. Expected: all pass.
- [ ] **Step 4:** Check the dashboard no longer touches strategies: `grep -rn "trading_agent_framework.strategies" src --include=*.py | grep -v "^src/trading_agent_framework/strategies/"` must list only `utils/strategy_factory.py`.
- [ ] **Step 5:** Run the full gate, then `git add -A src tests && git commit -m "refactor: move yahoo_daily_bars to backtesting/data (core no longer needs strategies/common)"`.

### Task 2: Workspace skeleton

**Files:**
- Modify: `pyproject.toml`, `.github/workflows/ci.yml`
- Create: `packages/strategies/pyproject.toml`, `packages/strategies/src/trading_agent_strategies/__init__.py`

**Interfaces:**
- Produces: workspace member `trading-agent-strategies` (importable `trading_agent_strategies`, `__version__`), installed only by `--all-packages` or `--package trading-agent-strategies`.

- [ ] **Step 1:** Root `pyproject.toml`: add `[tool.uv.workspace]` with `members = ["packages/*"]`; remove `strategies = []` if still present; extend `[tool.ruff] src`, `[tool.pyright] include`, `[tool.coverage.run] source` and `[tool.interrogate] paths` with `packages/strategies/src` (keep the existing entries).
- [ ] **Step 2:** Create `packages/strategies/pyproject.toml`: name `trading-agent-strategies`, version `0.1.3`, `requires-python = ">=3.14"`, `dependencies = ["trading-agent-framework"]`, `[tool.uv.sources] trading-agent-framework = { workspace = true }`, hatchling build system, `[tool.hatch.build.targets.wheel] packages = ["src/trading_agent_strategies"]`.
- [ ] **Step 3:** Create `__init__.py` with a module docstring and `__version__ = get_version("trading-agent-strategies")` (import `get_version` from `trading_agent_framework.utils.package_helper`).
- [ ] **Step 4:** `.github/workflows/ci.yml`: the sync line becomes `uv sync --all-packages --extra dashboard`.
- [ ] **Step 5:** Run `uv lock` then `uv sync --all-packages --extra dashboard`. Expected: success (if uv rejects `--extra` with `--all-packages`, report the exact error and use `--all-packages` plus a second `uv sync --extra dashboard --inexact`; update CI to match). Then `uv run python -c "import trading_agent_strategies as s; print(s.__version__)"` prints `0.1.3`.
- [ ] **Step 6:** Prove the core-only default: `uv sync --extra dashboard` then `uv run python -c "import trading_agent_strategies"` must fail with `ModuleNotFoundError`; then re-run the Step 5 sync.
- [ ] **Step 7:** Full gate; commit `build: add the strategies workspace package skeleton`.

### Task 3: Move the code and rename the imports

**Files:**
- Move: every directory under `src/trading_agent_framework/strategies/` (`bill_ackman bull_bear common congress_trades cross_momentum earnings_drift fallout_defensive_swing insider_trades news_builtin ray_dalio sector_pods vwap_pullback`) and its `CLAUDE.md` -> `packages/strategies/src/trading_agent_strategies/`
- Modify: root `pyproject.toml` (scripts), `packages/strategies/pyproject.toml` (scripts), every `.py` under `src tests scripts` that imports strategies, `common/batch_us_stock_universe.py`
- Test: `tests/strategies/common/test_batch_universe_paths.py`

**Interfaces:**
- Produces: `trading_agent_strategies.<strategy>` (same sub-structure as before); `trading_agent_strategies.common.batch_us_stock_universe.default_output_dir() -> Path` (returns `find_project_root() / "data" / "universe"`; replaces `PROJECT_ROOT` and `DEFAULT_OUTPUT_DIR`).
- Until Task 5, `utils/strategy_factory.py` still imports the strategies (by their new names): a deliberate, temporary state.

- [ ] **Step 1:** `git mv` each directory and `strategies/CLAUDE.md` into `packages/strategies/src/trading_agent_strategies/`. Then delete the leftover old folder (it holds only the untracked `__init__.py` and `__pycache__`; check with `git status --short src/trading_agent_framework/strategies` first): `rm -rf src/trading_agent_framework/strategies`.
- [ ] **Step 2:** `grep -rl "trading_agent_framework\.strategies" src packages tests scripts --include=*.py | xargs sed -i 's/trading_agent_framework\.strategies/trading_agent_strategies/g'`. Then `uv run ruff check --fix --select I` and `uv run ruff format` (the new first-party name sorts after `trading_agent_framework`).
- [ ] **Step 3:** Move the two entry points: delete `batch-universe` and `bull-bear-scores` from the root `[project.scripts]`; add them to `packages/strategies/pyproject.toml` as `batch-universe = "trading_agent_strategies.common.batch_us_stock_universe:main"` and `bull-bear-scores = "trading_agent_strategies.bull_bear.batch.scores_cli:main"`.
- [ ] **Step 4:** Write the failing test file `tests/strategies/common/test_batch_universe_paths.py`:

```python
from pathlib import Path

import pytest

from trading_agent_framework.config import find_project_root
from trading_agent_strategies.common.batch_us_stock_universe import default_output_dir


def test_default_output_dir_is_data_universe_under_the_repo_root() -> None:
    assert default_output_dir() == find_project_root() / "data" / "universe"
    assert (default_output_dir().parent.parent / "pyproject.toml").is_file()


def test_default_output_dir_follows_the_working_directory(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    root = tmp_path.resolve()
    (root / "pyproject.toml").write_text("")
    monkeypatch.chdir(root)

    assert default_output_dir() == root / "data" / "universe"
```

- [ ] **Step 5:** Run it; expected FAIL (`default_output_dir` is not defined). Then in `batch_us_stock_universe.py` replace `PROJECT_ROOT`/`DEFAULT_OUTPUT_DIR` with `default_output_dir()` and update every use (`grep -rn "PROJECT_ROOT\|DEFAULT_OUTPUT_DIR" src packages tests scripts`); argparse defaults call it at run time, not import time. Re-run; expected PASS.
- [ ] **Step 6:** `uv sync --all-packages --extra dashboard` (refreshes the console scripts), then `uv run pytest -q` (whole suite). Expected: all pass; fix any test that located a file relative to the old tree.
- [ ] **Step 7:** `uv run batch-universe --help` and `uv run bull-bear-scores --help` both print usage. Full gate; commit `refactor: move strategies to the trading_agent_strategies workspace package`.

### Task 4: Entry-point discovery in the core

**Files:**
- Modify: `src/trading_agent_framework/utils/strategy_factory.py`
- Test: `tests/test_strategy_discovery.py`

**Interfaces:**
- Produces: `STRATEGY_ENTRY_POINT_GROUP: str = "trading_agent_framework.strategies"`; `available_strategies() -> dict[str, EntryPoint]` (names sorted as returned by `entry_points`; imports nothing; the same name registered twice with equal targets collapses to one; with different targets raises `ConfigurationError` naming the strategy).
- `strategy_factory` imports `EntryPoint, entry_points` from `importlib.metadata` at module level (tests monkeypatch `strategy_factory.entry_points`).

- [ ] **Step 1:** Write `tests/test_strategy_discovery.py`:

```python
from importlib.metadata import EntryPoint

import pytest

from trading_agent_framework.utils import strategy_factory
from trading_agent_framework.utils.errors import ConfigurationError
from trading_agent_framework.utils.strategy_factory import STRATEGY_ENTRY_POINT_GROUP, available_strategies


def _entry_point(name: str, value: str = "no_such_module:build") -> EntryPoint:
    return EntryPoint(name=name, value=value, group=STRATEGY_ENTRY_POINT_GROUP)


def _install(monkeypatch: pytest.MonkeyPatch, *entry_points: EntryPoint) -> None:
    monkeypatch.setattr(strategy_factory, "entry_points", lambda group: list(entry_points))


def test_available_strategies_lists_names_without_importing_anything(monkeypatch: pytest.MonkeyPatch) -> None:
    _install(monkeypatch, _entry_point("bull_bear"), _entry_point("ray_dalio"))

    assert list(available_strategies()) == ["bull_bear", "ray_dalio"]


def test_the_same_registration_twice_is_not_an_error(monkeypatch: pytest.MonkeyPatch) -> None:
    _install(monkeypatch, _entry_point("bull_bear", "a:build"), _entry_point("bull_bear", "a:build"))

    assert list(available_strategies()) == ["bull_bear"]


def test_two_targets_for_one_name_is_an_error(monkeypatch: pytest.MonkeyPatch) -> None:
    _install(monkeypatch, _entry_point("bull_bear", "a:build"), _entry_point("bull_bear", "b:build"))

    with pytest.raises(ConfigurationError, match="bull_bear"):
        available_strategies()
```

- [ ] **Step 2:** Run `uv run pytest tests/test_strategy_discovery.py -q`; expected FAIL (names undefined).
- [ ] **Step 3:** Add the constant and `available_strategies()` to `strategy_factory.py` (dict comprehension over `entry_points(group=STRATEGY_ENTRY_POINT_GROUP)` with the duplicate check). `build_strategy` and the enum are untouched in this task. Re-run; expected PASS.
- [ ] **Step 4:** Full gate; commit `feat: discover strategies through entry points`.

### Task 5: Switch the core to entry points and drop the enum

**Files:**
- Create: `packages/strategies/src/trading_agent_strategies/builders.py`
- Modify: `packages/strategies/pyproject.toml`, `src/trading_agent_framework/utils/strategy_factory.py`, `src/trading_agent_framework/main.py`, `tests/test_main.py`
- Move: `tests/test_strategy_factory.py` -> `tests/strategies/test_builders.py`
- Test: `tests/test_strategy_discovery.py` (add), `tests/test_core_standalone.py` (create), `tests/test_main.py`, `tests/strategies/test_builders.py`

**Interfaces:**
- Consumes: `available_strategies()` and `STRATEGY_ENTRY_POINT_GROUP` from Task 4.
- Produces in `builders.py`: `build_bill_ackman`, `build_bull_bear`, `build_congress_trades`, `build_cross_momentum`, `build_earnings_drift`, `build_earnings_drift_baseline`, `build_fallout_defensive_swing`, `build_insider_trades`, `build_news_binary`, `build_ray_dalio`, `build_sector_pods`, `build_vwap_pullback_continuation`, each with the builder signature above and the body of today's matching `_build_*` function; plus the private `_build_with_universe` and the import of `load_cross_momentum_universe` (tests patch `builders.load_cross_momentum_universe`).
- Produces in the core: `build_strategy(name: str, broker: Broker, mode: TradingMode, window: PredefinedWindow | None = None) -> Strategy | None`; `StrategyBuilder` type alias kept; the `Strategies` enum, `_STRATEGY_BUILDERS` and every strategy import are deleted from `strategy_factory.py`.
- `build_strategy` errors (all `ConfigurationError`): empty group -> message contains `uv sync --package trading-agent-strategies`; unknown name -> `Invalid strategy name: <name>`; `ImportError` while loading -> message contains the strategy name, chained with `from`.
- `main.py`: strategy names are plain `str`; `_run_strategy(console, trading_mode, strategy: str, window=None)`; right after the banner, `main()` exits 1 with the install hint when `available_strategies()` is empty; the listings print `sorted(available_strategies())`.

- [ ] **Step 1:** Add the failing tests. In `tests/test_strategy_discovery.py` (using `SimpleNamespace(load=...)` as a fake entry point returned by a monkeypatched `strategy_factory.available_strategies`): `test_build_strategy_passes_the_window_as_parameters` (a fake builder records `parameters`; no window -> `{}`; `PredefinedWindow.MONTH` -> `backtesting_start`/`backtesting_end` equal `backtest_window(PredefinedWindow.MONTH)`), `test_no_strategies_installed_raises_with_the_install_hint`, `test_unknown_name_raises` (match `Invalid strategy name: nope`), `test_a_strategy_that_fails_to_import_raises_naming_it` (`load` raises `ImportError`; match the name). In `tests/test_main.py`: replace every `Strategies.X` with its string (`"news_binary"`, `"bull_bear"`), monkeypatch `main_module.available_strategies` to `{"bull_bear": None, "news_binary": None}` where `main()` runs, and add `test_no_strategies_installed_exits_with_the_install_hint` (patch it to `{}`, `main()` raises `SystemExit` code 1, captured output contains `uv sync --package trading-agent-strategies`) and keep `test_an_unknown_strategy_name_exits`. Create `tests/test_core_standalone.py`:

```python
import subprocess
import sys

CODE = """
import sys
import trading_agent_framework.main
import trading_agent_framework.utils.strategy_factory
print(",".join(sorted(name for name in sys.modules if name.startswith("trading_agent_strategies"))))
"""


def test_importing_the_core_does_not_import_the_strategies_package() -> None:
    result = subprocess.run([sys.executable, "-c", CODE], capture_output=True, text=True, check=True)

    assert result.stdout.strip() == ""
```

- [ ] **Step 2:** `git mv tests/test_strategy_factory.py tests/strategies/test_builders.py`. In it, replace `Strategies.X` with the name strings, `strategy_factory` monkeypatch targets with the `builders` module, and replace `test_every_strategy_has_a_builder` and `test_strategy_names_are_the_cli_names` with one test: `set(available_strategies()) ==` the 12 names, and each `entry_point.load()` is callable.
- [ ] **Step 3:** Run `uv run pytest tests/test_strategy_discovery.py tests/test_main.py tests/test_core_standalone.py tests/strategies/test_builders.py -q`; expected FAIL.
- [ ] **Step 4:** Create `builders.py` (move the builder functions out of `strategy_factory.py`, rename to the public names above). Add to `packages/strategies/pyproject.toml` a `[project.entry-points."trading_agent_framework.strategies"]` table with the 12 `name = "trading_agent_strategies.builders:build_<name>"` lines. Run `uv sync --all-packages --extra dashboard` (entry-point metadata is written at install time).
- [ ] **Step 5:** Rewrite `strategy_factory.py` and `main.py` as specified in Interfaces (drop unused imports and the now-unused `logger`).
- [ ] **Step 6:** `tests/fundamentals/test_sec.py` (about line 324) imports `ANNUAL_FLOW_TAGS` from `trading_agent_strategies.bill_ackman`; a core test must not need the strategies package, so give that test a local copy of the value. Re-run the Step 3 command; expected PASS. Then `uv run pytest -q`; expected all pass.
- [ ] **Step 7:** Full gate; commit `refactor: the core finds strategies through entry points; drop the Strategies enum`.

### Task 6: Documentation and install flow

**Files:**
- Modify: `CLAUDE.md` (root), `README.md`, every `CLAUDE.md` under `packages/strategies/src/trading_agent_strategies/`

- [ ] **Step 1:** Root `CLAUDE.md`: Commands (`uv sync --all-packages --extra dashboard` for development; `agent` finds strategies through entry points; `batch-universe`/`bull-bear-scores` need the strategies package), Architecture (the nested `strategies/CLAUDE.md` index now lives at `packages/strategies/src/trading_agent_strategies/CLAUDE.md`; mention the workspace and the entry-point group), and remove the "see `Strategies` in `utils/strategy_factory.py`" wording. README rows "Sync dependencies" and "Run a strategy" likewise.
- [ ] **Step 2:** In the moved nested `CLAUDE.md` files, change "Paths are relative to `src/trading_agent_framework/`" to "Paths are relative to `packages/strategies/src/trading_agent_strategies/`" and strip the leading `strategies/` from backticked paths (`sed 's#`strategies/#`#g'`), then `grep -rn "strategies/" packages/strategies --include=CLAUDE.md` and fix the leftovers by hand. Replace `utils/strategy_factory.py`'s `Strategies` mentions with "the `trading_agent_framework.strategies` entry points".
- [ ] **Step 3:** Check which command keeps the strategies installed for day-to-day use: after `uv sync --all-packages --extra dashboard`, does a plain `uv run agent` still list the 12 strategies? Write the command that works (`uv run agent ...` or `uv run --all-packages agent ...`) into README and root `CLAUDE.md`.
- [ ] **Step 4:** Commit `docs: describe the strategies workspace package and the install flow`.

### Task 7: Final verification and review passes

- [ ] **Step 1:** Full gate with numbers: `uv run ruff check`, `uv run ruff format --check`, `uv run pyright`, `uv run pytest --cov` (>= 80%), `uv run interrogate -v` (>= 80%).
- [ ] **Step 2:** Core-only check: `uv sync --extra dashboard`, then `uv run agent` prints the install hint and exits 1; `uv run python -c "import trading_agent_framework.main"` works. Then `uv sync --all-packages --extra dashboard`, and `uv run agent` lists the 12 names.
- [ ] **Step 3:** Run `/simplify` and `/code-simplifier` on the whole diff, re-run the gate, stage, run `/ponytail:ponytail-review`; fix every "Must fix", list the "Should fix" for the user.
- [ ] **Step 4:** Add the spec and this plan with `git add -f docs/superpowers/specs/2026-12-02-strategies-package-split-design.md docs/superpowers/plans/2026-12-02-strategies-package-split.md` and commit. Stop: push, PR and merge wait for the user.
