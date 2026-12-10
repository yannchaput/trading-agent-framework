# Janus Trading Credentials Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Under `--janus`, build the broker from the trading keys in the Janus config, never from the strategy's env file.

**Architecture:** `brokers/janus/config.py` reads the config's `credentials` into the override entries of an env
mapping (`BROKER`, `BROKER_API_IS_PAPER`, `ALPACA_API_KEY`, `ALPACA_API_SECRET`). `supervise` takes a broker builder
instead of a built broker and, under Janus, calls it with `{**os.environ, **overrides}`; `build_broker(strategy,
env=...)` already reads everything from that mapping. The dashboard reads the Janus account with the same keys and a
Janus strategy's market data with its `ALPACA_DATA_*` keys only.

**Tech Stack:** Python 3.14, uv, pytest, Streamlit (dashboard).

**Spec:** `docs/superpowers/specs/2026-12-10-janus-credentials-design.md`

## Global Constraints

- Paths are relative to `src/trading_agent_framework/` unless they start with `tests/`, `docs/` or `packages/`.
- Credential key names are the env-file names: `ALPACA_API_KEY`, `ALPACA_API_SECRET`, `TASTYTRADE_CLIENT_SECRET`,
  `TASTYTRADE_REFRESH_TOKEN`, `TASTYTRADE_ACCOUNT_NUMBER`, inside a top-level `"credentials"` object.
- Tastytrade keys are refused with a message containing `Janus does not support Tastytrade yet`.
- The config file's mode decides the endpoint: paper config → `BROKER_API_IS_PAPER=true`, live → `false`.
- No error message ever contains a key value. Keys never reach `os.environ`.
- Standalone startup behaves as today; the standalone check reads budgets only, never credentials.
- Version 0.2.1 in `pyproject.toml` and `packages/strategies/pyproject.toml` (then `uv lock`).
- Hand-written fakes (`tests/fakes.py`), never `MagicMock`; Google docstrings; no `# noqa`, `# type: ignore`, `# pragma: no cover`.
- Gate: `uv run ruff check`, `uv run ruff format --check`, `uv run pyright` (0 errors), `uv run pytest --cov -q` (0 warnings, >= 80%), `uv run interrogate -v` (>= 80%).
- Commit trailer: `Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>`.

## Review Focus

- A strategy whose env file says `BROKER=tastytrade` (sector_pods) run with `--janus`: gets Alpaca from the Janus keys,
  and the Tastytrade-sandbox guard does not fire. (Task 2 test)
- A strategy env with `BROKER_API_IS_PAPER=false` under the paper Janus config: paper endpoint. (Task 2 test)
- A Janus config with no `credentials` while the strategy env has valid Alpaca keys: refused, no fallback. (Task 1 and Task 2 tests)
- A credential value that is not a non-blank string (number, null, `"  "`): refused without echoing it. (Task 1 test)
- A Janus strategy whose env file has no `ALPACA_API_*`: the Live/Paper tabs still show its slice. (Task 3 test)

---

### Task 1: Read the Janus credentials

**Files:**
- Modify: `brokers/janus/config.py`
- Test: `tests/brokers/janus/test_config.py`

**Interfaces:**
- Produces: `janus_trading_env(path: Path, mode: TradingMode) -> dict[str, str]`, the override entries
  `{"BROKER": "alpaca", "BROKER_API_IS_PAPER": "true"|"false", "ALPACA_API_KEY": ..., "ALPACA_API_SECRET": ...}`.
  Raises `ConfigurationError` (missing file and invalid JSON as `load_budgets` does).

- [ ] **Step 1: Write the failing tests** in `tests/brokers/janus/test_config.py`:
  - `test_janus_trading_env_reads_alpaca_keys_and_mode`: paper config with both Alpaca keys →
    `{"BROKER": "alpaca", "BROKER_API_IS_PAPER": "true", "ALPACA_API_KEY": "k", "ALPACA_API_SECRET": "s"}`; the same
    file read with `TradingMode.LIVE` → `"BROKER_API_IS_PAPER": "false"`.
  - `test_janus_trading_env_refuses` parametrized over: no `credentials`; `{}`; Alpaca key without secret; secret
    `"  "`; key `123`; key `null`; one Alpaca and one Tastytrade key; the three Tastytrade keys. Each raises
    `ConfigurationError`; the Tastytrade case matches `Janus does not support Tastytrade yet`; for every case, the
    secret test values (e.g. `"s3cr3t"`) do not appear in `str(exc)`.
  - `test_load_budgets_ignores_credentials`: a config with `credentials` and `strategies` → the budgets as before.
- [ ] **Step 2: Run** `uv run pytest tests/brokers/janus/test_config.py -q`. Expected: the new tests FAIL (`janus_trading_env` not defined).
- [ ] **Step 3: Implement** `janus_trading_env` in `brokers/janus/config.py`. Read the JSON the way `load_budgets` does
  (a small shared `_read_json(path) -> dict` helper for both is fine). Unknown keys inside `credentials` are refused
  too (a typo must not silently drop a key).
- [ ] **Step 4: Run** the same command. Expected: PASS.
- [ ] **Step 5: Commit** `feat(janus): read the trading keys from the Janus config`.

### Task 2: Build the Janus broker from the Janus keys

**Files:**
- Modify: `brokers/janus/setup.py`, `main.py`
- Test: `tests/brokers/janus/test_setup.py`, `tests/test_main.py`

**Interfaces:**
- Consumes: `janus_trading_env` (Task 1).
- Produces: `supervise(build: Callable[[Mapping[str, str] | None], Broker], strategy: str, mode: TradingMode, janus: bool, project_root: Path) -> Broker`.
  Standalone: config check first (unchanged rules), then `build(None)`. Janus: `load_budgets`, strategy listed,
  `janus_trading_env`, then `build({**os.environ, **overrides})`, then the existing Alpaca and budgets-fit checks.
  `main.py` passes `lambda env: build_broker(strategy, env=env)` and calls `_refuse_tastytrade_sandbox()` only when
  not `janus`.

- [ ] **Step 1: Write the failing tests.**
  - `test_setup.py`: replace the existing tests' built broker with a recording builder (a small function that
    appends the mapping it got and returns the fake `AlpacaBroker`). Keep every existing assertion. New:
    `test_supervise_janus_builds_from_the_config_keys` (config keys `k`/`s`, `monkeypatch.setenv` of other
    `ALPACA_API_KEY`, `BROKER=tastytrade`, `BROKER_API_IS_PAPER=false`, mode paper → the builder got `k`, `s`,
    `alpaca`, `"true"`, and `os.environ["ALPACA_API_KEY"]` is unchanged);
    `test_supervise_janus_refuses_without_credentials` (env has keys, config has none → `ConfigurationError`, builder
    never called); `test_supervise_standalone_ignores_janus_credentials` (config without credentials, strategy not
    listed → builder called with `None`); `test_supervise_standalone_refused_before_building` (listed → builder never called).
  - `tests/test_main.py`: update the fakes of `supervise`/`build_broker` to the new signature; new
    `test_janus_skips_the_tastytrade_sandbox_guard` (`BROKER=tastytrade`, `BROKER_API_IS_PAPER=true`, `--janus paper`
    → `supervise` is reached; without `--janus` the sandbox error still prints).
- [ ] **Step 2: Run** `uv run pytest tests/brokers/janus/test_setup.py tests/test_main.py -q`. Expected: FAIL on the new signature.
- [ ] **Step 3: Implement** the new `supervise` and the `main.py` wiring. Update `supervise`'s docstring (Args, Raises).
- [ ] **Step 4: Run** the same command, then `uv run pytest -q`. Expected: PASS.
- [ ] **Step 5: Commit** `feat(janus): build the supervised broker from the Janus keys`.

### Task 3: Dashboard reads the Janus account with the Janus keys

**Files:**
- Modify: `dashboard/janus_reader.py`, `dashboard/account_reader.py`, `dashboard/_pages/account.py`
- Test: `tests/dashboard/test_janus_reader.py`, `tests/dashboard/test_account_reader.py`, the Live/Paper page test file

**Interfaces:**
- Consumes: `janus_trading_env`, `config_path` (`brokers/janus/config.py`).
- Produces: `account_reader.load_data_credentials(strategy: str, mode: str, env_dir: Path) -> AlpacaCredentials`
  (`ALPACA_DATA_*` only). `account_settings(strategy, mode, env_dir)` returns, for a strategy of the mode's Janus
  config, `BrokerSettings(kind=ALPACA, is_paper=mode == "paper")` without reading its trading keys.

- [ ] **Step 1: Write the failing tests.**
  - `janus_overview` builds its account client from the config's keys: an env file for the first strategy with
    different `ALPACA_API_*` and the config keys `k`/`s` → the trading credentials used are `k`/`s` (capture via a
    monkeypatched `build_trading_client`); a config without credentials → `ConfigurationError`.
  - `load_strategy_pnl` and `account_settings` for a Janus strategy whose env file has only `ALPACA_DATA_*` keys:
    no error; `account_settings` → Alpaca, paper for the paper tab.
  - The Live/Paper caption for a Janus strategy says `Janus` (e.g. `bull_bear · paper Alpaca account (Janus)`) and
    shows no mode warning.
- [ ] **Step 2: Run** `uv run pytest tests/dashboard -q`. Expected: the new tests FAIL.
- [ ] **Step 3: Implement.** `janus_overview`: trading creds `AlpacaCredentials.for_trading(env=janus_trading_env(...))`,
  data creds `load_data_credentials(first strategy)`; update its docstring. `load_strategy_pnl` Janus branch: use
  `load_data_credentials`. `account_settings`: the Janus branch above. Page caption: append ` (Janus)` for a Janus strategy.
- [ ] **Step 4: Run** `uv run pytest tests/dashboard -q`. Expected: PASS.
- [ ] **Step 5: Commit** `feat(dashboard): read the Janus account with the Janus keys`.

### Task 4: Docs, examples and version

**Files:**
- Modify: `README.md` (Janus section), `brokers/CLAUDE.md` (## Janus), `dashboard/CLAUDE.md` (Janus bullet),
  `pyproject.toml`, `packages/strategies/pyproject.toml`, `uv.lock`

- [ ] **Step 1:** README: the config example gains `"credentials": {"ALPACA_API_KEY": "...", "ALPACA_API_SECRET": "..."}`;
  "How to run it" step 1 becomes "put the trading keys in the Janus config" (strategy env files keep their own trading
  keys for standalone, ignored under Janus; market data and news keys stay in the env files); say that keys are read
  at startup (restart after changing them), Tastytrade is not supported yet, and the config now holds secrets (it is
  under `data/`, ignored by git: never force-add it).
- [ ] **Step 2:** `brokers/CLAUDE.md` ## Janus: one bullet — under `--janus` the broker is built only from the Janus
  config's keys (one key set, one account), and the strategy's own trading keys never connect. `dashboard/CLAUDE.md`:
  extend the Janus bullet — the Janus account is read with the config's keys, a Janus strategy's data with its `ALPACA_DATA_*`.
- [ ] **Step 3:** version `0.2.1` in both `pyproject.toml`, then `uv lock`.
- [ ] **Step 4:** full gate (Global Constraints). Expected: all green.
- [ ] **Step 5: Commit** `docs(janus): trading keys in the Janus config; v0.2.1`.

After the branch is merged, the two example configs in the main checkout's `data/janus/` (outside git) get a
placeholder `credentials` object; that edit is outside this worktree, so it waits for the user's go-ahead.
