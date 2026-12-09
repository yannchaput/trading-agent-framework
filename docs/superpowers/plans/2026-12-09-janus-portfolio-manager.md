# Janus Portfolio Manager Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Run several strategies, one process each, on one Alpaca account, each seeing and spending only its own slice, chosen with `agent <strategy> <mode> --janus`.

**Architecture:** `JanusBroker` wraps the real `AlpacaBroker` behind the `Broker` interface. A shared SQLite ledger (`data/janus/janus_ledger-<mode>.db`) records every order Janus lets through and its fills. A strategy's cash and shares are computed from those rows. A hand-written JSON config (`data/janus/janus_config-<mode>.json`) holds the budgets. Every order is checked and sent inside one `BEGIN IMMEDIATE` transaction, so two processes never spend the same cash.

**Tech Stack:** Python 3.14, `sqlite3` (stdlib), `Decimal`, alpaca-py, Streamlit (dashboard), pytest with the hand-written fakes in `tests/fakes.py`.

**Spec:** `docs/superpowers/specs/2026-12-09-janus-portfolio-manager-design.md`

## Global Constraints

- Money is `Decimal` in `brokers/janus/`; stored in SQLite as TEXT, parsed back with `Decimal(text)`. Floats only in `dashboard/janus_reader.py` (the dashboard seam).
- The ledger is written only from the strategy thread (no stream-thread writes); one `sqlite3` connection per `JanusLedger`, `isolation_level=None`, `PRAGMA busy_timeout = 60000`, `PRAGMA journal_mode = WAL`.
- Timestamps come from `broker.clock.now()`, never `datetime.now()`.
- A refused order raises `JanusRefusedError(OrderValidationError)` (new, in `utils/errors.py`) so the `Rebalancer` (catches `TradingFrameworkError`) handles it like `InsufficientFundsError`.
- Janus runs on Alpaca only: `--janus` with any other `BROKER` exits with an error.
- No `# noqa`, `# type: ignore`, `# pragma: no cover`. Google docstrings on every public name. KISS: plain functions and dataclasses.
- Version `0.2.0` for both `trading_agent_framework` and `trading-agent-strategies`.
- `docs/` is excluded locally (`.git/info/exclude`): add docs with `git add -f`, and run `uv run ruff format --check docs` before pushing (CI checks Python blocks in plans/specs).

## Review Focus

1. **A strategy's order filled while its process was down.** On restart, the tracker no longer knows the ledger's open rows. They must be re-read with `real.pull_order` and booked, otherwise the slice's cash is wrong forever. Test in Task 2: `test_sync_reads_untracked_open_rows_from_the_broker`.
2. **`modify_order` on a buy.** Alpaca's replace gives the order a new identifier. The ledger must follow the new id, otherwise its fills are never booked. Test in Task 2: `test_modify_moves_the_ledger_row_to_the_replacement`.
3. **`close_position` / `sell_all` under Janus.** They must sell only the slice's shares, never the account's whole position, which may include another strategy's shares. Test in Task 2: `test_close_position_sells_only_the_slice_shares`.
4. **The budget file edited or broken while strategies run.** A strategy removed from the config, or a JSON typo, must refuse the next buy with a clear message, not crash the tick with a raw exception. Test in Task 2: `test_buy_refused_when_strategy_removed_from_config`.
5. **Two processes racing for the same cash.** Process A's committed order must be visible to process B's check. The test runs two `JanusLedger` objects on one file. Test in Task 1: `test_two_ledgers_on_one_file_serialize_writes`.

---

### Task 1: Config and ledger

**Files:**
- Create: `src/trading_agent_framework/brokers/janus/__init__.py`, `brokers/janus/config.py`, `brokers/janus/ledger.py`
- Modify: `src/trading_agent_framework/utils/errors.py` (add `JanusRefusedError`)
- Test: `tests/brokers/janus/test_config.py`, `tests/brokers/janus/test_ledger.py`

**Interfaces:**
- Produces (`config.py`):
  - `janus_dir(project_root: Path) -> Path`, which is `project_root / "data" / "janus"`
  - `config_path(project_root: Path, mode: TradingMode) -> Path`, which is `janus_dir(...) / f"janus_config-{mode.value}.json"`
  - `ledger_path(project_root: Path, mode: TradingMode) -> Path`, which is `janus_dir(...) / f"janus_ledger-{mode.value}.db"`
  - `load_budgets(path: Path) -> dict[str, Decimal]`, which raises `ConfigurationError` on a missing file, invalid JSON, a missing `strategies` list, a duplicate name, or a budget that is not a positive number
- Produces (`ledger.py`):
  - `@dataclass(frozen=True) Holding(quantity: Decimal, average_cost: Decimal)`
  - `@dataclass(frozen=True) LedgerOrder(identifier: str, strategy: str, symbol: str, side: str, quantity: Decimal | None, notional: Decimal | None, limit_price: Decimal | None, status: str, filled_quantity: Decimal, avg_fill_price: Decimal | None, created_at: datetime, filled_at: datetime | None)`
  - `class JanusLedger(path: Path)`, which creates the parent directory and the tables when missing
    - `write_lock() -> ContextManager[None]`: `BEGIN IMMEDIATE` … `COMMIT`; `ROLLBACK` and re-raise on any exception
    - `record_order(strategy: str, order: Order, now: datetime) -> None`
    - `update_order(identifier: str, status: OrderStatus, filled_quantity: Decimal, avg_fill_price: Decimal | None, now: datetime) -> None`: sets `filled_at = now` when `filled_quantity` grew
    - `replace_order(old_identifier: str, new: Order, now: datetime) -> None`: old row gets status `replaced`, new row inserted with the old row's strategy
    - `open_orders(strategy: str | None = None) -> list[LedgerOrder]`: rows whose status is not in `{fill, canceled, expired, error, replaced}`; `None` means every strategy
    - `filled_orders(strategy: str) -> list[LedgerOrder]`: rows with `filled_quantity > 0`, ordered by `filled_at`
    - `cash_flow(strategy: str) -> Decimal`: sum of sell proceeds, minus buy costs, plus dividend shares (filled parts at `avg_fill_price`)
    - `holdings(strategy: str) -> dict[str, Holding]`: average-cost replay of `filled_orders`. A buy adds shares and cost; a sell removes shares at the average cost. Symbols with 0 shares are dropped.
    - `record_dividend(activity_id: str, symbol: str, day: date, amount: Decimal, shares: dict[str, Decimal]) -> None`: `INSERT OR IGNORE` on `activity_id`, then splits `amount` pro rata over `shares` (strategy -> shares) into `dividend_shares(activity_id, strategy, amount)`. Nothing is inserted when `shares` is empty.
    - `dividends(strategy: str) -> list[tuple[date, Decimal]]`
    - `last_dividend_day() -> date | None`
    - `strategies() -> list[str]`: distinct strategies with at least one order

- [ ] **Step 1: Write the failing tests**
  - `test_load_budgets_reads_decimal_budgets`: the file `{"strategies": [{"name": "bull_bear", "budget": 5000}, {"name": "cross_momentum", "budget": 3000.5}]}` gives `{"bull_bear": Decimal("5000"), "cross_momentum": Decimal("3000.5")}`.
  - `test_load_budgets_rejects_bad_files` (parametrized): missing file, `"{"`, `{}`, a duplicate name, `"budget": 0`, `"budget": -1`, `"budget": "abc"`. Each raises `ConfigurationError` and the message contains the path.
  - `test_paths_follow_the_mode`: `config_path(root, TradingMode.LIVE) == root / "data/janus/janus_config-live.json"`, and `ledger_path(root, TradingMode.PAPER)` ends with `janus_ledger-paper.db`.
  - `test_holdings_and_cash_flow_replay_fills`:
    - Buy 10 @ 100 then buy 10 @ 110 gives a `Holding(20, Decimal("105"))`.
    - Then sell 5 @ 120 gives a holding of 15 @ 105 and `cash_flow == -1000 - 1100 + 600 == Decimal("-1500")`.
  - `test_partial_fill_counts_only_the_filled_part`: a buy of 10 with 4 filled @ 50 gives `cash_flow == Decimal("-200")`.
  - `test_open_orders_excludes_final_and_replaced`.
  - `test_replace_order_keeps_strategy_and_closes_old_row`.
  - `test_record_dividend_splits_pro_rata_and_ignores_duplicates`: `$30` over `{"a": 10, "b": 20}` gives `a: 10`, `b: 20`. Recording the same id again changes nothing. `last_dividend_day()` returns the day.
  - `test_write_lock_rolls_back_on_error`: an order recorded inside a `write_lock()` that then raises leaves no row.
  - `test_two_ledgers_on_one_file_serialize_writes`: ledger A takes `write_lock()` and records an order without committing yet. Ledger B, with `busy_timeout` patched to 100 ms, raises `sqlite3.OperationalError` ("locked") on its own `write_lock()`. After A commits, B's `open_orders()` sees A's row.
- [ ] **Step 2: Run the tests to make sure they fail.** Run `uv run pytest tests/brokers/janus -q`. Expected: FAIL with an `ImportError`.
- [ ] **Step 3: Implement `config.py`, `ledger.py`, `JanusRefusedError`.**
  - Tables: `orders` (PK `identifier`), `dividends` (PK `activity_id`, `symbol`, `day`, `amount`), `dividend_shares` (`activity_id`, `strategy`, `amount`).
  - Statuses are stored as `OrderStatus.value`.
  - `busy_timeout` is a module constant `BUSY_TIMEOUT_MS = 60_000` so the test can patch it.
  - Wrap `sqlite3.Error` in `BrokerError`, except inside `write_lock` where the lock wait error is re-raised as `BrokerError("Janus ledger is locked: ...")`. Adjust that test to expect `BrokerError`.
- [ ] **Step 4: Run the tests to make sure they pass.** Run `uv run pytest tests/brokers/janus -q`. Expected: all pass.
- [ ] **Step 5: Commit.** `feat(janus): budget config and SQLite ledger`.

### Task 2: `JanusBroker`

**Files:**
- Create: `src/trading_agent_framework/brokers/janus/broker.py`
- Modify: `src/trading_agent_framework/entities/account.py` (add `DividendActivity`)
- Test: `tests/brokers/janus/test_broker.py` (uses `FakeBroker`, `FakeClock` from `tests/fakes.py`)

**Interfaces:**
- Consumes: Task 1's `JanusLedger`, `load_budgets`, `Holding`, `JanusRefusedError`.
- Produces:
  - `@dataclass(frozen=True) DividendActivity(activity_id: str, symbol: str, day: date, amount: Decimal)` in `entities/account.py`
  - `DividendFetcher = Callable[[date | None], list[DividendActivity]]`: activities strictly after the given day; `None` means all of them
  - `class JanusBroker(Broker)` with `__init__(self, real: Broker, ledger: JanusLedger, config: Path, fetch_dividends: DividendFetcher)`. It calls `super().__init__(real.strategy_name, real.tracker, clock=real.clock, is_paper=real.is_paper)`. The tracker is shared, so the executor's listener and `Strategy.spendable_cash` see the real orders. `name = "janus"`.
  - `slice_balances(cash_flow: Decimal, budget: Decimal, holdings: dict[str, Holding], prices: Mapping[str, Decimal | None]) -> AccountBalances` (module function): `cash = budget + cash_flow`; `portfolio_value = cash + Σ quantity × (price or average_cost)`; `buying_power = cash`.
  - `unallocated(real: Broker, ledger: JanusLedger, budgets: dict[str, Decimal]) -> Decimal` (module function): `real.get_account().portfolio_value` minus the sum of each configured strategy's slice `portfolio_value`.

- [ ] **Step 1: Write the failing tests.** `real = FakeBroker(clock, "bull_bear")`, config `{"bull_bear": 1000, "other": 1000}`, ledger in `tmp_path`.
  - `test_get_account_is_the_slice`: after a filled buy of 2 @ 100 and a last price of 110, the result is `cash == 800`, `portfolio_value == 1020`, `buying_power == 800`.
  - `test_pull_positions_returns_only_slice_shares`: the real `FakeBroker.positions` holds 50 AAPL, the slice holds 2, and the result is one `Position` with quantity 2 whose `strategy_name` is `"bull_bear"`.
  - `test_buy_within_slice_and_account_is_sent_and_recorded`: the order is in `real.submitted`, and `ledger.open_orders("bull_bear")` has its row.
  - `test_buy_above_slice_cash_refused`: a buy of 11 @ limit 100 with $1000 of slice cash raises `JanusRefusedError`, and nothing is sent or recorded.
  - `test_buy_counts_own_open_buys`: an open unfilled buy of 6 @ 100, then a new buy of 5 @ 100, is refused.
  - `test_buy_above_account_buying_power_refused`: `real.account.buying_power = 500`, a buy of 6 @ 100 is refused, and the message names the account.
  - `test_sell_more_than_held_refused` (covers the "no short selling" rule): holding 2, an open sell of 1, then a sell of 2 is refused.
  - `test_notional_sell_refused`.
  - `test_broker_error_on_send_records_nothing`: `real._submit_order` raises `BrokerError`, the ledger stays empty, and the error propagates.
  - `test_fill_synced_from_tracker_before_reads`: the order is filled through `real.tracker.process_trade_event(...)`, and `get_account().cash` reflects it.
  - `test_sync_reads_untracked_open_rows_from_the_broker` (Review Focus 1): a row recorded, the order untracked, and a filled copy in `real.remote_orders`. `get_account()` books it.
  - `test_modify_moves_the_ledger_row_to_the_replacement` (Review Focus 2).
  - `test_close_position_sells_only_the_slice_shares` (Review Focus 3): the account holds 50 and the slice 2, so `close_position(AAPL)` submits a SELL of 2 through the checks and `real.closed` stays empty. `close_position(AAPL, Decimal("0.5"))` sells 1. An empty slice returns `None`.
  - `test_close_all_positions_cancels_own_orders_then_sells_each_holding`.
  - `test_buy_refused_when_strategy_removed_from_config` (Review Focus 4): the config is rewritten without `bull_bear`, or with invalid JSON, and the buy raises `JanusRefusedError` naming the config path.
  - `test_budget_raise_takes_effect_without_restart`.
  - `test_dividends_booked_once_per_session_by_shares`: the fetcher returns `$3` of AAPL, slices `bull_bear` 2 and `other` 1 share, so `bull_bear` cash goes up by `$2`. A second `get_account()` the same day does not call the fetcher again.
  - `test_unallocated`: an account of 2500 with two untouched slices of 1000 gives 500.
  - `test_market_data_and_streams_forward_to_real`: `get_last_price`, `get_bars`, `news_provider`, `start_stream`, `sync_open_orders`.
- [ ] **Step 2: Run the tests to make sure they fail.** Run `uv run pytest tests/brokers/janus/test_broker.py -q`. Expected: FAIL with an `ImportError`.
- [ ] **Step 3: Implement `JanusBroker`.**
  - **`submit_order` override** (not the template). Inside `with ledger.write_lock()`:
    1. sync fills;
    2. read the budget (`load_budgets(config)[name]`). A `ConfigurationError` or `KeyError` becomes `JanusRefusedError`;
    3. sell check: held minus open sells;
    4. buy checks, in this order:
       - slice: cost against `cash` minus the unfilled value of its own open buys. The price is the limit, else the stop limit, else `real.get_last_price`. A notional buy costs its notional. An unpriced buy is refused;
       - account: `real.get_account().buying_power`;
    5. `sent = real.submit_order(order)`;
    6. `ledger.record_order(...)`;
    7. return `sent`.
  - **Fill sync (`_sync_fills`):** for each `ledger.open_orders(name)`, use `tracker.get_tracked_order(id)`, falling back to `real.pull_order(id)`. Copy `status`, `filled_quantity`, `avg_fill_price`. The sync opens its own `write_lock` when called outside one.
  - **Dividends:** booked in `_sync_fills` once per `clock.now().date()`. Call `fetch_dividends(ledger.last_dividend_day())`, then `record_dividend` with `shares = {s: holdings(s)[symbol].quantity}` for every strategy in `ledger.strategies()` holding the symbol.
  - **`modify_order`:** inside the lock, call `real.modify_order`, then `ledger.replace_order`.
  - **Forwarded one line each:** `cancel_order`, `pull_order`, `pull_orders`, `sync_open_orders`, the four market-data methods, `news_provider`, `start_stream`, `stop_stream`, `settle_unknown_orders`, `refresh_order`.
  - **`_conform_order` / `_submit_order`:** raise `NotImplementedError("JanusBroker.submit_order sends through the real broker")`. They are unreachable because `submit_order` is overridden.
- [ ] **Step 4: Run the tests to make sure they pass.** Run `uv run pytest tests/brokers/janus -q`. Expected: all pass.
- [ ] **Step 5: Commit.** `feat(janus): JanusBroker gives each strategy its own slice of the account`.

### Task 3: Alpaca dividend activities

**Files:**
- Modify: `src/trading_agent_framework/brokers/alpaca/account.py` (pure parser), `brokers/alpaca/broker.py`
- Test: `tests/brokers/alpaca/test_alpaca_account.py`, `tests/brokers/alpaca/test_broker_account.py`; extend `FakeTradingClient` in `tests/fakes.py` with `get(path, data)` returning `self.activities` (a list of dicts)

**Interfaces:**
- Produces:
  - `parse_dividend_activities(items: list[dict[str, Any]]) -> list[DividendActivity]`: keeps `activity_type` in `{"DIV", "DIVNRA"}` (a withholding is negative, as Alpaca signs it); `id` becomes `activity_id`, `date` becomes `day`, `net_amount` becomes `amount`
  - `AlpacaBroker.pull_dividends(after: date | None) -> list[DividendActivity]`: `GET /account/activities` with `activity_types=DIV,DIVNRA`, `direction=asc`, `after=<iso date>` when given, paged with `page_size=100` and `page_token`, as `dashboard/account_reader.fetch_activities` does. An SDK error becomes `BrokerError`.

- [ ] **Step 1: Write the failing tests.**
  - `test_parse_dividend_activities_keeps_div_and_divnra`: a FILL item is dropped, and the amounts are Decimal.
  - `test_pull_dividends_pages_and_passes_after`.
  - `test_pull_dividends_wraps_errors`.
- [ ] **Step 2: Run the tests to make sure they fail.** Run `uv run pytest tests/brokers/alpaca -q -k dividend`. Expected: FAIL.
- [ ] **Step 3: Implement both functions.**
- [ ] **Step 4: Run the tests to make sure they pass.** Run `uv run pytest tests/brokers/alpaca -q`. Expected: all pass.
- [ ] **Step 5: Commit.** `feat(alpaca): read dividend activities for Janus`.

### Task 4: CLI and launch scripts

**Files:**
- Modify: `src/trading_agent_framework/main.py`, `scripts/run_trading_agent.sh` (usage text only), `scripts/run_all_strategies.sh`
- Create: `src/trading_agent_framework/brokers/janus/setup.py`
- Test: `tests/test_main.py` (extend), `tests/brokers/janus/test_setup.py`

**Interfaces:**
- Consumes: Tasks 1-3.
- Produces: `supervise(broker: Broker, strategy: str, mode: TradingMode, janus: bool, project_root: Path) -> Broker` in `brokers/janus/setup.py`. It returns `broker` unchanged for a standalone run, else a `JanusBroker`. It raises `ConfigurationError` when:
  - `janus` is set and the broker is not an `AlpacaBroker` ("Janus runs on Alpaca only");
  - `janus` is set and the config is missing or invalid;
  - `janus` is set and the strategy is not in the config;
  - `janus` is set and `unallocated(...) < 0`. The message gives the account value and each slice's value;
  - `janus` is not set (standalone) and the strategy IS listed in an existing config ("remove it from <path> to run it standalone").

- [ ] **Step 1: Write the failing tests.**
  - `test_supervise_standalone_returns_broker_unchanged`, both with no config and with a config not listing the strategy.
  - `test_supervise_standalone_refused_when_listed`.
  - `test_supervise_janus_wraps_alpaca_broker`, built from `AlpacaBroker` with the fake clients of `tests/fakes.py`.
  - `test_supervise_janus_refuses_non_alpaca` (`FakeBroker`), `test_supervise_janus_refuses_missing_strategy`, `test_supervise_janus_refuses_budgets_above_account`.
  - In `tests/test_main.py`:
    - `--janus --standalone` is a usage error (exit 2);
    - `--janus` with `backtesting` exits 1 with the message "--janus applies to live and paper only";
    - `--janus` reaches `supervise(..., janus=True, ...)` (monkeypatch it), and with no flag it gets `janus=False`;
    - `--help` lists both flags.
- [ ] **Step 2: Run the tests to make sure they fail.** Run `uv run pytest tests/test_main.py tests/brokers/janus/test_setup.py -q`. Expected: FAIL.
- [ ] **Step 3: Implement.**
  - `main.py`: add a mutually exclusive group of `--janus` and `--standalone`, both `store_true`, help "run under the Janus portfolio manager (live/paper, Alpaca)" and "run alone on the strategy's own account (default)". Pass `janus` into `_run_strategy`, which calls `supervise(...)` right after `build_broker`, inside the same `try` (a `ConfigurationError` prints in red and exits 1). Update the usage line.
  - `run_trading_agent.sh`: the usage text becomes `[strategy_name] [backtest|paper|live] [--janus|--standalone] [extra_args...]`.
  - `run_all_strategies.sh`:
    - the comment says `One "<strategy> <mode> [janus|standalone]" entry per agent (default standalone)`;
    - `read -r STRATEGY_NAME MODE RUN_MODE`, with `RUN_MODE=${RUN_MODE:-standalone}`;
    - `run_strategy` takes it as `$3` and passes `"--$3"`, and the START/END logs show it;
    - the `STRATEGIES` values are left as they are.
- [ ] **Step 4: Run the tests to make sure they pass, and check the shell.** Run `uv run pytest tests/test_main.py tests/brokers/janus -q && bash -n scripts/run_all_strategies.sh && bash -n scripts/run_trading_agent.sh`. Expected: all pass.
- [ ] **Step 5: Commit.** `feat(janus): --janus / --standalone on the CLI and launch scripts`.

### Task 5: Dashboard: Janus slices in Live/Paper and a Janus tab

**Files:**
- Create: `src/trading_agent_framework/dashboard/janus_reader.py` (Streamlit-free), `dashboard/_pages/janus.py`
- Modify: `dashboard/account_reader.py` (`load_strategy_pnl`, `load_strategy_return_bases`, `strategies_for_mode`), `dashboard/app.py` (`NAV_PAGES`)
- Test: `tests/dashboard/test_janus_reader.py`, `tests/dashboard/test_janus_page.py`, extend `tests/dashboard/test_account_reader.py`

**Interfaces:**
- Consumes: `JanusLedger`, `load_budgets`, `config_path`, `ledger_path`; `pnl.Fill`, `pnl.Dividend`, `pnl.BrokerPosition`, `pnl.daily_account_pnl`, `pnl.ReturnBases`.
- Produces (`janus_reader.py`):
  - `janus_budgets(mode: str, project_root: Path) -> dict[str, float]`: `{}` when there is no config
  - `slice_fills(ledger: JanusLedger, strategy: str) -> list[Fill]`: one `Fill` per filled ledger order (`time=filled_at`, quantity and price as floats)
  - `slice_dividends(ledger: JanusLedger, strategy: str) -> list[Dividend]`
  - `load_slice_pnl(strategy: str, mode: str, project_root: Path, data: AccountDataClient, today: date) -> AccountPnl`: the fills and dividends replayed with `daily_account_pnl`. The positions are `BrokerPosition`s built from `ledger.holdings`, priced at the latest daily close, with `unrealized_pl` taken from the average cost.
  - `slice_equity_closes(budget: float, pnl: AccountPnl) -> dict[date, float]`: for each day, `budget + cumulative realized + unrealized`
  - `JanusRow(strategy: str, budget: float, value: float, cash: float, return_pct: float, max_drawdown_pct: float)` and `janus_overview(mode: str, project_root: Path, today: date) -> tuple[float, float, list[JanusRow]]`, giving the account value, the unallocated cash and the rows. Account credentials come from the first configured strategy's env file, through `load_account_credentials`.
- `account_reader`:
  - when `strategy in janus_budgets(mode, root)`, `load_strategy_pnl` returns `load_slice_pnl(...)`, and `load_strategy_return_bases` returns `ReturnBases(equity=slice_equity_closes(...), benchmark=fetch_benchmark_closes(...))`;
  - `strategies_for_mode` also lists Janus strategies (union with the `DASHBOARD_DISPLAY` ones).
- `_pages/janus.py`: `page_janus()` shows:
  - a Live/Paper `st.segmented_control`;
  - the account value and unallocated cash as metric cards (`render_metric_card`);
  - the rows in `st.dataframe`;
  - one returns line per slice vs SPY, through the existing `charts` helpers;
  - "No Janus config for <mode>" when the config is missing.
- `NAV_PAGES` gains `("Janus", "janus", page_janus)` after Paper.

- [ ] **Step 1: Write the failing tests.**
  - `test_slice_fills_and_dividends_from_ledger`.
  - `test_load_slice_pnl_matches_hand_replay`: buy 2 @ 100, sell 1 @ 120, and a close of 130 give realized 20 and unrealized 30.
  - `test_slice_equity_closes_adds_budget`.
  - `test_janus_overview_rows_and_unallocated`, with the account client faked.
  - `test_load_strategy_pnl_routes_janus_strategy_to_ledger` and `test_standalone_strategy_still_reads_account`.
  - `test_page_janus_renders_rows` and `test_page_janus_without_config` (`AppTest.from_function`).
  - `test_nav_has_janus_tab`.
- [ ] **Step 2: Run the tests to make sure they fail.** Run `uv run pytest tests/dashboard -q -k janus`. Expected: FAIL.
- [ ] **Step 3: Implement.** Use the `developing-with-streamlit` skill for the page. Theme rules are in `dashboard/CLAUDE.md` (`charts.CHART_TEMPLATE`, never `plotly_white`).
- [ ] **Step 4: Run the tests to make sure they pass.** Run `uv run pytest tests/dashboard -q`. Expected: all pass, with no drop in the dashboard test count (the extra is installed).
- [ ] **Step 5: Commit.** `feat(dashboard): Janus slices and Janus tab`.

### Task 6: Version 0.2.0 and design records

**Files:**
- Modify: `pyproject.toml` and `packages/strategies/pyproject.toml` (`version = "0.2.0"`), `uv.lock`, `README.md` (a Janus section: config format, flags, one example), root `CLAUDE.md` (a Commands line for `--janus`, and an Architecture bullet pointing to `brokers/CLAUDE.md`), `src/trading_agent_framework/brokers/CLAUDE.md` (a `## Janus` section with the cross-module contracts only)

- [ ] **Step 1: Bump both versions and run `uv lock`.** Check with `uv run python -c "import trading_agent_framework as t; print(t.__version__)"`. Expected output: `0.2.0`.
- [ ] **Step 2: Write the docs.** The `brokers/CLAUDE.md` Janus bullets cover:
  - the tracker is shared with the real broker;
  - every order passes `submit_order` inside `write_lock`;
  - fills are booked on the strategy thread only;
  - the account check uses `buying_power` only, with no credit for open sells (stale rows of sleeping processes);
  - a strategy listed in the config refuses `--standalone`;
  - shares no slice owns count in unallocated.
- [ ] **Step 3: Run the full quality gate.** Run `uv run ruff check && uv run ruff format --check && uv run ruff format --check docs && uv run pyright && uv run pytest --cov && uv run interrogate -v`. Expected: exit 0 for each, coverage >= 80%, interrogate >= 80%.
- [ ] **Step 4: Commit.** `chore: version 0.2.0 with Janus`.
