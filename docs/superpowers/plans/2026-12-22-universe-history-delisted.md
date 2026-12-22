# Universe History With Delisted Stocks Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** `cross_momentum` and `bull_bear` backtest on a cached universe that includes delisted stocks, and the live and history files share one header.

**Architecture:** `common/all_stocks/build.py` builds both universes; a `UniverseSpec` holds the file, cache directory and filters of each. Both strategies read prices through `AllStocksBacktestData`. The Yahoo history build is deleted.

**Tech Stack:** Python 3.14, uv, pandas/parquet, alpaca-py, pytest with the fakes of `tests/fakes.py` and `all_stocks_helpers.py`.

**Spec:** `docs/superpowers/specs/2026-12-22-universe-history-delisted-design.md`

## Global Constraints

- Filters of the history: `MIN_PRICE` 10.0, `MIN_DOLLAR_VOLUME` 20,000,000, top 1,200, lookback 63. All stocks: no filter.
- Header order: `built, source, pool_date, top_n, min_market_cap, min_price, min_dollar_volume, lookback, pool_size, unanswered, bars_absent`, then `symbols` or `months`.
- Earliest month: 2017-03. Warm-up: 435 days, never before 2016-01-04.
- `ensure_all_stocks`, `all_stocks_parameters`, `AllStocks` and `LIVE_FILE` keep their names and signatures: the `diamonds` branch uses them.
- No network in tests, no new `MagicMock`, no `noqa`/`type: ignore`. Gate before each commit: ruff check, ruff format --check, pyright, pytest --cov >= 80%, interrogate.
- Nothing is written in the main checkout before the user agrees. The real build runs in this worktree.

## Review Focus

- Cache built on 5 December, window ending on 20 December: rebuilt, not read as mass delisting (Task 2).
- Cache directory still holding Yahoo files: clear error, not wrong prices (Task 2).
- Old history file without `source`, with the same filters: rebuilt; its 2016 months do not make the build fail (Task 2).
- A held stock delisted mid-run: closed by the broker, run goes on (Task 3).
- Live file in the old format (`date`): still accepted by the staleness check (Task 1).

Paths below: `S` = `packages/strategies/src/trading_agent_strategies`, `T` = `tests/strategies`.

---

### Task 1: One header for both files

**Files:** Modify `S/common/universe_history.py`, `S/common/batch_us_stock_universe.py`, `S/cross_momentum/utils.py`. Test `T/common/test_universe_history.py`, `T/common/test_batch_us_stock_universe.py`, and a new `T/test_cross_momentum_universe_file.py`.

**Interfaces — Produces:**
- `UniverseHistory` gains `source: str = ALPACA_SOURCE` and `min_market_cap: float = 0.0` (after the existing fields); constants `YAHOO_SOURCE = "yahoo"`, `ALPACA_SOURCE = "alpaca"`.
- `UniverseHistory.header() -> dict[str, Any]`: every header key, in the order above. `to_json()` is `{**header(), "months": ...}`.
- `screen_tickers(tickers, max_workers=3) -> tuple[list[dict], dict[str, list[str]]]`: the passed rows, and the rejected tickers by reason.
- `build_universe_json(results: list[dict], rejected: Mapping[str, list[str]], source: str) -> dict`: `{**header, "symbols": [...]}`.

- [ ] **Step 1: Failing tests**
  - `test_the_live_and_history_files_have_the_same_header`: `list(live)[:-1] == list(history.to_json())[:-1] == [the 11 keys]`; last keys `symbols` and `months`.
  - `test_the_live_header_values`: 2 passed rows, `rejected={"fetch failed": ["B", "A"], "no volume": ["C"], "price below threshold": ["D"]}` gives `pool_size == 6`, `unanswered == ["A", "B"]`, `bars_absent == ["C"]`, `min_market_cap == 2_000_000_000`, `lookback == 63` (Yahoo's `averageVolume` covers three months), `built == pool_date == today`, symbols by market cap, best first.
  - `test_an_old_file_without_a_source`: `from_json` without `source` gives `"yahoo"` for `top_n=1200` and `"alpaca"` for `top_n=0`.
  - `test_the_universe_date_reads_both_formats`: `get_cross_momentum_universe_last_date()` gives 2026-12-21 for `{"built": "2026-12-21"}` and for `{"date": "2026-12-21"}` (monkeypatch `_UNIVERSE_FILE`).
- [ ] **Step 2:** `uv run pytest T/common/test_universe_history.py T/common/test_batch_us_stock_universe.py T/test_cross_momentum_universe_file.py -q` fails on the new tests only.
- [ ] **Step 3: Implement.** `build_universe_json` builds a `UniverseHistory(months={})` and uses `header()`, so the header exists once. `save_universe` names the archive from `data["built"]`. `main()` prints `len(data["symbols"])`. Adapt `test_screen_tickers_reports_rejected_with_reason_split` to the new return value; the printed text stays.
- [ ] **Step 4:** Same command passes. Gate.
- [ ] **Step 5:** Commit `feat(universe): give the live and history files the same header`.

### Task 2: Build the filtered universe with the all-stocks build

**Files:** Modify `S/common/all_stocks/build.py`, `S/common/all_stocks/bars.py`, `S/common/universe_params.py`. Test `T/common/all_stocks/test_all_stocks_build.py`, `test_all_stocks_bars.py`.

**Interfaces — Produces:**
- `universe_params.TOP_N = 1200`, `universe_params.BACKTEST_FUNDS = ("SPY", "SHV", "GLD", "IEF")`.
- In `build.py`: frozen dataclass `UniverseSpec(mode: str, history_file: str, cache_name: str, top_n: int, min_price: float, min_dollar_volume: float)`; `ALL_STOCKS = UniverseSpec("all_stocks_point_in_time", "us_stock_universe_all_history.json", "universe_all_stocks", 0, 0.0, 0.0)`; `TOP_STOCKS = UniverseSpec("point_in_time", "us_stock_universe_history.json", "universe_history", TOP_N, MIN_PRICE, MIN_DOLLAR_VOLUME)`.
- `ensure_all_stocks(start, end, *, spec: UniverseSpec = ALL_STOCKS, <existing keywords>) -> AllStocks`.
- `ensure_universe_history(start: date, end: date, **sources: Any) -> AllStocks`: the same with `TOP_STOCKS`.
- `universe_parameters(built: AllStocks) -> dict[str, Any]`: `mode="point_in_time"`, `history_built`, `pool_date`, `top_n`, `pool_size`, `unanswered_count`, `bars_absent_count`, then `built.counts`.
- `WARMUP_DAYS = 435`, `EARLIEST_MONTH = date(2017, 3, 1)`.

- [ ] **Step 1: Failing tests** (extend `Market.build` with `spec` and give the fake bars client the four funds)
  - `test_the_filters_are_the_only_difference`: a $5 stock, a stock trading $1M a day and a good stock dead on 2024-02-14. All stocks lists the three; `TOP_STOCKS` lists only the dead one, in 2024-01 and 2024-02, not 2024-03.
  - `test_the_history_is_cut_to_its_top_n`: `replace(TOP_STOCKS, top_n=2)` with 3 good stocks keeps the 2 with the largest dollar volume, best first.
  - `test_the_funds_are_cached_and_never_listed`: `SPY` is in `built.listings`, in no month, and not in `counts["live"]`.
  - `test_a_fund_without_bars_saves_nothing`: raises `UniverseHistoryError` naming `SHV`.
  - `test_prices_that_stop_before_the_window_are_downloaded_again`: built on 2024-08-05; on 2024-09-02 a window ending 2024-08-30 requests bars, a window ending 2024-08-02 does not.
  - `test_a_window_ending_today_is_built_once_a_day`: two calls with `end == today` make one build.
  - `test_other_filters_or_an_old_yahoo_history_are_rebuilt`: a saved file without `source`, with month `2016-01`, is replaced by the requested months only.
  - `test_old_yahoo_prices_are_refused`: a cached parquet with columns `Open..Adj Close` raises `UniverseHistoryError` telling to move the cache directory away.
  - `test_a_month_without_any_stock_is_refused`: raises, saves nothing.
  - `test_march_2017_is_the_first_month`: 2017-02 refused with `2017-03` and `2016-01-04` in the message (adapts the existing test); for 2017-03 the first bars request starts on 2016-01-04.
- [ ] **Step 2:** `uv run pytest T/common/all_stocks -q` fails on the new tests.
- [ ] **Step 3: Implement.**
  - A saved history is usable when `source == ALPACA_SOURCE` and `top_n`, `min_price`, `min_dollar_volume` match the spec; an unusable one is treated as absent. An unreadable file raises `UniverseHistoryError`.
  - It is fresh when `built - 1 day >= min(end, today - 1 day)`: bars run up to the day before `built`.
  - Add the funds as live `Candidate`s after `merge_candidates`; leave them out of the ranking, the counts, and the 1% check.
  - `top_n=0` ranks with `len(frames)`.
  - `read_bars` raises when `traded_close` is missing.
- [ ] **Step 4:** Same command passes. Gate.
- [ ] **Step 5:** Commit `feat(universe): build the filtered history with the all-stocks build`.

### Task 3: Backtest both strategies from the cache

**Files:** Modify `S/cross_momentum/agent_cross_momentum.py`, `S/bull_bear/agent_bull_bear.py`, `S/common/all_stocks/data.py`, `src/trading_agent_framework/backtesting/time_window.py`, `src/trading_agent_framework/dashboard/components/metric_cards.py`. Test `T/test_cross_momentum_universe_history.py`, `T/bull_bear/test_bull_bear_universe_history.py`, `T/bull_bear/test_bull_bear_strategy.py`, `T/test_backtest_defaults.py`, `T/common/all_stocks/test_all_stocks_data.py`, `tests/dashboard/test_header_card.py`, new `tests/backtesting/test_time_window.py`.

**Interfaces — Consumes:** `ensure_universe_history`, `universe_parameters` (Task 2). **Produces:** data source `partial(AllStocksBacktestData, stocks=built)`; `AllStocksBacktestData.name == f"alpaca_{cache_dir.name}"`.

- [ ] **Step 1: Failing tests**
  - For each strategy: `run_backtesting` passes a data source that is an `AllStocksBacktestData` on the built universe; `parameters["universe"]["dead"]` is recorded; a failing build still stops the run.
  - For each strategy: `test_a_backtest_downloads_no_price`: with cached files for the stocks and the four funds, loading and reading every preload asset leaves the inner source without any `load` or `bars` call.
  - `cross_momentum`: `test_a_held_stock_that_is_delisted_is_closed`: a short simulated run in which the only ranked stock stops trading ends with no position in it and later sessions completed.
  - `test_decade_starts_in_march_2017`: `decade` and `decade_latest` start on 2017-03-01 in market time; the ends are unchanged.
  - Header card: a run with `dead` in `universe` reads `as it stood on each date (delisted stocks included)`, also in mode `all_stocks_point_in_time`; an old run keeps `(delisted stocks missing)`.
- [ ] **Step 2:** Run those files; the new tests fail.
- [ ] **Step 3: Implement.** `vars.universe_history` and `_history` keep holding a `UniverseHistory` (`built.history`). Keep the preload list: a benchmark outside the cache still goes to Alpaca.
- [ ] **Step 4:** Same files pass. Gate.
- [ ] **Step 5:** Commit `feat(strategies): backtest on the cached universe with delisted stocks`.

### Task 4: Delete the Yahoo history build, update the docs

**Files:** Modify `S/common/batch_us_stock_universe.py`, `scripts/tests/smoke_universe_history.py`, `README.md`, the `CLAUDE.md` of `S/common`, `S/cross_momentum`, `S/bull_bear` and `src/trading_agent_framework/backtesting`. Delete `S/common/universe_backtest_data.py`, `T/common/test_universe_backtest_data.py`.

- [ ] **Step 1: Failing test** `test_the_history_cli_builds_the_filtered_universe`: `--history --start 2024-01 --end 2024-03` calls `build.ensure_universe_history(JANUARY, MARCH, output_dir=...)`.
- [ ] **Step 2:** It fails.
- [ ] **Step 3: Implement.** `_main_history` calls it. Delete `default_cache_dir`, `HISTORY_BATCH_SIZE`, `_same_parameters`, `download_batch`, `_download_symbols`, `_ensure_bars`, `_load_traded_frames`, `_load_usable`, `ensure_universe_history`, `_build_history` and their constants from the batch. Keep `_build_lock`, `_resolve_pool` and the bars index, which the shared build uses.
- [ ] **Step 4: Tests.** Remove only tests of deleted functions. Move those of kept behaviour (lock waits and says so, crash while overwriting a file, index entry without its file, pool older than the last month, unanswered candidates of a reused pool) to `ensure_all_stocks` or the kept helper.
- [ ] **Step 5: Docs.** README: March 2017, the credentials, `cache/universe_history` from Alpaca, delisted stocks included. CLAUDE.md files: drop "delisted stocks are absent" and the Yahoo preload; say why two universes remain (filters only) and that prices must reach the end of the window. The smoke script reads the new files.
- [ ] **Step 6:** `git grep -n "UniverseBacktestData\|download_batch"` finds only closed research scripts and `docs/`. Gate. Commit `refactor(universe): delete the Yahoo history build`.

### Task 5: Check with real data

- [ ] **Step 1:** Copy `cache/sec/filers` and `cache/universe_all_stocks/pool.json` from the main checkout into this worktree (copy only), and run `batch-universe --history --start 2017-03 --end 2026-12` in the background with the credentials given through `--env-file`.
- [ ] **Step 2:** Check: 118 months of at most 1,200 stocks; `SIVB` in 2023-02 and not in 2023-04; `TWTR` in 2022-09 and not in 2022-12; SPY and SHV in no month. Report the dead count and the overlap with the old lists.
- [ ] **Step 3:** Run a `cross_momentum` backtest on `decade_latest` and on `2y_latest`, and a `bull_bear` one on about a month (it uses the local model). Each must complete, record `dead`, and log no Yahoo price download. Run `cross_momentum` a second time: no bars request.
- [ ] **Step 4:** Run the live `batch-universe` into the worktree and compare both headers.
- [ ] **Step 5:** `/simplify` (large diff), gate, stage, `/ponytail:ponytail-review`, fix every "Must fix", gate, final commit.
- [ ] **Step 6:** Report. The user decides on push and PR, and on these steps in the main checkout after the merge:
  1. Add `SEC_EDGAR_USER_AGENT` to `env/.env.cross_momentum.backtesting` and `ALPACA_DATA_*` to `env/.env.bull_bear.backtesting`.
  2. Rename `cache/universe_history` to `cache/universe_history_yahoo`, and copy the worktree's new cache and history file into place.
  3. Restart live `cross_momentum` and `bull_bear`, then install the new live file.
