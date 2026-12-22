# All-Stocks Universe with Delisted Companies: Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** A point-in-time universe with no size, price or volume limit that includes delisted companies, and one core backtest rule that closes a holding whose stock stopped trading.

**Architecture:** The core gains the SEC filer table, Alpaca corporate actions and `backtesting/delistings.py`, and `BacktestBroker` settles stopped holdings for every data source. The strategies package gains `common/all_stocks/`: who existed, their Alpaca bars, the monthly lists, and a data source reading that cache. The existing Yahoo universe is untouched.

**Tech Stack:** Python 3.14, uv workspace, alpaca-py, httpx, pandas, pytest.

**Spec:** `docs/superpowers/specs/2026-12-22-all-stocks-universe-design.md`

## Global Constraints

- Work in `.worktrees/universe-delisted`, branch `feat/universe-delisted`. No push, PR or merge without the user.
- No paid data. No EODHD.
- The delisting rule applies to every backtest and data source, with no option to turn it off.
- `cross_momentum` and `bull_bear` keep their universe, files and cache.
- Money is `Decimal` in the broker and ledger. No new float boundary.
- `fundamentals/edgar_client.py` is the only module using `httpx` for the SEC. `brokers/alpaca/market_data.py` is the only one importing `alpaca.data.requests`.
- The core never imports `trading_agent_strategies`.
- Tests use hand-written fakes with real SDK objects, never the network, no new `MagicMock`.
- Google docstrings on everything public. No `noqa`, `type: ignore` or coverage exclusions added.
- Values: stopped = more than **10** sessions without a bar before the last session; unknown payout **0.45**; bankruptcy payout **0**; merger payout **1**; evidence window **30** days before to **90** days after the last session; at least **63** prior sessions to be listed; at most **1%** of today's stocks without bars; industry code **6221** dropped.
- Each task ends with its tests plus `uv run ruff check && uv run ruff format --check && uv run pyright` clean, then its commit, ending with `Co-Authored-By: Claude Opus 5.6 <noreply@anthropic.com>`.

## Review Focus

1. A stock halted for 15 sessions that then trades again: the holding stays open and orders are accepted (Task 4).
2. A ticker taken over by another company while the first is held: the holding is closed at the first company's price (Task 8).
3. A build killed halfway, then rerun: finished downloads are reused and no list is saved from partial data (Tasks 6, 7).
4. A stock delisted in the last 10 sessions of the window: it stays at its last price, since it cannot be told from a halt (Task 4).
5. A company with several share classes (`BRK-B`, SEC prefix `brka`): it does not also appear as a dead company (Task 5).

## Files

| File | Role |
|---|---|
| `src/trading_agent_framework/fundamentals/sec.py` | + `Filer`, `parse_filers`, `bankruptcy_dates` |
| `src/trading_agent_framework/fundamentals/edgar_client.py` | + `get_filers_table`, `tickers_by_cik` |
| `src/trading_agent_framework/brokers/alpaca/market_data.py`, `client.py` | + `asof`/`adjustment` on bars, corporate actions |
| `src/trading_agent_framework/backtesting/delistings.py` (new) | How a stock ended |
| `src/trading_agent_framework/backtesting/data/base.py`, `broker.py`, `runner.py` | Detect, settle, refuse orders |
| `packages/strategies/src/trading_agent_strategies/common/all_stocks/` (new) | `listings.py` (pure), `bars.py` (download, cache), `build.py`, `data.py` |
| `.../common/batch_us_stock_universe.py` | + `--all-stocks` flag only |

`all_stocks/` below means that new directory. Its tests go in `tests/strategies/common/all_stocks/`.

---

### Task 1: SEC filers of a quarter

**Files:** Modify `fundamentals/sec.py`, `fundamentals/edgar_client.py`. Test `tests/fundamentals/test_sec.py`, `test_edgar_client.py`.

**Produces:**
- `sec.Filer(cik: str, name: str, ticker: str, sic: str, filed: date)`, frozen dataclass; `cik` zero-padded to 10 as `ticker_to_cik` returns it.
- `sec.parse_filers(text: str) -> tuple[list[Filer], int]`: one `Filer` per filing with a readable ticker, and the number of distinct companies that have none in any row.
- `sec.bankruptcy_dates(submissions: Mapping[str, Any]) -> list[date]`: filing dates of 8-Ks whose `items` contain `1.03`. Accepts the main payload (`filings.recent`) and an older page (columns at the top level).
- `SecEdgarClient.get_filers_table(year: int, quarter: int) -> str`: `sub.txt`, cached as `filers/<year>q<quarter>.txt`.
- `SecEdgarClient.tickers_by_cik() -> dict[str, set[str]]`, from the cached `company_tickers.json`.

- [ ] **Step 1: Failing tests**

```python
SUB = (
    "adsh\tcik\tname\tsic\tform\tfiled\tinstance\n"
    "a\t768835\tBIG LOTS INC\t5331\t10-Q\t20221207\tbig-20221029_htm.xml\n"
    "b\t111\tNO TICKER CO\t1000\t10-Q\t20221101\tform10-q_htm.xml\n"
    "c\t222\tFUND\t6221\t8-K\t20221101\tdba-20221101_htm.xml\n"
)

def test_parse_filers_reads_the_ticker_and_counts_the_unreadable():
    filers, unreadable = sec.parse_filers(SUB)
    assert filers == [sec.Filer("0000768835", "BIG LOTS INC", "BIG", "5331", date(2022, 12, 7))]
    assert unreadable == 1

def test_bankruptcy_dates_reads_item_1_03_of_8ks_only():
    recent = {"form": ["8-K", "8-K", "10-Q"], "filingDate": ["2024-09-10", "2024-08-01", "2024-09-11"], "items": ["1.03,2.04", "2.02", "1.03"]}
    assert sec.bankruptcy_dates({"filings": {"recent": recent}}) == [date(2024, 9, 10)]
    assert sec.bankruptcy_dates(recent) == [date(2024, 9, 10)]
```

  In `test_edgar_client.py`, with the existing `httpx.MockTransport` pattern: `test_filers_table_is_read_from_the_zip_and_cached` (two calls, one request, the returned text equals `sub.txt`), `test_filers_table_missing_quarter_raises_not_found` (404 gives `FundamentalsNotFoundError`), `test_filers_table_that_is_not_a_zip_raises_fundamentals_error`.

- [ ] **Step 2:** `uv run pytest tests/fundamentals -q`. Expected: the new tests fail (names missing).
- [ ] **Step 3: Implement.** Forms kept: `10-K`, `10-Q`. Ticker pattern on the lower-cased `instance`: `^([a-z]{1,5})-\d{8}`. URL: `https://www.sec.gov/files/dera/data/financial-statement-data-sets/{year}q{quarter}.zip`. Use a 120 s timeout for this request only (about 110 MB), and write the cache file through a temp name then rename.
- [ ] **Step 4:** Same command. Expected: PASS.
- [ ] **Step 5: Commit** `feat(fundamentals): read the SEC quarterly filer table`.

### Task 2: Alpaca bars as of a date, and corporate actions

**Files:** Modify `brokers/alpaca/market_data.py`, `brokers/alpaca/client.py`. Test the existing `tests/brokers` modules for market data and client. Add `FakeCorporateActionsClient` to `tests/fakes.py`, answering with real `CorporateActionsSet` objects.

**Produces:**
- `build_bars_request(..., feed="iex", adjustment: str = "all", asof: date | None = None)`; `adjustment` is `"all"` or `"raw"`.
- `EndedSymbol(symbol: str, day: date, kind: str)`, frozen; `kind` is `"merger"`, `"worthless"` or `"bankrupt_rename"`.
- `build_ended_request(start: date, end: date, symbols: Sequence[str] | None = None) -> CorporateActionsRequest`
- `parse_ended(response: object) -> list[EndedSymbol]`
- `AlpacaCorporateActionsClient` Protocol with `get_corporate_actions(request_params)`, and `client.build_corporate_actions_client(creds)`.

- [ ] **Step 1: Failing tests**
  - `test_bars_request_defaults_are_unchanged`: `adjustment is Adjustment.ALL`, `asof is None`.
  - `test_bars_request_raw_as_of_a_date`: `Adjustment.RAW`, `asof == "2022-12-07"`.
  - `test_ended_request_asks_only_for_endings`: types are cash, stock, and stock-and-cash mergers, worthless removal, name change; `limit is None`.
  - `test_parse_ended`: a cash merger of `ATVI` on 2023-10-13 gives `EndedSymbol("ATVI", date(2023, 10, 13), "merger")`; a worthless removal gives `"worthless"`; the renames `BIG` to `BIGGQ` and `SAVE` to `SAVEQ` give `"bankrupt_rename"` for `BIG` and `SAVE`; `FB` to `META` gives nothing.
- [ ] **Step 2:** `uv run pytest tests/brokers -q`. Expected: new tests fail.
- [ ] **Step 3: Implement.** A bankruptcy rename is a 5-letter new symbol ending in `Q` that starts with the old symbol. Convert symbols with `from_alpaca_symbol`. Read alpaca-py's paging code to confirm that `limit=None` returns every page; if not, page here.
- [ ] **Step 4:** Same command. Expected: PASS.
- [ ] **Step 5: Commit** `feat(alpaca): request bars as of a date and read corporate endings`.

### Task 3: How a stock ended

**Files:** Create `backtesting/delistings.py`. Test `tests/backtesting/test_delistings.py`.

**Consumes:** `sec.bankruptcy_dates`, `sec.older_pages`, `EndedSymbol`, `build_ended_request`, `parse_ended`.

**Produces:**
- `UNKNOWN_PAYOUT = Decimal("0.45")`
- `Ending(reason: str, payout: Decimal)`, frozen; `reason` is `"merger"`, `"bankruptcy"`, `"unknown"` or `"lookup failed"`.
- `judge_ending(last_session: date, ended: Sequence[EndedSymbol], bankruptcies: Sequence[date]) -> Ending` (pure).
- `EndingLookup(cache_file: Path, *, corporate_actions: AlpacaCorporateActionsClient | None = None, edgar: SecEdgarClient | None = None)`, called as `lookup(symbol: str, last_session: date, cik: str | None) -> Ending`. Clients left as `None` are built on first use from `AlpacaCredentials.for_data()` and `default_client`.
- `default_ending_lookup(project_root: Path) -> EndingLookup`, caching in `<project_root>/cache/delistings.json`.

- [ ] **Step 1: Failing tests**

```python
LAST = date(2024, 9, 6)

@pytest.mark.parametrize(("ended", "bankruptcies", "expected"), [
    ([EndedSymbol("X", date(2024, 9, 9), "merger")], [], Ending("merger", Decimal(1))),
    ([], [date(2024, 9, 10)], Ending("bankruptcy", Decimal(0))),
    ([EndedSymbol("X", date(2024, 9, 10), "worthless")], [], Ending("bankruptcy", Decimal(0))),
    ([EndedSymbol("X", date(2024, 9, 9), "merger")], [date(2024, 9, 10)], Ending("bankruptcy", Decimal(0))),
    ([], [date(2024, 8, 7)], Ending("bankruptcy", Decimal(0))),   # 30 days before
    ([], [date(2024, 8, 6)], Ending("unknown", Decimal("0.45"))),
    ([], [date(2024, 12, 5)], Ending("bankruptcy", Decimal(0))),  # 90 days after
    ([], [date(2024, 12, 6)], Ending("unknown", Decimal("0.45"))),
])
def test_judge_ending(ended, bankruptcies, expected):
    assert judge_ending(LAST, ended, bankruptcies) == expected
```

  A `"bankrupt_rename"` counts as bankruptcy: add one row for it. For `EndingLookup`: `test_result_is_cached_on_disk` (a second instance makes no call); `test_failed_lookup_is_unknown_payout_warned_and_not_cached` (`Ending("lookup failed", Decimal("0.45"))`, one WARNING, the next call asks again); `test_missing_credentials_is_a_failed_lookup`; `test_cik_falls_back_to_the_current_ticker_list` when `cik` is `None`; `test_ticker_unknown_to_the_sec_uses_corporate_actions_only` (not a failure).

- [ ] **Step 2:** `uv run pytest tests/backtesting/test_delistings.py -q`. Expected: FAIL, module missing.
- [ ] **Step 3: Implement.** Failures that count as `lookup failed`: `ConfigurationError`, `FundamentalsError` other than not-found, and any exception from the Alpaca call. Keep `alpaca` and `httpx` imports inside methods (`tests/backtesting/test_lazy_imports.py`).
- [ ] **Step 4:** Same command plus `tests/backtesting/test_lazy_imports.py`. Expected: PASS.
- [ ] **Step 5: Commit** `feat(backtesting): tell a buyout from a bankruptcy`.

### Task 4: The broker closes stopped holdings

**Files:** Modify `backtesting/data/base.py`, `broker.py`, `runner.py`, `backtesting/CLAUDE.md`. Test `tests/backtesting/test_broker_delisting.py` (new), `test_runner.py`.

**Consumes:** `Ending`, `EndingLookup`, `default_ending_lookup`.

**Produces:**
- `BacktestDataSource.last_bar_close(asset: Asset, at: datetime, end: datetime) -> datetime | None`, not abstract: the close of the last daily bar up to `end` of whichever company owns the ticker at `at`. Default: from `self.bars(asset, end, 1, "day")`.
- `BacktestDataSource.company_id(asset: Asset, at: datetime) -> str | None`, default `None`.
- `BacktestBroker(..., sessions: Sequence[MarketSession] = (), endings: Callable[[str, date, str | None], Ending] | None = None)`. The runner always passes `sessions`; `endings=None` builds the default lookup on first use, as `news_provider` does.

Rule: an asset has stopped at `now` when `last_bar_close < now` and more than 10 of `sessions` close after `last_bar_close`.

- [ ] **Step 1: Failing tests** (`FakeBacktestDataSource`, 30 daily sessions, a recording fake for `endings`)
  - `test_merger_pays_the_last_close`: 10 shares, last close 95 gives cash +950, no position.
  - `test_bankruptcy_pays_zero` and `test_unknown_ending_pays_45_percent` (100 last close, 10 shares, +450).
  - `test_nothing_happens_before_the_last_bar_closed`: position open and `endings` not called up to and including the last bar's close; closed at the next advance.
  - `test_open_orders_are_cancelled_first`: a GTC limit sell on the asset ends CANCELED, before the closing fill.
  - `test_the_close_is_a_recorded_sell`: one `FillRecord` with `side=SELL`, `trade_cost=0`, `event_kind="delisting: merger"`, and the tracker's listeners get one FILLED event, for a zero price too.
  - `test_an_order_on_a_stopped_stock_is_refused`: `OrderValidationError` matching `BIG stopped trading on 2024-09-06`.
  - `test_a_long_halt_that_ends_is_not_a_delisting`: 15 sessions without bars, then bars: still held, a buy during the halt is accepted.
  - `test_a_stop_in_the_last_10_sessions_keeps_the_last_price`.
  - `test_a_run_without_a_stopped_holding_makes_no_lookup`.
  - `test_same_rule_for_every_source`, parametrized over `YahooBacktestData` and `AlpacaBacktestData` built with their existing test fakes.
  - In `test_runner.py`: `test_runner_closes_a_delisted_holding`, end to end, with the lookup monkeypatched.
- [ ] **Step 2:** `uv run pytest tests/backtesting -q`. Expected: only the new tests fail.
- [ ] **Step 3: Implement.** In `on_advance`: pending fills, then settle, then sample equity. Settle through a synthetic market sell `Order` that goes through the tracker (NEW, then FILLED), with no fee or slippage. Keep the per-asset result of `last_bar_close` only while the position is open, because a ticker can be reused. `last_bar_close` reads past the clock, so it must not go through `_source_bars`: say in one comment that only the broker may use it. Log one INFO line per close: ticker, last session, reason, amount received.
- [ ] **Step 4:** Same command, then `uv run pytest tests/strategies tests/core -q`. Expected: PASS. An existing test that now settles a holding is a finding to report, not to silence.
- [ ] **Step 5:** Add the rule to `backtesting/CLAUDE.md` (Fill rules): what counts as stopped, the three payouts with their reason, and that `last_bar_close` must never reach a strategy.
- [ ] **Step 6: Commit** `feat(backtesting): close holdings whose stock stopped trading`.

### Task 5: Who existed

**Files:** Create `all_stocks/__init__.py`, `all_stocks/listings.py`. Test `test_listings.py`.

**Consumes:** `sec.Filer`, `EndedSymbol`.

**Produces:**
- `Candidate(ticker: str, cik: str | None, name: str, asof: date | None)`, frozen; `asof=None` means listed today. `key` is `"BIG"` when listed today, else `"BIG@2022-12-07"`.
- `Listing(key: str, ticker: str, cik: str | None, name: str, first_session: date, last_session: date)`, frozen.
- `merge_candidates(today: Sequence[str], ciks: Mapping[str, set[str]], filers: Iterable[Filer], ended: Iterable[EndedSymbol]) -> list[Candidate]`, sorted by `key`. `ciks` is `tickers_by_cik()`.
- `owner_at(listings: Sequence[Listing], day: date) -> Listing | None`: among listings of one ticker, the one with the latest `first_session <= day`.

- [ ] **Step 1: Failing tests**, one per rule:
  - a filer whose `cik` has a ticker listed today is not added (renames; share classes: `brka` when `BRK-B` is listed);
  - several filings of one company give one candidate, with the ticker and `asof` of the latest;
  - `sic == "6221"` is dropped;
  - `BBBY` listed today under another `cik` gives both `BBBY` and `BBBY@<asof>`;
  - `BBBY` listed today with an unknown `cik` gives only `BBBY`;
  - an ended symbol absent from both adds a candidate with `cik=None` and `asof` = its day minus 7 days;
  - an ended symbol already known or listed today adds nothing;
  - `owner_at` before the first listing is `None`, in the gap between two owners is the first one, and after the second's first session is the second.
- [ ] **Step 2:** `uv run pytest tests/strategies/common/all_stocks -q`. Expected: FAIL.
- [ ] **Step 3: Implement** (pure, no I/O).
- [ ] **Step 4:** Same command. Expected: PASS.
- [ ] **Step 5: Commit** `feat(universe): merge today's stocks with companies that disappeared`.

### Task 6: Their prices

**Files:** Create `all_stocks/bars.py`. Test `test_bars.py`.

**Consumes:** `Candidate`, `build_bars_request`, `parse_bars`, `reindex_to_bar_close`. From the batch module: `_write_frame`, `_load_bars_index`, `_save_bars_index`.

**Produces:**
- `ensure_bars(candidates: Sequence[Candidate], start: date, end: date, *, cache_dir: Path, client: AlpacaStockDataClient, sessions: Sequence[MarketSession]) -> list[str]`: caches `<cache_dir>/bars/<key>.parquet` and returns the keys without bars.
- `read_bars(cache_dir: Path, key: str) -> pd.DataFrame`: indexed by bar close, columns `open, high, low, close, volume, traded_close, traded_volume`.

- [ ] **Step 1: Failing tests**
  - `test_both_prices_are_stored`: adjusted close 170.8 and raw close 4.88 on the same day end in `close` and `traded_close`.
  - `test_dead_tickers_are_requested_as_of_their_date` and `test_live_tickers_have_no_asof`.
  - `test_one_ticker_with_two_companies_gives_two_files` (never in one request).
  - `test_trailing_sessions_without_volume_are_removed` (Alpaca ends `EXPR` with zero-volume rows).
  - `test_cached_window_is_not_downloaded_again`, and `test_wider_window_replaces_the_file`.
  - `test_a_killed_download_resumes`: the client raises on the second chunk; the rerun requests only what is missing.
  - `test_no_bars_is_reported_not_raised`.
- [ ] **Step 2:** Run the directory. Expected: new tests fail.
- [ ] **Step 3: Implement.** SIP feed, `chunk_assets` batches. Group dead candidates by the calendar month of `asof` and send the earliest `asof` of the group. Two requests per batch: `"all"` and `"raw"`. Join on date and drop a day missing from either.
- [ ] **Step 4:** Run the directory. Expected: PASS.
- [ ] **Step 5: Commit** `feat(universe): cache Alpaca prices of live and dead stocks`.

### Task 7: The build and the command

**Files:** Create `all_stocks/build.py`. Modify `batch_us_stock_universe.py` (`main` only), `README.md`. Test `test_build.py`.

**Consumes:** everything above, `build_history_pool`, `_build_lock`, `MAX_ABSENT_FRACTION`, `monthly_lists`, `UniverseHistory`.

**Produces:**
- `AllStocks(history: UniverseHistory, listings: list[Listing], cache_dir: Path, counts: dict[str, int])`, frozen. `counts` keys: `live`, `dead`, `dead_without_bars`, `filers_without_ticker`.
- `ensure_all_stocks(start: date, end: date, *, output_dir=None, cache_dir=None, today=date.today, pool=None, edgar=None, bars_client=None, actions_client=None, calendar_client=None) -> AllStocks`. Clients default to the real ones.
- `all_stocks_parameters(built: AllStocks) -> dict[str, Any]`: `{"mode": "all_stocks_point_in_time", "history_built": <iso>, **counts}`, for `parameters["universe"]`.
- `save_live_list(symbols: Sequence[str], output_dir: Path, day: date) -> Path`

- [ ] **Step 1: Failing tests** (all clients faked)
  - `test_a_dead_stock_is_listed_until_it_stops`: in the month lists before its end, absent after. Lists contain plain tickers.
  - `test_no_price_volume_or_size_limit`: a $0.30 stock trading $5,000 a day is listed, and 1,300 stocks give a list of 1,300.
  - `test_under_63_sessions_is_not_listed`.
  - `test_a_dead_candidate_still_trading_is_a_duplicate`: bars reaching the build date drop it.
  - `test_missing_newest_quarter_warns` and `test_missing_older_quarter_raises` (`UniverseHistoryError`).
  - `test_over_1_percent_of_live_stocks_without_bars_saves_nothing`, while dead tickers without bars only count.
  - `test_second_call_downloads_nothing`, and `test_new_month_keeps_the_same_format`.
  - `test_start_before_2016_is_refused` for a window whose warm-up starts before 2016-01-04.
  - CLI: `--all-stocks` writes `us_stock_universe_all.json`; `--all-stocks --history --start 2025-12` calls `ensure_all_stocks`; without the flag, `main` behaves as before.
- [ ] **Step 2:** Run the directory. Expected: new tests fail.
- [ ] **Step 3: Implement.**
  - Files: `data/universe/us_stock_universe_all_history.json`, `data/universe/us_stock_universe_all.json`, `cache/universe_all_stocks/listings.json`.
  - Bars start 400 days before `start`, so a 52-week high exists on the first day. SEC quarters run from one year before `start` to `end`.
  - Save the history with `top_n=0`, `min_price=0`, `min_dollar_volume=0`, and call `monthly_lists` with `top_n=len(frames)`.
  - When any month is missing, recompute all months from the cache: every list then comes from one pool.
  - Write the history last, after bars and listings.
- [ ] **Step 4:** Run the directory plus `tests/strategies/common`. Expected: PASS.
- [ ] **Step 5:** Add the two commands to `README.md` next to the existing `batch-universe` ones.
- [ ] **Step 6: Commit** `feat(universe): build the all-stocks universe with batch-universe --all-stocks`.

### Task 8: The data source

**Files:** Create `all_stocks/data.py`. Test `test_data.py`.

**Consumes:** `AllStocks`, `owner_at`, `read_bars`, `AlpacaBacktestData`, `BacktestBroker`.

**Produces:** `AllStocksBacktestData(start: datetime, end: datetime, *, stocks: AllStocks, inner: BacktestDataSource | None = None)`, with `name = "alpaca_all_stocks"`. `inner` defaults to `AlpacaBacktestData(start, end)` and serves `sessions()` and any ticker outside the listings. Project 2 passes the class with `functools.partial(..., stocks=...)`.

- [ ] **Step 1: Failing tests**
  - `test_bars_come_from_the_company_that_owned_the_ticker`: `BBBY` in 2023 and in 2026 give different frames, never joined, and nothing after `cutoff`.
  - `test_unknown_ticker_goes_to_the_inner_source` (SPY).
  - `test_minute_bars_of_a_listing_are_refused` (`BacktestDataError`).
  - `test_last_bar_close_and_company_id_follow_the_owner`.
  - `test_a_held_stock_whose_ticker_is_reused_is_closed_at_its_own_price`: through a real `BacktestBroker`.
  - `test_bars_after_the_window_end_are_not_served`.
- [ ] **Step 2:** Run the directory. Expected: new tests fail.
- [ ] **Step 3: Implement.** Read each parquet once, when first asked.
- [ ] **Step 4:** Run the directory. Expected: PASS.
- [ ] **Step 5: Commit** `feat(universe): backtest on the all-stocks cache`.

### Task 9: Real build, bias measurement, final gate

**Files:** Modify `common/CLAUDE.md` and the root `CLAUDE.md` only if a rule there is now wrong.

- [ ] **Step 1:** Load the keys as the research scripts do: `load_strategy_env("bull_bear", "paper")`. Build `2022-06` to `2024-12` in the background with `--output-dir` in the scratchpad. Record duration, disk use and the counts.
- [ ] **Step 2: Check the lists.** `SIVB` in 2023-03 and not in 2023-04. `BIG`, `TUP`, `SAVE` in 2024-02, and none of the three in 2025-01 (extend the build by one month if needed). For 10 random dead listings, print name, first and last session and last `traded_close`, and look at them.
- [ ] **Step 3: Check the endings** with `default_ending_lookup`: `ATVI` and `VZIO` merger; `SIVB`, `BIG`, `TUP`, `EXPR` bankruptcy.
- [ ] **Step 4: Measure the bias** with a throwaway script in the scratchpad: each month, an equal-weight basket of listed stocks at least 40% below their 252-session high, with and without dead listings, using the three payouts. Report both returns and maximum drawdowns.
- [ ] **Step 5:** `common/CLAUDE.md`, a few lines: why there are two universes, that the date decides who owns a ticker, that adjusted prices are not what was paid (`traded_close` is), and the known gaps.
- [ ] **Step 6: Full gate:** `ruff check`, `ruff format --check`, `pyright`, `pytest --cov` (at least 80%), `interrogate -v` (at least 80%). Report the numbers.
- [ ] **Step 7:** The diff exceeds 300 lines: run `/simplify`, rerun the gate, stage, run `/ponytail:ponytail-review`, fix every "Must fix", rerun the gate, list the "Should fix".
- [ ] **Step 8: Commit** `docs(universe): record the all-stocks rules`.
