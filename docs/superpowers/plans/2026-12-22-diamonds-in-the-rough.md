# Diamonds in the Rough: Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Lumibot's two-agent turnaround strategy on the all-stocks universe, with every money rule enforced in code, and a report that says whether it earns paper trading.

**Architecture:** The core gains three point-in-time fixes or readers (SEC statements, company lookup, filing index and press releases). The Form 4 and House readers move to `common/filings/`. A new package `diamonds/` holds pure modules (pool, milestones, sheet, handoff), thin tools around them, and one strategy class that runs the six steps of a session.

**Tech Stack:** Python 3.14, uv workspace, LangChain agents through `AgentManager`, httpx, pandas, SQLite memory, pytest.

**Spec:** `docs/superpowers/specs/2026-12-22-diamonds-in-the-rough-design.md`

## Global Constraints

- Work in `.worktrees/diamonds`, branch `feat/diamonds-in-the-rough`. No push, PR or merge without the user.
- No EODHD, no paid data. Orders only in backtests; no broker connector.
- Reuse the framework, not the rules of other strategies. The core never imports `trading_agent_strategies`.
- Every number in a prompt is rendered from `DiamondsParams`.
- Values: `max_positions` **10**, `max_weight` **0.20**, `rebalance_band` **0.02**, invested at most **0.98**, `min_fall` **0.40**, `milestone_sessions` **60**, `extension_sessions` **20**, `cooldown_sessions` **20**, `grace_sessions` **3**, page of **25**, filings of the last **5** sessions, insider and House trades of the last **90** days, live list at most **35** days old.
- A date-only filing counts from the day **after** its date. A filing with an acceptance time counts from that time.
- No agent gets a tool that shows adjusted prices (`market_data_tools`, `account_tools`, `indicator_tools`).
- Modules that define agent tools have no `from __future__ import annotations`; each tool has a one-line docstring and returns `{"error": ...}` on a refusal.
- LangChain imports stay inside functions. Order tools carry `mutates_trading`.
- Money is `Decimal`; weights and ratios may be float. Tests use hand-written fakes and never the network.
- Google docstrings on everything public. No `noqa`, `type: ignore` or coverage exclusions added.
- Each task ends with its tests plus `uv run ruff check && uv run ruff format --check && uv run pyright` clean, then its commit, ending with `Co-Authored-By: Claude Opus 5.6 <noreply@anthropic.com>`.

## Review Focus

1. A ticker used by two companies: filings, news and insider trades must come from the company of that day (Tasks 2, 8).
2. A holding delisted, or a buy that never fills: its thesis closes and it no longer counts as a position (Task 9).
3. The researcher answers "met" every 60 sessions with an old article: refused, because the source predates the milestone (Task 6).
4. A stock whose later reverse split makes $4.88 read $170: every price shown is $4.88 (Task 5).
5. The LLM server fails halfway through a session, after a forced sale: the next session neither repeats the sale nor loses the state (Task 9).

## Files

| File | Role |
|---|---|
| `src/trading_agent_framework/fundamentals/sec.py` | next-day rule; + `parse_daily_index`, `press_release` |
| `src/trading_agent_framework/fundamentals/edgar_client.py` | + `get_daily_index`, `get_press_release` |
| `src/trading_agent_framework/agents/tools/fundamentals.py` | + `cik_of` |
| `src/trading_agent_framework/backtesting/news.py` | + `name_of` |
| `packages/strategies/.../common/filings/{form4,house_ptr,house_clerk}.py` | readers moved from insider_trades and congress_trades |
| `packages/strategies/.../common/all_stocks/data.py` | + `company_name` |
| `packages/strategies/.../diamonds/parameters.py` | `DiamondsParams` |
| `.../diamonds/pool.py` | which stocks fit, and their figures. Pure |
| `.../diamonds/milestones.py` | the deadline rule and the state file |
| `.../diamonds/handoff.py` | `submit_research` and its checks |
| `.../diamonds/sheet.py` | target weights to share counts. Pure |
| `.../diamonds/desk.py` | guarded order tools |
| `.../diamonds/tools.py` | search, prices, releases, insider and House trades |
| `.../diamonds/prompts.py` | Lumibot's prompts, rendered |
| `.../diamonds/agent_diamonds.py` | `DiamondsStrategy` |
| `scripts/diamonds/decision.py`, `scripts/diamonds/knowledge.py` | the report and the model's knowledge test |

Tests mirror these paths under `tests/`.

---

### Task 1: SEC figures count from the day after filing

**Files:** modify `fundamentals/sec.py` (`filter_facts_as_of`, `_known_debt`, `parse_filings`); test `tests/fundamentals/test_sec.py`.

**Interfaces:** Produces `known_at(value: Any, as_of: datetime) -> bool` in `sec.py`: a date alone is known from the next calendar day in `as_of`'s timezone, a datetime from that instant, an unreadable value never.

- [ ] **Step 1: Failing tests**

```python
@pytest.mark.parametrize(("value", "known"), [
    ("2025-05-07", True), ("2025-05-08", False), ("2025-05-09", False), (None, False),
    ("2025-05-08T14:59:00Z", True), ("2025-05-08T15:01:00Z", False),
])
def test_a_filing_date_counts_from_the_next_day_and_a_time_from_that_time(value, known):
    assert sec.known_at(value, datetime(2025, 5, 8, 11, tzinfo=MARKET_TZ)) is known

def test_a_statement_hides_the_figures_filed_the_same_day(): ...   # revenue filed 2025-05-08 absent at 11:00 on the 8th, present on the 9th
def test_total_debt_hides_the_row_filed_the_same_day(): ...
```

- [ ] **Step 2:** `uv run pytest tests/fundamentals -q` -> the new tests FAIL.
- [ ] **Step 3:** Add `known_at`; replace the three comparisons with it. `parse_filings` keeps preferring the acceptance time.
- [ ] **Step 4:** Whole suite passes. A test of another strategy that breaks because it filed and read on one day gets its clock moved a day, never its assertion weakened. List those tests in the commit message.
- [ ] **Step 5:** Note the rule in `fundamentals/CLAUDE.md`; commit `fix(fundamentals): hide statement figures until the day after they are filed`.

### Task 2: The company behind a ticker, on that day

**Files:** modify `agents/tools/fundamentals.py`, `backtesting/news.py`, `common/all_stocks/data.py`; tests beside the existing ones of each.

**Interfaces:** Produces
- `fundamentals_tools(strategy, *, client=None, cik_of: Callable[[str], str] | None = None)`; `cik_of` raises `FundamentalsNotFoundError` for an unknown company. Default: `edgar.ticker_to_cik`.
- `GdeltNewsProvider(root=..., names=..., name_of: Callable[[str, datetime], str | None] | None = None)`; called with the ticker and the search's `end`. When it is given, today's name list is not used, `ALIASES` still are.
- `AllStocksBacktestData.company_name(asset: Asset, at: datetime) -> str | None`.

- [ ] **Step 1: Failing tests**

```python
def test_filings_of_a_reused_ticker_are_those_of_its_owner_that_day(): ...  # cik_of -> "0000886158"; every tool of the five requests that CIK
def test_an_unknown_company_is_an_error_not_todays_owner(): ...             # {"error": ...} and no request sent
def test_news_matches_the_company_name_of_that_day(): ...                   # BBBY in 2023 matches "Bed Bath & Beyond", not today's name
def test_company_name_changes_with_the_owner(): ...
```

- [ ] **Step 2:** Run them -> FAIL. **Step 3:** Implement. **Step 4:** They pass, and the existing tests pass unchanged.
- [ ] **Step 5:** Commit `feat(core): look a company up by ticker and day`.

### Task 3: The filing index and the press release

**Files:** modify `fundamentals/sec.py`, `fundamentals/edgar_client.py`; tests `test_sec.py`, `test_edgar_client.py`.

**Interfaces:** Produces
- `sec.parse_daily_index(text: str) -> dict[str, set[str]]`: zero-padded CIK to its forms. Rows are read from the right (the last three columns are CIK, date, path), because the form's width changes between years and forms contain spaces.
- `SecEdgarClient.get_daily_index(day: date) -> str`, from `https://www.sec.gov/Archives/edgar/daily-index/<YYYY>/QTR<n>/form.<YYYYMMDD>.idx`, cached for good under `daily_index/`. A missing day answers **403**, not 404 (checked): both raise `FundamentalsNotFoundError`, and nothing is cached.
- `sec.press_release(submission: str) -> str | None`: readable text of the first `EX-99*` document of a complete submission.
- `SecEdgarClient.get_press_release(cik, accession_number) -> str | None`, from `<folder>/<accession>.txt`. The file is about 8 MB: only the extracted text is cached, and "no exhibit" is cached as an empty file.

- [ ] **Step 1: Failing tests** with the two real layouts seen: `8-K              1 800 FLOWERS COM INC   1084869     20250508    edgar/data/...` and `8-K         ACCURAY INC   1138723     20241125    ...`, plus a form with a space (`1-A POS`).

```python
def test_daily_index_reads_both_layouts(): ...        # {"0001084869": {"8-K"}, ...}
def test_a_day_without_index_is_not_found_and_not_cached(status): ...   # 403 and 404
def test_press_release_is_the_first_exhibit_99(): ... # 8-K cover, EX-99.1, EX-99.2 -> text of 99.1 without tags
def test_only_the_release_text_is_cached(): ...       # one request for two calls; cache file < 1% of the submission
```

- [ ] **Step 2:** FAIL. **Step 3:** Implement. **Step 4:** PASS. **Step 5:** Commit `feat(fundamentals): read the SEC daily index and earnings releases`.

### Task 4: Move the Form 4 and House readers

**Files:** `git mv` `insider_trades/form4/parse.py` -> `common/filings/form4.py`, `congress_trades/congress/ptr.py` -> `common/filings/house_ptr.py`, `congress_trades/congress/clerk_client.py` -> `common/filings/house_clerk.py`, and their three test files to `tests/strategies/common/filings/`. Update every import, scripts included.

- [ ] **Step 1:** Move and update imports. No line of logic changes.
- [ ] **Step 2:** `grep -rn "form4.parse\|congress.ptr\|congress.clerk_client" packages src tests scripts` -> nothing. Whole suite passes with the same number of tests.
- [ ] **Step 3:** One line in `common/CLAUDE.md`, the two strategies' notes corrected; commit `refactor(common): share the Form 4 and House readers`.

### Task 5: The pool

**Files:** create `diamonds/__init__.py`, `parameters.py`, `pool.py`; tests `tests/strategies/diamonds/test_parameters.py`, `test_pool.py`.

**Interfaces:** Produces
- `DiamondsParams`: frozen dataclass with the values of Global Constraints; raises `ConfigurationError` when a value is out of range or `max_weight * max_positions < invested`.
- `PoolRow(symbol, company, fall, rise, change_20, price, dollars_per_day, forms: tuple[str, ...], has_filings: bool)`; `fall` and `rise` are positive fractions.
- `pool_row(symbol: str, frame: pd.DataFrame, params) -> PoolRow | None`: None without 252 completed sessions, or when the stock does not fit. `price` is `traded_close` when the frame has it, else `close`; `dollars_per_day` is the median of 20 sessions of traded price times traded volume.
- `as_traded(frame) -> pd.DataFrame`: open, high, low, close scaled by `traded_close / close` of the last row, volume by the inverse.

- [ ] **Step 1: Failing tests**

```python
def test_a_stock_down_forty_percent_and_rising_is_in(): ...       # high 100, last 60, above its 50-day mean, up over 20 sessions
@pytest.mark.parametrize("broken", ["fell 39%", "under the 50-day average", "down over 20 sessions", "251 sessions"])
def test_each_condition_is_needed(broken): ...
def test_the_price_is_the_one_traded_that_day(): ...              # close 170.80, traded_close 4.88 -> price 4.88, fall unchanged
def test_prices_shown_end_at_the_traded_price(): ...              # as_traded: last close 4.88; daily changes unchanged
def test_a_penny_stock_with_little_volume_is_in(): ...            # no limit on price or dollars
```

- [ ] **Step 2:** FAIL. **Step 3:** Implement with numpy on the last 252 rows; no pandas rolling. **Step 4:** PASS. **Step 5:** Commit `feat(diamonds): find fallen stocks that are rising again`.

### Task 6: Milestones and state

**Files:** create `diamonds/milestones.py`; test `test_milestones.py`.

**Interfaces:** Produces
- `Holding(symbol, bought_on: date, milestone: str, due: date, set_on: date, source: str, exit_trigger: str, extended: bool = False, thesis_id: str | None = None)`.
- `BookState(holdings: dict[str, Holding], sold_on: dict[str, date])`, and `book_store(path, *, log, fresh) -> JsonStateStore[BookState]`, like `ray_dalio/store.py`.
- `sessions_between(start: date, end: date) -> int`: weekdays. `shortcut: exchange holidays count as sessions, so 60 are really about 58; use the exchange calendar if a day ever matters.`
- `overdue(holding, today, params) -> bool`: more than `grace_sessions` after `due`.
- `in_cooldown(state, symbol, today, params) -> bool`.
- `apply_review(holding, review, sources: Mapping[str, date], today, params) -> Holding`, raising `HandoffError`. `review` has `state` (`pending|met|missed|moved`), `source`, `next_milestone`, `next_due`.

Rules pinned by tests:

| Case | Result |
|---|---|
| `met`, source dated after `set_on`, next due within 60 sessions | new milestone, `set_on` = today, `extended` False |
| `met`, source dated on or before `set_on` | refused |
| `met` without a next milestone, and the verdict is `keep` | refused |
| `moved`, not extended, source seen, new date at most 20 sessions after the old one | `due` changes, `extended` True, `set_on` unchanged |
| `moved` twice, or by 21 sessions | refused |
| `missed` with verdict `keep` | refused |
| `pending` with another milestone text or date | refused |
| `due` + 3 sessions | not overdue; + 4 is |
| sold 20 sessions ago | in cooldown; 21 is not |

- [ ] **Step 1:** One test per row, plus a save and reload of a full state, plus an unreadable file giving an empty state with a warning. **Step 2:** FAIL. **Step 3:** Implement. **Step 4:** PASS. **Step 5:** Commit `feat(diamonds): give every holding a dated milestone`.

### Task 7: The researcher's answer, the order sheet and the order desk

**Files:** create `diamonds/handoff.py`, `sheet.py`, `desk.py`; tests `test_handoff.py`, `test_sheet.py`, `test_desk.py`.

**Interfaces:**
- Consumes: Task 5 `DiamondsParams`, Task 6 `Holding`, `BookState`, `apply_review`.
- Produces:
  - `Review` and `Pick` as `TypedDict`: `Review(symbol, verdict: "keep"|"sell", target_weight, reason, state, source, next_milestone, next_due)`; `Pick(symbol, target_weight, sector, why_fell, catalyst, source, milestone, due, exit_trigger)`.
  - `ResearchRecorder(NodeRecorder)` and `research_tool(recorder)` -> `submit_research(reviews: list[Review], picks: list[Pick])`. A valid submission is stored as `Research(holdings: dict[str, Holding], reviews, picks)`.
  - `SheetLine(symbol, action: "buy"|"sell"|"trim"|"leave alone", shares: Decimal, current_weight, target_weight, required: bool, reason)`.
  - `build_sheet(research, positions: Mapping[str, Decimal], prices: Mapping[str, Decimal], equity: Decimal, params) -> list[SheetLine]`, sales first.
  - `OrderDesk(strategy, params)` with `set_sheet(lines)`, `tools() -> list`, `place_required() -> list[Order]`, `placed: dict[str, Order]`.

Refusals of `submit_research`, one test each, each naming what is allowed: a holding without review; a review of a stock not held; a pick held already, outside the pool, in cooldown, or twice; weight not above 0 or above 20%; more than 10 positions after sales; weights above 98%; a due date today or earlier, or more than 60 sessions away; a source the run never returned. An empty `picks` is accepted.

Sheet rules, one test each: within 2 points of target -> `leave alone`; above 20% by more than the band -> `trim`, `required`; verdict `sell` -> whole position, `required`; a trim back to a target under 20% -> not required; shares use `fractional_qty`; a stock without price -> left out with a warning, unless it is a sale.

Desk rules, one test each: the agent's `submit_order(symbol, quantity, side)` sends market orders only and delegates to the framework's tool; a stock not on the sheet, a wrong side, a quantity above the sheet's (summed over the run) is refused with the largest quantity allowed; the first purchase waits for this run's sales with `wait_for_orders_execution(orders, timeout=30)` outside a backtest; `place_required()` sends each required line the trader left out or did in part, once, and never a purchase. All order tools carry `mutates_trading`.

- [ ] **Step 1:** Tests above. **Step 2:** FAIL. **Step 3:** Implement. **Step 4:** PASS. **Step 5:** Commit `feat(diamonds): check the research and guard the orders`.

### Task 8: Research tools and prompts

**Files:** create `diamonds/tools.py`, `prompts.py`; tests `test_tools.py`, `test_prompts.py`.

**Interfaces:**
- Consumes: Tasks 2, 3, 4, 5.
- Produces:
  - `Sources`: `add(key: str, day: date)`, `seen: dict[str, date]`, `clear()`. Keys are accession numbers and news headlines, compared without case or outer spaces.
  - `tracked(tools, sources)`: wraps `get_filings` and `search_news` so that what they return is added. `functools.wraps`, and flags kept.
  - `diamond_tools(strategy, *, pool: Callable[[], list[PoolRow]], cik_of, sources, edgar, clerk, params) -> list`: `search_fallen_stocks(sort="newest filing", page=1)`, `get_price_history(symbol, sessions=60)`, `get_earnings_release(symbol)`, `get_insider_trades(symbol)`, `get_house_trades(symbol)`.
  - `recent_forms(edgar, sessions: Sequence[date]) -> dict[str, set[str]]`: forms by CIK over the 5 sessions before today.
  - `researcher_prompt(params) -> str`, `trader_prompt(params) -> str`, `RESEARCH_TASK`, `TRADER_TASK`.

Tests that pin the behaviour:

```python
def test_newest_filing_comes_first_and_the_page_is_25(): ...
def test_todays_filings_are_not_shown(): ...                  # index of today never requested
def test_a_missing_index_day_is_skipped_with_a_warning(): ...
def test_price_history_is_as_traded(): ...
def test_earnings_release_is_the_latest_8k_with_item_2_02(): ...   # accepted before now; text cut at 8,000 characters; adds its accession to Sources
def test_insider_trades_are_open_market_and_filed_before_today(): ...
def test_insider_trades_name_none_when_there_are_none(): ...
def test_house_trades_cover_every_member(): ...               # two members, same ticker; filed today is hidden
def test_prompts_have_no_number_that_is_not_a_setting(): ...  # render with max_positions=7, max_weight=0.15: "7" and "15%" appear, "10" and "20%" do not
def test_prompts_never_mention_previous_notes(): ...
```

House reports are read once per year index, and each PDF once, through the client's cache. A report that cannot be read is counted in the answer (`unreadable`), never raised.

The researcher's prompt keeps Lumibot's sentences: the whole market, no watchlist, genuine comebacks against falling knives with its four marks, the evidence list, several sectors, exit triggers, "use only information available by today", "do not trade". It adds the milestone rule, that picking nothing is a valid answer, and that recent reports come from `get_filings` with forms `SC 13D`, `SC 13G`, `SCHEDULE 13D`, `SCHEDULE 13G` for large holders.

- [ ] **Step 1:** Tests. **Step 2:** FAIL. **Step 3:** Implement. **Step 4:** PASS. **Step 5:** Commit `feat(diamonds): give the researcher its sources`.

### Task 9: The strategy

**Files:** create `diamonds/agent_diamonds.py`, `diamonds/CLAUDE.md`; modify `builders.py`, `packages/strategies/pyproject.toml`, `README.md`; tests `test_diamonds_strategy.py`, `test_diamonds_backtest.py`, `tests/test_strategy_discovery.py`.

**Interfaces:**
- Consumes: everything above; `ensure_all_stocks`, `AllStocksBacktestData`, `all_stocks_parameters`.
- Produces: `DiamondsStrategy(OrderLoggingStrategy)`, entry point `diamonds_in_the_rough`, builder `build_diamonds_in_the_rough` (None with a warning when paper/live has no `us_stock_universe_all.json`).

`run_backtesting` follows `cross_momentum`: `ensure_all_stocks` over the window first, `parameters["universe"]`, then `data_source=AllStocksBacktestData` and `news_source=CutoffNewsProvider(GdeltNewsProvider(name_of=...), ...)`. Window default `PredefinedWindow.BI_YEAR_LATEST`, benchmark SPY, budget 10,000.

`on_trading_iteration` is six short private methods in the spec's order. State is saved after the forced sales and again at the end.

Tests, with fake agents as in `test_ray_dalio_strategy.py` and a real `MemoryStore`:

```python
def test_a_session_buys_a_pick_and_opens_its_thesis(): ...
def test_an_overdue_holding_is_sold_before_the_researcher_runs(): ...
def test_nothing_trades_when_the_researcher_never_submits(): ...        # one retry with force_tool="submit_research"
def test_a_sale_the_trader_skipped_is_placed_by_code(): ...
def test_a_buy_without_a_thesis_is_asked_once_more_then_opened_by_code(): ...
def test_a_sold_holding_closes_its_thesis_and_starts_the_cooldown(): ...
def test_a_buy_that_never_filled_closes_its_thesis_the_next_session(): ...
def test_a_delisted_holding_closes_its_thesis_with_the_reason(): ...
def test_a_model_failure_after_a_forced_sale_does_not_repeat_it(): ...
def test_the_researcher_sees_each_open_thesis_and_the_sessions_left(): ...
def test_no_agent_gets_an_adjusted_price_tool(): ...
def test_an_old_live_list_stops_purchases_but_not_reviews(): ...        # 36 days
def test_a_backtest_of_ten_sessions_runs_end_to_end(): ...              # a small AllStocks cache on disk, scripted agents, trades and theses checked
```

- [ ] **Step 1:** Tests. **Step 2:** FAIL. **Step 3:** Implement. **Step 4:** Whole suite passes; `uv sync --all-packages --extra dashboard`, then `uv run agent --help` lists the strategy.
- [ ] **Step 5:** Measure the pool on the real cache for 5 sessions: at most 5 seconds per session after the first. If slower, fix before going on.
- [ ] **Step 6:** Commit `feat(diamonds): run Lumibot's turnaround team on the all-stocks universe`.

### Task 10: The decision report and the knowledge test

**Files:** create `scripts/diamonds/decision.py`, `scripts/diamonds/knowledge.py`; tests `tests/strategies/diamonds/test_decision.py`.

**Interfaces:** `decision.py RUN_DIR [RUN_DIR] [--bull-bear RUN_DIR]` reads `trades.parquet`, `equity.parquet` and `settings.json`. Pure functions, tested:
- `trade_cost(price, dollars_per_day) -> float`: 0.0005 at $50 million a day or more, 0.0025 at $1 million or more, 0.01 below; never less than $0.005 per share.
- `replay(trades, prices, costs) -> pd.Series`: the equity curve from fills with other costs. With the backtest's own costs it must match `equity.parquet` within 0.1%, or the script stops.
- `without_thin(trades) -> trades`: drops round trips of stocks under $1 million a day at purchase; their money stays in cash.
- `basket(...) -> pd.Series`: the pool, equal weights, bought at each month's first open, dead companies settled by `EndingLookup`; with a minimum of dollars per day.
- `verdict(...) -> list[tuple[str, bool]]`: the three conditions of the spec, per run.

Output, one table each: return, drawdown and Sharpe at both cost levels against the basket, SPY and the SPY and cash mix of equal volatility; result per half-year; the share of thin stocks; how holdings ended; how often the trader left the sheet; correlation with `bull_bear`; the verdict.

`knowledge.py` asks the configured model, without tools, about 40 stocks of the universe with a known large move, 2024 to 2026, spread evenly over the months, and prints the share it gets right per quarter beside what chance gives.

- [ ] **Step 1:** Tests for each pure function on small hand-made frames. **Step 2:** FAIL. **Step 3:** Implement. **Step 4:** PASS. **Step 5:** Commit `feat(diamonds): report the go or no-go decision`.

### Task 11: The two-week run

The user starts the LLM server. No other backtest may use it at the same time: ask first.

- [ ] **Step 1:** Extend the universe to the window if a month is missing.
- [ ] **Step 2:** `uv run agent --start 2026-06-01 --end 2026-06-14 diamonds_in_the_rough backtesting`.
- [ ] **Step 3:** Read every decision in the log. Check: no price shown is adjusted; every source is dated before the session; each holding has one open thesis; no required sale was missed.
- [ ] **Step 4:** Fix defects with a failing test first. Do not tune settings on the result.
- [ ] **Step 5:** Report to the user: minutes per session, the length of a full run, and the proposed window. The full runs wait for their answer.
- [ ] **Step 6:** Final gate, `/simplify`, `/ponytail:ponytail-review`, final commit.
