# earnings_open Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** A strategy that trades, long and short, the opening move of stocks that reported earnings since the last close, on ORB's order code.

**Architecture:** What ORB and the new strategy share moves from `orb/` to `common/opening/`, with a base class `OpeningStrategy` that does everything but choose the trades. `orb/` keeps its parameters and `select`; `earnings_open/` adds its rules, the SEC check and its sizes. ORB's results must not change by a cent.

**Tech Stack:** Python 3.14, uv workspace, pandas, `Decimal` money, httpx (SEC client), alpaca-py.

**Spec:** [2027-01-01-earnings-open-design.md](../specs/2027-01-01-earnings-open-design.md)

## Global Constraints

- Values, verbatim: list of 1,000 stocks above $5; ATR(14) > $0.50; relative volume > 5 (14 bars, at least 10); half spread < 15 bps; |gap| < 50%; 20% of the portfolio above 10x volume, else 10%; 98% in total; stop 15%; entries until 09:40; exit 5 minutes before the close; 10 bps of slippage a side; blocked at -10%; bid within 20% of the bar's close; SEC timeout 5 s.
- Nothing is held overnight. No filing accepted after the strategy's clock may count.
- Money is `Decimal`, converted through `str`. No `time.sleep` or `datetime.now` in strategy code.
- No `# noqa`, `# type: ignore`, lowered threshold, new `MagicMock` or network in tests. Google docstrings. Tests in the root `tests/`.
- Run everything with `uv run --no-sync`. `uv sync --all-packages --extra dashboard` only after an entry point changes, never a plain `uv sync`.
- Before each commit: `ruff check`, `ruff format --check`, `pyright`, and the tests of the touched area. The full suite with coverage after Tasks 2, 3, 8 and 10.
- Never open or print env files, never run a smoke or live-check script, never delete through the `cache` link, never `git add cache`. No push.

## Review Focus

1. **The SEC refresh fails but an old copy exists:** the stock is skipped with an error, never read as "no earnings" (Tasks 4, 6).
2. **A restart while a limit entry works:** it is found again with its limit price, and still cancelled at 09:40 (Task 3).
3. **A busy day whose trades add up to more than 98%:** all shrink in the same proportion, and every one is accepted by the framework's money check (Tasks 5, 8).
4. **A ticker that belonged to another company then:** its filings are never used (Task 8).
5. **An early close or a holiday weekend:** the filing window starts at 16:00 of the previous *session's* day, and the exit follows the real close (Tasks 6, 8).

---

### Task 1: Shared code moves to `common/opening/`

**Files:**
- Move with `git mv` from `orb/` to `common/opening/` (both under `packages/strategies/src/trading_agent_strategies/`): `desk.py`, `trades.py`, `lost_orders.py`, `state.py`, `live_data.py`, `data.py`, `universe.py`
- Create: `common/opening/__init__.py`, `common/opening/parameters.py`, `common/opening/bars.py`
- Modify: `orb/parameters.py`, `orb/signals.py`, `orb/agent_orb.py`, `tests/strategies/orb/*.py` (imports only)

**Interfaces, produced:**
- `OpeningParameters` (frozen, slots): `min_price`, `universe_size`, `atr_period`, `volume_days`, `min_opening_bars`, `min_relative_volume`, `min_atr`, `entry_deadline`, `exit_minutes_before_close`, `max_missing_sip`, `max_missing_iex`, `cancel_wait_seconds`, `close_retry_seconds`, with ORB's defaults and the `__post_init__` check. `OrbParameters(OpeningParameters)` adds `positions`, `stop_atr`, `risk_per_trade`, `max_position`.
- `common/opening/bars.py`: `Candidate`, `Pick`, `split_ratios`, `wilder_atr`, `relative_volume`, `enough_bars`, `build_candidates`, `add_flat_bars`, `is_sound` and `cents` (today `_is_sound`, `_cents`). `orb/signals.py` keeps `position_size`, `select`, `_pick`.
- `OrbTrade` -> `OpeningTrade`, `OrbState` -> `OpeningState`, `OrbData` -> `OpeningData`, `orb_data` -> `opening_data`, `orb_stocks` -> `opening_stocks`. Same signatures, `OpeningParameters` as parameter type.

- [ ] **Step 1: Baseline, before any move.** Run `uv run --no-sync agent --start 2026-11-02 --end 2026-11-30 orb backtesting`; copy `trades.jsonl` and `equity.parquet` of its log folder to the plan's workspace as `baseline/`. Expected: exit 0, at least 100 trades.
- [ ] **Step 2: Move and rename.** No behaviour change, no new test, no re-export left in `orb/`.
- [ ] **Step 3: Name the running strategy.** Messages starting with `[orb]` start with `[{strategy.name}]`, and texts that say "ORB" use the strategy's name. `too_many_closed(trade)` -> `too_many_closed(trade, name: str)`; `lock_state(path, name)`, `load_state(path, name)`. For ORB the `[orb]` text stays identical.
- [ ] **Step 4: Verify.** `uv run --no-sync pytest tests/strategies/orb -q`: all 520 pass, with assertions changed only where a text said "ORB". Run the baseline command again: both files equal to `baseline/`.
- [ ] **Step 5: Commit** `refactor(orb): move what another opening strategy needs to common/opening`

### Task 2: `OpeningStrategy`

**Files:**
- Create: `common/opening/strategy.py`; Modify: `orb/agent_orb.py`
- Test: `tests/strategies/common/test_opening_strategy.py`

**Interfaces, produced:**
```python
class OpeningStrategy(OrderLoggingStrategy):
    settings: OpeningParameters
    def choose(self, candidates: Mapping[str, Candidate], previous_day: date) -> list[Pick]: ...  # raises NotImplementedError
```
`previous_day` is the last session before today: `days[-1]` in a backtest, the last key of `Morning.past` in paper and live. `OrbStrategy` keeps `__init__` with its default settings, and `choose`, today's `_select`.

- [ ] **Step 1: Failing test** `test_a_strategy_only_chooses_its_trades`: a subclass whose `choose` records its arguments and returns one pick, on the `Market` rig of `tests/strategies/orb/test_orb_strategy.py`. Assert `previous_day == ` the session before `DAY` and that the returned pick is the only entry sent.
- [ ] **Step 2:** Run it. Expected: FAIL, no module `strategy`.
- [ ] **Step 3:** Move every method of `OrbStrategy` except `choose` to the base class.
- [ ] **Step 4: Verify.** The full suite passes; the baseline backtest is equal again.
- [ ] **Step 5: Commit** `refactor(orb): a base class for strategies that trade the opening`

### Task 3: Market and limit entries in the desk

**Files:**
- Modify: `common/opening/bars.py`, `desk.py`, `state.py`, `strategy.py`
- Test: `tests/strategies/common/test_opening_entries.py` (on `LiveRig` and `BacktestRig` of `test_orb_desk.py`), `tests/strategies/orb/test_orb_live.py`

**Interfaces, produced:**
- `Pick.entry_type: OrderType = OrderType.STOP`. `entry` is the order's stop or limit price, and for a market order the level the sizes and the stop are counted from.
- `Desk.cancel_late_entries() -> None`: cancels the limit entries that still work. The strategy calls it from `settings.entry_deadline` on: paper and live in the check of every minute; a backtest sleeps until the deadline after `enter`, only when a pick is a limit.
- State: `limit_price` saved with an order, `entry_type` with a pick, `VERSION = 2`.

- [ ] **Step 1: Failing tests**
```python
def test_a_market_pick_sends_a_market_entry_and_its_stop_after_the_fill(): ...   # order_type MARKET, intent OPEN; then STOP at pick.stop, intent CLOSE
def test_a_limit_pick_sends_a_limit_entry(): ...                                 # LIMIT, limit_price == pick.entry
def test_a_limit_entry_without_a_fill_is_cancelled_at_the_deadline(): ...        # working at 09:39, CANCELED after 09:40, trades == {}
def test_a_stop_entry_still_works_after_the_deadline(): ...                      # ORB: unchanged
def test_a_partly_filled_limit_keeps_its_shares_with_a_stop(): ...               # 40 of 100 filled: rest cancelled at the next check, stop for 40
def test_a_fill_during_the_late_cancel_is_protected(): ...                       # filled while cancelling: stop sent, no second entry
def test_a_restart_finds_a_working_limit_and_cancels_it_at_the_deadline(): ...   # limit_price survives encode_state/load_state
def test_a_backtest_cancels_the_limit_at_0940(): ...                             # a price that reaches the limit at 09:45 does not fill it
```
- [ ] **Step 2:** Run them. Expected: FAIL on `entry_type`.
- [ ] **Step 3:** Implement. In `lost_orders.py` only a *stop* holds its stock for 20 seconds: check that a market or limit entry without an answer is still taken over by `_take_over` when it shows later, and add `test_a_lost_market_entry_that_was_accepted_gets_its_stop`.
- [ ] **Step 4: Verify.** The full suite passes; the baseline backtest is equal again.
- [ ] **Step 5: Commit** `feat(opening): market and limit entries`

### Task 4: An SEC read that refuses an old copy

**Files:**
- Modify: `src/trading_agent_framework/fundamentals/edgar_client.py`, `fundamentals/CLAUDE.md` (one bullet)
- Test: the existing test file of `edgar_client`

**Interfaces, produced:**
- `get_json(..., fresh_only: bool = False)`, the same on `get_submissions_payload`; `read_earnings_events(..., fresh_only: bool = False)`. When a stale copy cannot be refreshed, `fresh_only=True` raises the `FundamentalsError` instead of serving it. `get_submissions_page` is not touched.
- `SecEdgarClient(..., timeout: float = REQUEST_TIMEOUT_SECONDS)`, used by `_get`; `default_client(project_root, *, timeout=REQUEST_TIMEOUT_SECONDS)`.
- `_rate_limit` holds a `threading.Lock`, so that several threads keep the spacing between requests.

- [ ] **Step 1: Failing tests** with `httpx.MockTransport`: `test_fresh_only_raises_when_the_refresh_fails`, `test_without_fresh_only_the_old_copy_is_served_with_a_warning`, `test_fresh_only_serves_a_copy_that_is_fresh_for_the_date` (no request), `test_threads_keep_the_spacing_between_requests` (4 threads, interval 0.02 s: starts at least 0.02 s apart).
- [ ] **Step 2:** Run. Expected: FAIL, unexpected argument `fresh_only`.
- [ ] **Step 3:** Implement. **Step 4:** `uv run --no-sync pytest tests -q -k "edgar or fundamentals or earnings or release"` passes.
- [ ] **Step 5: Commit** `feat(fundamentals): an SEC read that refuses an old copy`

### Task 5: The rules

**Files:**
- Create: `earnings_open/__init__.py` (docstring only for now), `earnings_open/parameters.py`, `earnings_open/signals.py`
- Modify: `common/opening/bars.py`; Test: `tests/strategies/earnings_open/test_earnings_open_signals.py`

**Interfaces, produced:**
- `Candidate` gains `volume: float`, `previous_close: float` (yesterday's `traded_close` in today's shares) and `fall_before: float` (yesterday's low against the close before it, adjusted bars, 0.0 when unknown).
- `EarningsOpenParameters(OpeningParameters)`: `min_relative_volume = 5.0`, `max_half_spread_bps = 15.0`, `max_gap = 0.50`, `strong_volume = 10.0`, `strong_size = 0.20`, `normal_size = 0.10`, `max_invested = 0.98`, `stop_distance = 0.15`, `blocked_fall = -0.10`, `max_bid_distance = 0.20`, `sec_timeout_seconds = 5.0`. The four cost coefficients and the half variance are module constants in `signals.py`, copied from `scripts/orb/earnings_quality.py`.
- `half_spread_bps(c: Candidate) -> float`
- `side_of(c: Candidate) -> PositionSide | None`: None when the bar is flat or goes against the gap.
- `setups(candidates, params, *, check_cost: bool) -> dict[str, Candidate]`: every rule but earnings, highest relative volume first, ties by symbol.
- `is_blocked_short(c, params) -> bool`
- `sizes(chosen: Mapping[str, Candidate], params) -> dict[str, Decimal]`: shares of the portfolio.
- `make_pick(symbol, c, size: Decimal, portfolio: Decimal, limit: Decimal | None, params) -> Pick | None`: `limit` None is a market entry at the bar's close; None when not one share fits. Stop to the cent, 15% from `entry`, below for a long and above for a short.

- [ ] **Step 1: Failing tests**, one parametrized table per rule, each at its limit:
```python
# relative volume: 5.0 -> out, 5.01 -> in.  ATR: 0.50 -> out.  gap: 0.50 -> out, 0.49 -> in.  cost: 15.0 -> out.
# direction: gap up + bar up -> LONG; gap down + bar down -> SHORT; gap up + bar down -> None; open == close -> None
# blocked short: low / previous_close - 1 == -0.10 -> True; -0.0999 -> False; fall_before == -0.10 -> True; a long -> False
def test_sizes_below_the_limit_are_not_touched(): ...       # volumes 12, 6 -> 0.20, 0.10
def test_sizes_shrink_together_to_98_percent(): ...         # seven stocks at 12x: 1.40 -> each 0.14, total <= 0.98
def test_exactly_10_times_is_a_normal_size(): ...           # 10.0 -> 0.10
def test_pick_rounds_shares_down(): ...                     # $10,000, 20%, price 333 -> 6 shares; price 2001 -> None
def test_half_spread_matches_the_research_script(): ...     # the `cost` of three trades of the script, to 1e-6, written as literals
```
- [ ] **Step 2:** Run. Expected: FAIL, no module. **Step 3:** Implement. `check_cost=False` skips only the spread rule.
- [ ] **Step 4:** These tests and `tests/strategies/orb` pass. **Step 5: Commit** `feat(earnings_open): the rules`

### Task 6: Who reported

**Files:** Create `earnings_open/earnings.py`; Test `tests/strategies/earnings_open/test_earnings_open_earnings.py`

**Interfaces:**
- Consumes: `read_earnings_events(..., fresh_only=True)` (Task 4).
- Produces: `reported(client: SecEdgarClient, companies: Mapping[str, str], *, previous_day: date, now: datetime) -> tuple[set[str], dict[str, str]]`: the symbols with an 8-K item 2.02 accepted from 16:00 New York time of `previous_day` up to the earlier of 09:30 today and `now`; and the error of each symbol that could not be read. `companies` is symbol to CIK. Four threads. `FundamentalsNotFoundError` is neither: the SEC does not know the company.

- [ ] **Step 1: Failing tests**: accepted 15:59:59 -> no, 16:00:00 -> yes, 09:29:59 -> yes, 09:30:00 -> no; after `now` -> no; Friday 17:00 for a Monday and for a Tuesday after a holiday -> yes; Saturday 10:00 -> yes; item 7.01 only -> no; an old copy with a failed refresh -> in the errors, not in the set; a 404 -> in neither; one failure leaves the other symbols' answers.
- [ ] **Step 2:** Run, FAIL. **Step 3:** Implement. **Step 4:** PASS. **Step 5: Commit** `feat(earnings_open): who reported since the last close`

### Task 7: The national bid

**Files:** Modify `common/opening/live_data.py`, `src/trading_agent_framework/brokers/alpaca/market_data.py`; Test `tests/strategies/common/test_opening_quotes.py`

**Interfaces, produced:**
- `build_latest_quote_request(assets, feed: DataFeed = FEED)`: unchanged for today's callers.
- `LiveData.bids(symbols: Sequence[str]) -> dict[str, Decimal]`: one request on the opening bars' feed; a stock without a bid is absent. `LiveData.feed: str`.

- [ ] **Step 1: Failing tests**: the request carries the `sip` feed when `ALPACA_DATA_FEED` is `sip`; a bid of 0 is absent; the default request still uses IEX.
- [ ] **Steps 2-4:** FAIL, implement, PASS. **Step 5: Commit** `feat(opening): read the bid on the strategy's own feed`

### Task 8: The strategy

**Files:**
- Create: `earnings_open/agent_earnings_open.py`; Modify: `earnings_open/__init__.py`, `builders.py`, `packages/strategies/pyproject.toml`, `tests/strategies/test_builders.py`, `tests/strategies/test_backtest_defaults.py`
- Test: `tests/strategies/earnings_open/test_earnings_open_strategy.py`

**Interfaces:**
- Consumes: `OpeningStrategy.choose` (Task 2), `setups`, `sizes`, `make_pick`, `is_blocked_short` (5), `reported` (6), `LiveData.bids` (7).
- Produces: `EarningsOpenStrategy(OpeningStrategy)`, `backtesting_slippage = Decimal("0.0010")`, ORB's window, budget and benchmark; `build_earnings_open`, entry point `earnings_open`.

`choose`: `setups` -> companies (`broker.company_id(symbol)`, then `ticker_to_cik` in paper and live only; none: skipped and logged) -> `reported` -> blocked shorts without a usable bid dropped -> `sizes` of those left -> `make_pick`. In a backtest a blocked short's limit is the bar's close + $0.01. On IEX `check_cost` is False and blocked shorts are skipped, with one warning a day.

SEC errors: in a backtest any error raises `FundamentalsError`, which ends the run. In paper and live each one is logged; when no stock could be read, `choose` raises, and the next minute tries again.

- [ ] **Step 1: Failing tests** on the `Market` and `LiveDay` rigs, with a fake SEC transport:
```python
def test_only_a_stock_that_reported_is_traded(): ...
def test_sizes_follow_the_volume(): ...                                     # 12x -> 20% of the portfolio, 6x -> 10%
def test_a_busy_day_is_accepted_whole_by_the_money_check(): ...             # eight picks at 12x, longs and shorts: all accepted, invested <= 98%
def test_a_blocked_short_is_a_limit_just_above_the_national_bid(): ...      # bid 45.20 -> LIMIT 45.21
def test_a_bid_far_from_the_bar_is_not_used(): ...                          # 21% away -> no entry
def test_iex_skips_blocked_shorts_and_the_cost_rule(): ...
def test_a_company_is_the_one_of_that_day(): ...                            # backtest: the listing's CIK, ticker_to_cik never called
def test_a_backtest_ends_when_the_sec_does_not_answer(): ...
def test_a_failed_sec_is_asked_again_until_0940(): ...                      # fails at 09:35, answers at 09:36: entries sent once
def test_nothing_is_held_after_an_early_close(): ...                        # close 13:00: flat by 13:00
```
- [ ] **Step 2:** Run, FAIL. **Step 3:** Implement; `uv sync --all-packages --extra dashboard`. **Step 4:** the full suite passes.
- [ ] **Step 5: One real month.** `uv run --no-sync agent --start 2026-11-02 --end 2026-11-30 earnings_open backtesting`, with the env link the controller provides. Expected: exit 0, no error in the log, no position left, every entry after an 8-K in the window.
- [ ] **Step 6: Commit** `feat(earnings_open): the strategy`

### Task 9: The user's check scripts

**Files:** Modify `scripts/tests/smoke_alpaca_short.py`, `scripts/tests/live_check_tastytrade_short.py` and their tests (`tests/test_smoke_alpaca_short.py`, `tests/test_live_check_tastytrade_short.py`)

- [ ] **Step 1: Failing tests** with the scripts' fakes: a short sale by limit far above the market is accepted, shows as working with its limit price, is cancelled, and leaves no position; a refusal makes the exit code non-zero; the clean-up also cancels it when the script is interrupted.
- [ ] **Steps 2-4:** FAIL, implement, PASS. The scripts themselves are **never run**: they trade.
- [ ] **Step 5: Commit** `test(scripts): check a short entry by limit`

### Task 10: Same trades as the test, documents, last checks

**Files:** Create `earnings_open/CLAUDE.md`, `common/opening/CLAUDE.md`; Modify `orb/CLAUDE.md`, `packages/.../CLAUDE.md`, `brokers/CLAUDE.md`, `README.md`, `env/.env.example`, `TODO.md`

- [ ] **Step 1: Compare with the research script over 2023.** Run `earnings_open` from 2023-01-03 to 2023-12-29. Compare day, symbol and side of the trades *chosen* (log lines, so that an unfilled limit counts) with `find_trades` of `scripts/orb/earnings_quality.py`. Expected: at least 95% of the script's trades, and a named cause for each difference. Write the result in `docs/superpowers/replays/2027-01-01-orb-earnings-quality.md`. Below 95%, stop and find the cause; never change a rule to reach it.
- [ ] **Step 2: ORB unchanged**, a last time: the baseline backtest is equal.
- [ ] **Step 3: Documents.** Shared decisions move from `orb/CLAUDE.md` to `common/opening/CLAUDE.md`, without duplicates; decisions only, no results. README: a section beside ORB's, in simple English (rules, sizes, the SIP feed for paper, the margin account, "expect about 11% a year before surprises, falls of 20 to 25% possible"). `TODO.md`: the user's own steps, in a section `earnings_open`.
- [ ] **Step 4: Gate.** `ruff check`, `ruff format --check`, `pyright`, `pytest --cov` (at least 80%), `interrogate -v`. Then `/simplify` and `/ponytail:ponytail-review`, as the user's workflow asks for a large diff, and the gate again.
- [ ] **Step 5: Commit** `docs(earnings_open): how it works and what is left to do`

The full backtests (2017 to August 2024, then the last two years) are the user's, after the merge decision.
