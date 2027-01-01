# ORB long/short Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Add opt-in short selling to the framework (backtest, Alpaca, Janus, dashboard), then the QuantConnect opening range breakout strategy on top of it, ready for the user to backtest.

**Architecture:** One pure module holds the short-selling rules (what opens, what closes, how much money is free); the backtest broker, `Strategy` and Janus all call it, and only when `allow_short` is on. ORB is a normal strategy of the strategies package: pure signals, cached opening bars, a backtest data source that loads minute bars one day at a time, and a small order desk.

**Tech Stack:** Python 3.14, uv workspace, pandas, alpaca-py, SQLite (Janus ledger), pytest.

**Spec:** `docs/superpowers/specs/2026-12-30-orb-long-short-design.md` (approved by the user on 2026-12-30). Read it with this plan.

## Global Constraints

- Work only in the worktree `.claude/worktrees/orb-long-short`, branch `feat/orb-long-short`. Never push, open a PR or merge without the user's go-ahead.
- **A strategy that does not short must behave exactly as today**: same results, same errors, same API calls. New code runs only when `allow_short` is on or an order carries an `intent`.
- Money is `Decimal`. The float boundaries stay the existing ones; ORB's signals read float bars and convert to `Decimal` in `signals.py`.
- No `time.sleep`, no `datetime.now` in strategy or executor code: use `strategy.sleep()` and `strategy.clock`.
- KISS: plain functions and dicts, short readable code. Google docstrings on every public name.
- TDD. Hand-written fakes from `tests/fakes.py`, no new `MagicMock`, no network in tests. Never weaken or delete a test.
- No `# noqa`, `# type: ignore`, `# pragma: no cover` or lower threshold without asking the user.
- **The gate** (run before every commit): `uv run ruff check && uv run ruff format --check && uv run pyright && uv run pytest -q && uv run interrogate -v`. Baseline on this branch: 6283 tests pass.
- Commit messages end with `Co-Authored-By: Claude Opus 5.6 <noreply@anthropic.com>` (use the executing model's own name if the session's attribution says otherwise).
- Stage files by name. Never `git add -A`: `cache` is a link in this worktree and `docs/superpowers/` stays uncommitted.
- Never print a key. Never place an order on a real account; the smoke script is for the user to run.
- **ORB holds nothing overnight** (spec 6.4, decided by the user). In a backtest a position held after a close ends the run with an error. In paper and live, the close at the next open exists only as a safety net after a halt or an outage.
- **Backtests read SIP data only** (decided by the user): daily, opening and minute bars. `ALPACA_DATA_FEED` is read in paper and live only.
- **Backtest data is paged by day and cached on disk** (spec 6.2, asked by the user, to prevent running out of memory), through the two general types of Task 8. ORB contains no cache or paging code. Never load minute bars for more than one day, never keep a list or dict of bars that grows with the length of the run.
- ORB values, verbatim: price > $5, top 1,000, 14 days, relative volume > 1, ATR > $0.50, 20 positions, stop 10% of ATR, risk 1% / 20 per trade, position cap 4.9%, 09:35 entry, 15:59 exit, budget $10,000, slippage 5 bps per side.

## Review Focus

1. **A stop fills while its cancel is on the way, then the 15:59 close is sent**: the late close must be refused, never open a reverse position (Tasks 1, 2, 11).
2. **A stock has no trade in the 15:59 minute, or is halted through the close**: a backtest must still close it that day, at its last price (Tasks 9 and 12).
3. **An early close (13:00)**: everything is closed at 12:59, not carried (Task 12).
4. **A backtest starting before February 2016**: a clear error naming the first possible date, not an empty run (Task 10).
5. **ORB started or restarted at 11:00**: no late entries, and open positions keep their stop and their 15:59 close (Task 13).

## File map

| File | Role |
|---|---|
| `src/trading_agent_framework/brokers/shorting.py` (new) | Pure rules: opening or closing, refusal reason, free money |
| `src/.../backtesting/broker.py`, `runner.py` | Simulated shorts, `allow_short` passed and recorded |
| `src/.../backtesting/data/day_cache.py`, `day_paged.py` (new) | Two general types: a disk cache by day, and a source that keeps few days in memory |
| `src/.../core/strategy.py` | `allow_short`, `create_order(intent=)`, money checks |
| `src/.../brokers/base.py`, `brokers/alpaca/broker.py`, `brokers/factory.py`, `config/env.py` | The switch, `is_shortable`, `shorting_problem` |
| `src/.../brokers/janus/{config,ledger,broker,setup}.py` | Signed slices, one strategy per stock |
| `src/.../dashboard/{pnl,reader,account_reader,janus_reader}.py`, `components/charts.py` | Profit of shorts |
| `packages/strategies/.../common/all_stocks/intraday.py` (new) | Downloads one day of intraday bars, dead companies included; for any strategy |
| `packages/strategies/.../orb/` (new) | `parameters.py`, `signals.py`, `universe.py`, `data.py`, `desk.py`, `live_data.py`, `agent_orb.py` |
| `scripts/tests/smoke_alpaca_short.py` (new) | The user's manual check on a paper account |

---

### Task 0: Baseline runs on the untouched code

**Files:** none committed.

- [ ] **Step 1: Link the data the backtests need** (git-ignored in the main checkout; this worktree has none)

```bash
M=/mnt/data/projets/trading-agent-framework
ln -s $M/cache cache && mkdir -p data && ln -s $M/data/universe data/universe
for s in cross_momentum fallout_defensive_swing; do ln -s $M/env/.env.$s.backtesting env/; done
ln -s $M/env/.env.vwap_pullback_continuation.backtesting env/.env.orb.backtesting
git status --short   # only `?? cache` and `?? docs/...` may show
```

- [ ] **Step 2: Run both baselines, one after the other**

```bash
uv run agent --start 2025-01-02 --end 2025-06-30 cross_momentum backtesting
uv run agent --start 2025-01-02 --end 2025-06-30 fallout_defensive_swing backtesting
```

Expected: two run folders under `logs/<strategy>/backtesting/`, each with `trades.parquet` and `equity.parquet`. Copy both folders to `<scratchpad>/baseline/<strategy>/`; Task 14 compares against them.

---

### Task 1: The short-selling rules

**Files:**
- Create: `src/trading_agent_framework/brokers/shorting.py`
- Modify: `entities/enums.py`, `entities/order.py`, `brokers/base.py`, `core/strategy.py` (`create_order` only)
- Test: `tests/brokers/test_shorting.py`, `tests/test_order_helpers.py`

**Interfaces, produced:**
- `OrderIntent(StrEnum)`: `OPEN = "open"`, `CLOSE = "close"` in `entities/enums.py`.
- `Order.intent: OrderIntent | None = None` (last field before `raw`).
- `Strategy.create_order(..., intent: OrderIntent | None = None)`.
- `Broker.allow_short: bool = False` (instance attribute set in `Broker.__init__`), `Broker.is_shortable(symbol: str) -> bool` (default: `self.allow_short`), `Broker.shorting_problem() -> str | None` (default: None when `allow_short`, else a sentence naming `BROKER_ALLOW_SHORT=true` and the Janus `allow_short` option).
- In `shorting.py`:
  - `signed_quantity(position: Position | None) -> Decimal` (negative for a short, 0 when None; uses `abs(position.quantity)` and `side`)
  - `short_value(quantities: Mapping[str, Decimal], prices: Mapping[str, Decimal]) -> Decimal` (positive value of the negative quantities)
  - `is_opening(order: Order) -> bool` (intent when given; else a buy opens, a sell closes)
  - `free_cash(cash: Decimal, shorts: Decimal) -> Decimal` = `cash - 2 * shorts`
  - `refusal(order: Order, held: Decimal, open_closing: Decimal, *, allow_short: bool) -> str | None`; `held` is signed, `open_closing` is the unfilled quantity of the closing orders already open in that stock

- [ ] **Step 1: Write the failing tests** in `tests/brokers/test_shorting.py`, one parametrized table for `refusal` (orders of 10 shares unless noted)

| side | intent | held | open_closing | allow_short | refused, message contains |
|---|---|---|---|---|---|
| sell | OPEN | 0 | 0 | False | `short selling is off` |
| sell | OPEN | 0 | 0 | True | no |
| sell | OPEN | -5 | 0 | True | no |
| sell | OPEN | 5 | 0 | True | `cross` |
| buy | OPEN | -5 | 0 | True | `cross` |
| buy | None | -5 | 0 | True | `cross` |
| sell | CLOSE | 10 | 0 | True | no |
| sell | CLOSE | 0 | 0 | True | `nothing to close` |
| buy | CLOSE | 0 | 0 | True | `nothing to close` |
| buy | CLOSE | -10 | 0 | True | no |
| buy | CLOSE | -10 | 4 | True | `6` |
| sell | None | 0 | 0 | True | `nothing to close` |
| sell 1.5 | OPEN | 0 | 0 | True | `whole shares` |
| sell $500 (notional) | OPEN | 0 | 0 | True | `whole shares` |

Plus `free_cash(Decimal(11000), Decimal(1000)) == Decimal(9000)`, `signed_quantity` for a long, a short with quantity 10, a short with quantity -10 (both -10) and None, and `create_order("AAPL", 1, "sell", intent=OrderIntent.OPEN).intent is OrderIntent.OPEN` with the default None.

- [ ] **Step 2:** `uv run pytest tests/brokers/test_shorting.py -q`. Expected: FAIL (module not found).
- [ ] **Step 3: Implement** the names above. A notional closing order is also refused (`a share quantity`).
- [ ] **Step 4:** Same command. Expected: PASS. Then the gate.
- [ ] **Step 5: Commit** `feat(brokers): add the rules of short selling`.

---

### Task 2: Shorts in the backtest broker

**Files:**
- Modify: `src/trading_agent_framework/backtesting/broker.py`, `backtesting/runner.py`, `core/strategy.py` (class attribute only)
- Test: `tests/backtesting/test_broker_shorts.py` (new), `tests/backtesting/test_runner.py`, `tests/backtesting/test_broker_delisting.py`

**Interfaces:**
- Consumes: Task 1.
- Produces: `Strategy.allow_short: bool = False` (class attribute); `BacktestBroker(..., allow_short: bool = False)`; `settings.json` key `"allow_short"` (bool, always written).

- [ ] **Step 1: Write the failing tests.** Budget 10,000, no fee, no slippage unless said, minute bars from `tests/backtesting/fakes.py`.

```python
def test_short_then_cover_lower_makes_money(): ...
    # sell 10 OPEN at 100, buy 10 CLOSE at 90 -> cash == 10100, no position left
def test_short_then_cover_higher_loses_money(): ...
    # cover at 110 -> cash == 9900
def test_open_short_is_a_positive_quantity_with_side_short(): ...
    # position.quantity == 10, side is SHORT, avg_fill_price == 100; portfolio value 9900 when the price is 110
def test_adding_to_a_short_averages_the_entry_and_a_cover_keeps_it(): ...
    # 10 at 100 then 10 at 110 -> avg 105; cover 5 -> avg 105, quantity 15
def test_short_proceeds_are_not_buying_power(): ...
    # short 10 at 100 -> get_account().cash == 11000, buying_power == 9000
def test_pending_short_entry_reserves_its_stop_price(): ...
    # sell stop OPEN 50 at stop 90, last close 100 -> buying_power == 10000 - 4500
def test_pending_protective_stop_reserves_nothing(): ...
    # long 10 held, sell stop CLOSE resting -> buying_power unchanged by it
def test_cover_is_never_refused_for_money(): ...
    # short 90 at 100, price 210 (free money negative) -> the cover still fills
def test_short_above_the_free_money_is_refused_at_submission_and_at_fill(): ...
def test_late_close_on_a_flat_position_is_refused_both_sides(): ...
    # OrderValidationError at submission; with the position closed between submission and fill, the order ends ERROR
    # and the account does not move
def test_close_position_and_close_all_cover_a_short(): ...
    # the order sent is a buy with intent CLOSE
def test_without_allow_short_an_opening_sell_is_refused(): ...
def test_slippage_and_sell_fee_hit_the_opening_sale(): ...
    # 5 bps: short fills at 99.95
```

In `test_broker_delisting.py`: a held short of a stock that stopped trading is **bought** back at the ending price (`payout=Decimal(0)` gives the full gain). In `test_runner.py`: a strategy with `allow_short = True` gets a broker with it on, and `settings.json` holds `true`; the default holds `false`.

- [ ] **Step 2:** `uv run pytest tests/backtesting/test_broker_shorts.py -q`. Expected: FAIL.
- [ ] **Step 3: Implement.** Decisions:
  - Every branch below runs only when `self.allow_short or order.intent is not None`; the long-only code stays where it is, messages included.
  - `_projected_rejection_reason`: `refusal(...)` first, with `held` from the position and `open_closing` summed over `_pending`; then, for an opening order only, its value plus fee against `_projection(now).cash`.
  - `_projection` with `allow_short`: start from `free_cash(self._cash, value of the shorts)`; an opening order takes its value plus fee; a closing order gives back its value minus fee (selling a long adds `v`; covering spends `v` and frees `2v`); a closing stop or trailing stop gives nothing.
  - `_estimated_price` with `allow_short`: an opening stop order is priced at its `stop_price`.
  - `_rejection_reason` at the fill: `refusal(order, held, Decimal(0), ...)`, then the money for an opening order.
  - `_apply_to_position`: compute on signed quantities; the assert becomes "never crosses zero"; the average price moves only when the position grows.
  - `_close_stopped`, `close_position`: the side comes from the position; the order gets `intent=CLOSE` when `allow_short`.
- [ ] **Step 4:** `uv run pytest tests/backtesting -q`. Expected: PASS, with no existing test edited except the added cases. Then the gate.
- [ ] **Step 5: Commit** `feat(backtesting): simulate short selling`.

---

### Task 3: The strategy's money checks

**Files:**
- Modify: `src/trading_agent_framework/core/strategy.py` (`spendable_cash`, `_unfilled_value`, `_check_buy_budget`, `submit_order`)
- Test: `tests/core/test_strategy_short_budget.py` (new)

**Interfaces:** consumes Tasks 1 and 2. Signatures do not change. `submit_order` raises `OrderValidationError` for a refusal of Task 1 and `InsufficientFundsError` for money.

- [ ] **Step 1: Write the failing tests** with `FakeBroker` (`allow_short` set to True on it; add an attribute-free counter of `pull_positions` calls to the fake if it has none)

```python
def test_spendable_cash_excludes_short_proceeds(): ...
    # cash 11000, buying power 11000, portfolio 10000, short 10 at current price 100 -> 9000 - 200 == 8800
def test_opening_orders_of_both_sides_are_debited_at_their_stop_price(): ...
def test_protective_stops_are_neither_debited_nor_credited(): ...
def test_short_above_the_money_raises_insufficient_funds(): ...
def test_cover_with_no_free_money_is_sent(): ...
def test_close_on_a_flat_position_is_refused_and_never_reaches_the_broker(): ...
def test_second_close_beside_a_resting_stop_is_refused(): ...
def test_long_only_strategy_never_reads_positions_to_submit(): ...
    # allow_short False: pull_positions is not called by submit_order or spendable_cash
```

- [ ] **Step 2:** `uv run pytest tests/core/test_strategy_short_budget.py -q`. Expected: FAIL.
- [ ] **Step 3: Implement.** With `broker.allow_short`: positions are read once per submit and shared by both checks (a private helper taking the positions); a short is valued at `current_price`, else the last price, else its average price. An opening stop order is valued at its stop price. Without it, the code path is today's.
- [ ] **Step 4:** `uv run pytest tests/core -q`. Expected: PASS. Then the gate.
- [ ] **Step 5: Commit** `feat(core): count shorts in the spendable money`.

---

### Task 4: Shorts in the dashboard's profit

**Files:**
- Modify: `dashboard/pnl.py`, `dashboard/reader.py` (`load_session_pnl`), `dashboard/account_reader.py`, `dashboard/components/charts.py` (near line 998)
- Test: `tests/dashboard/test_pnl.py`, `test_reader.py`, `test_account_reader.py`, `test_session_pnl_chart.py`

**Interfaces, produced:** `AverageCostBook(allow_short: bool = False)`; `Sale.side: str = "long"`; `daily_account_pnl(..., allow_short: bool = False)`; `load_session_pnl` positions gain `"side": "long" | "short"`.

- [ ] **Step 1: Write the failing tests**

```python
def test_short_profit_is_entry_minus_exit_minus_fees(): ...
    # sell 10 at 100 fee 1, buy 10 at 90 fee 1 -> Sale.side "short", pnl == 98
def test_open_short_is_negative_shares_and_cost(): ...
    # holdings() == {"AAA": (-10, -999)} after a sell of 10 at 100 with fee 1
def test_unrealized_of_a_short_falls_when_the_price_rises(): ...   # through daily_account_pnl
def test_without_allow_short_an_unmatched_sale_stays_unmatched(): ...
def test_account_with_a_sell_short_fill_is_replayed_with_shorts(): ...
def test_short_broker_position_has_a_negative_quantity(): ...      # to_broker_position, whatever sign Alpaca sends
def test_session_pnl_reads_allow_short_from_settings(): ...        # and False when the key is absent
```

- [ ] **Step 2:** `uv run pytest tests/dashboard/test_pnl.py -q`. Expected: FAIL.
- [ ] **Step 3: Implement.** In the book, a short is held as negative shares and negative cost (entry proceeds, fee taken off). For its `Sale`: `basis` is the entry proceeds, `gross` the cost of the cover, and `pnl` is `basis - gross - fees`. A fill larger than the position closes it and opens the rest. `avg_cost` stays the entry price and `sell_price` the exit price. The chart's hover text says `short` for a short.
- [ ] **Step 4:** `uv run pytest tests/dashboard -q`. Expected: PASS. Then the gate.
- [ ] **Step 5: Commit** `feat(dashboard): show the profit of short positions`.

---

### Task 5: The Alpaca switch

**Files:**
- Modify: `config/env.py`, `brokers/factory.py`, `brokers/alpaca/broker.py`, `brokers/alpaca/orders.py` (`parse_broker_position`)
- Create: `scripts/tests/smoke_alpaca_short.py`
- Test: `tests/config/test_env.py`, `tests/brokers/test_factory.py`, `tests/brokers/alpaca/test_broker_account.py`, `tests/brokers/alpaca/test_orders_parse.py`

**Interfaces, produced:** `BrokerSettings.allow_short: bool` from `BROKER_ALLOW_SHORT`; `alpaca_data_feed(env=None) -> str` from `ALPACA_DATA_FEED` (`iex` default, or `sip`), both in `config/env.py`; `AlpacaBroker.from_credentials(..., allow_short: bool = False)`; `AlpacaBroker.is_shortable`, `AlpacaBroker.shorting_problem`.

- [ ] **Step 1: Write the failing tests**
  - `BROKER_ALLOW_SHORT`: unset or `false` is False, `true` is True, `maybe` raises `ConfigurationError`. `true` with `BROKER=ibkr` or `tastytrade` raises `ConfigurationError` in `build_broker`.
  - `ALPACA_DATA_FEED=otc` raises `ConfigurationError`.
  - `from_credentials(allow_short=True)` pushes `no_shorting=False` and `max_margin_multiplier="1"`; the default still pushes `no_shorting=True`.
  - `is_shortable`: True only for raw `{"shortable": True, "borrow_status": "easy_to_borrow"}`; False for `hard_to_borrow`, for a missing field and for a 404; the request goes through `client.get("/assets/AAPL")`.
  - `shorting_problem`: None when the account has `shorting_enabled`; otherwise a sentence with the equity and `$2,000`.
  - `parse_broker_position`: a short with `qty="-10"` gives quantity 10 and side SHORT.
- [ ] **Step 2:** Run the four test files. Expected: the new tests FAIL.
- [ ] **Step 3: Implement.** Never call the SDK's `get_asset` (its model requires `easy_to_borrow`, which Alpaca removed).
- [ ] **Step 4: Write the smoke script**, in the style of `smoke_alpaca_orders.py`. It refuses to run unless `BROKER_API_IS_PAPER=true` and the market is open. It turns shorting on with multiplier `"1"`, shorts 1 share of `F` at market, sends a protective buy stop 5% above, cancels it, covers, and prints: whether multiplier 1 was accepted, the raw `qty` and `side` of the position, and the `side` of the fill activity. On a refusal it prints Alpaca's message and stops; it does **not** try multiplier 2 (the user decides that). A `finally` block closes the position. **Do not run it.**
- [ ] **Step 5:** The gate. Expected: PASS.
- [ ] **Step 6: Commit** `feat(alpaca): allow short selling when the strategy asks for it`.

---

### Task 6: Janus knows who may short

**Files:**
- Modify: `brokers/janus/config.py`, `brokers/janus/ledger.py`, `brokers/janus/setup.py`, `dashboard/janus_reader.py`
- Test: `tests/brokers/janus/test_config.py`, `test_ledger.py`, `test_setup.py`, `tests/dashboard/test_janus_reader.py`

**Interfaces, produced:**
- `load_short_strategies(path: Path) -> frozenset[str]`
- `janus_trading_env(...)` also returns `BROKER_ALLOW_SHORT`: `"true"` when any listed strategy may short, else `"false"` (always present, so it replaces the strategy's own setting)
- `JanusLedger.holdings(strategy: str, *, short: bool = False) -> dict[str, Holding]`: with `short=True` quantities are signed, and `average_cost` stays positive

- [ ] **Step 1: Write the failing tests**
  - Config: `allow_short` absent is false; `"yes"`, `1` and `null` raise `ConfigurationError`; two strategies, one with it, give `{"orb"}` and `BROKER_ALLOW_SHORT == "true"` whichever strategy starts. The existing equality test of `janus_trading_env` gains the new key.
  - Setup: the env passed to `build` holds `"false"` when no strategy shorts, even with `BROKER_ALLOW_SHORT=true` in `os.environ`.
  - Ledger, `short=True`: sell 5 at 100 gives `Holding(-5, 100)`; a second sell of 5 at 110 gives `(-10, 105)`; buying 4 leaves `(-6, 105)`; buying the rest removes the symbol. `short=False` keeps today's clamp at zero.
  - Dashboard: a slice short 5 at 100 with a price of 90 shows an unrealized profit of 50 and `unrealized_plpc` of 0.1; its equity curve uses `allow_short`.
- [ ] **Step 2:** Run those files. Expected: the new tests FAIL.
- [ ] **Step 3: Implement.** No schema change. A replayed fill that crosses zero closes, then opens the rest at the fill price. `slice_values` and `janus_reader` pass `short=name in load_short_strategies(...)`.
- [ ] **Step 4:** The gate. Expected: PASS.
- [ ] **Step 5: Commit** `feat(janus): let the config allow a strategy to short`.

---

### Task 7: Janus orders with shorts

**Files:**
- Modify: `brokers/janus/broker.py`
- Test: `tests/brokers/janus/test_broker_shorts.py` (new)

**Interfaces:** consumes Tasks 1, 5 and 6. Produces: `JanusBroker.allow_short` (this slice's own flag, read at construction), `is_shortable` and `shorting_problem` forwarded to the real broker (with this slice's flag off, `shorting_problem` names the config option).

- [ ] **Step 1: Write the failing tests** (slices `orb`, budget 1000, `allow_short`, and `bull_bear`, budget 1000; AAPL at 100)

```python
# the slice
def test_short_slice_balances(): ...            # short 5 -> cash 1500, portfolio_value 1000, buying_power 500
def test_short_position_is_reported_with_side_short(): ...
def test_short_above_the_slice_free_money_is_refused(): ...
def test_cover_is_sent_at_the_limit_of_the_money(): ...
def test_close_on_a_flat_slice_is_refused(): ...
def test_close_all_covers_a_short_with_a_closing_buy(): ...
def test_slice_without_the_option_cannot_short(): ...
# one strategy per stock
def test_orb_cannot_open_where_the_other_slice_holds_or_has_an_open_order(): ...
def test_other_slice_cannot_open_where_orb_is_in(): ...
def test_other_slice_can_always_close(): ...
def test_orb_cannot_open_where_the_account_holds_shares_outside_the_slices(): ...
def test_two_long_only_slices_still_share_a_stock(): ...
def test_stale_rows_of_a_stopped_process_do_not_block(): ...
    # orb's row still open in the ledger, order ended at the broker, account flat -> bull_bear's buy is sent
def test_a_position_really_left_open_still_blocks(): ...
# the safety net
def test_long_only_sell_above_the_real_position_is_refused_when_a_slice_may_short(): ...
def test_no_extra_broker_read_when_no_slice_may_short(): ...
def test_dividend_is_split_between_longs_only_and_a_short_is_warned_about(): ...
```

- [ ] **Step 2:** `uv run pytest tests/brokers/janus/test_broker_shorts.py -q`. Expected: FAIL.
- [ ] **Step 3: Implement**, inside the existing `write_lock()`. With no short strategy in the config, `submit_order` follows today's path. Otherwise:
  - `refusal(...)` with the slice's signed holding. In the ledger, an open sell row is opening when the slice's holding is zero or short, closing when it is long; the mirror for buys.
  - Opening: its value (stop price, else limit, else last price) must fit in the slice's free money (`free_cash`, minus its open opening rows) and in `min(account.buying_power, free_cash(account.cash, real shorts))`. The "budget changed" check of `_check_buy` applies to it too.
  - Closing: its quantity must not exceed the account's real position on that side.
  - One strategy per stock, opening orders only. `blockers` is every other slice when this one may short, else the other slices that may short. `rest` is the account's real signed position minus the signed holdings of the slices that are not blockers (this one included). Refuse when `rest != 0`, or when an open row of a blocker is still active after `real.pull_order`. For a long-only slice, skip all reads when no blocker has a holding or an open row in the stock. Nothing is written to another slice's rows.
  - `slice_balances`: `buying_power` is `free_cash(cash, value of the shorts)`; signed shares make `portfolio_value` right.
  - `_book_dividends_locked`: only positive holdings take part.
- [ ] **Step 4:** `uv run pytest tests/brokers/janus -q`. Expected: PASS, existing tests untouched. Then the gate.
- [ ] **Step 5: Commit** `feat(janus): book short positions, one strategy per stock`.

---

### Task 8: Two general data types for long intraday backtests

**Files:**
- Create: `src/trading_agent_framework/backtesting/data/day_cache.py`, `src/trading_agent_framework/backtesting/data/day_paged.py`
- Modify: `src/trading_agent_framework/backtesting/__init__.py` (lazy exports)
- Test: `tests/backtesting/data/test_day_cache.py`, `tests/backtesting/data/test_day_paged.py`, `tests/backtesting/test_no_look_ahead.py`

**Interfaces, produced:**
- `DayFetch = Callable[[date, Sequence[Asset]], dict[Asset, pd.DataFrame]]`: one day of bars, indexed by bar close; an asset without a bar is absent
- `DayCache(directory: Path, fetch: DayFetch, *, key: Callable[[Asset, date], str] | None = None)` with `read(day: date, assets: Sequence[Asset], *, save: bool = True) -> dict[Asset, pd.DataFrame]`; `key` names an asset in the file (default: its symbol)
- `DayPagedData(inner: BacktestDataSource, days: DayCache, *, keep_days: int = 1, prepare: Callable[[pd.DataFrame, MarketSession], pd.DataFrame] | None = None)`, a `BacktestDataSource`, with one more method: `day_bars(day: date, assets: Sequence[Asset], cutoff: datetime) -> dict[Asset, pd.DataFrame]`

- [ ] **Step 1: Write the failing tests** (a fake fetch that records its calls; no strategy in these files)

```python
# DayCache
def test_second_read_does_not_fetch(): ...                       # also from a second instance on the same directory
def test_only_the_missing_assets_are_fetched(): ...
def test_an_asset_without_bars_is_remembered(): ...
def test_two_owners_of_a_ticker_do_not_share_bars(): ...         # through `key`
def test_days_already_written_survive_a_failed_fetch(): ...
def test_save_false_writes_nothing(): ...
def test_an_unreadable_file_raises_backtest_data_error(): ...
# DayPagedData
def test_minutes_never_close_after_the_cutoff(): ...             # bars() and day_bars()
def test_old_days_leave_memory(): ...                            # 5 days read, keep_days=2 -> 2 days held
def test_bars_go_back_over_the_kept_days_only(): ...             # before the open: the previous session's bars
def test_loading_one_day_reads_its_assets_in_one_fetch(): ...
def test_loading_a_longer_window_fetches_nothing(): ...          # what the runner asks for the benchmark
def test_bars_outside_the_session_are_dropped(): ...             # an early close included
def test_prepare_is_applied_once_per_asset_and_day(): ...
def test_everything_else_goes_to_the_inner_source(): ...
    # day bars, sessions, last_bar_close, company_id, ticker, company_name
```

- [ ] **Step 2:** `uv run pytest tests/backtesting/data -q`. Expected: the new tests FAIL.
- [ ] **Step 3: Implement.** Decisions:
  - One parquet file per day, `<directory>/<YYYY-MM-DD>.parquet`, written to a temporary file then renamed. A missing asset is kept as one row of NaN.
  - `DayCache` keeps nothing in memory; `DayPagedData` holds at most `keep_days` sessions and drops the oldest **before** it reads a new one. A lock protects the pages, as in `YearChunkedData`, because a strategy may read from several threads.
  - Only `"minute"` is paged. `YearChunkedData` and `CachedDataSource` are not changed.
- [ ] **Step 4:** `uv run pytest tests/backtesting -q`. Expected: PASS. Then the gate.
- [ ] **Step 5: Commit** `feat(backtesting): add a day cache and a day-paged data source`.

---

### Task 9: ORB signals and minute frames

**Files:**
- Create: `packages/strategies/src/trading_agent_strategies/orb/{__init__,parameters,signals}.py`
- Test: `tests/strategies/orb/test_orb_signals.py`

**Interfaces, produced:**
- `OrbParameters` (frozen dataclass) with the values of the Global Constraints, plus `min_opening_bars=10`, `max_missing_sip=0.10`, `max_missing_iex=0.40`, `entry_deadline=time(9, 40)`, `cancel_wait_seconds=10.0`, `close_retry_seconds=5.0`
- `Pick` (frozen dataclass): `symbol: str`, `side: PositionSide`, `entry: Decimal`, `stop: Decimal`, `quantity: Decimal`, `relative_volume: float`, `atr: float`
- `wilder_atr(daily: pd.DataFrame, period: int) -> float | None`: on adjusted bars; the first value is the mean of the first `period` true ranges, then Wilder's smoothing; None under `period + 1` rows
- `relative_volume(today: float, past: Sequence[float], minimum: int) -> float | None`: None when fewer than `minimum` past bars or a zero mean
- `position_size(portfolio: Decimal, entry: Decimal, distance: Decimal, params: OrbParameters) -> Decimal`
- `select(candidates: Mapping[str, Candidate], portfolio: Decimal, params: OrbParameters) -> list[Pick]`, where `Candidate` holds `open, high, low, close, relative_volume, atr` as floats
- `add_flat_bars(minutes: pd.DataFrame, session: MarketSession) -> pd.DataFrame`

- [ ] **Step 1: Write the failing tests**
  - ATR: 15 bars with a range of 2 and equal closes give 2.0; 14 bars give None; one hand-computed series with a gap (true range uses the previous close).
  - Size: portfolio 10000, entry 100, distance 0.2 gives 4 (the cap: 490 / 100); distance 5 gives 1 (the risk: 5 / 5); entry 500 gives 0.
  - `select`: relative volume of exactly 1 and ATR of exactly 0.50 are left out; the 20 highest are kept, ties by symbol; an equal open and close, or a size of 0, takes one of the 20 places and is **not** replaced by the 21st.
  - Long: open 10, close 11, high 11.5, ATR 2 gives entry 11.50 and stop 11.30. Short: open 11, close 10, low 9.5 gives entry 9.50 and stop 9.70.
  - `add_flat_bars` (bars are stamped at their close): missing bars at 5 minutes after the open, 1 minute before the close and at the close become flat bars at the last close before them, with volume 0, however long the gap; no other missing minute is filled; an existing bar is never changed; nothing is added before the first bar of the day; with an early close the stamps are 12:59 and 13:00.
- [ ] **Step 2:** `uv run pytest tests/strategies/orb -q`. Expected: FAIL.
- [ ] **Step 3: Implement.** Stops are rounded to the cent. The flat bars exist because the backtest broker skips the next bar when none closed at the moment an order is sent, and fills nothing without a bar: without them a stock with no trade at 15:59 would be kept overnight, and a first trade after 09:35 could be missed. They use past prices only. Only these three minutes are filled: a flat bar elsewhere could trigger an entry with no trade behind it.
- [ ] **Step 4:** Same command. Expected: PASS. Then the gate.
- [ ] **Step 5: Commit** `feat(orb): add the signals`.

---

### Task 10: ORB data for the backtest

**Files:**
- Create: `common/all_stocks/intraday.py`, `orb/universe.py`, `orb/data.py`
- Modify: `common/all_stocks/bars.py` only if a helper must be shared
- Test: `tests/strategies/common/all_stocks/test_intraday.py`, `tests/strategies/orb/test_orb_universe.py`, `test_orb_data.py`

**Interfaces:**
- Consumes: `DayCache`, `DayPagedData`, `DayFetch` (Task 8), `add_flat_bars` (Task 9).
- Produces:
  - in `intraday.py`: `intraday_fetch(client: AlpacaStockDataClient, *, feed: str, minutes: int, start: time, end: time, stocks: AllStocks | None = None) -> DayFetch` and `listing_key(stocks: AllStocks) -> Callable[[Asset, date], str]` (`Listing.key`, else the ticker)
  - in `universe.py`: `backtest_lists(stocks: AllStocks, sessions: Sequence[date], start: date, end: date, params: OrbParameters) -> dict[str, tuple[str, ...]]` ("YYYY-MM" to tickers) and `orb_stocks(start: date, end: date) -> AllStocks`
  - in `data.py`: `OrbData` (dataclass: `prices: DayPagedData`, `opening: DayPagedData`), `orb_data(start: datetime, end: datetime, *, stocks: AllStocks, client: AlpacaStockDataClient, cache_dir: Path) -> OrbData` and `split_today(stocks: AllStocks, ticker: str, day: date) -> float`

- [ ] **Step 1: Write the failing tests**
  - `intraday_fetch`: 1,000 tickers make 2 requests of 500, with the given feed, raw prices, 5-minute bars, 09:30:00 to 09:34:59 New York time; bars come back stamped at their close (09:35); a download error raises `BacktestDataError`.
  - Dead companies (`stocks` given): asked in a separate request with `asof` equal to the day; those still missing are asked again with `asof` in the month of `last_session`. A bar outside that day's traded low and high (2% tolerance) belongs to another company: it is retried, then dropped.
  - Lists: ranked on the one session before the month; a price of 5.00 is out and 5.01 is in; a company is ranked only inside its own `first_session..last_session`; `start` before 2016-02-01 raises `UniverseHistoryError` naming `2016-02-01`.
  - `orb_stocks(2016-02-01, 2016-03-31)` asks `ensure_all_stocks` for `2017-03-01` to `2017-03-01`; a window ending later than that keeps its own end.
  - `orb_data`: `opening` returns nothing at 09:34 and the bar at 09:35; both use `feed="sip"`; `prices` keeps 1 day and adds the flat bars of Task 9, `opening` keeps 15 days.
  - `split_today` is 4.0 for the AAPL rows of 2020-08-31 and 1.0 on 2020-08-28.
- [ ] **Step 2:** `uv run pytest tests/strategies/orb tests/strategies/common/all_stocks -q`. Expected: the new tests FAIL.
- [ ] **Step 3: Implement.** Decisions:
  - `orb/data.py` is wiring only: two `DayCache`, two `DayPagedData`, both around one `AllStocksBacktestData`. Directories shared by every strategy: `cache/intraday/sip/5min_0930-0935/` and `cache/intraday/sip/1min_0930-1600/`, keyed by `listing_key` (a ticker can change owner).
  - Lists use `monthly_lists(..., min_price=math.nextafter(5, 6), min_dollar_volume=0, top_n=1000, lookback=1)` on frames keyed by listing. They are computed at each run and not cached. Only `traded_close` and `traded_volume` are read (about 0.4 GB for the 10,700 listings), and released when the lists are made.
  - `split_today` = (`traded_volume / volume` today) / (the same yesterday), 1.0 when either volume is 0. It returns that ratio only, never today's price or volume.
- [ ] **Step 4:** Same command. Expected: PASS. Then the gate.
- [ ] **Step 5: Commit** `feat(orb): add the monthly lists and the backtest data`.

---

### Task 11: The order desk

**Files:**
- Create: `orb/desk.py`
- Test: `tests/strategies/orb/test_orb_desk.py`

**Interfaces, produced:**
- `OrbTrade` (dataclass): `symbol, side, entry_level, stop_price, quantity` (planned), `entry_order_id, stop_order_id=None, exit_order_id=None, held=Decimal(0), entry_price=None, exit_value=Decimal(0), exited=Decimal(0), exit_reason=None, day: date`
- `Desk(strategy: Strategy, params: OrbParameters, trade_log: Callable[[], Path | None])` with `trades: dict[str, OrbTrade]`, `enter(picks)`, `on_filled(order, price, quantity)`, `on_canceled(order)`, `reconcile()`, `flatten(deadline: datetime)`, `close_leftovers()` (paper and live only)

- [ ] **Step 1: Write the failing tests** (`BacktestBroker` for the flows, `FakeBroker` for refusals and lost events)

```python
def test_long_and_short_entries_are_stop_orders_with_intent_open(): ...
def test_fill_places_the_protective_stop_on_the_other_side_with_intent_close(): ...
def test_refused_entry_is_logged_and_not_retried(): ...
def test_stock_that_cannot_be_borrowed_is_skipped_and_not_replaced(): ...
def test_refused_protective_stop_closes_at_market(): ...
def test_flatten_cancels_entries_and_stops_then_closes_both_sides(): ...
def test_stop_filled_during_its_cancel_sends_no_reverse_order(): ...
    # the closing order is not sent, or is refused; the account ends flat
def test_unconfirmed_cancel_is_retried_until_the_deadline_without_a_second_close(): ...
def test_partly_filled_entry_is_cancelled_then_protected_for_what_filled(): ...
def test_reconcile_puts_back_a_missing_stop_and_books_a_missed_fill(): ...
def test_live_position_left_by_a_halt_is_closed_at_the_next_open(): ...   # and logged as an error at the close
def test_closed_trade_is_logged_with_side_and_pnl(): ...
    # trades.jsonl: day, symbol, side, quantity, entry_level, entry_price, exit_price, stop_price, exit_reason, pnl
```

- [ ] **Step 2:** `uv run pytest tests/strategies/orb/test_orb_desk.py -q`. Expected: FAIL.
- [ ] **Step 3: Implement.** Decisions:
  - Every order carries an intent. The quantity of a close is the broker's position read just before, never the desk's own count.
  - A cancel is final only when the order's stream event says so (`wait_for_order_execution`, `cancel_wait_seconds`). On a timeout, nothing else is sent for that stock; it is tried again after `close_retry_seconds`, and `broker.refresh_order` is used only from 20 seconds after the cancel, because Alpaca's `pending_cancel` reads as cancelled. If the stop is in fact alive, Alpaca refuses the close and the loop goes on.
  - `flatten`: cancel everything first, then close, then loop with `strategy.sleep(close_retry_seconds)` until flat or 10 seconds before `deadline`; what is left is logged as an error and stays in `trades`. In a backtest there is one pass and no loop.
  - Catch `BrokerError`, `BacktestError` and `OrderValidationError` around each stock, so that one failure never stops the others.
- [ ] **Step 4:** Same command. Expected: PASS. Then the gate.
- [ ] **Step 5: Commit** `feat(orb): add the order desk`.

---

### Task 12: The strategy, backtest first

**Files:**
- Create: `orb/agent_orb.py`, `orb/CLAUDE.md`
- Modify: `packages/strategies/.../builders.py`, `packages/strategies/pyproject.toml` (entry point `orb = "trading_agent_strategies.builders:build_orb"`), `tests/strategies/test_builders.py`, `tests/strategies/test_backtest_defaults.py` where they list strategies
- Test: `tests/strategies/orb/test_orb_strategy.py`

**Interfaces, produced:** `OrbStrategy(OrderLoggingStrategy)` with `allow_short = True`, `iteration_start_time = time(9, 35)`, `minutes_before_closing = 1`, `sleeptime = "1M"`; `build_orb(broker, mode, parameters)`.

- [ ] **Step 1: Write the failing tests** on synthetic data through `run_backtesting` (a fake Alpaca client, a small `AllStocks`)
  - **One hand-computed day**: stock A opens up and breaks its high, stock B opens down and breaks its low. Assert the entry prices, the stop prices, the sizes, B stopped out, A closed by the 15:59 order, and the final cash to the cent.
  - A 4-for-1 split 5 sessions earlier: the relative volume and the ATR equal those of the same stock without a split. The same with the split effective today.
  - An early close at 13:00: the closing orders are sent at 12:59 and nothing is held after 13:00.
  - With `ALPACA_DATA_FEED=iex` in the environment, every bar request of a backtest still asks for `sip`.
  - A held stock whose last trade is at 14:10: it is closed that day at its 14:10 price, by the 15:59 order.
  - Over a run of several days, both sides and one early close included, `get_positions()` is empty after every close. A position forced to survive the close raises `FatalStrategyError`.
  - Opening bars missing for 11% of the list: no order, one error line. For 9%: it trades.
  - A failed download ends the run (`FatalStrategyError`), instead of a day that silently looks quiet.
  - A new month uses the new list, and a stock new to it can trade on its first day.
  - `initialize` raises `FatalStrategyError` with the text of `shorting_problem()` when the broker does not allow shorts.
- [ ] **Step 2:** `uv sync --all-packages --extra dashboard && uv run pytest tests/strategies/orb -q`. Expected: the new tests FAIL.
- [ ] **Step 3: Implement.** Decisions:
  - `initialize`: check `shorting_problem()`; in a backtest set `self.sleeptime = "1D"` and `self.clock.max_wait_slice = 60.0`.
  - 09:35: list of the month, 100 daily bars per stock through the broker (the no-look-ahead gate), the opening bars of the previous 14 sessions and of today (`opening.day_bars(..., cutoff=self.clock.now())`), `select`, `prices.load` of the picks for today alone (one request), `desk.enter`.
  - Scales, with `s = split_today`: a past opening volume is multiplied by `(volume / traded_volume)` of its day and by `(traded_volume / volume)` of yesterday times `s`; the ATR on adjusted bars is multiplied by yesterday's `traded_close / close` and divided by `s`.
  - Backtest check: the first thing `on_trading_iteration` does is raise `FatalStrategyError` naming any position still held (only that hook can end a run), and `on_strategy_end` logs an error for the last session.
  - Hooks: `before_starting_trading` closes leftovers in paper and live, `on_filled_order` and `on_canceled_order` call the base class then the desk, `before_market_closes` calls `flatten`.
  - `run_backtesting`: `orb_stocks`, `backtest_lists`, `orb_data` (its `prices` is the run's data source), `timestep="minute"`, `agent_telemetry=False`. Default window `PredefinedWindow.BI_YEAR_LATEST`, budget 10000, benchmark SPY. `parameters["universe"]` records `{"mode": "orb_top_1000_monthly", "history_built": ...}`, `parameters["feed"]` is `sip`.
  - `orb/CLAUDE.md`: decisions only: the differences from the article, the known optimism (spec 6.3), nothing held overnight (spec 6.4), the flat bars, raw prices and their scales, why the universe is ranked here, one strategy per stock under Janus.
- [ ] **Step 4:** Same command. Expected: PASS. Then the gate.
- [ ] **Step 5: Commit** `feat(orb): add the opening range breakout strategy`.
- [ ] **Step 6: Run a real month** (link from Task 0): `uv run agent --start 2016-03-01 --end 2016-03-31 orb backtesting`. Check in the run folder: 22 sessions; **no position held after any close** (replay `trades.parquet` per day: shares bought equal shares sold for every stock); at most 20 entries a day; both sides present; `trades.jsonl` totals equal the change in equity within fees. Look up three opening bars by hand in the cache, one of them for a dead company. Run it a second time: no download, identical `trades.parquet`. Note both durations and the time per simulated day. Run both under `/usr/bin/time -v` and note the peak memory (`Maximum resident set size`), then run three months (2016-03-01 to 2016-05-31): the peak must stay under 4 GB and must not grow with the number of days beyond the daily bars of newly listed stocks. If a year would take more than 30 minutes once cached, profile before going on.

---

### Task 13: Paper and live

**Files:**
- Create: `orb/live_data.py`, `orb/state.py`
- Modify: `orb/agent_orb.py`, `orb/desk.py`, `builders.py`, `common/all_stocks/bars.py` (rename `_download` to `download_bars`, callers included)
- Test: `tests/strategies/orb/test_orb_live.py`, `tests/strategies/test_builders.py`

**Interfaces, produced:**
- `live_list(tickers: Sequence[str], sessions: Sequence[MarketSession], today: date, client, params) -> list[str]`: ranked on the last session before the month began, whatever the day
- `daily_frames(tickers: Sequence[str], sessions: Sequence[MarketSession], client) -> dict[str, pd.DataFrame]`: the last 100 sessions through yesterday, with `traded_close` and `traded_volume`
- `OrbState`: `day`, `month`, `month_list`, `trades`, saved with `JsonStateStore` in `state_file()` after every order and fill (never in a backtest)

- [ ] **Step 1: Write the failing tests** (`FakeBroker`, `FakeClock`, fake Alpaca client)
  - Started on the 17th: the list equals the one ranked before the 1st.
  - On `iex`, opening bars missing for 41% of the list: no trade; 39%: it trades. One warning at start says that the picks differ from a backtest's.
  - Opening bars late: read again every 5 seconds for at most 30 seconds.
  - Restart at 11:00 with a saved open trade: no entry, the trade keeps its stop, orders adopted from the broker get their `intent` back, and it is closed at 15:59.
  - First start at 11:00 without state: no entry that day.
  - Safety net: a saved trade from an earlier day (halt or outage) is closed at the open, with an error in the log.
  - A position that no saved trade explains is never touched.
  - `split_today` is 1.0 in live (Alpaca's adjusted bars already include today's split).
  - `build_orb` in paper without the list file returns None and warns to run `uv run batch-universe --all-stocks`.
  - Under a `JanusBroker`, a `JanusRefusedError` on one stock leaves the others trading.
- [ ] **Step 2:** `uv run pytest tests/strategies/orb -q`. Expected: the new tests FAIL.
- [ ] **Step 3: Implement.** The month's list, the daily bars and the past opening bars are read in `before_market_opens`, or at the first iteration after a late start. Entries are sent only before `entry_deadline`. Every later iteration calls `desk.reconcile()`. The opening bars come from a `DayCache` in `cache/intraday/live/<feed>/`, read with `save=False` for today, whose bars may still be incomplete. The feed comes from `alpaca_data_feed()`.
- [ ] **Step 4:** Same command. Expected: PASS. Then the gate.
- [ ] **Step 5: Commit** `feat(orb): run on paper and live`.

---

### Task 14: Proof of no change, documentation, version

**Files:**
- Modify: `README.md`, `env/.env.example`, `CLAUDE.md` (root, `src/.../backtesting/`, `core/`, `brokers/`, `dashboard/`, `packages/strategies/.../`), the versions

- [ ] **Step 1: Compare with Task 0.** Run the two baseline commands again, then for each strategy:

```bash
uv run python - <<'E'
import pandas as pd, sys
for s in ("cross_momentum", "fallout_defensive_swing"):
    old, new = f"<scratchpad>/baseline/{s}", "<newest run folder of s>"
    for f in ("trades.parquet", "equity.parquet"):
        a, b = pd.read_parquet(f"{old}/{f}"), pd.read_parquet(f"{new}/{f}")
        a, b = (x.drop(columns=[c for c in x if "identifier" in c]) for x in (a, b))
        pd.testing.assert_frame_equal(a, b); print(s, f, "identical", len(a))
E
```

Expected: `identical` four times. Any difference is a bug of this branch: stop and fix it.

- [ ] **Step 2: Documentation.** README: a section for `orb` (rules, how to run it, results are the user's to judge), `BROKER_ALLOW_SHORT` and `ALPACA_DATA_FEED`, the Janus `allow_short` option with the "one strategy per stock" rule and its cost, and the need for a separate account or Janus; correct the lines that say Janus has no short selling (near 111 and 161). `env/.env.example`: both settings. `CLAUDE.md` files: decisions only, and every "long-only" statement that is no longer true.
- [ ] **Step 3: Version.** `uv run bump-my-version bump --new-version 0.4.2 --no-commit --no-tag patch`, then `uv lock`. Expected: 0.4.2 in `pyproject.toml` (twice), `packages/strategies/pyproject.toml` and both workspace packages in `uv.lock`; `uv run pytest tests/test_package_versions.py -q` passes.
- [ ] **Step 4: Final review pass** (the user's rule for a large change): stage the branch's changes, run `/simplify`, run the gate and `uv run pytest --cov` (total >= 80%), then `/ponytail:ponytail-review`. Fix every "Must fix", run the gate again, list the "Should fix" to the user.
- [ ] **Step 5: Commit** `feat: release 0.4.2 with short selling and the orb strategy`.
- [ ] **Step 6: Hand over.** Tell the user: the gate's figures, the one-month and three-month runs (duration, peak memory, number of trades; no claim about profit from one month), the command for their backtest, and that they must create `env/.env.orb.backtesting` in the main checkout (the same keys as `env/.env.vwap_pullback_continuation.backtesting`). Copy the spec and this plan to the main checkout's `docs/superpowers/` before the worktree is removed. Wait for the go-ahead to push.

## After the backtest (the user decides, not in this plan)

If the result is good: subscribe to Alpaca's full price feed, run the smoke script on a paper account with at least $2,000 (it settles the 1x margin question), then start ORB on paper.
