# fallout_defensive_swing_leveraged Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** A new no-LLM strategy that rides the SPY and QQQ trends with x1/x2/x3 ETFs on Alpaca, with a fixed 1 x ATR stop
under each entry, a limit buy-back 1% under a stop sale, and SHV while a trend is down; plus the two core changes it
needs (fractional limit/stop orders on Alpaca, DAY-order expiry in the backtester).

**Architecture:** Two pure modules (`signals.py`: tier and ATR from daily bars; `rule.py`: one sleeve's state and
its transitions) under a thin strategy class that ticks every minute, converges each sleeve from the fund it holds to
the fund it wants with marketable limit orders, and keeps one resting DAY stop or buy-back per sleeve. State is a
`JsonStateStore`. Core changes are isolated in `brokers/alpaca/orders.py` and `backtesting/broker.py`.

**Note:** Task 2 (SIP daily bars) was added after the user's choice on 2026-12-05; it applies to every strategy.

**Tech Stack:** Python 3.14, uv, pandas, `pandas-ta-classic` (`import pandas_ta_classic as ta`: `ta.ema`, `ta.adx`,
`ta.macd`, `ta.atr`), pytest with hand-written fakes (`tests/fakes.py`, `tests/backtesting/fakes.py`).

**Spec:** `docs/superpowers/specs/2026-12-05-fallout-defensive-swing-leveraged-design.md`

## Global Constraints

- Money and prices are `Decimal`; floats only inside indicator maths on `Bars.df` (convert results with `Decimal(str(x))`).
- No `time.sleep` / `datetime.now` in strategy code: `self.clock.now()`, `self.sleep()`.
- Every new public module, class, function, method has a Google-style docstring (units and invariants where not obvious).
- Quality gate on touched code before each commit: `uv run ruff check`, `uv run ruff format --check`, `uv run pyright`
  (0 errors), `uv run pytest` (all pass), `uv run pytest --cov` (>= 80%), `uv run interrogate -v` (>= 80%). No
  `# noqa`, `# type: ignore`, `# pragma: no cover`.
- `docs/` is in the local `.git/info/exclude`: add docs with `git add -f`.
- Work on branch `docs/fallout-swing-leveraged-design` (already holds the spec), or a `feat/` branch made from it; never `main`. No push, PR or merge without the user.
- Defaults (copied from the spec): sleeves `spy` = SPY / SSO / UPRO on signal SPY, `qqq` = QQQ / QLD / TQQQ on signal QQQ;
  `park_symbol` SHV; `weight` 0.49; `ema_length` 100; `adx_length` 14; `adx_x2` 20; `adx_x3` 30; `macd` (12, 26, 9);
  `atr_length` 14; `stop_atr` 1.0; `buyback_dip` 0.01; `limit_offset` 0.002; `budget` 10000; benchmark SPY;
  backtest window 2025-01-02 .. 2026-12-04 (market time).
- Tick: `sleeptime = "1M"`, `iteration_start_time = time(9, 31)`.

## Review Focus

1. **Restart during a session with a resting stop or buy-back at the broker** -> the saved order id is found among
   the active orders and no second stop/buy-back is placed (Task 8 test `test_restart_keeps_the_resting_stop`).
2. **The fund opens under yesterday's stop** -> sold at once with a marketable limit, sleeve STOPPED at the fill
   price, buy-back from that price next session (Task 8 test `test_gap_under_the_stop_sells_at_once`).
3. **No quote / no daily bars for a symbol** -> that sleeve does nothing this tick, one warning, the other sleeve
   still trades (Task 7 test `test_missing_bars_skips_only_that_sleeve`).
4. **A switch buy only partly fills and is canceled at the wait limit** -> the sleeve records the filled quantity and
   its stop covers exactly that quantity (Task 8 test `test_partial_entry_gets_a_stop_on_the_filled_quantity`).
5. **Both sleeves parked in SHV** -> one SHV position split by the saved quantities; a later switch sells only the
   sleeve's own share (Task 8 test `test_parked_sleeves_share_one_shv_position`).

---

### Task 1: Alpaca accepts fractional LIMIT / STOP / STOP_LIMIT orders (DAY only)

**Files:**
- Modify: `src/trading_agent_framework/brokers/alpaca/orders.py:275-280` (`validate_order`, rule 2)
- Modify: `tests/brokers/alpaca/test_orders_validate.py:36-45`
- Modify: `src/trading_agent_framework/brokers/CLAUDE.md` (one bullet: fractional orders on Alpaca)
- Create: `scripts/tests/smoke_alpaca_fractional_limit_stop.py`

**Interfaces:**
- Produces: `validate_order(order)` accepts a fractional quantity for `OrderType.MARKET`, `LIMIT`, `STOP`, `STOP_LIMIT`
  with `TimeInForce.DAY`; still raises `OrderValidationError` (message contains "quantity") for `TRAIL`, and for any
  type with a non-DAY TIF. Notional stays MARKET-only.

- [ ] **Step 1: Replace the rule-2 test with these (keep `make_order` as used today)**

```python
@pytest.mark.parametrize("order_type", [OrderType.LIMIT, OrderType.STOP, OrderType.STOP_LIMIT])
def test_validate_order_accepts_fractional_limit_and_stop_orders_with_day_tif(order_type: OrderType) -> None:
    validate_order(make_order(quantity=Decimal("1.5"), order_type=order_type, time_in_force=TimeInForce.DAY))


@pytest.mark.parametrize("order_type", [OrderType.LIMIT, OrderType.STOP, OrderType.STOP_LIMIT])
def test_validate_order_rejects_fractional_limit_and_stop_orders_with_gtc(order_type: OrderType) -> None:
    with pytest.raises(OrderValidationError, match="quantity"):
        validate_order(make_order(quantity=Decimal("1.5"), order_type=order_type, time_in_force=TimeInForce.GTC))


def test_validate_order_rejects_fractional_trailing_stop() -> None:
    with pytest.raises(OrderValidationError, match="quantity"):
        validate_order(make_order(quantity=Decimal("1.5"), order_type=OrderType.TRAIL, time_in_force=TimeInForce.DAY))
```

`make_order` may need `stop_price` / `limit_price` / `trail_percent` for those types to be valid `Order`s; pass them.

- [ ] **Step 2: Run** `uv run pytest tests/brokers/alpaca/test_orders_validate.py -v` -- Expected: the accept tests FAIL.
- [ ] **Step 3: Change rule 2** to a set `_FRACTIONAL_ORDER_TYPES = {MARKET, LIMIT, STOP, STOP_LIMIT}`; message
  `fractional quantity is only supported for MARKET, LIMIT, STOP and STOP_LIMIT orders (order_type=...)`. Update the
  docstring's rule list.
- [ ] **Step 4: Run** the same file, then `uv run pytest tests/brokers/` -- Expected: PASS.
- [ ] **Step 5: Write the smoke script** (manual, paper credentials, like `scripts/tests/smoke_alpaca_orders.py`):
  buys 0.5 SPY at market and waits for the fill; sends a fractional DAY buy limit 0.5 SPY at 50% of the last price and
  a fractional DAY sell stop 0.5 SPY at 50% of the last price; prints each order's status read back from Alpaca
  (expected `new`/`accepted`), cancels both, sells the 0.5 SPY. Exits non-zero if either order is refused. It must
  refuse to run outside market hours (opening market orders are refused then) and refuse a live (non-paper) account.
- [ ] **Step 6: Docs**: in `brokers/CLAUDE.md` add a bullet: Alpaca fractional orders may be MARKET, LIMIT, STOP or
  STOP_LIMIT, DAY only (never TRAIL); the smoke script name.
- [ ] **Step 7: Gate and commit**

```bash
git add src/trading_agent_framework/brokers/alpaca/orders.py tests/brokers/alpaca/test_orders_validate.py \
  src/trading_agent_framework/brokers/CLAUDE.md scripts/tests/smoke_alpaca_fractional_limit_stop.py
git commit -m "feat(alpaca): accept fractional limit and stop orders (DAY only)"
```

The user runs the smoke script during market hours before Task 10; a refused stop switches Task 8 to its fallback
(see Task 8, "Fallback").

---

### Task 2: Alpaca daily bars on the SIP feed (all strategies)

**Files:**
- Modify: `src/trading_agent_framework/brokers/alpaca/market_data.py` (a pure `bars_feed(timestep: str, end: datetime) -> tuple[str, datetime]`)
- Modify: `src/trading_agent_framework/brokers/alpaca/data.py:83-105` (`get_bars` uses it)
- Modify: `tests/brokers/alpaca/test_market_data_requests.py`, `tests/brokers/alpaca/test_alpaca_data.py`
- Modify: `packages/strategies/src/trading_agent_strategies/earnings_drift/parameters.py:59` (`live_bar_delay_seconds` 300.0 -> 1200.0, docstring says why)
- Modify: `src/trading_agent_framework/brokers/CLAUDE.md` ("Market data" bullet), `packages/strategies/src/trading_agent_strategies/earnings_drift/CLAUDE.md` (the 300 s mention)

**Interfaces:**
- Produces: `bars_feed("day", end) == ("sip", end - timedelta(minutes=15))`; `bars_feed("minute", end) == ("iex", end)`.
  `AlpacaMarketData.get_bars` builds every request with that feed and end; its sessions window still uses the
  caller's `end`. Constant `SIP_DELAY = timedelta(minutes=15)` in `market_data.py`.

- [ ] **Step 1: Failing tests**

```python
def test_day_bars_use_sip_fifteen_minutes_back() -> None:
    assert bars_feed("day", _END) == ("sip", _END - timedelta(minutes=15))


def test_minute_bars_stay_on_iex_in_real_time() -> None:
    assert bars_feed("minute", _END) == ("iex", _END)
```

and in `test_alpaca_data.py`, with its fake data client recording requests:

```python
def test_get_bars_requests_daily_bars_from_sip():
    data.get_bars([Asset("SPY")], 30, "day", end=END)
    assert fake_client.bar_requests[-1].feed == DataFeed.SIP
    assert fake_client.bar_requests[-1].end == END - timedelta(minutes=15)


def test_get_bars_requests_minute_bars_from_iex():
    data.get_bars([Asset("SPY")], 30, "minute", end=END)
    assert fake_client.bar_requests[-1].feed == DataFeed.IEX
```

- [ ] **Step 2: Run** `uv run pytest tests/brokers/alpaca/ -v` -- Expected: the new tests FAIL.
- [ ] **Step 3: Implement** `bars_feed` and use it in `get_bars`; change earnings_drift's default.
- [ ] **Step 4: Run** `uv run pytest tests/brokers/ tests/strategies/earnings_drift/ tests/strategies/vwap_pullback/` -- Expected: PASS (a test pinning 300 s is updated to 1200 s: it pins a default, not a behaviour).
- [ ] **Step 5: Docs** (the two `CLAUDE.md` bullets), gate, commit:

```bash
git add src/trading_agent_framework/brokers/alpaca/market_data.py src/trading_agent_framework/brokers/alpaca/data.py \
  tests/brokers/alpaca/ packages/strategies/src/trading_agent_strategies/earnings_drift/ src/trading_agent_framework/brokers/CLAUDE.md
git commit -m "feat(alpaca): daily bars from the SIP feed in paper and live"
```

The user runs `uv run python scripts/tests/smoke_alpaca_data.py` once during market hours afterwards (read-only):
it must still print daily bars (SIP) and minute bars (IEX).

---

### Task 3: The backtester expires DAY orders at the close

**Files:**
- Modify: `src/trading_agent_framework/backtesting/broker.py` (`_PendingOrder`, `_submit_order`, `_process_pending`)
- Create: `tests/backtesting/test_broker_day_expiry.py`
- Modify: `src/trading_agent_framework/backtesting/CLAUDE.md` (one gotcha bullet)
- Modify: root `CLAUDE.md` only if a line there contradicts it (none expected)

**Interfaces:**
- Produces: a DAY order still pending when its session closes is canceled through the tracker
  (`OrderEvent.CANCELED`, status CANCELED, `on_canceled_order` fires) -- only if at least one bar closing inside that
  session was evaluated for it after submission. GTC (and other TIFs) unchanged. Broker-independent (`BROKER` plays
  no part).

- [ ] **Step 1: Write the failing tests** in `tests/backtesting/test_broker_day_expiry.py`, with
  `FakeBacktestDataSource`, `set_sessions([...])`, minute frames from `make_close_indexed_frame(..., freq="1min")` and
  daily frames with the default freq. Names and assertions:

```python
def test_unfilled_day_limit_is_canceled_at_the_close_on_minute_bars() -> None:
    # buy limit far under the market, submitted 10:00; advance the clock past 16:00 (bars 10:01..16:00)
    assert order.status is OrderStatus.CANCELED
    assert order in broker.tracker.canceled.snapshot()


def test_day_limit_filled_during_the_session_is_not_canceled() -> None:
    assert order.status is OrderStatus.FILLED


def test_gtc_limit_survives_the_close() -> None:
    assert order.status is OrderStatus.NEW  # still pending the next morning


def test_day_order_on_daily_bars_keeps_filling_at_the_next_open() -> None:
    # daily frame, market buy submitted 09:30 on day 1; advance to day 2's close
    assert order.status is OrderStatus.FILLED
    assert order.avg_fill_price == Decimal(str(day2_open))


def test_day_order_sent_after_the_close_expires_at_the_next_close() -> None:
    # submitted 16:05 on day 1 (minute bars), limit never touched; at 16:00 day 1 + 1 minute: still NEW;
    # after day 2's 16:00: CANCELED
    assert statuses == [OrderStatus.NEW, OrderStatus.CANCELED]


def test_expiry_is_recorded_when_the_clock_passes_the_close_without_a_new_bar() -> None:
    # advance exactly to 16:00 then to 20:00 (no bars after 16:00): CANCELED by 20:00
    assert order.status is OrderStatus.CANCELED
```

- [ ] **Step 2: Run** `uv run pytest tests/backtesting/test_broker_day_expiry.py -v` -- Expected: the cancel tests FAIL.
- [ ] **Step 3: Implement.** `_PendingOrder` gains `expires_at: datetime | None = None` (the close of the order's
  session, DAY only) and `bar_in_session: bool = False`. In `_submit_order`, for `TimeInForce.DAY`, set `expires_at`
  from `self._data_source.sessions(now, now + 7 days)`: the first session with `now < close` (a session in progress,
  or the next one when submitted at/after a close or before an open). In `_process_pending`, per bar: if
  `expires_at` and `bar_time > expires_at` and `bar_in_session` -> cancel (same path as `cancel_order`: pop + tracker
  CANCELED) and stop walking; if `expires_at` and `bar_time > expires_at` and not `bar_in_session` (daily bars: the
  session's bar was the skipped forming bar) -> set `expires_at = None` (keeps today's next-open behaviour); after a
  non-skipped evaluation with `bar_time <= expires_at` set `bar_in_session = True`. After the bar walk, if
  `expires_at` and `cutoff >= expires_at` and `bar_in_session` -> cancel. Log one debug line per expiry.
- [ ] **Step 4: Run** the new file, then `uv run pytest tests/backtesting/ tests/strategies/vwap_pullback/` -- Expected:
  PASS. If a vwap_pullback test fails because a DAY stop or limit used to survive a close, do not change the test to
  pass: report it to the user with the test name (its backtests change by design).
- [ ] **Step 4b: Regression check on a real daily strategy** (controller runs it, not the implementer): rerun
  `uv run agent --window <the baseline's window> cross_momentum backtesting` and compare with the baseline run
  `logs/cross_momentum/backtesting/*11-21_203459*` (+19.5%): same window (check `settings.json`), compared at the
  common last session from `equity.parquet`, same fills in `trades.parquet`. A difference blocks the task until it
  is explained; one caused by something else (Yahoo data refresh, a later cross_momentum change) is shown by running
  the same command on the parent commit.
- [ ] **Step 5: Docs**: `backtesting/CLAUDE.md` bullet "Backtests expire DAY orders at the close, as Alpaca and
  Tastytrade do", with the daily-bar exception, the after-hours rule, and "runs before 2026-12-05 kept unfilled DAY
  limits and stops alive overnight (vwap_pullback minute backtests are not comparable across that date)".
- [ ] **Step 6: Gate and commit**

```bash
git add src/trading_agent_framework/backtesting/broker.py tests/backtesting/test_broker_day_expiry.py \
  src/trading_agent_framework/backtesting/CLAUDE.md
git commit -m "feat(backtesting): expire DAY orders at the session close like live brokers"
```

---

### Task 4: `signals.py` -- tier and ATR from daily bars

**Files:**
- Create: `packages/strategies/src/trading_agent_strategies/fallout_defensive_swing_leveraged/__init__.py` (empty
  docstring module for now; Task 9 exports the class)
- Create: `packages/strategies/src/trading_agent_strategies/fallout_defensive_swing_leveraged/signals.py`
- Create: `tests/strategies/fallout_defensive_swing_leveraged/__init__.py`, `.../test_signals.py`

**Interfaces:**
- Produces:
  - `@dataclass(frozen=True) class SignalParams: ema_length: int = 100; adx_length: int = 14; adx_x2: float = 20; adx_x3: float = 30; macd_fast: int = 12; macd_slow: int = 26; macd_signal: int = 9`
  - `@dataclass(frozen=True) class Reading: tier: int; close: Decimal; ema: Decimal; adx: Decimal; macd_up: bool` (for the log line)
  - `def read_tier(frame: pd.DataFrame, params: SignalParams) -> Reading | None` -- `frame` has `high`, `low`,
    `close`, completed sessions only, oldest first; `None` when too short for the EMA (`len < ema_length`) or any
    indicator is NaN on the last row.
  - `def atr(frame: pd.DataFrame, length: int) -> Decimal | None` -- Wilder ATR (`ta.atr(..., mamode="rma")`) of the
    last row; `None` when too short or NaN.
- Tier table (first match): `up and adx > adx_x3` -> 3; `up and adx > adx_x2` -> 2; `up` -> 1; `macd_up` -> 1; else 0;
  `up` = close > EMA(ema_length); `macd_up` = MACD line > signal line.

- [ ] **Step 1: Write the failing tests.** Build frames with a helper `_frame(closes, spread=0.5)` (high = close +
  spread, low = close - spread). Tests:

```python
def test_strong_uptrend_is_tier_3():  # 300 closes rising 1.0/day: ADX high, above EMA
    assert read_tier(_frame(rising), SignalParams()).tier == 3


def test_x3_threshold_is_a_parameter():  # same frame, adx_x3=1000 -> 2
    assert read_tier(_frame(rising), SignalParams(adx_x3=1000)).tier == 2


def test_weak_uptrend_is_tier_1():  # above EMA, adx_x2=1000 and adx_x3=1000
    assert read_tier(_frame(rising), SignalParams(adx_x2=1000, adx_x3=1000)).tier == 1


def test_downtrend_is_tier_0():  # 300 closes falling, last close below EMA, MACD under signal
    assert read_tier(_frame(falling), SignalParams()).tier == 0


def test_below_ema_with_macd_turning_up_is_tier_1():  # long fall then a sharp 10-day rebound still under the EMA
    reading = read_tier(_frame(fall_then_bounce), SignalParams())
    assert reading.close < reading.ema and reading.macd_up and reading.tier == 1


def test_too_short_history_reads_nothing():
    assert read_tier(_frame(rising[:50]), SignalParams()) is None


def test_atr_of_a_constant_range_is_that_range():  # high-low = 1.0 every day, no gaps
    assert atr(_frame([100.0] * 60, spread=0.5), 14) == Decimal("1.0")
```

- [ ] **Step 2: Run** `uv run pytest tests/strategies/fallout_defensive_swing_leveraged/test_signals.py -v` -- Expected: FAIL (module missing).
- [ ] **Step 3: Implement** `signals.py` with `pandas_ta_classic` (`ta.ema`, `ta.adx(high, low, close, length)`
  column `ADX_<length>`, `ta.macd(close, fast, slow, signal)` columns `MACD_...` and `MACDs_...`, `ta.atr`).
- [ ] **Step 4: Run** the test file -- Expected: PASS.
- [ ] **Step 5: Gate and commit** (`git commit -m "feat(fallout_leveraged): tier and ATR signals"`).

---

### Task 5: `rule.py` -- one sleeve's state and transitions (pure)

**Files:**
- Create: `packages/strategies/src/trading_agent_strategies/fallout_defensive_swing_leveraged/rule.py`
- Create: `tests/strategies/fallout_defensive_swing_leveraged/test_rule.py`

**Interfaces:**
- Produces:
  - `class Mode(StrEnum): FRESH, INVESTED, PARKED, STOPPED`
  - `@dataclass(frozen=True) class Sleeve:` `mode: Mode = Mode.FRESH`; `held: str | None = None` (fund the sleeve
    owns); `quantity: Decimal = 0`; `want: str | None = None` (fund it should hold; `None` = cash, STOPPED only);
    `tier: int | None = None` (tier when `want` was set); `entry_price: Decimal | None`; `stop_price: Decimal | None`;
    `sale_price: Decimal | None` (stop sale, STOPPED only); `stop_session: date | None` (session of the stop sale); `stop_order_id: str | None`; `buyback_order_id: str | None`;
    `planned_session: date | None`; `stop_refused_session: date | None`.
  - `@dataclass(frozen=True) class SleeveParams: funds: Mapping[int, str]; park: str; stop_atr: Decimal; buyback_dip: Decimal`
  - `def plan_session(sleeve: Sleeve, tier: int, session: date, params: SleeveParams) -> Sleeve` -- sets `want`,
    `tier`, `planned_session`: STOPPED with the same tier (>= 1) keeps `want=None` (waiting for the buy-back);
    STOPPED with a new tier, or any other mode: `want = funds[tier]` (tier >= 1) else `park`; a new tier also clears
    `sale_price` and the mode becomes what the held fund will make it once converged (it stays STOPPED until the
    entry fill: see `on_entry_fill`).
  - `def buyback_limit(sleeve: Sleeve, params: SleeveParams) -> Decimal | None` -- `sale_price * (1 - buyback_dip)`
    when STOPPED with `want is None`, else `None`.
  - `def on_entry_fill(sleeve: Sleeve, fund: str, quantity: Decimal, price: Decimal, atr: Decimal | None, params: SleeveParams) -> Sleeve`
    -- `held=fund`, `quantity` added to what is held of that fund, `entry_price=price`; park fund -> PARKED, no stop;
    otherwise INVESTED, `stop_price = price - stop_atr * atr` (`atr` required: `ValueError` when `None` for a non-park
    fund), `want=fund`, `sale_price=None`.
  - `def on_exit_fill(sleeve: Sleeve, quantity: Decimal) -> Sleeve` -- a switch sale: `quantity` subtracted; at 0,
    `held=None`, `entry_price=None`, `stop_price=None`, `stop_order_id=None`.
  - `def on_stop_fill(sleeve: Sleeve, quantity: Decimal, price: Decimal, session: date) -> Sleeve` -- quantity subtracted; at 0:
    STOPPED, `held=None`, `want=None`, `sale_price=price`, `stop_session=session`, `tier` kept, stop fields cleared. A partial stop fill keeps INVESTED
    with the rest (the DAY stop works on).
  - `def stop_crossed(sleeve: Sleeve, price: Decimal) -> bool` -- INVESTED and `price <= stop_price`.

- [ ] **Step 1: Write the failing tests** (one per transition; values from the spec):

```python
P = SleeveParams(funds={1: "SPY", 2: "SSO", 3: "UPRO"}, park="SHV", stop_atr=D("1.0"), buyback_dip=D("0.01"))


def test_fresh_sleeve_wants_the_tier_fund():
    assert plan_session(Sleeve(), 3, DAY, P).want == "UPRO"


def test_tier_0_wants_the_park_fund():
    assert plan_session(Sleeve(), 0, DAY, P).want == "SHV"


def test_entry_fill_sets_a_stop_one_atr_under_the_fill():
    s = on_entry_fill(Sleeve(want="SSO", tier=2), "SSO", D("10"), D("100"), D("2.5"), P)
    assert (s.mode, s.held, s.quantity, s.stop_price) == (Mode.INVESTED, "SSO", D("10"), D("97.5"))


def test_park_fill_has_no_stop():
    s = on_entry_fill(Sleeve(want="SHV", tier=0), "SHV", D("5"), D("110"), None, P)
    assert (s.mode, s.stop_price) == (Mode.PARKED, None)


def test_stop_fill_moves_to_stopped_with_a_buyback_one_percent_lower():
    s = on_stop_fill(invested_sso_10_at_100, D("10"), D("97"), DAY)
    assert (s.mode, s.held, s.want, s.sale_price) == (Mode.STOPPED, None, None, D("97"))
    assert buyback_limit(s, P) == D("96.03")


def test_partial_stop_fill_stays_invested_with_the_rest():
    s = on_stop_fill(invested_sso_10_at_100, D("4"), D("97"), DAY)
    assert (s.mode, s.quantity) == (Mode.INVESTED, D("6"))


def test_stopped_same_tier_keeps_waiting_for_the_buyback():
    s = plan_session(stopped_tier_2, 2, NEXT_DAY, P)
    assert (s.want, buyback_limit(s, P)) == (None, D("96.03"))


def test_stopped_new_tier_follows_the_trend_and_drops_the_buyback():
    s = plan_session(stopped_tier_2, 1, NEXT_DAY, P)
    assert (s.want, buyback_limit(s, P)) == ("SPY", None)


def test_stopped_tier_0_parks():
    assert plan_session(stopped_tier_2, 0, NEXT_DAY, P).want == "SHV"


def test_buyback_fill_reinvests_in_the_same_fund_with_a_new_stop():
    s = on_entry_fill(stopped_tier_2, "SSO", D("10"), D("96.03"), D("2"), P)
    assert (s.mode, s.stop_price, s.sale_price) == (Mode.INVESTED, D("94.03"), None)


def test_stop_crossed_only_at_or_under_the_stop():
    assert stop_crossed(invested_sso_10_at_100, D("97.5")) and not stop_crossed(invested_sso_10_at_100, D("97.51"))


def test_switch_sale_to_zero_clears_the_holding():
    s = on_exit_fill(invested_sso_10_at_100, D("10"))
    assert (s.held, s.quantity, s.stop_price) == (None, D("0"), None)
```

(`invested_sso_10_at_100` = `on_entry_fill(...)` with ATR 2.5 -> stop 97.5; `stopped_tier_2` = it after
`on_stop_fill(..., D("10"), D("97"), DAY)` with `tier=2`.)

- [ ] **Step 2: Run** `uv run pytest tests/strategies/fallout_defensive_swing_leveraged/test_rule.py -v` -- Expected: FAIL.
- [ ] **Step 3: Implement** with `dataclasses.replace`; quantities stay exact `Decimal`.
- [ ] **Step 4: Run** -- Expected: PASS.
- [ ] **Step 5: Gate and commit** (`git commit -m "feat(fallout_leveraged): sleeve state machine"`).

---

### Task 6: `store.py` -- the two sleeves on disk

**Files:**
- Create: `packages/strategies/src/trading_agent_strategies/fallout_defensive_swing_leveraged/store.py`
- Create: `tests/strategies/fallout_defensive_swing_leveraged/test_store.py`

**Interfaces:**
- Consumes: `Sleeve`, `Mode` (Task 5); `JsonStateStore`, `InvalidState` (`common/json_state.py`).
- Produces: `STATE_VERSION = 1`; `class StateStore(JsonStateStore[dict[str, Sleeve]])` with
  `__init__(self, path: Path, *, log: ColorLogger, fresh: bool = False)`; empty = `{}`; JSON =
  `{"sleeves": {"spy": {...}, "qqq": {...}}}`, Decimals and dates as strings, `None` as null.

- [ ] **Step 1: Failing tests** (pattern of `tests/strategies/fallout_defensive_swing/test_store.py`):
  `test_round_trip_keeps_every_field` (both sleeves, every field set, equal after load);
  `test_missing_file_is_empty`; `test_fresh_wipes_the_file`;
  `test_invalid_mode_is_rejected` (warning logged, empty state);
  `test_invested_without_stop_price_is_rejected`; `test_negative_quantity_is_rejected`.
- [ ] **Step 2: Run** -- Expected: FAIL.
- [ ] **Step 3: Implement** `_decode(raw) -> dict[str, Sleeve]` raising `InvalidState` for an unknown mode, a
  negative or non-finite quantity, INVESTED without `held`/`stop_price`, STOPPED without `sale_price`.
- [ ] **Step 4: Run** -- Expected: PASS.
- [ ] **Step 5: Gate and commit** (`git commit -m "feat(fallout_leveraged): state store"`).

---

### Task 7: The strategy -- session plan and converging each sleeve

**Files:**
- Create: `packages/strategies/src/trading_agent_strategies/fallout_defensive_swing_leveraged/agent_fallout_defensive_swing_leveraged.py`
- Create: `tests/strategies/fallout_defensive_swing_leveraged/test_strategy.py`

**Interfaces:**
- Consumes: `read_tier`, `atr`, `SignalParams` (Task 4); `Sleeve`, `SleeveParams`, `plan_session`, `on_entry_fill`,
  `on_exit_fill` (Task 5); `StateStore` (Task 6); `completed_bars` (`common/sessions.py`).
- Produces: `class FalloutDefensiveSwingLeveragedStrategy(Strategy)`, constructor
  `(broker, *, mode=TradingMode.PAPER, fees=None, **kwargs)`; class
  `parameters` with every default of Global Constraints (sleeves as
  `{"spy": {"signal": "SPY", "funds": {1: "SPY", 2: "SSO", 3: "UPRO"}}, "qqq": {...}}`); helpers later tasks use:
  `_daily_frames(symbols: list[str]) -> dict[str, pd.DataFrame]`, `_marketable_limit(symbol: str, side: OrderSide) -> Decimal | None`,
  `_converge(name: str, sleeve: Sleeve, prices) -> Sleeve`.

Behaviour (spec 5.3-5.4):
- `initialize`: `sleeptime = "1M"`, `iteration_start_time = time(9, 31)`, store with `fresh=self.is_backtesting`.
- Daily bars: `self.get_historical_prices(symbol, 300, "day")` in every mode (Alpaca SIP after Task 2; the backtest
  data source in backtests), cut with `completed_bars(df, today)`; read once per session and kept in memory.
- First tick of a session (any sleeve's `planned_session != today`): `read_tier` on each signal symbol, `plan_session`
  per sleeve, save, log one line per sleeve (`[spy] tier 3 (close .., EMA100 .., ADX .., MACD up) INVESTED UPRO 10.5 -> want UPRO`).
- Every tick, per sleeve, converge `held` -> `want`: sell the sleeve's own `quantity` of `held` (never more) with a
  marketable limit, wait (`ORDER_WAIT_SECONDS = 60`, cancel on timeout like the parent's `_wait_or_cancel`), apply
  `on_exit_fill` with the filled quantity; then buy `want` for `min(weight * portfolio value, spendable_cash())` /
  limit price (quantity `quantize(Decimal("0.000001"), ROUND_DOWN)`), wait, `on_entry_fill` with the filled quantity
  and ATR of `want` from yesterday's bars. A held stop is canceled (and its cancel confirmed) before the switch sale.
  Save after each fill. An unfilled order simply leaves `held != want` for the next tick.
- Marketable limit: buy `ask * (1 + limit_offset)`, sell `bid * (1 - limit_offset)` from `get_quote`, falling back
  to `get_last_price` when the quote is missing or one-sided; rounded to the cent (buy up, sell down); `None` when no
  price at all (the sleeve skips this tick with a warning).

- [ ] **Step 1: Failing tests** with a `FillingBroker` like the parent's (`tests/strategies/fallout_defensive_swing/test_strategy.py`:
  fills on wait, `stuck` symbols, quotes = last price +/- 0.01) whose `get_bars(..., "day")` returns hand-built
  frames (rising for SPY, falling for QQQ):

```python
def test_first_tick_buys_the_tier_fund_and_parks_the_other_sleeve():
    run_tick()
    assert broker.quantity("UPRO") > 0 and broker.quantity("SHV") > 0
    assert [o.order_type for o in broker.submitted] == [OrderType.LIMIT, OrderType.LIMIT]


def test_each_buy_is_49_percent_of_the_book_at_most():
    run_tick()
    assert broker.quantity("UPRO") * price("UPRO") <= D("0.49") * D(10000) + D("0.01")


def test_buy_limit_is_ask_plus_offset_rounded_up():
    run_tick()
    assert first_buy.limit_price == (ask("UPRO") * D("1.002")).quantize(D("0.01"), ROUND_UP)


def test_tier_change_sells_the_old_fund_before_buying_the_new_one():
    # day 2 bars: SPY ADX drops between 20 and 30 -> want SSO
    run_tick(day=2)
    assert [(o.side, o.asset.symbol) for o in day2_orders][:2] == [(OrderSide.SELL, "UPRO"), (OrderSide.BUY, "SSO")]


def test_second_tick_of_a_session_does_not_replan():
    run_tick()
    run_tick(minute=1)
    assert len(broker.submitted) == count_after_first_tick + stops_only


def test_unfilled_buy_is_retried_next_tick():
    broker.stuck = {"UPRO"}
    run_tick()
    broker.stuck = set()
    run_tick(minute=1)
    assert broker.quantity("UPRO") > 0


def test_missing_bars_skips_only_that_sleeve():  # Review Focus 3
    broker.daily.pop("QQQ")
    run_tick()
    assert broker.quantity("UPRO") > 0 and broker.quantity("SHV") == 0
    assert "no daily bars for QQQ" in caplog.text
```

- [ ] **Step 2: Run** `uv run pytest tests/strategies/fallout_defensive_swing_leveraged/test_strategy.py -v` -- Expected: FAIL.
- [ ] **Step 3: Implement** the class, starting from a copy of `fallout_defensive_swing/agent_fallout_defensive_swing.py`
  (keep `_send`, `_wait_or_cancel`, fee helpers, order hooks; drop `rule.decide` and the settlement guard: the
  account is Alpaca margin-type, spec section 8). `_send` takes `limit_price` / `stop_price`.
- [ ] **Step 4: Run** -- Expected: PASS.
- [ ] **Step 5: Gate and commit** (`git commit -m "feat(fallout_leveraged): session plan and sleeve switches"`).

---

### Task 8: The strategy -- stops, buy-backs, reconciliation

**Files:**
- Modify: `.../fallout_defensive_swing_leveraged/agent_fallout_defensive_swing_leveraged.py`
- Modify: `tests/strategies/fallout_defensive_swing_leveraged/test_strategy.py`

**Interfaces:**
- Consumes: Task 5 `on_stop_fill`, `buyback_limit`, `stop_crossed`, `on_entry_fill`; Task 7 helpers.
- Produces: `_protect(name, sleeve, price) -> Sleeve` (stop handling), `_buy_back(name, sleeve) -> Sleeve`,
  `_reconcile(sleeves) -> dict[str, Sleeve]`.

Behaviour (spec 5.2, 5.3, 6 "Reconciliation", 8):
- **Stop**: every tick, an INVESTED sleeve with no live stop (`stop_order_id` not among `tracker.get_active_orders()`)
  and `stop_refused_session != today`: if `stop_crossed(sleeve, last price)` -> sell `quantity` at a marketable limit
  now and treat the fill as a stop fill (`on_stop_fill`); else send a sell STOP, DAY, `quantity`, `stop_price`, save
  its id. A refused stop (submit raises) -> `stop_refused_session = today`, warning naming the PDT rule as a possible
  cause.
- **Stop fill**: an order whose id is `stop_order_id` and status FILLED (or partly) -> `on_stop_fill` with the fill.
- **Buy-back**: a STOPPED sleeve with `want is None`, `buyback_limit` not None, no live `buyback_order_id`, and
  today later than `stop_session` -> DAY buy limit at `buyback_limit` for
  `min(weight * portfolio, spendable_cash())`; on its fill `on_entry_fill(want=held fund of tier)` and the new stop on
  the next tick. When `plan_session` drops the buy-back (new tier), cancel the live buy-back order first.
- **Reconciliation** (dedicated account, spec 8): positions of the sleeve funds vs saved quantities. A sleeve fund
  held with no sleeve owning it -> adopt into the sleeve whose `funds`/`park` contain it (INVESTED with
  `entry_price` = position average cost and a stop from yesterday's ATR; PARKED for SHV, split by the saved
  quantities when both sleeves park, any remainder to the larger). A sleeve INVESTED with nothing held and no stop
  fill seen -> STOPPED at the last price.
- **Fallback** (only if Task 1's smoke test shows Alpaca refuses fractional stops): no STOP orders; each tick sells
  with a marketable limit when `stop_crossed`. Recorded in the package `CLAUDE.md`.

- [ ] **Step 1: Failing tests** (same harness; the fake broker fills a STOP when the set last price is <= its stop,
  a LIMIT buy when last price <= limit):

```python
def test_entry_fill_gets_a_day_stop_one_atr_under_it():
    run_tick()
    run_tick(minute=1)
    stop = order_by_id(state["spy"].stop_order_id)
    assert (stop.order_type, stop.time_in_force, stop.quantity) == (OrderType.STOP, TimeInForce.DAY, broker.quantity("UPRO"))


def test_stop_fill_moves_the_sleeve_to_stopped_and_cash():
    hit_stop("UPRO")
    run_tick(minute=2)
    assert state["spy"].mode is Mode.STOPPED and broker.quantity("UPRO") == 0 and broker.quantity("SHV") == shv_before


def test_buyback_is_placed_next_session_one_percent_under_the_sale():
    hit_stop("UPRO")
    run_tick(minute=2)
    run_tick(day=2)
    assert buyback_order().limit_price == (sale_price * D("0.99")).quantize(D("0.01"))


def test_no_buyback_on_the_stop_session():
    hit_stop("UPRO")
    run_tick(minute=2)
    run_tick(minute=3)
    assert no_buy_orders_after_the_stop()


def test_buyback_fill_reinvests_with_a_new_stop():
    ...
    fill_buyback()
    run_tick(day=2, minute=1)
    assert state["spy"].mode is Mode.INVESTED and state["spy"].stop_order_id is not None


def test_tier_change_cancels_the_buyback():
    ...
    run_tick(day=3)  # SPY bars now tier 1
    assert old_buyback.status is OrderStatus.CANCELED and broker.quantity("SPY") > 0


def test_gap_under_the_stop_sells_at_once():  # Review Focus 2
    set_last_price("UPRO", stop_price - 1)
    expire_stop()
    run_tick(day=2)
    assert state["spy"].mode is Mode.STOPPED and state["spy"].sale_price == filled_price_of_the_sale


def test_restart_keeps_the_resting_stop():  # Review Focus 1
    run_tick()
    run_tick(minute=1)
    restarted = new_strategy_same_broker_same_state()
    restarted_tick(minute=2)
    assert count_active_stops("UPRO") == 1


def test_partial_entry_gets_a_stop_on_the_filled_quantity():  # Review Focus 4
    broker.partial = {"UPRO": D("0.4")}
    run_tick()
    run_tick(minute=1)
    assert order_by_id(state["spy"].stop_order_id).quantity == broker.quantity("UPRO")


def test_parked_sleeves_share_one_shv_position():  # Review Focus 5
    # both signals falling -> both PARKED; day 2: SPY rising -> spy sleeve sells only its own SHV
    assert broker.quantity("SHV") == state["qqq"].quantity


def test_refused_stop_waits_for_the_next_session():
    broker.rejected = {"UPRO-stop"}
    run_tick()
    run_tick(minute=1)
    run_tick(minute=2)
    assert stop_submits("UPRO") == 1 and "pattern day trader" in caplog.text


def test_adopts_an_unowned_fund_position_with_a_stop():
    broker.hold("SSO", "3")
    run_tick()
    assert state["spy"].held == "SSO" and state["spy"].stop_price is not None
```

- [ ] **Step 2: Run** -- Expected: FAIL.
- [ ] **Step 3: Implement.**
- [ ] **Step 4: Run** the package's tests -- Expected: PASS.
- [ ] **Step 5: Gate and commit** (`git commit -m "feat(fallout_leveraged): stops, buy-backs, reconciliation"`).

---

### Task 9: Register the strategy and document it

**Files:**
- Modify: `.../fallout_defensive_swing_leveraged/__init__.py` (export the class)
- Create: `.../fallout_defensive_swing_leveraged/CLAUDE.md`
- Modify: `packages/strategies/src/trading_agent_strategies/builders.py` (`build_fallout_defensive_swing_leveraged`)
- Modify: `packages/strategies/pyproject.toml` (entry point `fallout_defensive_swing_leveraged = "trading_agent_strategies.builders:build_fallout_defensive_swing_leveraged"`)
- Modify: `packages/strategies/src/trading_agent_strategies/CLAUDE.md` (list it), root `CLAUDE.md` (strategy count/list line)
- Modify: `tests/strategies/fallout_defensive_swing_leveraged/test_strategy.py`

**Interfaces:**
- Produces: `build_fallout_defensive_swing_leveraged(broker, mode, parameters) -> Strategy | None` and
  `run_backtesting(**overrides)` defaults: `data_source=partial(YearChunkedData, inner=AlpacaBacktestData)`,
  `timestep="minute"`, `agent_telemetry=False`, `preload_assets` = the 6 funds + SHV, `warmup_trading_days=300`.

- [ ] **Step 1: Failing test** `test_factory_builds_the_strategy` (as the parent's: `build_strategy("fallout_defensive_swing_leveraged", broker, TradingMode.PAPER)` is a `FalloutDefensiveSwingLeveragedStrategy`).
- [ ] **Step 2: Run** -- Expected: FAIL (no entry point).
- [ ] **Step 3: Implement**, then `uv sync --all-packages --extra dashboard` (entry points are written at install).
- [ ] **Step 4: Run** the test and `uv run agent --help` listing -- Expected: PASS, name listed.
- [ ] **Step 5: Package `CLAUDE.md`**: the rule in 10 lines (tiers, states, orders, timing); the dedicated-account
  assumption; the PDT limit; daily bars are Alpaca SIP in every mode (Task 2); the fallback status from Task 1's smoke test; "do not
  tune the defaults to the 2025-2026 window" with the spike numbers (spec section 3).
- [ ] **Step 6: Gate and commit** (`git add -f` for any doc under `docs/`; `git commit -m "feat(fallout_leveraged): register the strategy"`).

---

### Task 10: Acceptance backtest

**Files:**
- Modify: `.../fallout_defensive_swing_leveraged/CLAUDE.md` (result line)

- [ ] **Step 1: Run** `uv run agent fallout_defensive_swing_leveraged backtesting` (needs `ALPACA_DATA_*`; long run:
  start it in the background).
- [ ] **Step 2: Read** `metrics.json` and `trades.parquet` of the run: total return, max drawdown, number of stop
  fills, number of switches (sell+buy pairs of different funds).
- [ ] **Step 3: Compare** with spike 6 V1: +64.8% / -14.4%, 38 stops, 87 switches. Accepted when within 15 points of
  return, 5 points of drawdown, 30% on the counts. Outside: find the cause in the log; fix a bug (back to the task
  that owns it, with a regression test), or write the modelling difference in the package `CLAUDE.md`. Never change
  a default to close the gap.
- [ ] **Step 4: Record** the run directory, the four numbers and the verdict in the package `CLAUDE.md`; commit
  (`git commit -m "docs(fallout_leveraged): acceptance backtest"`).
