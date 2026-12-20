# fallout_defensive_swing_leveraged momentum leads Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Add two switchable rule changes (`di_filter`, `recovery_reentry`) to fallout_defensive_swing_leveraged, then
run one minute backtest per lead (plus `stop_atr` 1.5) against the baseline and keep only what passes.

**Architecture:** Both changes live in the pure modules (`signals.py`, `rule.py`) behind parameters whose defaults keep
today's rule; the agent only passes the parameters and the fund's last daily close. Variants run through a throwaway
script that builds the strategy like `agent` does, with one parameter overridden.

**Tech Stack:** Python 3.14, uv, pandas-ta-classic (`ta.adx` gives `ADX_14`, `DMP_14`, `DMN_14`), pytest with the
fakes in `tests/strategies/fallout_defensive_swing_leveraged/test_strategy.py`.

**Spec:** `docs/superpowers/specs/2026-12-05-fdsl-momentum-leads-design.md`

## Global Constraints

- Branch `fix/session-equity-premarket`; commit with `git add -f` for files under `docs/` (local exclude hides it).
- Every new parameter's default keeps today's behaviour: `di_filter` False, `recovery_reentry` False, `stop_atr`
  stays `Decimal("1.0")`.
- Money and prices are `Decimal` in `rule.py`; floats only inside `signals.py` indicator maths (existing pattern).
- Baseline run: `logs/fallout_defensive_swing_leveraged/backtesting/2026-12-05_225513_backtesting` (+50.4%, worst
  drop -15.3%). Pass bar: total return > +50.4% and worst drop >= -17.3%.
- One setting per lead; no grid; never change a failing lead's default.
- Quality gate before each commit: `uv run ruff check`, `uv run ruff format --check`, `uv run pyright`,
  `uv run pytest` (all pass), coverage >= 80%, `uv run interrogate -v` >= 80%. No `# noqa` / `# type: ignore`.
- Each new parameter gets a one-line comment in the class `parameters` dict, like its neighbours.

## Review Focus

- Fund daily bars missing for a STOPPED sleeve with `recovery_reentry` on: no re-entry, today's buy-back (Task 2 test).
- Fund close exactly equal to the sale price: not a recovery (strict `>`), keeps waiting (Task 2 test).
- Tier changed while STOPPED with `recovery_reentry` on: today's rule (FRESH on the new tier), close ignored (Task 2 test).
- `di_filter` on with an index below its EMA: tiers 1 and 0 unchanged (Task 1 test).
- A recovery re-entry while yesterday's buy-back order id is still saved: it is canceled before the buy (Task 2
  strategy test; the existing `_plan` branch does it, the test pins it).

---

### Task 1: `di_filter` -- tiers 2 and 3 need +DI > -DI

**Files:**
- Modify: `packages/strategies/src/trading_agent_strategies/fallout_defensive_swing_leveraged/signals.py`
  (`SignalParams`, `Reading`, `read_tier`)
- Modify: `packages/strategies/src/trading_agent_strategies/fallout_defensive_swing_leveraged/agent_fallout_defensive_swing_leveraged.py`
  (class `parameters`, `_plan`: `SignalParams(...)` and the tier log line)
- Modify: `packages/strategies/src/trading_agent_strategies/fallout_defensive_swing_leveraged/CLAUDE.md` (rule item 2)
- Test: `tests/strategies/fallout_defensive_swing_leveraged/test_signals.py`, `.../test_strategy.py`

**Interfaces:**
- Produces: `SignalParams.di_filter: bool = False`; `Reading.plus_di: Decimal`, `Reading.minus_di: Decimal` (new
  fields after `adx`); class parameter `"di_filter": False`.

- [ ] **Step 1: Write the failing tests** in `test_signals.py`

```python
# Steep rise, then a sharp drop that stays above the EMA100: up, ADX still high, but -DI > +DI.
RISE_THEN_DROP = [100.0 + 2.0 * i for i in range(290)] + [678.0 - 8.0 * i for i in range(1, 11)]


def test_rise_then_drop_is_up_with_a_falling_direction():
    reading = read_tier(_frame(RISE_THEN_DROP), SignalParams())
    assert reading is not None
    assert reading.close > reading.ema and reading.minus_di > reading.plus_di
    assert reading.tier >= 2


def test_di_filter_drops_a_falling_strong_trend_to_tier_1():
    assert _tier(RISE_THEN_DROP, SignalParams(di_filter=True)) == 1


def test_di_filter_keeps_a_rising_strong_trend_at_tier_3():
    assert _tier(RISING, SignalParams(di_filter=True)) == 3


def test_di_filter_leaves_a_downtrend_at_tier_0():
    assert _tier(FALLING, SignalParams(di_filter=True)) == 0
```

If the first test shows the fixture is not `up` or `-DI <= +DI`, adjust only the drop length/size of
`RISE_THEN_DROP` until it is; never the assertions.

- [ ] **Step 2: Run** `uv run pytest tests/strategies/fallout_defensive_swing_leveraged/test_signals.py -q`
  Expected: FAIL (`unexpected keyword argument 'di_filter'` / no attribute `minus_di`).

- [ ] **Step 3: Implement** in `signals.py`: read `DMP_{n}` and `DMN_{n}` from the same `ta.adx` frame, add them to
  the NaN check and to `Reading`; `rising = plus_di > minus_di`; the tier 3 and tier 2 conditions become
  `up and strength > x and (rising or not params.di_filter)`. Tier 1 and 0 lines unchanged.

- [ ] **Step 4: Wire the agent:** class parameter `"di_filter": False,  # tiers 2 and 3 also need +DI above -DI
  (the trend rising, not falling)`; pass `di_filter=self.parameters["di_filter"]` to `SignalParams` in `_plan`; in
  the tier log line add `+DI {reading.plus_di:.1f}, -DI {reading.minus_di:.1f}` right after `ADX ...`.
  Update the existing log-text assertions in `test_strategy.py` only where they pin the ADX segment exactly.

- [ ] **Step 5: Strategy test** in `test_strategy.py`, using `_setup` (all funds RISING, QQQ FALLING):

```python
def test_di_filter_parameter_reaches_the_tier(tmp_path: Path) -> None:
    broker, strategy = _setup(tmp_path)
    broker.bar_frames["SPY"] = _daily(RISE_THEN_DROP)  # same list as test_signals.py, copied here
    strategy.parameters["di_filter"] = True

    strategy.on_trading_iteration()

    assert strategy.store.load()["spy"].want == "SPY"  # tier 1, not SSO/UPRO
```

- [ ] **Step 6: Run** `uv run pytest tests/strategies/fallout_defensive_swing_leveraged -q` — Expected: all PASS.

- [ ] **Step 7: Docs** — in the strategy `CLAUDE.md`, rule item 2: add "with `di_filter` on, tiers 3 and 2 also need
  +DI(14) > -DI(14), else tier 1 (default off)".

- [ ] **Step 8: Gate and commit**

```bash
git add packages/strategies/src/trading_agent_strategies/fallout_defensive_swing_leveraged/ tests/strategies/fallout_defensive_swing_leveraged/
git commit -m "feat: di_filter, tiers 2 and 3 only in a rising trend (fallout_defensive_swing_leveraged)"
```

---

### Task 2: `recovery_reentry` -- re-enter when the fund closed back above the sale price

**Files:**
- Modify: `.../fallout_defensive_swing_leveraged/rule.py` (`SleeveParams`, `plan_session`)
- Modify: `.../agent_fallout_defensive_swing_leveraged.py` (class `parameters`, `_sleeve_params`, `_plan`)
- Modify: `.../fallout_defensive_swing_leveraged/CLAUDE.md` (rule item 7)
- Test: `tests/strategies/fallout_defensive_swing_leveraged/test_rule.py`, `.../test_strategy.py`

**Interfaces:**
- Produces: `SleeveParams.recovery_reentry: bool = False` (last field, defaulted, so `P` in `test_rule.py` still
  builds); `plan_session(sleeve: Sleeve, tier: int, session: date, params: SleeveParams, fund_close: Decimal | None = None) -> Sleeve`;
  class parameter `"recovery_reentry": False`.

- [ ] **Step 1: Write the failing tests** in `test_rule.py` (`stopped` fixture: tier 2, SSO, sale 97):

```python
R = replace(P, recovery_reentry=True)  # import dataclasses.replace


def test_recovery_reenters_when_the_fund_closed_above_the_sale(stopped):
    s = plan_session(stopped, 2, NEXT_DAY, R, fund_close=D("97.50"))
    assert (s.mode, s.want, s.tier, s.sale_price, s.stop_session) == (Mode.FRESH, "SSO", 2, None, None)
    assert buyback_limit(s, R) is None


@pytest.mark.parametrize("close", [D("97"), D("96"), None])
def test_recovery_keeps_waiting_at_or_under_the_sale_or_without_a_close(stopped, close):
    s = plan_session(stopped, 2, NEXT_DAY, R, fund_close=close)
    assert (s.mode, buyback_limit(s, R)) == (Mode.STOPPED, D("96.03"))


def test_recovery_is_off_by_default(stopped):
    assert plan_session(stopped, 2, NEXT_DAY, P, fund_close=D("120")).mode is Mode.STOPPED


def test_recovery_ignores_the_close_when_the_tier_changed(stopped):
    s = plan_session(stopped, 3, NEXT_DAY, R, fund_close=D("50"))
    assert (s.mode, s.want, s.tier) == (Mode.FRESH, "UPRO", 3)
```

- [ ] **Step 2: Run** `uv run pytest tests/strategies/fallout_defensive_swing_leveraged/test_rule.py -q`
  Expected: FAIL (`unexpected keyword argument 'recovery_reentry'` / `'fund_close'`).

- [ ] **Step 3: Implement** in `plan_session`: in the STOPPED branch, the "keep waiting" return applies only when
  NOT (`params.recovery_reentry and fund_close is not None and fund_close > sleeve.sale_price`); a recovery falls
  through to the existing FRESH reset and `want = params.fund(tier)`. Update the docstring with one sentence.

- [ ] **Step 4: Wire the agent:** class parameter `"recovery_reentry": False,  # a stopped sleeve buys again at the
  next session's first tick once its fund closed back above the stop's sale price (tier unchanged)`;
  `_sleeve_params` passes it; in `_plan`, before the first `plan_session` call, compute
  `fund_close` = last `close` of `self._daily_frame(sleeve_params.fund(sleeve.tier))` as `Decimal(str(...))` when
  `sleeve.mode is Mode.STOPPED and sleeve.tier and self.parameters["recovery_reentry"]`, else None (frame None ->
  None); pass it to both `plan_session` calls. When the result leaves STOPPED with the same tier, log
  `[{name}] RECOVERY re-entry: {fund} closed {fund_close:.2f} above the sale at {sale_price:.2f}`.

- [ ] **Step 5: Strategy tests** in `test_strategy.py`, next to `test_a_stopped_sleeve_is_left_alone` (UPRO daily
  bars are RISING, last close 249.5):

```python
def test_recovery_reentry_buys_the_fund_when_it_closed_above_the_sale(tmp_path: Path, caplog: pytest.LogCaptureFixture) -> None:
    broker, strategy = _setup(tmp_path)
    strategy.parameters["recovery_reentry"] = True
    strategy.store.save({"spy": Sleeve(mode=Mode.STOPPED, tier=3, sale_price=D(95), stop_session=date(2026, 11, 25))})

    strategy.on_trading_iteration()

    assert (OrderSide.BUY, "UPRO") in _orders(broker)
    assert "RECOVERY re-entry: UPRO closed 249.50 above the sale at 95.00" in caplog.text


def test_recovery_reentry_cancels_the_saved_buyback_first(tmp_path: Path) -> None:
    # a buy-back order from the previous session still recorded on the sleeve
    ...  # build with the existing `_stopped_out` helper, set recovery_reentry, advance with `_new_day`;
    # assert the old buy-back is CANCELED and a UPRO buy was submitted after it
```

  Write the second test with `_stopped_out` / `_new_day` (both exist in `test_strategy.py`), choosing prices so the
  fund's daily close is above the sale price; assert the saved `buyback_order_id`'s order status is canceled and a
  new UPRO buy follows.

- [ ] **Step 6: Run** `uv run pytest tests/strategies/fallout_defensive_swing_leveraged -q` — Expected: all PASS.

- [ ] **Step 7: Docs** — strategy `CLAUDE.md` rule item 7: add "with `recovery_reentry` on, a STOPPED sleeve whose
  fund closed above the sale price (tier unchanged) buys again at the next session's first tick (default off)".

- [ ] **Step 8: Gate and commit**

```bash
git add packages/strategies/src/trading_agent_strategies/fallout_defensive_swing_leveraged/ tests/strategies/fallout_defensive_swing_leveraged/
git commit -m "feat: recovery_reentry after a stop (fallout_defensive_swing_leveraged)"
```

---

### Task 3: Variant backtests and results

**Files:**
- Create (throwaway, not committed): `/tmp/claude-1000/s/397186521197/scratchpad/run_variant.py`
- Modify: `docs/superpowers/specs/2026-12-05-fdsl-momentum-leads-design.md` (a `## Results` table)

**Interfaces:**
- Consumes: class parameters `di_filter`, `recovery_reentry`, `stop_atr` (Tasks 1-2).

- [ ] **Step 1: Write the runner** `run_variant.py NAME JSON`: mirror `trading_agent_framework/main.py`'s backtest
  path — `load_strategy_env("fallout_defensive_swing_leveraged", "backtesting", find_project_root())`,
  `PlaceholderBroker("fallout_defensive_swing_leveraged")`, `build_fallout_defensive_swing_leveraged(broker,
  TradingMode.BACKTESTING, overrides)` with `overrides` from the JSON (`stop_atr` as `Decimal`), `run_strategy()`;
  then write `{"description": "variant NAME: JSON"}` to the newest run dir's `description.json`.

- [ ] **Step 2: Run the three single-lead variants**, one at a time (each ~12 min, in the background):
  `di_filter` `{"di_filter": true}`, `recovery` `{"recovery_reentry": true}`, `stop15` `{"stop_atr": "1.5"}`.
  Expected: three complete run dirs (no "interrupted" line in `backtest.log`).

- [ ] **Step 3: Score each run** from `metrics.json` / `trades.parquet`: total return, worst drop, Sharpe, fills,
  stop sales, average exposure; PASS when total > +50.4% and worst drop >= -17.3%.

- [ ] **Step 4: Combined run** with every passing lead together (skip when none or one passes) and score it.

- [ ] **Step 5: Record** the table (baseline + each run: dir, return, worst drop, Sharpe, stops, verdict) under
  `## Results` in the design doc; commit with `git add -f`.

- [ ] **Step 6: Stop and report to the user** with the table. Turning defaults on and deleting failed leads is
  Task 4, only after the user's go-ahead.

---

### Task 4 (after the user's go-ahead): keep the winners, delete the losers

**Files:** the same three source files, their tests, the strategy `CLAUDE.md`.

- [ ] **Step 1:** For each passing lead, set its class-parameter default on (`stop_atr` `Decimal("1.5")` if it
  passed); update the default-pinning tests (`test_entry_fill_sets_a_stop_one_atr_under_the_fill` and any
  log/tier test that assumed the old default).
- [ ] **Step 2:** For each failing lead, delete its parameter, code path and tests (back to today's code there).
- [ ] **Step 3:** Rewrite the strategy `CLAUDE.md` rule items to the kept behaviour (no "default off" wording).
- [ ] **Step 4:** Gate, then commit `feat: keep <leads> as the default rule (fallout_defensive_swing_leveraged)`.
