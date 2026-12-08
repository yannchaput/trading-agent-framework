# fdsl 1x stop below the EMA100 Implementation Plan

> **Superseded.** The optional settings described here were turned into fixed rules (commit 09f7507c): a 1x fund bought under its EMA100 has no stop, a sleeve enters 2x under 20% volatility and keeps it under 25%, `buyback_days` is always 7. Kept as a record of the experiment.

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** an optional setting `stop_atr_below_ema` that gives a 1x fund bought while the index is under its EMA100 a wider stop (A = 3 ATR) or no stop (B = 0), then two decade backtests against W1.

**Architecture:** the planning reading already knows close and EMA; `plan_session` saves "under the EMA" on the sleeve, and `on_entry_fill` picks the stop distance from it when the bought fund is the 1x fund. A stop distance of 0 leaves `stop_price` None, and every stop path treats None as "no stop".

**Tech Stack:** Python 3.14, uv, pytest, `Decimal` money.

**Spec:** `docs/superpowers/specs/2026-12-07-fdsl-1x-stop-below-ema-design.md`

## Global Constraints

- Off by default: `stop_atr_below_ema` is None, and W1 must not change (decade run identical to `2026-12-07_170900`).
- Money stays `Decimal`; a JSON override `3` or `0` is converted with `Decimal(str(value))`.
- B is a real absence of stop: `stop_price` None, no stop order, never a far-away stop price.
- The stop is fixed at the buy (rule 6 "never moved"); a split rescales a stop only when there is one.
- Old state files (the paper account's) have no `below_ema` key: they load as `False`.

## Review Focus

- A paper state file saved before this change loads unchanged (`below_ema` missing -> False), and an INVESTED sleeve with no stop round-trips through the store.
- A split of a no-stop fund rescales shares and entry price without crashing on the missing stop.
- A no-stop sleeve is never "stop crossed" and never places a stop order, on any tick, and its status line says "no stop".
- A buy-back after a stop (tier unchanged) takes "under the EMA" from that session's reading, not the one of the stopped buy.
- A 2x fund keeps `stop_atr` even if `below_ema` were somehow True.

---

### Task 1: Rule and store carry "under the EMA" and choose the stop

**Files:**
- Modify: `packages/strategies/src/trading_agent_strategies/fallout_defensive_swing_leveraged/rule.py`
- Modify: `packages/strategies/src/trading_agent_strategies/fallout_defensive_swing_leveraged/store.py`
- Test: `tests/strategies/fallout_defensive_swing_leveraged/test_rule.py`, `tests/strategies/fallout_defensive_swing_leveraged/test_store.py`

**Interfaces:**
- Produces: `Sleeve.below_ema: bool = False` (after `tier`); `SleeveParams.stop_atr_below_ema: Decimal | None = None`; `plan_session(sleeve, tier, session, params, below_ema: bool = False) -> Sleeve` sets `below_ema` on every return, the STOPPED early return included; `on_entry_fill` unchanged signature.

- [ ] **Step 1: Write the failing tests** in `test_rule.py` (P has `funds={1: "SPY", 2: "SSO"}`, `stop_atr=D("1.0")`):

```python
P_WIDE = replace(P, stop_atr_below_ema=D(3))
P_NONE = replace(P, stop_atr_below_ema=D(0))


def test_1x_bought_under_the_ema_gets_the_wide_stop():
    s = on_entry_fill(plan_session(Sleeve(), 1, DAY, P_WIDE, below_ema=True), "SPY", D(10), D(100), D(2), P_WIDE)
    assert (s.mode, s.stop_price) == (Mode.INVESTED, D(94))


def test_1x_bought_under_the_ema_with_zero_has_no_stop():
    s = on_entry_fill(plan_session(Sleeve(), 1, DAY, P_NONE, below_ema=True), "SPY", D(10), D(100), D(2), P_NONE)
    assert (s.mode, s.stop_price) == (Mode.INVESTED, None)
    assert not stop_crossed(s, D(1))


@pytest.mark.parametrize(("tier", "fund", "below"), [(1, "SPY", False), (2, "SSO", True)])
def test_other_buys_keep_stop_atr(tier, fund, below):
    s = on_entry_fill(plan_session(Sleeve(), tier, DAY, P_NONE, below_ema=below), fund, D(10), D(100), D(2), P_NONE)
    assert s.stop_price == D(98)


def test_stopped_sleeve_takes_today_s_ema_side(stopped):
    assert plan_session(stopped, 2, NEXT_DAY, P, below_ema=True).below_ema is True
```

and in `test_store.py`: `_full` sets `below_ema=True`; add `test_invested_without_stop_round_trips` (an INVESTED sleeve with `stop_price=None` saves and loads equal) and `test_a_file_without_below_ema_loads_it_as_false` (write a saved file, drop the `below_ema` key from its JSON, load -> `below_ema is False`).

- [ ] **Step 2: Run them to see them fail**

Run: `uv run pytest tests/strategies/fallout_defensive_swing_leveraged/test_rule.py tests/strategies/fallout_defensive_swing_leveraged/test_store.py -q`
Expected: FAIL (`unexpected keyword argument 'below_ema'` / `stop_atr_below_ema`).

- [ ] **Step 3: Implement**
  - `on_entry_fill`: distance = `params.stop_atr_below_ema` when `sleeve.below_ema`, `fund == params.funds[1]` and the setting is not None, else `params.stop_atr`; `stop_price` None when the distance is 0. Update its docstring and the `Mode.INVESTED` comment ("`stop_price` None when bought without a stop").
  - `store.py`: `below_ema=raw.get("below_ema", False)` (reject a non-bool with `InvalidState`); INVESTED no longer requires `stop_price`.

- [ ] **Step 4: Run the fdsl tests**

Run: `uv run pytest tests/strategies/fallout_defensive_swing_leveraged -q`
Expected: all pass.

- [ ] **Step 5: Commit** `feat: fdsl rule carries the EMA side and an optional 1x stop below the EMA`

### Task 2: Strategy wiring, no-stop paths and docs

**Files:**
- Modify: `packages/strategies/src/trading_agent_strategies/fallout_defensive_swing_leveraged/agent_fallout_defensive_swing_leveraged.py`
- Modify: `packages/strategies/src/trading_agent_strategies/fallout_defensive_swing_leveraged/CLAUDE.md` (rule 6: one sentence on the setting, off by default)
- Test: `tests/strategies/fallout_defensive_swing_leveraged/test_strategy.py`

**Interfaces:**
- Consumes: Task 1's `plan_session(..., below_ema=...)`, `SleeveParams.stop_atr_below_ema`.
- Produces: parameter `"stop_atr_below_ema": None` (comment: a 1x fund bought while the index is under its EMA100 gets this many ATRs instead of `stop_atr`; 0 = no stop; None = off).

- [ ] **Step 1: Write the failing tests** with a falling SPY (`FALLING = [400 - i * 0.5 for i in range(300)]`: under its EMA, tier 1, every bar's range 2, so ATR 2):

```python
@pytest.mark.parametrize(("setting", "stop"), [(3, D(6)), (None, D(3))])
def test_1x_under_the_ema_stop_distance(tmp_path, setting, stop):
    broker, strategy = _setup(tmp_path)
    broker.bar_frames["SPY"] = _daily(FALLING)
    strategy.parameters["stop_atr"] = D("1.5")
    strategy.parameters["stop_atr_below_ema"] = setting
    strategy.on_trading_iteration()
    spy = _spy(strategy)
    assert (spy.held, spy.below_ema) == ("SPY", True)
    assert spy.stop_price == spy.entry_price - stop


def test_no_stop_below_the_ema_places_no_stop_order(tmp_path, caplog):
    # setting 0: SPY bought, several ticks and a new day: _stops(broker) == [], the status line says "no stop",
    # and a price far under the entry sells nothing
    ...
```

and `test_a_split_of_a_fund_without_stop_scales_shares_only` modelled on the existing split test, with `stop_price=None`.

- [ ] **Step 2: Run them to see them fail**

Run: `uv run pytest tests/strategies/fallout_defensive_swing_leveraged/test_strategy.py -q -k "under_the_ema or no_stop_below or without_stop"`
Expected: FAIL.

- [ ] **Step 3: Implement**
  - `_plan`: `plan_session(..., below_ema=reading.close < reading.ema)` (both calls).
  - `_sleeve_params`: `stop_atr_below_ema=None if value is None else Decimal(str(value))`.
  - `_protect`: return when `sleeve.stop_price is None` (replaces the assert).
  - `_status`: `", no stop -> keep"` when `stop_price` is None.
  - Split rescale (`_reconcile_splits`, around line 622): scale `stop_price` only when it is not None.

- [ ] **Step 4: Run the gate**

Run: `uv run ruff check && uv run ruff format --check && uv run pyright && uv run pytest --cov -q && uv run interrogate -v`
Expected: all green, coverage >= 80%.

- [ ] **Step 5: Commit** `feat: fdsl stop_atr_below_ema setting (off by default)`

### Task 3: Decade backtests A and B

**Files:** none tracked (throwaway runner `.superpowers/sdd/2026-12-07-fdsl-3x-gate/tmp/run_levers.py`, per-pid state file).

- [ ] **Step 1:** Start `run_levers.py decade stop_atr_below_ema=3`, wait 40 s, start `run_levers.py decade stop_atr_below_ema=0`, both detached (`setsid nohup`), one log folder each.
- [ ] **Step 2:** When both end, read `metrics.json`: total return, worst drop, Sharpe; equity at 2021-01-04 for the halves; 2022 return (2022-01-03 to 2023-01-03) and 2022 stop count against W1 (`2026-12-07_170900`).
- [ ] **Step 3:** Report against the bar (> +684.2%, drop no deeper than -37.1%, both halves) and record the result in memory, not in CLAUDE.md.
