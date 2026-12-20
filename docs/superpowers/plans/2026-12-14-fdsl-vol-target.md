# fdsl volatility-targeted leverage Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Replace fdsl's 1x/2x tier, stops and buy-back with per-sleeve leverage `clip(0.28 / 20d vol, 0.5, 2)`, traded once a session at 10:00 ET through the shared `Rebalancer`.

**Architecture:** `signals.py` becomes two pure functions (index closes -> leverage; leverage -> fund weights). The strategy file shrinks to one daily tick that reads both indices' daily bars, builds a `TargetPortfolio` and calls `Rebalancer.rebalance`. `rule.py`, `reconcile.py`, `store.py` and their tests are deleted. Backtests run on daily bars.

**Tech Stack:** Python 3.14, uv, pandas, numpy, pytest with hand-written fakes (`tests/fakes.py`).

**Spec:** `docs/superpowers/specs/2026-12-14-fdsl-vol-target-design.md`

> **Amendment 2026-12-14 (after the final review, before any acceptance run):** the band is per sleeve on exposure
> (`leverage_band` 0.15; `Rebalancer` `rebalance_band` 0), not 0.07 per fund. The spec is current; where the text below
> differs, the spec wins.

## Global Constraints

- Paths: package `packages/strategies/src/trading_agent_strategies/fallout_defensive_swing_leveraged/` (below: `PKG/`), tests `tests/strategies/fallout_defensive_swing_leveraged/` (below: `TESTS/`).
- Values: `target_vol` 0.28, `vol_length` 20, `leverage_min` 0.5, `leverage_max` 2.0, `weight` 0.49 per sleeve, `rebalance_band` 0.07, `min_trade_pct` 0.005, `parking_symbol` "SHV", `rebalance_time` "10:00".
- Sleeves unchanged: `spy` (signal SPY, funds 1: SPY, 2: SSO), `qqq` (signal QQQ, funds 1: QQQ, 2: QLD).
- vol = std of the last `vol_length` daily log returns x sqrt(252), closes of completed sessions only (`common/sessions.completed_bars`).
- All four funds always in the target, 0 when unused. Either index without a reading: no rebalance that session, one warning.
- Weights are float fractions of the book (the Rebalancer's unit); prices and quantities stay the Rebalancer's business.
- Keep the Alpaca-only `ConfigurationError` in `initialize`.
- No `# noqa`, `# type: ignore`, `# pragma: no cover`; Google docstrings on every public name; quality gate of the root `CLAUDE.md`.
- Do not delete anything under `data/` or `logs/`.
- Acceptance is one run against a bar fixed in the spec; no retuning after it.

## Review Focus

- An account still holding the 2x fund when L drops under 1 (old-rule leftovers, or the slice adopted live): QLD must be sold down by the Rebalancer because its target is 0, not ignored. Pinned in Task 2 (`test_two_x_fund_is_targeted_at_zero_under_one`).
- Flat closes (vol exactly 0): must give leverage 2.0, not a `ZeroDivisionError` or NaN. Pinned in Task 1 (`test_zero_volatility_is_capped_at_two`).
- One index with too few bars while the other is fine: nothing is sent at all (a partial target would sell the funds of the sleeve without a reading). Pinned in Task 2 (`test_no_rebalance_when_an_index_has_no_reading`).
- Both sleeves at 2x: weights sum to 0.98 and `target_portfolio(..., cash_buffer=BUY_BUFFER)` accepts them (it raises above `1 - buffer`). Pinned in Task 1 (`test_weights_never_exceed_the_investable_book`).
- Today's partial daily bar seen live at 10:00 must not enter the vol. Pinned in Task 2 (`test_todays_partial_bar_is_left_out`).

---

### Task 0: Reference run of today's rule (no code change)

**Files:** none (writes a run folder under `logs/fallout_defensive_swing_leveraged/backtesting/`).

- [ ] **Step 1: Start the reference minute backtest on the unchanged code, in the background (about an hour)**

Run (worktree root, before Task 1 changes anything): `uv run agent --start 2016-01-01 --end 2026-12-04 fallout_defensive_swing_leveraged backtesting`
Expected: a new run folder with `metrics.json` and `equity.parquet`. Note its name: it is the bar of Task 3. Run nothing else of this strategy in parallel (shared state file).

- [ ] **Step 2: Tell the user the folder name** so they can mark it as the dashboard's validated run in place of `2026-12-08_203358`.

### Task 1: Pure leverage and weights (`signals.py`)

**Files:**
- Modify (rewrite): `PKG/signals.py`
- Test (rewrite): `TESTS/test_signals.py`

**Interfaces:**
- Produces:
  - `@dataclass(frozen=True) class VolParams: target_vol: float = 0.28; vol_length: int = 20; leverage_min: float = 0.5; leverage_max: float = 2.0`
  - `@dataclass(frozen=True) class Reading: vol: float; leverage: float`
  - `def read_leverage(closes: pd.Series, params: VolParams) -> Reading | None` (None when fewer than `vol_length + 1` closes or the vol is NaN)
  - `def sleeve_weights(leverage: float, weight: float, funds: Mapping[int, str]) -> dict[str, float]` (keys `funds[1]` and `funds[2]`, both always present)

- [ ] **Step 1: Write the failing tests** (delete every old test in the file; helper `_closes(returns)` builds a price series from daily returns)

```python
def test_calm_index_is_capped_at_two():  # alternating +/-0.5% days: vol about 8%
    assert read_leverage(_closes([0.005, -0.005] * 15), VolParams()).leverage == 2.0


def test_wild_index_is_floored_at_half():  # alternating +/-5%: vol about 80%
    assert read_leverage(_closes([0.05, -0.05] * 15), VolParams()).leverage == 0.5


def test_leverage_is_target_over_vol_in_between():
    reading = read_leverage(_closes([0.012, -0.012] * 15), VolParams())
    assert reading.leverage == pytest.approx(0.28 / reading.vol)
    assert 0.5 < reading.leverage < 2.0


def test_zero_volatility_is_capped_at_two():
    assert read_leverage(pd.Series([100.0] * 30), VolParams()).leverage == 2.0


def test_short_history_has_no_reading():
    assert read_leverage(pd.Series([100.0 + i for i in range(20)]), VolParams()) is None  # 20 closes = 19 returns


def test_vol_uses_only_the_last_twenty_returns():  # a wild stretch older than 20 returns does not count
    calm = read_leverage(_closes([0.2, -0.2] * 10 + [0.005, -0.005] * 10), VolParams())
    assert calm.leverage == 2.0


@pytest.mark.parametrize(("leverage", "one_x", "two_x"), [(2.0, 0.0, 0.49), (1.5, 0.245, 0.245), (1.0, 0.49, 0.0), (0.7, 0.343, 0.0), (0.5, 0.245, 0.0)])
def test_sleeve_weights(leverage, one_x, two_x):
    weights = sleeve_weights(leverage, 0.49, {1: "QQQ", 2: "QLD"})
    assert weights == pytest.approx({"QQQ": one_x, "QLD": two_x})


def test_weights_never_exceed_the_investable_book():
    weights = {**sleeve_weights(2.0, 0.49, {1: "SPY", 2: "SSO"}), **sleeve_weights(2.0, 0.49, {1: "QQQ", 2: "QLD"})}
    assert sum(weights.values()) == pytest.approx(0.98)
    target_portfolio(weights, cash_buffer=float(BUY_BUFFER))  # does not raise
```

- [ ] **Step 2: Run, expect FAIL** — `uv run pytest TESTS/test_signals.py -q` -> ImportError on `VolParams`.

- [ ] **Step 3: Implement** `read_leverage` (log returns of the tail, `.std()` (ddof 1, as today) x sqrt(252); `vol == 0` gives `leverage_max`; clip) and `sleeve_weights` (`L >= 1`: `weight*(2-L)`, `weight*(L-1)`; else `weight*L`, 0). Keep `SignalParams`, `read_tier` and `atr` (and their tests, moved below the new ones) for now: the strategy still uses them until Task 2 deletes them, so every commit stays green.

- [ ] **Step 4: Run, expect PASS** — `uv run pytest TESTS/test_signals.py -q`.

- [ ] **Step 5: Commit** — `git commit -m "feat(fdsl): leverage from 20-day volatility and the sleeve's fund weights"` after `uv run pytest -q` passes in full.

### Task 2: The daily tick on the Rebalancer, old rule removed, docs

**Files:**
- Modify (rewrite): `PKG/agent_fallout_defensive_swing_leveraged.py`
- Delete: `PKG/rule.py`, `PKG/reconcile.py`, `PKG/store.py`, `TESTS/test_rule.py`, `TESTS/test_reconcile.py`, `TESTS/test_store.py`
- Test (rewrite): `TESTS/test_strategy.py`
- Modify: `PKG/__init__.py` (exports, if it names removed modules), `PKG/CLAUDE.md`

**Interfaces:**
- Consumes: Task 1's `VolParams`, `read_leverage`, `sleeve_weights`; `common.rebalancer.Rebalancer(strategy, params)` and `.rebalance(target)`; `common.portfolio.target_portfolio`; `common.sessions.completed_bars`, `parse_rebalance_time`; `utils.helpers.BUY_BUFFER`.
- Produces:
  - `FalloutDefensiveSwingLeveragedStrategy.parameters` with exactly: `sleeves`, `weight` (`Decimal("0.49")`), `target_vol`, `vol_length`, `leverage_min`, `leverage_max`, `rebalance_band`, `min_trade_pct`, `parking_symbol`, `rebalance_time`, `budget`, `benchmark_symbol`, `backtesting_start`, `backtesting_end` (window unchanged).
  - `@dataclass(frozen=True) class _RebalanceSettings: parking_symbol: str; rebalance_band: float; min_trade_pct: float` satisfying `RebalanceParams`.
  - `initialize()`: Alpaca check (unchanged message), `sleeptime = "1D"`, `iteration_start_time = parse_rebalance_time(parameters["rebalance_time"])`, `self._rebalancer = Rebalancer(self, _RebalanceSettings(...))`.
  - `on_trading_iteration()`: for each sleeve, `completed_bars` of `get_historical_prices(signal, DAILY_BARS, "day")` (keep `DAILY_BARS`, 60 is enough), `read_leverage`; if any is None, `log_warning` and return; else log one line per sleeve (`[name] vol 23.1% -> L 1.21: SPY 38.7%, SSO 10.3%`) and `self._rebalancer.rebalance(target_portfolio(weights, cash_buffer=float(BUY_BUFFER)))`.
  - `run_backtesting(**overrides)`: defaults `daily_assets` = the signals, funds and `parking_symbol`; `data_source=_alpaca_with_yahoo_history` (no `YearChunkedData`); `timestep="day"`; `agent_telemetry=False`; `fees=self.fees`.

- [ ] **Step 1: Write the failing tests** (replace the file; keep a small fake broker with daily bar frames per symbol, prices and positions from `tests/fakes.py`; capture the target by monkeypatching `strategy._rebalancer.rebalance` as `tests/strategies/ray_dalio/test_ray_dalio_strategy.py:193` does). Tests:
  - `test_factory_builds_the_strategy` and `test_initialize_refuses_a_broker_other_than_alpaca` (keep the existing two, adapted).
  - `test_initialize_ticks_once_a_day_at_ten`: `sleeptime == "1D"`, `iteration_start_time == time(10, 0)`.
  - `test_tick_sends_the_four_fund_target`: calm SPY bars (L 2) and wild QQQ bars (L 0.5) -> one call; `target.weights == approx({"SPY": 0.0, "SSO": 0.49, "QQQ": 0.245, "QLD": 0.0})`; `target.parking_weight == approx(1 - 0.02 - 0.735)`.
  - `test_two_x_fund_is_targeted_at_zero_under_one`: account holds QLD, QQQ wild -> `"QLD"` in the target with weight 0.0.
  - `test_no_rebalance_when_an_index_has_no_reading`: QQQ has 10 bars -> `rebalance` never called; one warning naming QQQ.
  - `test_todays_partial_bar_is_left_out`: add a bar dated the clock's session with a -20% close -> same target as without it.
  - `test_rebalancer_settings_come_from_parameters`: band 0.07, min trade 0.005, parking "SHV".
  - `test_run_backtesting_uses_daily_bars`: capture `super().run_backtesting` kwargs (as the current test of that method does): `timestep == "day"`, `data_source is _alpaca_with_yahoo_history`, `{"SPY","SSO","QQQ","QLD","SHV"} == {a.symbol for a in daily_assets}`.

- [ ] **Step 2: Run, expect FAIL** — `uv run pytest TESTS -q`.

- [ ] **Step 3: Rewrite the strategy file** to the Produces block; delete the six files listed, and `SignalParams`, `read_tier`, `atr` with their tests (and the `pandas_ta_classic` import); fix `PKG/__init__.py`. Module docstring states the rule in two lines.

- [ ] **Step 4: Run, expect PASS** — `uv run pytest TESTS -q`, then the whole suite `uv run pytest -q`.

- [ ] **Step 5: Rewrite `PKG/CLAUDE.md`** to decisions only: the rule and why (one line each: target 28% and floor 0.5x are user decisions of 2026-12-14; no stops, they did not pay); all four funds always targeted (Rebalancer sells what is missing); no rebalance when an index lacks a reading (same reason); daily bars through yesterday only; daily-bar backtests fill one session later than live (insensitive in the replay); Alpaca only; the Janus slice is the account. Drop every stop, buy-back, split, reconcile and "never in cash" bullet.

- [ ] **Step 6: Quality gate** — `uv run ruff check`, `uv run ruff format --check`, `uv run pyright`, `uv run pytest --cov` (total >= 80%), `uv run interrogate -v` (>= 80%): all green.

- [ ] **Step 7: Commit** — `git commit -m "feat(fdsl): volatility-targeted leverage through the shared Rebalancer; remove the tier, stops and buy-back"`.

### Task 3: Acceptance run and the end-of-task passes

**Files:** none in the repo (comparison script in the session scratchpad).

- [ ] **Step 1: Wait for Task 0's run to finish**, then run the candidate once: `uv run agent --start 2016-01-01 --end 2026-12-04 fallout_defensive_swing_leveraged backtesting`. Expected: a new run folder, `settings.json` showing `timestep` "day" and `target_vol` 0.28.

- [ ] **Step 2: Compare against the bar** with a throwaway script reading both `equity.parquet` (`portfolio_value`): CAGR, max drop, Calmar for the whole window and for 2016-01-01..2021-01-04 and 2021-01-04..2026-12-04. Pass = all of: CAGR >= reference; max drop not deeper; Calmar > reference; each half's Calmar >= reference's.

- [ ] **Step 3: Record the result** in auto-memory (`fdsl-independent-review.md`: run folders and the four numbers each, PASS or FAIL). On FAIL: stop, report to the user; the branch is not merged and no other setting is tried.

- [ ] **Step 4 (PASS only): End-of-task passes** — `/simplify`, then `code-simplifier`, stage, `/ponytail:ponytail-review` on the staged diff; fix every "Must fix", re-run the Task 2 Step 6 gate, commit, list the "Should fix" to the user.

- [ ] **Step 5 (PASS only): Hand over** — push, PR and merge wait for the user's go-ahead. Merging changes what the live Janus slice runs at its next restart (`scripts/run_all_strategies.sh` runs `main`), so the paper forward check runs from this branch (`uv run agent fallout_defensive_swing_leveraged paper` in the worktree) before the merge, for as long as the user decides.
