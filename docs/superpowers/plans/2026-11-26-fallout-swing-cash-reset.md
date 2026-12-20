# fallout_defensive_swing cash reset Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** After `cash_reset_days` trading days in cash, buy the mix back at market even without the 1% dip.

**Architecture:** One more condition in the pure `rule.decide` (phase CASH), fed a new strategy parameter; the
strategy's log line names a reset buy. Then backtests with 5, 10 and no reset over three start dates.

**Tech Stack:** Python 3.14, uv, pytest; backtests on `AlpacaBacktestData` minute bars (`ALPACA_DATA_*`).

**Spec:** `docs/superpowers/specs/2026-11-26-fallout-swing-cash-reset-design.md`

## Global Constraints

- Paths below are relative to `src/trading_agent_framework/strategies/fallout_defensive_swing/` unless they start with `tests/`.
- `cash_reset_days = 5` in `FalloutDefensiveSwingStrategy.parameters`; `None` means no reset (the baseline).
- The reset buy is a market order through the existing `_buy`; no limit orders.
- No change to the saved state (`store.py`, `STATE_VERSION` stays 1), the first buy, the take profit, the settlement guard.
- Trading days = weekdays after `last_sale_session` up to and including today; holidays count (shortcut, see the spec).
- Do not tune the thresholds to a backtest (strategy `CLAUDE.md`); 2026-11-03 -> 2026-11-25 never decides.
- Project quality gate before each commit (root `CLAUDE.md`); `main` is protected: work on `feat/fallout-cash-reset`.

## Review Focus

- A sale on a Friday: the weekend must not count, so a 5-day reset fires the next Friday, not on Wednesday.
- `cash_reset_days=None`: behaves exactly like today (the long run still sits in cash after 2025-04-22).
- The dip still buys back earlier than the reset; the reset never fires in FRESH or HOLDING.
- A state saved before this change (CASH with an old `last_sale_session`) resets on its first tick, no migration.
- The log line on a reset buy says it is a reset, with the day count, not a misleading "price vs last sale" alone.

---

### Task 1: The reset rule and its log line

**Files:**
- Modify: `rule.py` (`decide`, new `trading_days_since`)
- Modify: `agent_fallout_defensive_swing.py` (`parameters`, the `decide` call, `_describe`)
- Modify: `CLAUDE.md` (one bullet on the reset)
- Test: `tests/strategies/fallout_defensive_swing/test_rule.py`, `tests/strategies/fallout_defensive_swing/test_strategy.py`

**Interfaces:**
- Produces: `trading_days_since(sale: date, session: date) -> int` (weekdays in `(sale, session]`);
  `decide(..., buyback_dip: Decimal, cash_reset_days: int | None) -> Action` (keyword-only, like the others).

- [ ] **Step 1: Write the failing tests** in `test_rule.py`. Add `"cash_reset_days": None` to `_decide`'s defaults so
  the existing tests keep today's behaviour. New tests, with `FRIDAY = date(2026, 11, 20)` and a CASH state sold on it
  at `{"XLP": 100, "XLU": 50}`, prices at the sale prices (no dip):
  - `test_trading_days_since_skips_the_weekend`: `trading_days_since(FRIDAY, date(2026, 11, 23)) == 1`, `(FRIDAY, date(2026, 11, 27)) == 5`.
  - `test_cash_without_a_dip_holds_before_the_reset_day`: session `date(2026, 11, 26)`, `cash_reset_days=5` -> `HOLD`.
  - `test_cash_without_a_dip_buys_on_the_reset_day`: session `date(2026, 11, 27)`, `cash_reset_days=5` -> `BUY`.
  - `test_without_a_reset_cash_waits_for_the_dip`: session `date(2027, 11, 26)`, `cash_reset_days=None` -> `HOLD`.
  - `test_the_dip_still_buys_before_the_reset`: session `date(2026, 11, 23)`, prices 1% under, `cash_reset_days=5` -> `BUY`.
  - `test_holding_never_resets`: `_holding()` below target, session a year later, `cash_reset_days=5` -> `HOLD`.
- [ ] **Step 2: Run** `uv run pytest tests/strategies/fallout_defensive_swing/test_rule.py -q`. Expected: the new tests
  fail (`ImportError` on `trading_days_since` / unexpected keyword `cash_reset_days`).
- [ ] **Step 3: Implement** `trading_days_since` and the CASH condition in `rule.py`: buy when the dip is reached, or
  when `cash_reset_days is not None` and `trading_days_since(state.last_sale_session, session) >= cash_reset_days`
  (`last_sale_session` is always set in CASH; assert it like `basis` in HOLDING). Docstring of `decide`: document the
  new argument. Keep `_settled` as is.
- [ ] **Step 4: Run** the rule tests. Expected: PASS.
- [ ] **Step 5: Write the failing strategy test** `test_a_reset_buy_says_so_in_the_log` in `test_strategy.py`: CASH
  state sold on `date(2026, 11, 20)` at the current prices (no dip), the broker clock on 2026-11-30 (`_broker()`),
  `caplog.set_level(logging.INFO)`; after `on_trading_iteration()`, two buys are submitted and the log contains
  `"reset after 6 trading days in cash"`.
- [ ] **Step 6: Run** `uv run pytest tests/strategies/fallout_defensive_swing -q`. Expected: the new test fails.
- [ ] **Step 7: Wire it** in `agent_fallout_defensive_swing.py`: `"cash_reset_days": 5` in `parameters` (after
  `buyback_dip`); pass `cash_reset_days=self.parameters["cash_reset_days"]` to `decide`; in `_describe`, for CASH with
  action BUY and the ratio above the dip, append `, reset after {n} trading days in cash`. Add one bullet to `CLAUDE.md`:
  the reset, its weekday count, and that `None` turns it off.
- [ ] **Step 8: Run** the quality gate (`ruff check`, `ruff format --check`, `pyright`, `pytest --cov`, `interrogate -v`).
  Expected: all green, fallout files covered.
- [ ] **Step 9: Commit** on `feat/fallout-cash-reset`: `feat(fallout_defensive_swing): buy back at market after cash_reset_days in cash`.

### Task 2: Backtests with 5, 10 and no reset

**Files:**
- Create (not committed): `<scratchpad>/reset_backtests.py`

**Interfaces:**
- Consumes: `FalloutDefensiveSwingStrategy(broker, mode=TradingMode.BACKTESTING, parameters={...})` with
  `cash_reset_days`, `backtesting_start`, `backtesting_end` overridden; build the placeholder broker the way
  `uv run agent ... backtesting` does (`main.py` / `utils/strategy_factory.py`). Each run writes its own `logs/` directory.

- [ ] **Step 1: Write the script**: for `cash_reset_days` in `(None, 5, 10)` and start in `2024-09-02`, `2025-01-02`,
  `2025-06-02` (end `2026-11-25`), plus `2026-11-03 -> 2026-11-25` (reported only), run `run_backtesting()` and collect
  from each run directory: total return, max drawdown, SPY total return, sessions with `positions_value > 0` at the
  close, number of sales, worst sale (P&L of a cycle). Write each run's `description.json` as `reset=<N|none> start=<date>`.
- [ ] **Step 2: Run it** with `uv run python <scratchpad>/reset_backtests.py` (Alpaca minute data; minutes per run).
  Expected: 12 run directories, one table.
- [ ] **Step 3: Report** the table to the user, 5 vs 10 vs none, the November window apart; the user picks the default.
  If they pick 10, change `parameters["cash_reset_days"]` and commit that one line.
