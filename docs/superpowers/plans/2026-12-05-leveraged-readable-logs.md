# Readable logs for fallout_defensive_swing_leveraged Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Each order line says why it was sent; each sleeve line says where the sleeve stands and what happens next.

**Architecture:** Message text only, in the agent module. The purpose of an order is known where it is sent, so it is logged there and kept in an in-memory dict `{order.identifier: (sleeve, purpose)}` that the fill hooks read.

**Tech Stack:** Python 3.14, pytest, hand-written fakes (`tests/fakes.py`).

**Spec:** `docs/superpowers/specs/2026-12-05-leveraged-readable-logs-design.md`

## Global Constraints

- Source: `packages/strategies/src/trading_agent_strategies/fallout_defensive_swing_leveraged/agent_fallout_defensive_swing_leveraged.py`. Tests: `tests/strategies/fallout_defensive_swing_leveraged/test_strategy.py`.
- No change to trading, saved state, parameters or other files.
- Sleeve line: `[sleeve] tier N (label) = <what> (close, EMA, ADX, MACD) | status -> next action`; labels `0 weak, 1 normal, 2 high, 3 overperforming`; `<what>` is `Nx FUND` for tiers 1-3, the park symbol for tier 0.
- Purposes, verbatim: `ENTRY BUY`, `SWITCH SELL`, `STOP ORDER`, `STOP EXIT`, `BUY-BACK`.
- Logged quantities and prices show 2 decimals.

## Review Focus

- A stop that filled earlier in the same session, then planning: next action says the buy-back starts next session.
- A fill of an order with no remembered purpose (restart): logged without sleeve or purpose, no `KeyError`.
- A refused or failed submit: no "sent" line.
- A partial fill: carries the purpose.
- A switch pending on a PARKED sleeve (SHV -> tier fund): reads `PARKED ... signal now wants X`.

---

### Task 1: Sleeve line

**Files:** the source and test files above.

**Interfaces:** Produces module function `_status(sleeve: Sleeve, today: date, params: SleeveParams) -> str` returning `status -> next action`, and `_TIER_LABELS`.

- [ ] **Step 1: Failing tests.** In `test_first_tick_buys_the_tier_fund_and_parks_the_other_sleeve` replace the two log asserts with:

```python
assert "[spy] tier 3 (overperforming) = 3x UPRO (close 249.50, EMA100 " in caplog.text
assert "[qqq] tier 0 (weak) = SHV (close " in caplog.text
assert "MACD down) | NO POSITION -> buy SHV" in caplog.text
```

Add a parametrized `test_status_says_where_the_sleeve_stands_and_what_comes_next(sleeve, expected)` on `_status(sleeve, TODAY, P)` (funds SPY/SSO/UPRO, park SHV, buyback_dip 0.01):

| sleeve | expected |
|---|---|
| STOPPED, tier 2, sale_price 44.457760, stop_session 2025-01-10 | `STOPPED: sold at 44.46 on 2025-01-10, awaiting buy-back -> limit buy SSO at 44.01` |
| same, stop_session TODAY | `... -> limit buy SSO at 44.01 from the next session` |
| INVESTED, held=want QQQ, 9.461210, stop 498.10 | `INVESTED: 9.46 QQQ, stop 498.10 -> keep, place today's stop` |
| INVESTED, held QQQ, want QLD | `INVESTED: 9.46 QQQ, signal now wants QLD -> sell QQQ, then buy QLD` |
| PARKED, held=want SHV, 55.1 | `PARKED: 55.10 SHV -> keep` |
| PARKED, held SHV, want SSO | `PARKED: 55.10 SHV, signal now wants SSO -> sell SHV, then buy SSO` |
| FRESH, want UPRO | `NO POSITION -> buy UPRO` |

- [ ] **Step 2:** `uv run pytest tests/strategies/fallout_defensive_swing_leveraged -q` -> the new tests FAIL.
- [ ] **Step 3:** Implement `_status`; use it in the `self.log_info` of `_plan`. The buy-back limit is `buyback_limit(...)` rounded to cents down, as `_buy_back` does.
- [ ] **Step 4:** Same command -> all pass.
- [ ] **Step 5:** `git commit -m "feat: readable sleeve line in fallout_defensive_swing_leveraged"`

### Task 2: Order lines

**Files:** the source and test files above.

**Interfaces:** `self._purposes: dict[str, tuple[str, str]]`; `_send` gains `name: str, purpose: str` and a log suffix; the stop `submit_order` path in `_protect` logs and registers the same way.

- [ ] **Step 1: Failing tests** (drive them with `FillingBroker`, hooks dispatched as the existing tests do, or by calling the hook with a submitted order):
  - first tick: `[spy] ENTRY BUY sent: buy <q> UPRO, limit 100.01`
  - next tick: `[spy] STOP ORDER sent: sell <q> UPRO if price falls to 98.01`
  - price under the stop before a stop rests: `[spy] STOP EXIT sent: sell <q> UPRO, limit <l> (price already under stop 98.01)`
  - buy-back after a stop-out: `[spy] BUY-BACK sent: buy <q> UPRO, limit <l>`; a tier change: `[spy] SWITCH SELL sent: sell`
  - `on_filled_order` and `on_partially_filled_order` for a known id: `[spy] ENTRY BUY filled: buy <q> UPRO at <p>` / `partially filled`; unknown id: `filled buy <q> UPRO at <p>`
  - a rejected submit: no `sent:` line for it.
  - stop-out: `[spy] STOPPED OUT: sold <q> UPRO at <p>` (replaces `stop sale of`).
- [ ] **Step 2:** run the tests -> FAIL.
- [ ] **Step 3:** Implement. Delete `on_new_order` (it logged `submitted ...`). Register the purpose right after `submit_order` returns, before any wait.
- [ ] **Step 4:** run the tests -> all pass; then `uv run ruff check && uv run ruff format --check && uv run pyright && uv run pytest --cov && uv run interrogate -v`.
- [ ] **Step 5:** `git commit -m "feat: say why each order is sent in fallout_defensive_swing_leveraged"`
