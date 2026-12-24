# Diamonds: winners pay for a new stock Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** A pick with a free place is always bought at full size: the largest holdings are trimmed to pay for it.

**Architecture:** `build_sheet` gets the cash available and adds `trim` lines when the purchases cost more. The order desk does not change: it already sends trims before purchases and waits for live fills.

**Tech Stack:** Python 3.14, pytest.

**Spec:** `docs/superpowers/specs/2026-12-24-diamonds-winners-pay-design.md`

## Global Constraints

- Every number in a prompt comes from `DiamondsParams`. No new setting.
- No `noqa`, `type: ignore` or `pragma: no cover`. Google docstrings. Simple functions.
- Gate: ruff check, ruff format --check, pyright 0 errors, all tests pass, coverage >= 80%, interrogate >= 80%.
- No backtest is started: the user runs it.
- Commits end with `Co-Authored-By: Claude Opus 5.6 <noreply@anthropic.com>`.

Paths: `D` = `packages/strategies/src/trading_agent_strategies/diamonds`, `T` = `tests/strategies/diamonds`.

## Review Focus

- A sale on the same sheet already pays: nothing is trimmed (Task 1).
- A holding both above 22% and needed to pay: one `trim` line, not two (Task 1).
- A holding without a price: never trimmed, no division by zero (Task 1).
- Cash already below the 2% reserve (`spendable_cash()` negative): the trims also refill the reserve (Task 1).
- No purchase on the sheet: no trim, however low the cash (Task 1).

---

### Task 1: The largest holdings pay

**Files:**
- Modify: `D/sheet.py`, `D/agent_diamonds.py` (`_trade`)
- Test: `T/test_diamonds_sheet.py`, `T/test_diamonds_strategy.py`

**Interfaces:**
- Produces: `build_sheet(wanted, positions, prices, equity, cash: Decimal, params) -> list[SheetLine]`; `cash` is what purchases may spend before the sheet's own sales.

- [ ] **Step 1: Write the failing tests.** The `_sheet` helper gets `cash: int = 10_000`. Equity is 10,000 and a stock costs 10, so 1% is 10 shares.

```python
def _trims(lines: Mapping[str, SheetLine]) -> dict[str, int]:
    return {symbol: round(line.shares) for symbol, line in lines.items() if line.action == "trim"}


def test_the_largest_holdings_pay_for_a_new_stock_down_to_a_common_level() -> None:
    lines = _sheet({"A", "B", "C", "NEW"}, {"A": 160, "B": 140, "C": 100}, cash=580)

    assert (_trims(lines), lines["NEW"].shares) == ({"A": 30, "B": 10}, 98)  # 400 are missing: both go to 13%


def test_nothing_is_trimmed_when_a_sale_pays() -> None:
    assert _trims(_sheet({"A", "NEW"}, {"A": 160, "OLD": 100}, cash=0)) == {}


def test_nothing_is_trimmed_without_a_purchase() -> None:
    assert _trims(_sheet({"A"}, {"A": 160}, cash=-300)) == {}


def test_a_holding_is_never_trimmed_below_a_full_position() -> None:
    lines = _sheet({"A", "B", "NEW"}, {"A": 120, "B": 50}, cash=0)

    assert _trims(lines) == {"A": 22}


def test_a_winner_above_the_band_is_trimmed_once_and_further_when_it_must_pay() -> None:
    assert _trims(_sheet({"A", "NEW"}, {"A": 250}, cash=0)) == {"A": 98}  # not 50, its trim to 20%


def test_the_trims_also_refill_the_cash_reserve() -> None:
    assert _trims(_sheet({"A", "NEW"}, {"A": 215}, cash=-100)) == {"A": 108}


def test_a_holding_without_a_price_does_not_pay() -> None:
    assert _trims(_sheet({"A", "HALTED", "NEW"}, {"A": 160, "HALTED": 200}, {"HALTED": 0}, cash=580)) == {"A": 40}
```

In `T/test_diamonds_strategy.py`, `test_a_large_holding_pays_for_a_new_stock`: `HELD` has 42 shares at 50 (21%), cash and buying power 300, portfolio 10,000. The researcher keeps `HELD` and picks `ACME`; the trader buys `ACME` after selling 17.6 `HELD`. Assert the orders are `[("sell", "HELD"), ("buy", "ACME")]` with quantities 17.6 and 19.6 (tolerance 0.001).

- [ ] **Step 2: Run them.** `uv run --no-sync pytest T/test_diamonds_sheet.py T/test_diamonds_strategy.py -q`. Expected: the new tests FAIL (`unexpected keyword argument 'cash'`, no `HELD` sale).

- [ ] **Step 3: Implement.** In `sheet.py`, a pure helper, then its use in `build_sheet`:

```python
def _common_level(weights: Iterable[float], missing: float, floor: float) -> float:
    """The weight to bring the largest holdings down to, so that together they free `missing`; never below `floor`."""
    largest = sorted(weights, reverse=True)
    level = floor
    for count, following in enumerate([*largest[1:], floor], start=1):
        level = (sum(largest[:count]) - missing) / count
        if level >= following:
            break
    return max(level, floor)
```

`build_sheet`: the target of a kept holding is `max_weight` when it is above the band, else its current weight. `missing` = purchases − `cash` − sales, all as shares of equity, where sales include the trims to `max_weight`. When there are purchases and `missing > 0`, every kept holding whose target is above `_common_level(targets above slot_weight, missing, slot_weight)` gets that level as target. A holding whose target is below its current weight becomes a `trim` line. In `_trade`, pass `self.spendable_cash()`.

- [ ] **Step 4: Run the whole folder.** `uv run --no-sync pytest T -q`. Expected: all pass.
- [ ] **Step 5: Commit** `fix(diamonds): the largest holdings pay for a new stock`

### Task 2: Tell the agents and the design record

**Files:**
- Modify: `D/prompts.py`, `D/CLAUDE.md`, `docs/superpowers/specs/2026-12-22-diamonds-in-the-rough-design.md` (row "size of a purchase")
- Test: `T/test_diamonds_prompts.py`

- [ ] **Step 1: Write the failing test**

```python
def test_both_agents_know_that_the_largest_holdings_pay() -> None:
    assert "code trims the largest holdings to pay" in researcher_prompt(DiamondsParams())
    assert "pays for a new stock" in trader_prompt(DiamondsParams())
```

- [ ] **Step 2: Run it.** `uv run --no-sync pytest T/test_diamonds_prompts.py -q`. Expected: FAIL.
- [ ] **Step 3: Change the texts.**
  - Researcher, after "a new stock needs a sale.": "A free place can always be filled: when cash is short, code trims the largest holdings to pay."
  - Trader, trim line: "You cannot refuse a trim: the stock has grown above {max_weight}, or it is one of the largest and pays for a new stock."
  - `CLAUDE.md`, sizing bullet: winners pay, because otherwise they leave a free place without cash and every pick is refused; the largest and not the weakest, which would sell stocks just before they recover.
  - Old spec, purchase size: "9.8%; when cash is short the largest holdings are trimmed to pay (2026-12-24)".
- [ ] **Step 4: Run the folder, then the full gate.** `uv run --no-sync pytest T -q`, then ruff, pyright, all tests with coverage, interrogate. Expected: all pass.
- [ ] **Step 5: Review and commit.** `/ponytail:ponytail-review` on the staged changes, fix the "Must fix", then commit `docs(diamonds): winners pay for a new stock`.
