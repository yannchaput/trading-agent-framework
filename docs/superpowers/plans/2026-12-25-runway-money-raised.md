# Runway: long-term investments and money raised — Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: superpowers:executing-plans. Steps use checkbox (`- [ ]`) syntax.

**Goal:** `runway_months` counts long-term investments, and every agent knows that money raised since the balance sheet is not in it.

**Architecture:** one new field in `sec.BALANCE_SHEET_TAGS` (the statement's period rule already drops a figure of another date), one new argument to `_runway_months`, one sentence in the shared `_FIGURES` prompt.

**Tech Stack:** Python 3.14, pytest. **Spec:** `docs/superpowers/specs/2026-12-25-runway-money-raised-design.md`

## Global Constraints

- A company without long-term investments keeps exactly the same fact sheet.
- Do not touch `BALANCE_SHEET_TAGS["cash"]`, `CASH_FLOW_TAGS` or `total_debt_sources` (bill_ackman's records depend on them).
- `_FIGURES` is also read by the no-news researcher, whose prompt must not mention news.

## Review Focus

- Long-term investments last reported in an older period: left out (Task 1).
- Both a securities tag and `LongTermInvestments` at the same date: counted once, never added (Task 1).
- Long-term investments reported as 0: not shown on the sheet (Task 2).
- Current liabilities above current assets, with investments: the investments fill the hole first (Task 2).
- The no-news researcher's prompt stays free of the word "news" (Task 3).

### Task 1: read the investments (`src/trading_agent_framework/fundamentals/sec.py`, `tests/fundamentals/test_sec.py`)

- [ ] Failing tests: the securities tag wins over `LongTermInvestments` at the same date; `LongTermInvestments` alone is read; a value from an older quarter is absent.
- [ ] Add `"long_term_investments"` to `BALANCE_SHEET_TAGS`, in this order: `MarketableSecuritiesNoncurrent`, `AvailableForSaleSecuritiesDebtSecuritiesNoncurrent`, `AvailableForSaleSecuritiesNoncurrent`, `DebtSecuritiesAvailableForSaleExcludingAccruedInterestNoncurrent`, `LongTermInvestments`.
- [ ] `uv run pytest tests/fundamentals tests/agents/tools` passes.

### Task 2: count them (`bull_bear/fundamentals.py`, `tests/strategies/bull_bear/test_bull_bear_fundamentals.py`)

- [ ] Failing tests: Global Blood Therapeutics at 2016-12-31 (149.769M, 15.515M, 50.058M) gives `long_term_investments_bn` 0.05 and a longer runway; liabilities above current assets use the investments; 0 is not shown.
- [ ] `_runway_months(flow_row, assets, liabilities, investments: float)`; `long_term_investments_bn` after `current_liabilities_bn`.

### Task 3: tell the agents (`bull_bear/prompts.py`, `tests/strategies/bull_bear/test_bull_bear_prompts.py`)

- [ ] Failing test: every prompt names `long_term_investments_bn` and says "Money raised after that balance sheet, such as a share sale, is not in runway_months and makes the real runway longer."
- [ ] Reword the `runway_months` lines of `_FIGURES`.

### Task 4: prove nothing else moved, then the gate

- [ ] Old and new fact-sheet fields on real cached filings: they differ only where long-term investments exist.
- [ ] Full quality gate, `/ponytail:ponytail-review`, commit.
