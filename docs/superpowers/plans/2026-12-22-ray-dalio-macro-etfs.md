# ray_dalio macro ETFs Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Replace `ray_dalio`'s 53 leveraged ETFs with 21 plain macro ETFs plus SHV, and give its agents price trends and the current portfolio.

**Architecture:** Same graph (three analysts in parallel, disagreement, code rebalance). `prompts.py` gets a new universe and rules. A new pure module turns daily closes into one label per ETF. The strategy computes labels and holdings before the graph starts and passes them in the state.

**Tech Stack:** Python 3.14, LangGraph, pytest, uv.

**Spec:** `docs/superpowers/specs/2026-12-21-ray-dalio-macro-etfs-design.md`

## Global Constraints

- Universe, in this order: SPY QQQ IWM VNQ EEM FXI TLT IEF TIP GLD DBC UUP HYG EMB XLP XLV XLU XLE EWJ INDA DBA SHV.
- No leverage or inverse funds, stops, volatility targeting, regime overlay or equal-weight code. Decisions stay daily.
- Unchanged: `submit_basket` checks, 3% band, `MIN_POSITIONS = 3`, no order tool for any agent, parallel analysts.
- Prompts: no absolutes such as "no material risk"; the holdings are shown to the disagreement agent only.
- No wall-clock time: "today" comes from `self.clock.now()` in `MARKET_TZ`.
- No `noqa`, `type: ignore` or lowered gate. Never `git add` anything under `docs/`.
- Paths: `RD` = `packages/strategies/src/trading_agent_strategies/ray_dalio`, `T` = `tests/strategies/ray_dalio`.

## Review Focus

1. An ETF with no bars, or whose fetch fails: labelled "no price history", the session still runs (Task 2).
2. Fewer than 200 closes: "no price history", never an average over a shorter window (Task 2).
3. First session with an empty account: holdings is `{}` and the graph runs (Task 2).
4. An account still holding an old leveraged fund (TQQQ): sold by the first accepted basket (Task 1).
5. An agent submits an old ticker from memory: refused, naming the ticker (Task 1).

---

### Task 1: Universe and prompts

**Files:** Modify `RD/prompts.py`, `RD/basket.py` (docstring), `RD/__init__.py` (docstring); Test `T/test_prompts.py`, `T/test_basket.py`, `T/test_ray_dalio_strategy.py`

**Interfaces:** Produces `UNIVERSE: dict[str, str]` (22), `DIVERSIFICATION_RULE: str` (replaces `LEVERAGE_RULE`). `CONTEXT` keeps `universe`, `min_positions`, `data_expectation`; `leverage_expectation` becomes `basket_expectation`.

- [ ] **Step 1: Write the failing tests.** In `test_prompts.py`, delete the 54-symbol, misread-fund, inverse-fund and leverage-rule tests and add:

```python
def test_universe_is_the_official_etfs_plus_nine_with_shv_last():
    official = {"SPY", "QQQ", "IWM", "VNQ", "EEM", "FXI", "TLT", "IEF", "TIP", "GLD", "DBC", "UUP", "SHV"}
    added = {"HYG", "EMB", "XLP", "XLV", "XLU", "XLE", "EWJ", "INDA", "DBA"}
    assert set(UNIVERSE) == official | added and list(UNIVERSE)[-1] == "SHV"

def test_nothing_the_agents_read_mentions_leverage():
    texts = [*SYSTEM_PROMPTS.values(), *TASK_PROMPTS.values(), *_context_strings()]
    for word in ("leverage", "3x", "2x", "inverse", "TQQQ", "UPRO", "TMF"):
        assert all(word.lower() not in text.lower() for text in texts), word

def test_analysts_are_asked_to_expose_weak_assumptions():
    assert all("weak assumptions" in SYSTEM_PROMPTS[name] for name in ANALYSTS)

def test_the_disagreement_agent_has_the_official_traders_duties():
    text = SYSTEM_PROMPTS[DISAGREEMENT]
    assert "override" in text and "variable weights" in text
    for sleeve in ("growth", "duration", "inflation", "currency", "defensive"):
        assert sleeve in text, sleeve
```

In the other two files swap symbols: TQQQ→SPY, UPRO→GLD, TMF→TLT, SOXL→XLE. Then add to `test_basket.py`:

```python
def test_an_old_leveraged_ticker_is_refused_by_name():
    assert "TQQQ" in str(basket_problem({"TQQQ": 0.4, "GLD": 0.3, "SHV": 0.3}))
```

and to `test_ray_dalio_strategy.py` (add `| {"TQQQ": Decimal(50)}` to the fake `last_prices`):

```python
def test_a_leveraged_fund_left_from_the_old_version_is_sold(tmp_path, monkeypatch):
    strategy, agents = _strategy(tmp_path, monkeypatch, held={"TQQQ": 40})
    strategy.initialize()
    agents[DISAGREEMENT].script = _submits({"SPY": 0.4, "GLD": 0.3, "SHV": 0.3})
    strategy.on_trading_iteration()
    assert _sold(strategy) == {"TQQQ"}
```

- [ ] **Step 2: Run** `uv run pytest tests/strategies/ray_dalio -q`. Expected: the new tests FAIL.
- [ ] **Step 3: Implement.** Rewrite `prompts.py`: source credit now names `ai_trading_team_ray_dalio_idea_meritocracy.py`; each ETF gets a one-line description of what it holds (issuer included). Adapt the official prompts to our tool names. The rule every agent reads:

```python
DIVERSIFICATION_RULE = (
    "Build a diversified macro basket, not a bet on one ETF. Use only symbols from the universe in the context and read "
    "what each fund holds there, never from memory. Hold at least three positions; SHV may count as one when the evidence is weak."
)
```

The disagreement prompt adds: justify any override of an analyst; use variable weights; diversify across growth, duration, inflation/commodities, international/currency and defensive sleeves when the evidence supports it. Example basket: `{"SPY": 0.35, "IEF": 0.25, "GLD": 0.20, "SHV": 0.20}`.
- [ ] **Step 4: Run** the same command. Expected: PASS.
- [ ] **Step 5: Commit** `feat(ray-dalio): trade plain macro ETFs instead of leveraged funds`

### Task 2: Trends and holdings for the agents

**Files:** Create `RD/trends.py`, `T/test_trends.py`; Modify `RD/agent_ray_dalio.py`, `RD/prompts.py`; Test `T/test_ray_dalio_strategy.py`, `T/test_prompts.py`

**Interfaces:**
- Consumes: `GateBars(fetch, today=, warn=).load(universe, held) -> dict[str, DailySeries]` (completed sessions only, skips a symbol on `BrokerError`), `compute_return_from_prices(closes, 63)`, `Rebalancer.current_weights() -> dict[str, float]` (SHV left out).
- Produces: `trend_label(closes: Sequence[float]) -> str`; state slots `trends: dict[str, str]` (every agent) and `holdings: dict[str, float]` (disagreement only), both rendered in the agent's context under those names.

- [ ] **Step 1: Write the failing tests.** `test_trends.py`:

```python
def test_labels():
    rising, falling = [float(i) for i in range(1, 251)], [float(i) for i in range(250, 0, -1)]
    assert trend_label(rising) == "above its 200-day average, up over 3 months"
    assert trend_label(falling) == "below its 200-day average, down over 3 months"
    assert trend_label([*rising[:-1], 180.0]) == "above its 200-day average, down over 3 months"  # average ~150, 187 three months ago

def test_too_little_history_has_no_label():
    assert trend_label([]) == trend_label([1.0] * 199) == "no price history"
    assert trend_label([1.0] * 200) != "no price history"
```

In `test_ray_dalio_strategy.py`, give the fake broker `bar_frames["SPY"] = make_bars_frame(range(1, 251), start=et(2025, 1, 1))` and test, one behaviour each:
  - every agent's context has `trends` for all symbols but SHV; `trends["SPY"]` is the rising label and a symbol without bars reads "no price history";
  - a bar dated today (the fake clock's 2026-09-14) does not change the label;
  - `holdings` is `{"TLT": 0.2}` for the disagreement agent with 40 TLT held, `{}` with an empty account, and absent from every analyst's context;
  - update `test_an_iteration_runs_analysts_then_disagreement` to the new contexts.

In `test_prompts.py`: all four system prompts mention `trends`; only the disagreement one mentions `holdings`.
- [ ] **Step 2: Run** `uv run pytest tests/strategies/ray_dalio -q`. Expected: FAIL (`trends` module missing).
- [ ] **Step 3: Implement** `trend_label` (last close against the mean of the last 200; "up" only when the 63-session return is above 0). In `on_trading_iteration`, compute both slots on the strategy thread before `graph.invoke`. `_node`'s `upstream` for analysts is `("trends",)`, for disagreement `("trends", "holdings", *_DEBATE)`. Prompt lines: all agents, "`trends` gives each ETF's price trend, computed from completed sessions; weigh it with the macro evidence."; disagreement, "`holdings` is the current portfolio as fractions, without SHV; change a position when the evidence changed, and say what changed."
- [ ] **Step 4: Run** the same command. Expected: PASS.
- [ ] **Step 5: Commit** `feat(ray-dalio): show the agents price trends and the current portfolio`

### Task 3: Documentation and full gate

**Files:** Modify `RD/CLAUDE.md`, `README.md` (ray_dalio section), docstrings in `RD/agent_ray_dalio.py`, `build_ray_dalio` docstring in `builders.py`

- [ ] **Step 1:** Update the text: plain macro ETFs, four agents, code trades the basket (the README still describes a trader agent). In `RD/CLAUDE.md` drop the leverage notes and add three decisions with their reason: why macro ETFs and not stocks; why trends are labels computed by code; why only the disagreement agent sees holdings. Add the gotcha: DBC, UUP and DBA are partnerships, exempt from the 10% US withholding on non-US residents' sales only while Alpaca flags them `ptp_with_exception`: re-check before live.
- [ ] **Step 2:** `grep -rniE "leverag|TQQQ" packages/strategies/src/trading_agent_strategies/ray_dalio`. Expected: no output.
- [ ] **Step 3: Run the gate:** `uv run ruff check`, `uv run ruff format --check`, `uv run pyright`, `uv run interrogate -v`, `uv run pytest --cov`. Expected: all pass, coverage and docstrings at least 80%.
- [ ] **Step 4:** Stage, run `/ponytail:ponytail-review`, fix every "Must fix", re-run the gate, commit `docs(ray-dalio): describe the macro ETF strategy`. No push or PR without the user's go-ahead.
