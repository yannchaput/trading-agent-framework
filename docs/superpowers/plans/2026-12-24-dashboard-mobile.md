# Dashboard on a phone: Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** The dashboard fits a Redmi Note (393 x 873 CSS px) and is usable by touch, with the same figures as on the desktop.

**Architecture:** One layout for both screens. Cards go in `st.grid`, which wraps by itself; tables are reordered and unpinned; one media query trims our own CSS. Readers and `pnl.py` are untouched.

**Tech Stack:** Python 3.14, Streamlit 1.68, Plotly, pandas, `streamlit.testing.v1.AppTest`.

**Spec:** `docs/superpowers/specs/2026-12-24-dashboard-mobile-design.md`

## Global Constraints

- Same information on phone and desktop: no figure added, removed or recomputed.
- No phone detection, no new dependency, no visual restyle.
- At 393 px no page scrolls sideways; only a table scrolls inside itself.
- Live is the default tab.
- No test may reach a broker or the network. The app's default page reads real accounts from now on.
- Never lower a gate; adapt a test to the new layout without weakening what it checks.
- Work in `.worktrees/dashboard-mobile` on `feat/dashboard-mobile`. No push without the user's go-ahead.

Already measured in a throwaway app: `st.grid(4, min_column_width=140)` gives two cards per row at 393 px, `<details>`
survives `st.markdown`, a swipe on a chart with Plotly's default drag mode scrolls the page by 0 px and with
`dragmode=False` it scrolls normally.

## Review Focus

- Two runs of one strategy compared side by side: both columns appear (duplicate column names crash a dataframe). Task 3.
- `uv run pytest` in the main checkout, which holds real env files: no broker call. Task 1.
- An account with positions but no fill history: positions and the "No fill history" note both show. Task 2.
- A card help text with blank lines: the card stays one HTML block. Task 1.
- An account with a mismatch warning: the warning is read before the positions it is about. Task 2.

---

### Task 1: Page frame, cards and charts

**Files:**
- Modify: `src/trading_agent_framework/dashboard/app.py`, `theme.py`, `components/metric_cards.py`, `components/charts.py`
- Test: `tests/dashboard/test_app_smoke.py`, `test_metric_card.py`, `test_header_card.py`, `test_dark_theme.py`, `test_account_returns_chart.py`

**Interfaces:**
- Produces: `card_grid(columns: int)` in `components/metric_cards.py`, returns `st.grid(columns, min_column_width=140)`; used as `with card_grid(4): render_metric_card(...)`.

- [ ] **Step 1: Keep the tests off the brokers.** In `test_app_smoke.py`:
  - the `run_dir` fixture also does `monkeypatch.setattr(account_reader, "default_env_dir", lambda: tmp_path / "env")` (that folder does not exist, so no strategy is listed);
  - a self-contained `_backtesting_script()` that calls `page_backtesting()`; `_detail_page`, the slippage-column test and the Backtesting sidebar test use `AppTest.from_function(_backtesting_script, ...)` instead of `from_file(APP_PATH)`;
  - `test_backtesting_is_the_default_tab_with_its_sidebar` becomes `test_backtesting_opens_on_the_scorecard_with_its_sidebar`, same assertions.
  Run `uv run pytest -q tests/dashboard/test_app_smoke.py`: PASS before any source change.

- [ ] **Step 2: Write the failing tests**

```python
# test_app_smoke.py: in test_nav_has_janus_tab
assert app.DEFAULT_PAGE == "Live"

def test_the_app_opens_on_live(run_dir: Path) -> None:
    at = AppTest.from_file(str(APP_PATH), default_timeout=30).run()
    assert not at.exception
    assert [title.value for title in at.title] == ["Live"]

# test_metric_card.py: the two help tests keep their title="..." assertions and add
assert "<details" in html and "<summary" in html          # opens on tap
assert html.count("first&#10;&#10;second&#10;third") == 2  # hover title and tapped text (multi-line test)

# test_dark_theme.py
def test_a_swipe_over_a_chart_scrolls_the_page() -> None:
    assert charts.CHART_TEMPLATE.layout.dragmode is False

# test_account_returns_chart.py: replaces the "top right"/"bottom right" expectation
assert (spy.textposition, strategy.textposition) == ("top left", "bottom left")

def test_the_plot_keeps_the_width_of_a_phone() -> None:
    assert account_returns_chart(ROWS).layout.margin.r <= 20
```

- [ ] **Step 3: Run them, check they fail** for the expected reason: `uv run pytest -q tests/dashboard`

- [ ] **Step 4: Implement**
  - `app.py`: `DEFAULT_PAGE = "Live"`, `initial_sidebar_state="auto"`, module docstring if it names a default.
  - `charts.py`: `_template_layout.dragmode = False`, with a one-line comment giving the reason (Plotly's drag-to-zoom swallows a finger's swipe; zoom stays in the toolbar). `account_returns_chart`: `margin.r=20`, text positions `top left` / `bottom left`.
  - `metric_cards.py`: `card_grid`; the ⓘ becomes `<details class="help"><summary title="{tip}">ⓘ</summary>{tip}</details>` inside the label, still one line of HTML; `render_header_card` uses `card_grid(4)` with one `grid.cell()` per former column.
  - `theme.py`: `.metric-card details` inline, no list marker, opened text in normal case, left-aligned, `white-space: pre-line`; `@media (max-width: 640px)`: `.metric-card` padding 10px 8px and value 1.15rem, `h1` 1.75rem, main block top padding 3.75rem.

- [ ] **Step 5: Run** `uv run pytest -q tests/dashboard`: all pass.
- [ ] **Step 6: Commit** `feat(dashboard): Live opens first and the frame fits a phone`

### Task 2: Live, Paper and Janus

**Files:**
- Modify: `_pages/account.py`, `_pages/janus.py`
- Test: `tests/dashboard/test_account_page.py`, `test_janus_page.py`

**Interfaces:**
- Consumes: `card_grid(columns: int)`.

- [ ] **Step 1: Write the failing tests**

```python
# test_account_page.py
def _kinds(at: AppTest) -> list[str]:
    return [element.type for element in at.main]

def test_the_positions_come_before_the_plots(env_dir, monkeypatch) -> None:
    at, _ = _run(_live_script, monkeypatch, PNL)
    kinds = _kinds(at)
    assert kinds.index("dataframe") < kinds.index("plotly_chart")

def test_the_positions_table_starts_with_the_result(env_dir, monkeypatch) -> None:
    at, _ = _run(_live_script, monkeypatch, PNL)
    assert list(at.dataframe[0].value.columns) == ["symbol", "unrealized_pl", "unrealized_plpc", "market_value", "qty", "avg_entry_price", "current_price"]
    assert json.loads(at.dataframe[0].proto.columns)["symbol"]["pinned"] is True

def test_a_warning_about_the_figures_comes_before_the_positions(env_dir, monkeypatch) -> None:
    at, _ = _run(_live_script, monkeypatch, replace(PNL, unpriced=["AAA"]))
    kinds = _kinds(at)
    assert kinds.index("warning") < kinds.index("dataframe")

def test_positions_without_a_fill_history_still_show(env_dir, monkeypatch) -> None:
    at, _ = _run(_live_script, monkeypatch, replace(PNL, days=[], realized_total=0.0))
    assert not at.exception
    assert at.dataframe[0].value["symbol"].tolist() == ["AAA"]
    assert any("No fill history" in info.value for info in at.info)

# test_janus_page.py: in test_page_janus_renders_rows
assert list(table.columns) == ["strategy", "value", "return_pct", "max_drawdown_pct", "budget", "cash"]
```

  `test_the_account_value_is_the_first_card` reads its four cards from the `metric-card` markdown elements instead of `at.columns`, same assertions.

- [ ] **Step 2: Run them, check they fail**
- [ ] **Step 3: Implement.** `_render_metrics` and the two Janus cards use `card_grid`. `page_account` calls: metrics, captions, `_problems` warning, `_render_positions`, then the P&L plot with its caption (or the "No fill history" info) and `_render_returns`. The columns are ordered on the frame itself; `symbol` gets `pinned=True`; the Janus strategy is not pinned.
- [ ] **Step 4: Run** `uv run pytest -q tests/dashboard`: all pass.
- [ ] **Step 5: Commit** `feat(dashboard): positions and slices before the plots, results first`

### Task 3: Backtesting and Models

**Files:**
- Modify: `_pages/scorecard.py`, `_pages/detail.py`, `_pages/side_by_side.py`, `_pages/models.py`, `components/tables.py`, `theme.py`
- Test: `tests/dashboard/test_scorecard_page.py`, `test_side_by_side_page.py`, `test_models_page.py`

**Interfaces:**
- Consumes: `card_grid(columns: int)`.
- Produces: `_metrics_frame(runs, spy_metrics, benchmark_label, benchmark_run) -> pd.DataFrame` in `side_by_side.py`: text cells, first column `Metric`, one column per run named `"{strategy_name} ({run_ts})"` (unique), then `benchmark_label` when `spy_metrics` is not None. First row `Run date` (the SPY cell says `as in {benchmark_run}`), then the eight metrics of `metrics_spec` in today's order and format.

- [ ] **Step 1: Write the failing tests**

```python
# test_scorecard_page.py
assert pinned == {"Select", "Strategy"}      # was also "Run Date"
def test_the_results_come_right_after_the_strategy(logs) -> None:
    ...  # columns of at.dataframe[0].value
    assert columns[:8] == ["Select", "Strategy", "CAGR%", "Sharpe", "Sortino", "Max DD%", "Volatility%", "Run Date"]

# test_side_by_side_page.py: the two SPY-column tests read at.dataframe[0].value instead of markdown
assert table.loc[table["Metric"] == "CAGR%"].iloc[0, 1:].tolist() == ["50.00%", "25.00%"]   # run, SPY
assert "SPY" not in table.columns                                                            # without a benchmark

def test_two_runs_of_one_strategy_keep_their_own_columns(tmp_path) -> None:
    # same strategy, same day, two times: 2026-06-22_194053 and 2026-06-22_201500
    assert len(table.columns) == 3 and table.columns.is_unique

# test_models_page.py: the summary-table test, renamed, same width/label assertions
assert not columns["Model"].get("pinned")
```

  `_write_run` gets an optional `stamp` parameter for the second run.

- [ ] **Step 2: Run them, check they fail**
- [ ] **Step 3: Implement**
  - Scorecard: row keys in the tested order, the rest unchanged (Broker stays left of Slippage fee); `Select` `width=60`, `Strategy` `width=130`.
  - Detail: the five metric rows use `card_grid`.
  - Side-by-Side: one `st.dataframe(_metrics_frame(...), hide_index=True, width="stretch")`; `column_config` labels each run column with its strategy name and pins `Metric`. The winner summary is untouched.
  - Models: `_render_headline_cards` uses `card_grid`; `Model` loses `pinned`.
  - Agents: the review list container gets `key="agents_review_list"`; the narrow media query caps it at 220px.
- [ ] **Step 4: Run** `uv run pytest -q tests/dashboard`: all pass.
- [ ] **Step 5: Commit** `feat(dashboard): backtesting and models tables show their figures on a phone`

### Task 4: Check on a phone-sized screen, document, gate

**Files:**
- Modify: `src/trading_agent_framework/dashboard/CLAUDE.md`, `README.md`, and whatever the screenshots show broken

- [ ] **Step 1: Fake preview.** In the session scratchpad (not the repo), a script that patches `account_reader` and `janus_reader` with made-up figures (long strategy names, 8 positions, one mismatch, 60 days, 3 slices), then runs the app; its working directory holds copies of four real runs from `logs/`, two of one strategy and one with `reviews.jsonl`. Bind it to 127.0.0.1.
- [ ] **Step 2: Look at every page and Run Detail sub-tab** at 393 x 873 with touch, and at 1440 x 900. Check at 393 px:
  - `document.documentElement.scrollWidth <= innerWidth`;
  - sidebar closed at 393, open at 1440;
  - Live: the first position rows are on the first screen;
  - ⓘ opens on tap, and a swipe over a chart moves the page;
  - no legend covers a line: where one does, use `allocation_chart`'s legend (horizontal, above the plot).
  Fix what fails, with a test when the fix is in Python.
- [ ] **Step 3: Document.** `dashboard/CLAUDE.md`, one bullet: one layout for phone and desktop, same figures on both; cards go through `card_grid`; `dragmode=False` in `CHART_TEMPLATE` because drag-to-zoom swallows a swipe; tests that boot `app.py` must patch `default_env_dir`, since Live is the default. `README.md`: the dashboard opens on Live and adapts to a phone.
- [ ] **Step 4: Full gate**, independent checks run at the same time: `ruff check`, `ruff format --check`, `pyright`, `interrogate -v`, `pytest --cov`. All meet the project's thresholds.
- [ ] **Step 5: Final review.** `/simplify` first if the diff is over about 300 lines or 10 files, then stage and run `/ponytail:ponytail-review`; fix every "Must fix", re-run the gate.
- [ ] **Step 6: Commit** `docs(dashboard): one layout for phone and desktop`, then ask the user to check on the real phone before any push.
