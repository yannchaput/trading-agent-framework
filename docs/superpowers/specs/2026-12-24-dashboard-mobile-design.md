# Dashboard on a phone: design

## Intent

Yann opens the dashboard on a Redmi Note (about 393 x 873 CSS px) to check the live P&L, the open positions and the
Janus tab. Today the open sidebar covers the page and the tables hide their figures. The dashboard must fit the phone
and be usable by touch.

## Decided by Yann

- Mobile first, usable at Redmi Note size.
- The figures matter most; plots stay where possible.
- The phone and the desktop show the same information: only the layout changes.
- One layout that adapts (approach A).
- Live is the default tab, on the phone and on the desktop.

## Goals

- At 393 px no page scrolls sideways; only a table scrolls inside itself.
- Live, Paper: cards, then open positions, then plots. Cards and the first position rows show without scrolling.
- Janus: cards, then the slices table, then plots.
- Backtesting and Models: every figure is reachable and readable.

## Non-goals

- No new, removed or recomputed figure. No change to the readers, `pnl.py` or the refresh timer.
- No phone detection, no second set of pages, no new dependency, no visual restyle.
- DNS, Google sign-in and firewall are separate TODO items.

## Approaches

| | What | Trade-off |
|---|---|---|
| **A. One adaptive layout (picked)** | Same code everywhere, blocks that reflow | Desktop also gets the new order of blocks and columns |
| B. Separate phone pages | Detect the phone, draw another page | Desktop untouched, but two versions that drift apart |
| C. CSS only | Media queries on the current pages | Cannot reorder or unpin table columns; depends on Streamlit internals |

A was picked because one set of code keeps the figures identical on both screens.

## Design

### Every page

- `app.py`: `initial_sidebar_state="auto"` (open on desktop, closed on a phone); `DEFAULT_PAGE = "Live"`.
- Card rows use `st.grid(n, min_column_width=140)` in place of `st.columns(n)`: n per row on desktop, two on the phone.
- `theme.py`: one media query for narrow screens, on our own `.metric-card` (less padding) and page padding/title size.
- The card's ⓘ opens on tap as well as on hover. Its text does not change.
- Charts: legends and margins must leave the plot most of the width, in particular `account_returns_chart`, whose
  130 px right margin is a third of the phone. The end-of-line labels keep their information.
- Swiping over a chart must scroll the page. Check it first with touch emulation; if a chart captures the swipe, turn
  off drag-to-zoom (`dragmode=False`). Zoom then stays available from the chart's toolbar.

### Live and Paper (`_pages/account.py`)

- Order: cards, notes about the cards, warnings about the figures, open positions, P&L plot, returns plot.
- Positions columns: Symbol (pinned), Unrealized, Unrealized %, Value, Qty, Avg cost, Price.

### Janus (`_pages/janus.py`)

- The two cards stay side by side on the phone.
- Slices columns: Strategy, Total value, Return, Max drawdown, Budget, Remaining cash. Strategy is not pinned: the
  longest name would take half the screen. The "Unallocated cash" row stays.

### Backtesting

- Scorecard: only Select and Strategy stay pinned. CAGR%, Sharpe, Sortino, Max DD% and Volatility% come right after
  them, then Run Date, Period and the rest. Strategy gets a bounded width so that figures show at 393 px.
- Run Detail: all card rows use the grid; the header's four blocks wrap two per row. The tabs keep their names and
  order.
- Side-by-Side: the metric comparison becomes one real table (a row per metric, a column per run, then SPY), so labels
  stay beside their values. Same metrics, same formats, same run date and SPY source notes.
- Agents sub-tab: the review list is shorter than 520 px on a phone, so the selected review is reachable.

### Models

- The headline cards use the grid. The summary's Model column is no longer pinned. Charts already stack.

## Checks

- Test first (`AppTest`) for: block order on Live, column order of the three tables, unpinned columns, the
  Side-by-Side table's values (with and without SPY), the ⓘ text still present.
- Existing tests that read cards through `at.columns` are adapted to the grid without weakening them.
- Screenshots at 393 x 873 and at 1440 px wide for every page, and `scrollWidth <= innerWidth` at 393 px.
  Live, Paper and Janus are checked with fake account data, so the check calls no broker.
- The project's full quality gate.
- Final check by Yann on the real phone.

## Left to the builder

Exact widths, paddings and breakpoints; how the ⓘ is made tappable (native help or an HTML `<details>`).
