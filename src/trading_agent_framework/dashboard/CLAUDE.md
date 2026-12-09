# dashboard/ -- Streamlit app

> Nested `CLAUDE.md`; project-wide rules are in the root `CLAUDE.md`. Paths are relative to `src/trading_agent_framework/` unless they start with `tests/`, `scripts/`, `docs/` or `packages/`.

## Decisions

- **Readers are Streamlit-free** (`account_reader.py`, `tastytrade_reader.py`, `benchmark_reader.py`, `reviews_reader.py`, `reader.py`) and `pnl.py` is pure; pages and `components/` only render.
- **Everything is read-only except**: `description.json` (Backtesting's dialog, Models sidebar box) and the Decision/Regime tags in `settings.json` (`reader.save_decision`/`save_regime`).
- **Live/Paper read an account with keys parsed by `dotenv_values`, never `load_dotenv`**, so no key reaches `os.environ`. A strategy appears in the picker only if its env file sets `DASHBOARD_DISPLAY=true` (hidden by default, so a retired strategy needs no API call). The caption says which account the keys hit and warns when that is not the tab's mode.
- **P&L is replayed from fills at average cost** (`AverageCostBook`, shared with `reader.load_session_pnl`). Alpaca's `unrealized_pl` is used only for a position the fills do not explain, because Alpaca re-bases overnight positions (FIFO) and Total must keep one cost basis. `realized + unrealized` is NOT a day's P&L (a flow plus a level): the chart plots `change` (realized plus the move of the unrealized level since the previous close).
- **Alpaca's portfolio history labels a close with the NEXT day's date**, and its `profit_loss` counts deposits as gains; `fetch_equity_closes` shifts the labels back one day.
- **Tastytrade**: from `/transactions` only `Dividend` and `Fee` money-movement sub-types count (deposits share the type); other sub-types are listed in the page warning (`AccountPnl.ignored`). Equity comes from EOD `/balance-snapshots` rows only. Unrealized is computed from the fee-less average open price (it differs from the page's by fees). Daily closes stay Alpaca's.
- **The returns plot divides by the equity at the previous close** over the whole history, then cuts to the window, so the first day keeps a base. SPY comes from `YahooDailyBars` (the backtests' own consolidated, dividend-adjusted closes), not the IEX closes behind the fills' unrealized P&L.
- **Allocation chart** stacks to exactly 100%: positions and cash from the ledger, only the sleeve rebuilt from fills priced with Yahoo's dividend-adjusted closes (the column the backtest filled on) and capped at the ledger's positions. It replaced peak-at-cost bars, which overstated stock share because winners' cost lags market value.
- **Run Detail**: the Agents sub-tab exists only for a run with `reviews.jsonl` (wins) or `runs.jsonl`; columns are the keys found in the file, hard-coding nothing since the schemas differ. The drawdown and monthly heatmap take the run's `budget` (first drawdown peak, as in `backtesting/metrics.py`). The universe line says "today's list" for any run without `parameters.universe.mode == "point_in_time"`.
- **Theme** is `cli.THEME_ARGS` (`--theme.*` flags, since `.streamlit/config.toml` would be read from the cwd) plus `charts.CHART_TEMPLATE`; never `plotly_white`. The benchmark directory is `--benchmark-dir`, no env var.
- **Testing**: `AppTest.switch_page` cannot reach callable pages; page tests use `AppTest.from_function`, and tabs are checked via `app.NAV_PAGES`.
- **Janus**: a strategy in the mode's Janus config is read from the ledger (its slice), not the account; a broken config falls back to standalone reading and shows the error.
