# trading-agent-framework

A trading agent harness managing runtime, the broker layer, agent layer, memory etc.

## 👷 Commands

| Goal | Commands |
| --- | --- |
| Sync dependencies (development) | `uv sync --all-packages --extra dashboard` installs the core, the optional `trading-agent-strategies` package (`packages/strategies/`) and the dashboard (what CI runs). Strategies are found through entry points, so `agent` needs that package installed; a later plain `uv run ...` keeps it |
| Sync the core only | `uv sync` is an exact sync: it installs the core without strategies and REMOVES the strategies package (and the dashboard extra) if installed. Don't run it while live or paper strategies use this `.venv` |
| Sync the strategies package only | `uv sync --package trading-agent-strategies` |
| Sync with the dashboard extra | `uv sync --extra dashboard` (core and dashboard, no strategies) |
| Upgrade dependencies | `uv lock --upgrade` then `uv sync --all-packages --extra dashboard` to install them in .venv. |
| Upgrade uv | `uv self update` |
| Build the core package | `uv build` builds only the root package (`trading-agent-framework`: sdist and wheel in `dist/`) |
| Build the strategies package | `uv build --package trading-agent-strategies` |
| Build both packages | `uv build --all-packages` |
| Run a strategy | `uv run agent <strategy_name> <trading_mode>` (backtesting only: `--window <PredefinedWindow value>`, e.g. `uv run agent --window 2y_latest bull_bear backtesting`, replaces the strategy's default window; or `--start YYYY-MM-DD --end YYYY-MM-DD` for exact dates) or `uv run poe <script_name>` where script name is defined in `pyproject.tom` |
| Run strategies on one shared Alpaca account | `uv run agent --janus <strategy_name> <live\|paper>` (see [Janus](#-janus-several-strategies-on-one-alpaca-account)); `--standalone` is the default |
| Run the dashboard | `uv run dashboard` or `uv run poe dashboard` |
| Run a batch | `uv run batch-universe` or `uv run poe batch-universe` (needs the strategies package installed) |
| Run the ruff linter | `uv run ruff check` |
| Run unit tests | `uv run pytest` |
| Run code coverage and view the report | `coverage run -m pytest` and `coverage report` |
| Display dependency tree | `uv tree` |
| List outdated package | `uv tree --outdated` and `uv tree --outdated --depth=1` |
| Test upgrade of a package | `uv lock --upgrade-package <package>`, `git diff uv.lock` to see the changes, `git restore uv.lock` in case of failures |
| Identify conflict on a package | `uv tree --invert <culprit>` |

## Naming convention

Strategy- and mode-specific env files follow:

```bash
env/.env.{strategy_name}.{live|paper|backtesting}
```

For example, a strategy named `momentum` running in paper mode reads from
`env/.env.momentum.paper`. `{strategy_name}` should match the `strategy_name` you
pass to `load_strategy_env`, and the mode suffix must be one of the three values in
`trading_agent_framework.config.env.TRADING_MODES`: `live`, `paper`, `backtesting`.

## Resolution order

`trading_agent_framework.config.env.resolve_env_file` (called by
`load_strategy_env`) looks for the first file that exists, in this order:

1. `env/.env.{strategy_name}.{trading_mode}` -- the strategy- and mode-specific file.
2. `env/.env` -- a shared fallback for all strategies/modes.
3. `.env` at the repository root -- a last-resort fallback.

The first candidate found is loaded (via `python-dotenv`, with `override=True`) and
its path is returned. If none of the three exist, `load_strategy_env` raises
`ConfigurationError`.

## Getting started

Copy `.env.example` to a strategy- and mode-specific file (or to `env/.env` for a
shared default) and fill in real values:

```bash
cp env/.env.example env/.env.momentum.paper
```

Never commit the copy -- it is already covered by the `env/.env.*` gitignore
pattern, so a plain `git add` will not pick it up.

## ✏️ Environment variables

| Variables | Used by | Required when |
| --- | --- | --- |
| `BROKER`, `BROKER_API_IS_PAPER` | broker factory | optional (`alpaca`, `true`) |
| `ALPACA_API_KEY`, `ALPACA_API_SECRET` | Alpaca trading | `BROKER=alpaca`, paper/live |
| `BROKER_ALLOW_SHORT` | broker factory (ignored under Janus, whose config decides) | `true` to let the strategy sell short; Alpaca or Tastytrade, not IBKR; `false` by default |
| `IBKR_HOST`, `IBKR_PORT`, `IBKR_CLIENT_ID` | IBKR trading | `BROKER=ibkr` (all have defaults) |
| `TASTYTRADE_CLIENT_SECRET`, `TASTYTRADE_REFRESH_TOKEN`, `TASTYTRADE_ACCOUNT_NUMBER` | Tastytrade trading | `BROKER=tastytrade`, live |
| `ALPACA_DATA_API_KEY`, `ALPACA_DATA_API_SECRET`, `ALPACA_DATA_IS_PAPER` | market data and calendar | paper/live (every broker: Alpaca, IBKR, Tastytrade); `AlpacaBacktestData` backtests for historical market data |
| `ALPACA_DATA_FEED` | the opening bars of `orb` and `earnings_open`, and the bids `earnings_open` reads, in paper/live | optional: `iex` (default) or `sip` (needs Alpaca's paid plan); `earnings_open` needs `sip` for live |
| `ALPACA_NEWS_API_KEY`, `ALPACA_NEWS_API_SECRET` | news tool | a strategy uses the news tool |
| `LLM_REASONING_EFFORT` | every agent's model calls (`reasoning_effort` in the request) | optional: `low`, `medium`, `high` or `xhigh`; blank sends nothing |
| `DASHBOARD_DISPLAY` | dashboard Live/Paper picker (the agent ignores it) | `true` to show the strategy in that mode's picker (`BROKER=alpaca` or `tastytrade`); missing means hidden |

Groups never fall back to each other; with one Alpaca key pair, repeat it in each group you need.

`bull_bear` checks for a news source when it starts and refuses to run without one, in every mode (backtests included), unless `BullBearParams.research_news` is off: set `ALPACA_NEWS_*` in its env file before the first run.

`FRED_API_KEY` is needed only if a strategy wires in `agents.tools.macro_tools` (FRED macro series). Get a free key at <https://fred.stlouisfed.org/docs/api/api_key.html>.

`SEC_EDGAR_USER_AGENT` is needed if a strategy wires in `agents.tools.fundamentals_tools` (SEC company facts/filings) or uses the fundamentals quality screen (`bill_ackman`) or the researcher's SEC tools (`bull_bear`), or reads earnings releases (`release_rank`, `earnings_open`), or the `insider_trades` strategy (Form 4 filings). SEC's fair-access policy requires a real identity string on every request: `"<app or project name> <contact email>"`.

`CONGRESS_USER_AGENT` is needed by the `congress_trades` strategy (House Clerk financial disclosures). Same format: `"<app or project name> <contact email>"`.

## 📈 Alpaca

Alpaca is the default broker (`BROKER=alpaca`). It handles orders, account and positions with
`ALPACA_API_KEY` and `ALPACA_API_SECRET`; `BROKER_API_IS_PAPER` picks paper (`true`, the default) or live.
Market data, the calendar and news come from the `ALPACA_DATA_*` and `ALPACA_NEWS_*` groups.

1. Use a paper account for forward tests: it is where the strategies running on the other brokers are checked.
2. Live trading needs the live key pair and `BROKER_API_IS_PAPER=false` in the strategy's live env file.
3. Several strategies can share one account through Janus (see below), each with its own budget.
4. Short selling is off by default: each start switches it off on the account. `BROKER_ALLOW_SHORT=true` switches it on for a
   strategy that sells short, such as [`orb`](#-orb--opening-range-breakout-on-stocks-in-play-long-and-short-no-llm). It needs a margin account with at least $2,000. [Tastytrade](#-tastytrade) supports it too, live only.

## 📈 Interactive Brokers (IBKR)

Set `BROKER=ibkr` in the strategy's paper/live env file. IBKR handles orders, account and
positions; prices, bars, the market calendar and news still come from Alpaca (`ALPACA_DATA_*`,
`ALPACA_NEWS_*`). Backtests are unaffected (Yahoo or Alpaca data).

1. Install and start **IB Gateway**, and log in with your paper (or live) IBKR username.
2. In IB Gateway, *Configure > Settings > API > Settings*: enable "ActiveX and Socket Clients",
   untick "Read-Only API", keep socket port 4002 (paper) / 4001 (live), trust 127.0.0.1.
3. Use a **cash** account: the broker refuses to trade live on a margin account (IBKR cannot
   turn off margin or shorting through the API).
4. Give each strategy running at the same time its own `IBKR_CLIENT_ID`, and keep it stable
   across restarts: only the client id that placed an order can modify or cancel it.
5. IB Gateway logs out and restarts daily. For unattended runs use [IBC](https://github.com/IbcAlpha/IBC)
   to restart and log in automatically; the broker reconnects on its next call.
6. IBKR trades whole shares through the API: fractional quantities are rounded down, and
   notional (dollar-amount) orders are rejected.

Manual checks against a paper Gateway (env file `env/.env.ibkr.integration-tests`):

```bash
uv run python scripts/tests/smoke_ibkr_account.py   # read-only
uv run python scripts/tests/smoke_ibkr_orders.py    # places paper orders
```

## 📈 Tastytrade

Set `BROKER=tastytrade` and `BROKER_API_IS_PAPER=false` in the strategy's **live** env file, with
`TASTYTRADE_CLIENT_SECRET`, `TASTYTRADE_REFRESH_TOKEN` and `TASTYTRADE_ACCOUNT_NUMBER`. Tastytrade handles
orders, account and positions; prices, bars, the market calendar and news still come from Alpaca
(`ALPACA_DATA_*`, `ALPACA_NEWS_*`). Backtests are unaffected (Yahoo or Alpaca data; `BROKER=tastytrade` in a
backtest env file only picks the Tastytrade fee schedule).

1. Create an OAuth application and a grant at my.tastytrade.com; the grant's refresh token never expires.
2. Use a **cash** account: the broker refuses to trade live on a margin account. A strategy that sells short is the
   opposite: with `BROKER_ALLOW_SHORT=true` the account must be a **margin** account. Only
   [`orb`](#orb-live-on-tastytrade) and [`earnings_open`](#earnings_open-on-paper-or-live) sell short here.
3. There is no Tastytrade paper trading here: the sandbox clears trades and positions every 24 hours,
   so strategies refuse to run against it. Forward-test on Alpaca paper; the sandbox is for the manual
   checks in `scripts/tests/HOWTO.md`.
4. No trailing stops (`earnings_drift` can't run on Tastytrade). Fractional quantities work on market orders
   of eligible stocks only: a fractional limit or stop is rejected, and a fraction on a non-eligible stock is
   rounded down to whole shares. A dollar amount on an eligible stock goes as a notional market order;
   otherwise it is rounded down to whole shares (with a warning).
5. Known limitation: some strategy desks (`vwap_pullback`, `congress_trades`, ...; not `orb` or `earnings_open`) do not yet handle
   `BrokerUncertainError` (an order whose outcome is unknown after a timeout); read
   `src/trading_agent_framework/brokers/CLAUDE.md` before trading them live on Tastytrade.

## 🤝 Janus: several strategies on one Alpaca account

Janus lets several strategies trade one Alpaca account (live or paper) at the same time, each in its own process,
without one spending another's money. It is a portfolio manager in the order path, not a rebalancer: each strategy
gets a fixed dollar budget, keeps its own gains and losses, and never takes cash from another.

### What it does

- **One slice per strategy.** A strategy's slice is its budget, plus what it sold and the dividends it earned, minus
  what it bought. Under Janus, `get_account` and `pull_positions` return only that slice: the strategy sees its
  cash, its shares and its value, never the whole account. A strategy that does well grows its slice; one that does
  badly shrinks only its own.
- **Every order is checked before it is sent.** A buy must fit in the slice's free cash (its cash minus its open
  buys) and in the real account's buying power. A sell cannot exceed the slice's shares minus its open sells,
  protective stops included, so no strategy sells another one's shares. Short selling is off unless the config
  allows it for a strategy ([see below](#a-strategy-that-sells-short)). Notional
  (dollar amount) sells are refused: sell a share quantity. A refused order raises `JanusRefusedError`, which the
  strategy logs like any other rejected order.
- **One lock for all processes.** The check, the send and the booking run inside one write lock on the shared
  ledger, so two strategies can never both spend the same dollar. Other processes wait for it (up to 60 s).
- **Fills and dividends are booked per strategy** in the shared SQLite ledger `data/janus/janus_ledger-<mode>.db`.
  A dividend is split by the shares each slice holds; shares that belong to no slice keep their part outside every
  slice.
- **The account stays consistent.** At startup, and again when you raise a budget, Janus checks that every slice
  fits inside the account value. Money that no slice owns (unallocated) is never spent.

### How to run it

1. **Write the Janus config** `data/janus/janus_config-<mode>.json`, one file per mode (`live` or `paper`): the
   account's trading keys and each strategy's budget in dollars.

   ```json
   {
     "credentials": {"ALPACA_API_KEY": "...", "ALPACA_API_SECRET": "..."},
     "strategies": [{"name": "bull_bear", "budget": 5000}, {"name": "sector_pods", "budget": 3000}]
   }
   ```

   - **The trading keys live here, once.** Every Janus strategy trades with them, so they all trade the same
     account. The file's mode picks the endpoint (`janus_config-paper.json` is the paper account), whatever a
     strategy's `BROKER` or `BROKER_API_IS_PAPER` says.
   - **A strategy's env file keeps its own trading keys** for `--standalone` runs; under `--janus` they are ignored
     and may be left out. Its market data and news keys (`ALPACA_DATA_*`, `ALPACA_NEWS_*`) still come from it.
   - **Janus refuses to start** without keys, with an incomplete or unknown key, or with Tastytrade keys (not
     supported yet). The keys are read at startup: restart the strategies after changing them.
   - **The file holds secrets.** It sits under `data/`, which git ignores: never force-add it.
   - The budgets must add up to less than the account value. Leave a small cushion for fees and price moves, or
     Janus refuses to start.
2. **Start from cash.** Janus books only orders sent through it. Shares the account held before belong to no slice:
   sell a strategy's standalone positions before moving it under Janus.
3. **Run each strategy with `--janus`:**

   ```bash
   uv run agent --janus bull_bear live
   uv run agent --janus sector_pods live
   scripts/run_trading_agent.sh bull_bear live --janus      # same, through the launcher script
   ```

   `--standalone` is the default and runs a strategy alone on its account, as before (for example `sector_pods` on
   Tastytrade). `--janus` is refused in backtesting.
4. **Or start them all at once** with `scripts/run_all_strategies.sh`. Each `STRATEGIES` entry takes an optional
   third word: `"bull_bear live janus"` or `"bull_bear live standalone"` (the default when left out).

### A strategy that sells short

No strategy may sell short unless its entry in the config says so (`orb` and `earnings_open` need it):

```json
{"name": "orb", "budget": 3000, "allow_short": true}
```

- **One strategy per stock.** Alpaca adds up the positions of all the strategies in a stock, so a strategy that may short shares its stocks with nobody. It cannot open a stock that another strategy is in, nor one the account holds outside Janus. While it is in a stock, no other strategy can open it.
- **What it costs the others**: their buy of such a stock is refused with `JanusRefusedError`, for `orb` or `earnings_open` normally between 09:35 and the close. Their sales are never refused for this reason. Strategies that do not short still share stocks as before.
- **The account** must be a margin account with at least $2,000. This counts for the whole account, not for the slice.
- **To switch the option on**: stop the strategy, edit the config, start it, then restart the other strategies. They read at each buy who may short, but a restart makes every check know it at once.
- **To switch it off, close the shorts first**: stop the strategy (`orb` then closes its positions, if the market is open), check that the account has no short left, then edit the config. With the option off, `orb` does not start any more, so nothing would close what is left.

### Day to day

- **Change a budget** by editing the JSON file; no restart is needed. It is read again at each order, and a raised
  budget is checked against the account before the next buy.
- **Retire a strategy:** stop it and sell its positions first, then remove it from the config. Once it is removed,
  it can no longer read its slice.
- **A strategy listed in the config refuses `--standalone`**, since two processes would trade the same money. Remove
  it from the config to run it standalone.
- **Monitor** in the dashboard (`uv run dashboard`): the Janus tab shows the account value, the slices' total P&L
  and every slice side by side (budget, total value incl. cash, remaining cash, return, max drawdown), with each slice's daily return against
  SPY. An "Unallocated cash" row closes the table to the account value: what the account holds beyond the slices (cash no
  budget covers, plus small price differences between the account and the ledger). The Live and Paper tabs show a Janus strategy's own slice, not the whole account.

## Components

### 🚧 Backtesting

`Strategy.run_backtesting(start=..., end=...)` runs a strategy against simulated time
and simulated fills -- no network calls to a broker, and (with the default data
source) no Alpaca account needed at all.

```python
from datetime import datetime, timedelta
from zoneinfo import ZoneInfo

ET = ZoneInfo("America/New_York")
end = datetime.now(ET)

result = my_strategy.run_backtesting(
    start=end - timedelta(days=365),
    end=end,
)
print(result.metrics["sharpe_strategy"], result.run_dir)
```

`start` and `end` must be **timezone-aware** (trading sessions carry a market
timezone, so a naive bound cannot be compared against them) -- `datetime.now(ET)`,
not `datetime.now()`. A naive bound raises a `BacktestError` saying so.

`start`/`end`/`budget`/`benchmark`/`slippage`/`warmup_trading_days` fall back to the matching
`self.parameters` key (`backtesting_start`, `backtesting_end`, `budget`, `benchmark_symbol`, `slippage`,
`warmup_trading_days`), then to the `backtesting_start`/`backtesting_end`/`budget`/`benchmark_symbol`/
`backtesting_slippage` class attributes when the keyword argument is omitted (`budget` defaults to
`Decimal("10000")`, `benchmark_symbol` to `"SPY"`, slippage to 5 bps per side, warmup to 0). `run_backtesting` also accepts
`data_source`, `timestep` (`"day"` by default), `fees`, `slippage` and
`risk_free_rate` keyword arguments.

Fees default to the broker named by `BROKER` in the backtest env file (`alpaca`, `ibkr` or `tastytrade`;
`alpaca` when unset): `brokers/fees.py`'s `TradingFeeFactory` charges each order the broker's
commission or clearing fee (Alpaca $0, IBKR Pro Fixed max($1, $0.005/share), Tastytrade $0.0008/share, or $0.10 flat
instead for a fractional order) plus the regulatory fees every broker passes on (SEC and FINRA TAF on sells, CAT on
both sides). The run's totals are in
`settings.json["fees"]`. Calling the lower-level `run_backtest` directly with no `fees=` charges nothing.

- **Data source**: defaults to `YahooBacktestData(start, end)` -- free daily OHLCV, no
  API key, requires the `backtesting-yahoo` extra (`uv sync --extra backtesting-yahoo`).
  Pass `data_source=AlpacaBacktestData(...)` for feed parity with paper/live trading,
  or wrap either in `backtesting.CachedDataSource(source, cache_dir)` to cache fetched
  bars under `<cache_dir>/<source.name>/` for network-free reruns against the same
  window (useful when iterating on an agent prompt against a fixed period).
- **Fill model**: orders fill against the *next* bar's open (never the bar they were
  submitted on), so a strategy can't trade a price it has already observed. Limit and
  stop orders fill only when the bar's range actually touches the trigger price.
- **Short selling**: off unless the strategy class sets `allow_short = True`. Every stock can then be shorted, at no
  borrowing cost, which is optimistic.
- **Output**: `logs/<strategy>/backtesting/<timestamp>_backtesting/` -- `settings.json`,
  `metrics.json` (Sharpe, Sortino, Calmar, max drawdown, and the rest of the standard
  tearsheet), and three parquet files (`equity.parquet`, `trades.parquet`,
  `indicators.parquet`). `run_backtesting` returns a `BacktestResult` with `run_dir`,
  `settings` and `metrics` attributes pointing at the same data.
- **Agent telemetry**: on by default (`run_backtesting(agent_telemetry=False)` to skip it). Per-agent
  totals -- model calls, tool calls, tokens, latency -- go to `settings.json["agents"]`, and each
  model call to `memory/<strategy>/backtesting/llm_stats.sqlite`, which is wiped when the next
  backtest of that strategy starts (like the agent memory), so the dashboard's per-call chart covers
  the latest run only. Paper/live strategies opt in with `agent_telemetry = True` on the class; their
  database accumulates across runs, so delete it by hand when it grows -- it is separate from
  `memory.sqlite`, so agent memory is untouched.
- **No look-ahead, structurally**: every price the strategy can see is gated by
  `clock.now()` -- a bar is visible only after it has *closed*.

#### SEC data cache

Everything read from SEC EDGAR is saved in `cache/sec/`, shared by all strategies and all modes. There is no refresh
job: a file is checked when a strategy reads it, and only for the company being read.

| Data | Downloaded again when |
| --- | --- |
| A company's recent filings list (`submissions/CIK….json`) and its financial figures (`companyfacts/`) | the copy is more than 1 day older than the strategy's date |
| The same list, read for earnings releases (`diamonds`, `earnings_drift`, `earnings_open`, `release_rank`) or by `insider_trades` | the copy is older than the strategy's current time |
| The older pages of that list (`…-submissions-001.json`) | a page does not hold the number of filings the list gives it: the list and the needed pages are downloaded again together |
| Filing texts, press releases, daily indexes, quarterly company tables | never: once published, they do not change |
| The list of tickers (`company_tickers.json`) | when a stock universe is built, if the copy is more than 1 day old; each day before the open by `earnings_open` in paper and live |

- **The date that counts is the strategy's**, so in a backtest a saved copy is reused for every simulated day before it
  was saved, and downloaded again only for later days. A filing is still shown only from the time it was public.
- **If the SEC does not answer**, the saved copy is used, with a warning in the log. Exception: `earnings_open` never uses an old copy of a company's filings, because this morning's release could be missing from it.
- **To force a refresh**, delete the file. Its age is its modification date, so copy the cache with `cp -p` or `rsync -a`.

### 📊 Strategy Dashboard

Follow the live and paper accounts, compare backtesting runs across all strategies, and compare the local vLLM models benchmarked for the agents, in a dark-themed Streamlit web app with five tabs: Live, Paper, Janus, Backtesting and Models.

The dashboard opens on the Live tab, and its layout adapts to a phone: same figures, fewer per row.

**Run:** `uv run dashboard` (Models tab reads `../benchmark-vllm-models/results/{trading,coding,media}` by default, only trading is supported yet; override with `uv run dashboard --benchmark-dir PATH`)

**What it shows:**

- **Live and Paper tabs** — one strategy's broker account (Alpaca or Tastytrade), refreshed every 2 minutes: account value, realized and unrealized P&L, open positions, P&L per day, and daily return vs SPY. A strategy is listed only if its env file sets `DASHBOARD_DISPLAY=true`.
- **Janus tab** — every strategy's slice of the shared Alpaca account, live or paper: return, value, max drawdown, budget and remaining cash, with each slice's daily return vs SPY.
- **Backtesting tab** — the three pages below, reached from the switcher at the top of the page:
  - **Scorecard page** — aggregate table of all strategies' latest runs with key metrics (CAGR, Sharpe, Sortino, Max DD, Win Days%, etc.)
  - **Run Detail page** — deep dive into a single run with equity curve (with cash/asset decomposition), drawdown chart, cumulative returns vs SPY benchmark, rolling Sharpe/Sortino/volatility charts, monthly returns heatmap, daily returns distribution, parameters & LLM telemetry table, and yearly returns vs benchmark table. The **Agents** sub-tab (before Parameters; only for a run that wrote a `reviews.jsonl`: bill_ackman, bull_bear) lists its reviews as one row each — date, completed/abandoned, stage, holdings, target weights, forced exits, orders, error — with a clickable list of reviews beside the selected review's full record (verdicts, picks, bull/bear cases...) as JSON.
  - **Side-by-Side page** — compare two or more runs: equity curves on one plot, the key metrics in one table, and the best run for each metric.
- **Models tab** — pick a benchmark run (latest by default): best/fastest model cards, a summary table (overall and per-category scores, runs passed, text tool calls, latency, tokens/s), category bars, a quality-vs-speed scatter, a per-scenario heatmap, and a drill-down listing each repeat's checks with their pass/fail reasons.

**Data sources:** The Backtesting tab finds its runs by scanning `logs/` for `metrics.json` files; no manual indexing needed. Live and Paper read the broker accounts with the keys in `env/`, and Janus also reads its own ledger.

**Why:** Rapidly compare strategy performance, debug LLM agent behavior (token usage, latency, call counts), and validate that config changes (model, tools, prompts) produce measurable improvements.

## 📈 Strategies

### 📈 `triple_screen` — NASDAQ Triple Screen

| Field | Value |
| --- | --- |
| **File** | `agent_triple_screen.py` |
| **Model** | `openai/deepseek-v4-flash` |
| **Agent** | `triple_screen_portfolio_manager` |
| **Tools** | `run_triple_screen` (custom @agent_tool) |
| **Asset universe** | 50+ large-cap US stocks across tech, semiconductors, cloud, cybersecurity, biotech, consumer, financials, energy, industrials (see `portfolio.py`) |
| **Agent frequency** | every 5 trading days (backtest) |
| **Trading modes** | backtest |
| **Benchmark** | SPY |

Alexander Elder's Triple Screen system: Screen 1 (weekly MACD histogram slope), Screen 2 (daily Slow Stochastic oversold + turning up), Screen 3 (price break above prior-day high). A single agent tool batches all 3 screens. The AI selects up to 5 passing stocks for equal-weight allocation; holds cash when no setups pass.

Run: `uv run python -m lumibot_trading_agent.main triple_screen backtesting`

### 📈 `news_sentiment` — News Sentiment

| Field | Value |
| --- | --- |
| **File** | `agent_news_sentiment.py` |
| **Model** | `openai/deepseek-v4-pro` |
| **Agent** | `news_scout` |
| **Tools** | `search_news` (custom @agent_tool wrapping Alpaca News REST API) |
| **Asset universe** | any well-known US-listed stocks (AAPL, MSFT, NVDA…), rotates to SHV when defensive |
| **Agent frequency** | every 5 trading days (backtest) |
| **Trading modes** | backtest |
| **Benchmark** | SPY |

Event-driven strategy: the agent searches Alpaca news headlines for catalysts (earnings beats, upgrades, product launches, deals), discovers stocks to buy, and rotates to SHV when conviction is weak. Demonstrates @agent_tool wrapping a REST API, agent-driven stock discovery, and replay caching of deterministic runs.

Docs: [news-sentiment-strategy](https://lumibot.lumiwealth.com/agents_canonical_demos.html#news-sentiment-strategy)

Run: `uv run python -m lumibot_trading_agent.main news_sentiment backtesting`

### 📈 `news_binary` — Alpaca News Built-in

| Field | Value |
| --- | --- |
| **File** | `strategies/news_binary/agent_news_binary.py` |
| **Model** | from `LLM_MODEL` in the env file |
| **Agent** | `news_binary` |
| **Tools** | `PrebuiltTools.all(strategy)` + `news_tools(strategy)` (`search_news`) |
| **Asset universe** | SPY, QQQ, DIA, IWM + defensive ETF |
| **Agent frequency** | every 1h |
| **Trading modes** | backtest, paper |
| **Benchmark** | SPY |

News-driven trading through the framework's `search_news` tool (broker-agnostic `NewsProvider`; works in backtests, gated on the simulated clock). The agent scans broad-market headlines with `search_news`, reads the most relevant article in full (article content is capped), then holds SPY/QQQ when the regime is bullish or the defensive ETF (SHV) when it is negative or unclear. It uses the framework's memory tools to record decisions and its regime thesis, and compares article timestamps against the simulated datetime.

### 📈 `cross_momentum` — Cross Sectional Momentum (Final Version)

| Field | Value |
| --- | --- |
| **File** | `strategies/cross_momentum/agent_cross_momentum.py` (`CrossMomentumStrategy`) |
| **Model** | none |
| **Agents** | none |
| **Tools** | none |
| **Asset universe** | backtest: the top 1,200 US stocks as they stood each month (point-in-time, delisted stocks included); paper/live: the `batch-universe` file; parking sleeve GLD, IEF, SHV |
| **Agent frequency** | one tick a session at 12:00 ET; the rebalance runs on Tuesdays only |
| **Trading modes** | backtest, paper, live |
| **Benchmark** | SPY |
| **Env file** | `env/.env.cross_momentum.<mode>`: `BROKER`, `ALPACA_API_*` in paper/live; `ALPACA_DATA_*`; `SEC_EDGAR_USER_AGENT` in backtests |

Final Version of the **cross_momentum** strategy is `V5` drawn from `V2.3c` and `V2` flavors. This strategy keeps a good tradeoff between risk appetence and performance (Sortino, CAGR) and loss (DrawDown).

Capital the exposure legs take out of stocks is parked in a sleeve: GLD and IEF each take half of it while their last completed close is above their 200-day SMA, and SHV holds the rest (`parameters.py`, `parking`).

**Note:** The `cross_momentum` strategy can enable a "diagnostic mode" storing key KPIs during backtesting for further analysis.
This utility is hard coded in the method `_compute_and_persist_diagnostics` and is enabled with `enable_diagnostics` parameter. It applies only during backtesting.
Those diagnostics are useful for forensics. Use

```python
uv run python -m lumibot_trading_agent.strategies.candidates.cross_momentum.batch_diagnostics_drawdown_episodes logs/agent_cross_momentum_v23/backtesting/2024-01-01_120000_backtesting/diagnostics.parquet
```

to analyze the parquet file.

### 🚴‍♂️ Cross momentum universe batch

The **cross momentum universe** batch is used by several strategies to feed them with a universe of possible positions, e.g `cross_momentum`, `bull_bear`, `diamond_in_the_rough`.

#### Universe with filters

Run `uv run batch-universe` to retrieve an extended list of US shares and filter them based on market cap, vol, etc.
The strategy will rely on those symbols as input.

Backtests of `cross_momentum`, `bull_bear` and `release_rank` do not use that file: they trade the top 1,200 as it stood on each month, **with the companies delisted since** (ranked by traded dollar volume over the 63 sessions before the month, $10 and $20M screens, common stocks only, data before each month only). A backtest builds or extends that history by itself before it starts, in `data/universe/us_stock_universe_history.json`, and reads its daily prices from `cache/universe_history/` without downloading them again. To build it by hand:

```bash
uv run --env-file env/.env.<strategy>.paper batch-universe --history --start YYYY-MM [--end YYYY-MM]
```

It needs `ALPACA_DATA_*` and `SEC_EDGAR_USER_AGENT`, also in the `backtesting` env files. The first build is long (about 16,000 stocks). Months start in March 2017, because Alpaca's prices start in January 2016 and the strategies need a year of them. A build that misses more than 1% of the stocks stops the backtest with an error; the counts are in the history file and in `settings.json` under `parameters.universe`. The other strategies' backtests still use the universe file.

#### Universe without filters

`uv run batch-universe --all-stocks` saves every US common stock, without any size, price or volume limit, to `data/universe/us_stock_universe_all.json`. Its history is built the same way as the one above, without the filters:

```bash
uv run --env-file env/.env.<strategy>.paper batch-universe --all-stocks --history --start YYYY-MM [--end YYYY-MM]
```

It caches in `cache/universe_all_stocks/` and `cache/sec/`. `orb` and `earnings_open` use both: the list in paper and live, the history (which they build by themselves) in backtests.

### 📈 `bill_ackman` — Bill Ackman portfolio (researcher, short seller, trader)

| Field | Value |
| --- | --- |
| **File** | `strategies/bill_ackman/agent_bill_ackman.py` |
| **Model** | from `LLM_MODEL` in the env file (one model for the three agents) |
| **Agents** | `researcher`, `short_seller`, `trader` |
| **Tools** | researcher: SEC fundamentals + market data; short seller: SEC fundamentals + news + market data; trader: none. Each agent ends with one submit tool (`submit_ranking`, `submit_verdicts`, `submit_portfolio`); none can place an order |
| **Asset universe** | the `cross_momentum` universe file, cut to 15 candidates by the quality screen every day, plus SHV |
| **Agent frequency** | once per session |
| **Trading modes** | backtest, paper, live |
| **Benchmark** | SPY |
| **Env file** | `env/.env.bill_ackman.<mode>`: `LLM_*`, `SEC_EDGAR_USER_AGENT`, `ALPACA_NEWS_*` (the short seller's news tool), plus the broker keys in paper/live |

A concentrated long-only portfolio of at most 5 stocks, after lumibot's Bill Ackman example. Each day code screens the universe for simple, cash-generative, lightly indebted, reasonably priced companies (`strategies/bill_ackman/screen/`), the researcher ranks the best 5, the short seller attacks them and every stock already held, and the trader picks the weights. Code applies a hysteresis (a holding that fails the attack on 2 consecutive days is sold), validates every agent output, and places all orders; money not allocated to stocks is parked in SHV. Run `uv run agent bill_ackman backtesting` (default window `PredefinedWindow.BI_MONTH`); each run writes `reviews.jsonl` (one line per daily review) next to its report. The first run downloads about 5 GB of SEC data once.

### 📈 `bull_bear` — Bull vs bear debate over the momentum ranking (researcher, bull, bear, judge)

| Field | Value |
| --- | --- |
| **File** | `strategies/bull_bear/agent_bull_bear.py` (`BullBearStrategy`) |
| **Model** | from `LLM_MODEL` in the env file (one model for the four agents); `LLM_MAX_INPUT_TOKENS` (the server's context window) is required: the researcher's history is summarized at 80% of it |
| **Agents** | `researcher` (one run per stock), `bull`, `bear`, `judge` |
| **Tools** | researcher: news (while `research_news` is on) + SEC income statement and balance sheet; bull, bear and judge: no research tool. All four can count characters, and each ends with one submit tool (`submit_note`, `submit_bull_case`, `submit_bear_case`, `submit_verdicts`); none can place an order |
| **Asset universe** | the `cross_momentum` universe file (backtests: the monthly point-in-time history), cut to the top 15 by cross_momentum's momentum score (plus holdings still ranked 16-35), plus SHV |
| **Agent frequency** | once a week, Tuesday 12:00 ET |
| **Trading modes** | backtest, paper, live |
| **Benchmark** | SPY |
| **Env file** | `env/.env.bull_bear.<mode>`: `LLM_*`, `SEC_EDGAR_USER_AGENT`, `ALPACA_NEWS_*` (required in every mode while `research_news` is on: the strategy refuses to start without a news source), plus the broker keys in paper/live |

A port of lumibot's "Bull vs Bear AI Stock Trading Bot": instead of a fixed list of 13 large caps, the agents debate the 15 strongest stocks of the cross_momentum ranking, plus the holdings still ranked within the top 35. The ranking is computed by the same code and parameters as `cross_momentum`, except that its volatility cap only blocks new entries, never a holding. One review runs each week:

1. **Fact sheets (code).** For every stock: price and momentum figures, and the latest SEC figures against a year earlier (revenue growth, operating margin, free cash flow, debt, current assets and liabilities, long-term investments). For a company burning cash, code also computes its runway in months.
2. **Researcher.** One run per stock, writing a note of dated facts and who reported each one.
3. **Bull, then bear.** Each rates every stock from the same fact sheets and notes, without seeing the other: the bull its conviction, the bear its risk and concern. The bear is told to rate a risk high only on the company's fundamentals or on what the company itself reported, never on third-party news alone.
4. **Judge.** Rates every stock strong, standard or weak and puts it in or out, with a reason. At most 10 go in, and a weak stock is always out. A strong price trend alone is no reason to put a stock out. The judge sees its previous verdict on a stock and must say what changed to flip it.
5. **Code trades.** Each stock put in gets 9.8% of the portfolio, whatever its strength; the rest is parked in SHV. Holdings that fell below rank 35, or are no longer ranked, are sold without a debate. A holding the judge puts out is sold and cannot come back for 4 reviews.

No agent is told which stocks are held. An agent that does not submit a valid answer gets one forced retry (a bull, bear or judge run stuck in a loop gets none). A stock whose research still fails is debated as "research unavailable"; if the bull, the bear or the judge fails, or the data is unusable, the review trades nothing (a broker failure during the rebalance can leave orders already placed in the market). A backtest stops after 3 such reviews in a row.

**Running it.** `uv run agent bull_bear backtesting` covers two years by default (`PredefinedWindow.BI_YEAR_LATEST`). Each review runs one researcher call per debated stock, typically 15 to 25, so start with a shorter `--window`. Each run writes `reviews.jsonl` (one line per weekly review) next to its report.

- **Universe.** Paper and live need `uv run batch-universe` first, or the strategy refuses to start. Backtests build their own point-in-time history, delisted companies included (see Cross momentum universe batch); the first build is long, and a failing build stops the backtest.
- **Backtest fidelity.** Fact sheets show the ticker and company name of the simulated day. Sectors are still yfinance's as of today (the SEC industry code for companies delisted since), a known look-ahead on a label.
- **News off.** Setting `BullBearParams.research_news` to False makes the researcher work from the SEC statements alone (no command-line switch).

### 📈 `release_rank` — Five agents rating the earnings releases of the strongest momentum stocks

| Field | Value |
| --- | --- |
| **File** | `strategies/release_rank/agent_release_rank.py` (`ReleaseRankStrategy`) |
| **Model** | from `LLM_MODEL` in the env file (one model for the five agents) |
| **Agents** | `reader`, the raters `demand`, `cash` and `edge`, and `skeptic`; each only has its submit tool, none can place an order |
| **Asset universe** | the `cross_momentum` universe file (backtests: the monthly point-in-time history), cut to the 30 strongest stocks by cross_momentum's score, plus SHV |
| **Agent frequency** | once a week, Tuesday 12:00 ET, on the releases not rated yet |
| **Trading modes** | backtest, paper, live |
| **Benchmark** | SPY |
| **Env file** | `env/.env.release_rank.<mode>`: `LLM_*`, `SEC_EDGAR_USER_AGENT`, `ALPACA_DATA_*`, plus the broker keys in paper/live. No news key is needed |

One review runs each week:

1. **Shortlist (code).** The 30 strongest momentum stocks, and the newest earnings release of each (8-K item 2.02, at most 120 days old). A stock without one, often a foreign company, is left out.
2. **Reader.** Turns the release into dated facts, without an opinion.
3. **Three raters, in parallel.** Each gives one label from the facts, poor to excellent: demand and guidance, cash and financing, competitive edge.
4. **Skeptic.** Reads the release against the labels. It can only lower one, with a quote that code finds in the release.
5. **Code trades.** The labels count 1 to 5 and are added. The 10 best scores are held at 9.8% each, momentum breaking ties, and the rest is parked in SHV. A holding is sold when it leaves the shortlist, when its last release is over 120 days old, or when the book is full and a waiting stock scores at least 2 points more (`min_score_gain`).

When the SEC or the model server fails on a release, a stock already held keeps its place and any other is left out; the release is tried again the next week. After more than 2 failures the review is abandoned without an order, and 3 abandoned reviews in a row stop a backtest.

**Running it.** `uv run agent release_rank backtesting` covers two years by default. The state file (`data/release_rank/release_rank_state_<mode>.json`) keeps the labels of the current shortlist, so a release is not rated again every week or after a restart. A backtest starts with an empty state and rates every release itself (about 650 for two years, close to 3 hours on a local GPU). Two runs on the same window can therefore pick different stocks: compare several runs, not one. Run one backtest at a time, they share that file. An interrupted backtest starts again from its first day. Each run writes `reviews.jsonl` (one line per weekly review, with the agents' facts, labels and reasons) next to its report.

### 📈 `diamonds_in_the_rough` — A researcher and a trader looking for fallen US stocks that are turning around

| Field | Value |
| --- | --- |
| **File** | `strategies/diamonds/agent_diamonds.py` (`DiamondsStrategy`) |
| **Model** | from `LLM_MODEL` in the env file (one model for both agents); `LLM_MAX_INPUT_TOKENS` is required: the researcher's history is summarized at 80% of it |
| **Agents** | `researcher` (stock search, prices, news, SEC filings, earnings releases, insider trades), `trader` (orders limited to the order sheet, theses and decisions in memory) |
| **Asset universe** | every US common stock, delisted ones included in backtests, without size, price or volume limit; candidates fell at least 40% from their one-year high and are rising again |
| **Agent frequency** | once per trading day at 11:00 ET |
| **Trading modes** | backtest, paper, live |
| **Benchmark** | SPY |
| **Env file** | `env/.env.diamonds_in_the_rough.<mode>`: `LLM_*`, `SEC_EDGAR_USER_AGENT`, `ALPACA_NEWS_*`, `ALPACA_DATA_*`, plus the broker keys in paper/live |

Adapted from [lumibot's Diamonds in the Rough example](https://lumibot.lumiwealth.com/agents_example_diamonds_in_the_rough.html). Every holding waits for a dated milestone, such as the next quarterly results, that must show the turnaround is real. A holding whose milestone passes without a verdict is sold by code, so nothing stays in the portfolio forever: 3 sessions after the milestone's date and the company's results, or 20 sessions after the date when no results are published. At most 10 stocks: code buys each at 9.8% of the portfolio and lets it grow, back to 20% once it passes 22%; a stock sold cannot be bought back for 20 sessions. The limits are in `DiamondsParams`. Backtests build the universe on the first run (several minutes). Paper and live need `uv run batch-universe --all-stocks` first and at least every 35 days: with an older list nothing new is bought. **Use an account that holds only this strategy's positions:** a position it does not know is sold unless the researcher finds a reason to keep it. Backtests assume that any quantity trades at the open, which is optimistic for the smallest stocks. Never run two backtests at once: they share one memory file and one state file.

### 📈 `ray_dalio` — Growth, inflation and debt/liquidity analysts, a disagreement round whose basket the code trades, over 21 macro ETFs

| Field | Value |
| --- | --- |
| **File** | `strategies/ray_dalio/agent_ray_dalio.py` (`RayDalioStrategy`) |
| **Model** | from `LLM_MODEL` in the env file (one model for the four agents; `LLM_REASONING_EFFORT=high`) |
| **Agents** | `growth_agent`, `inflation_agent`, `debt_liquidity_agent` (in parallel), `thoughtful_disagreement` (submits the basket; once a week plain code trades the average of the last ten) |
| **Asset universe** | 21 unleveraged macro ETFs (stocks, bonds, credit, gold, commodities, dollar), plus SHV |
| **Agent frequency** | once per trading day at 11:00 ET; trades once a week, on Tuesday |
| **Trading modes** | backtest, paper, live |
| **Benchmark** | SPY |
| **Env file** | `env/.env.ray_dalio.<mode>`: `LLM_*`, `ALPACA_NEWS_*`, `FRED_API_KEY`, `SEC_EDGAR_USER_AGENT`, plus the broker keys in paper/live |

Adapted from lumibot's idea-meritocracy regular ETF example; not affiliated with Ray Dalio or Bridgewater. Three analysts argue from macro data (FRED), news and a price-trend label code computes for each ETF. A disagreement agent, the only one shown its previous basket, challenges them and submits a basket of at least three positions. Every Tuesday plain code trades towards the average of the last ten baskets, without SHV and 98% invested (the very first session trades at once, and a missed Tuesday is caught up the next session). The bar to beat is an equal-weight basket of the same ETFs, not SPY. Run `uv run agent ray_dalio paper` (or `backtesting`, default window `PredefinedWindow.BI_YEAR_LATEST`, about two years of daily agent runs). **Use an account that holds only this strategy's positions:** the rebalance sells every position the average leaves out. Before 2026-04-29, backtest news is GDELT headlines only, without article text (it needs the `cache/gdelt` files).

### 📈 `sector_pods` — Five sector pods, a risk manager and a portfolio manager over 27 sector ETFs

| Field | Value |
| --- | --- |
| **File** | `strategies/sector_pods/agent_sector_pods.py` (`SectorPodsStrategy`) |
| **Model** | from `LLM_MODEL` in the env file (one model for the seven agents) |
| **Agents** | five sector pods (`tech_pod`, `financials_pod`, `healthcare_pod`, `energy_pod`, `consumer_pod`), `risk_manager`, `portfolio_manager` |
| **Tools** | pods: news (`search_news`) + macro (FRED) tools and `submit_pod_view`; risk manager: `submit_risk_review`; portfolio manager: `search_memory`, `remember_lesson` and `submit_target_weights`. None can place an order |
| **Asset universe** | 27 sector ETFs in five sleeves, plus SHV for unspent money |
| **Agent frequency** | once a week, Tuesday 12:00 ET |
| **Trading modes** | backtest, paper, live |
| **Benchmark** | SPY |
| **Env file** | `env/.env.sector_pods.<mode>`: `LLM_*`, `ALPACA_NEWS_*` (required in every mode: the strategy refuses to start without a news source), `FRED_API_KEY`, plus the broker keys in paper/live |

Inspired by [lumibot's Citadel sector pods example](https://lumibot.lumiwealth.com/agents_example_citadel_sector_pods.html). Not affiliated with Citadel. Each week five pods run in parallel, one per group of sector ETFs, and score every ETF of their sleeve from -2 to +2 from price facts (returns, strength against SPY, volatility, distance from the 200-day average), news and macro data. A risk manager then raises objections (crowding, macro, drawdown, reversal) and the portfolio manager sets the target weights, also seeing how last week's book did. Code enforces the limits twice, in the submit tool and again before trading: 25% per ETF, 40% per pod, 98% in total (the rest is cash); an ETF whose pod gave no view can only be kept or cut. Money not allocated is parked in SHV. **Use an account that holds only this strategy's positions:** every long position that is not one of the 27 ETFs or SHV is sold on the first rebalance. A week that cannot complete (no portfolio manager book, unusable data, or a broker that accepts no order) trades nothing and a backtest stops after 3 such weeks in a row. Run `uv run agent sector_pods backtesting` (default window `PredefinedWindow.MONTH_LATEST`, about 10 weekly reviews; for the full history set `SEMI_DECADE_LATEST` in `SectorPodsStrategy.parameters`); each run writes `reviews.jsonl` (one line per weekly review) next to its report.

### 📈 `fallout_defensive_swing` — Tactical XLP + XLU swing for a volatile stretch (no LLM)

| Field | Value |
| --- | --- |
| **File** | `strategies/fallout_defensive_swing/agent_fallout_defensive_swing.py` (`FalloutDefensiveSwingStrategy`) |
| **Model** | none |
| **Agents** | none |
| **Tools** | none |
| **Asset universe** | XLP and XLU (consumer staples and utilities), 50/50 |
| **Frequency** | every 30 minutes from 10:30 ET |
| **Trading modes** | backtest, live (no Alpaca paper run: its fees and fills are not Tastytrade's) |
| **Benchmark** | SPY |
| **Env file** | `env/.env.fallout_defensive_swing.<mode>`: `BROKER=tastytrade`, `ALPACA_DATA_*`, plus `TASTYTRADE_*` in live |

**The rule:**
1. Buy the mix with the spendable cash, half in each ETF (fractional market orders).
2. Sell everything once its value, less the sell fees, is at least the cost of the buy (fees included) + 1%.
3. Buy back once the two prices are on average 1% or more under the prices they were sold at, or after 10 trading days in cash (`cash_reset_days`; a market holiday counts), whatever the price.
4. Never sell before the last sale has settled (the next day banks are open): on a cash account, what unsettled proceeds bought must not be sold before then.

**Conditions of applicability** — a short-term tactic, not an all-weather strategy:

- **Use it** in a short, volatile stretch with no clear trend (it was designed with the VIX near 28, November 2026), on a cash account holding only this strategy, with a **daily check** and a **manual stop** when the turbulence ends.
- **Not in a rising market:** after a sale it can sit in cash, then buy back higher. The 3-year study predates the 10-day reset: waiting for the dip with no limit, it was invested only 5% of the time (+4.7%, against +33% for holding the mix).
- **Not in a long fall:** there is no stop-loss. It holds until +1%; the longest hold in the study of the +1% rule was 232 days.
- **The evidence is thin:** in the study (Yahoo hourly bars, checked hourly), 3-25 November 2026 made +$40.34 on $768 (4 sales, worst drawdown -0.8%), against +$12.72 for holding the mix. That is three weeks, and the 1% buy-back was chosen after seeing them.

Run `uv run agent fallout_defensive_swing backtesting` (default window 3-25 November 2026, Alpaca minute bars, the fees of `BROKER`) or `uv run agent fallout_defensive_swing live`. **Before the first live run**, check one fractional buy and sale by hand on the account, and leave no XLP or XLU behind (any leftover is taken as the strategy's position). **On the first live buy**, check that the next status line says `holding`: if it keeps saying an order is still open, the account stream is not reporting fills, so check the account and restart. Stopping the process leaves the positions as they are.

### 📈 `fallout_defensive_swing_leveraged` — SPY and QQQ sleeves levered by volatility (no LLM)

| Field | Value |
| --- | --- |
| **File** | `strategies/fallout_defensive_swing_leveraged/agent_fallout_defensive_swing_leveraged.py` (`FalloutDefensiveSwingLeveragedStrategy`) |
| **Model** | none |
| **Agents** | none |
| **Tools** | none |
| **Asset universe** | SPY/SSO and QQQ/QLD (two sleeves of 49%), SHV for the unused part |
| **Agent frequency** | one tick a session at 10:00 ET |
| **Trading modes** | backtest, paper, live (`BROKER=alpaca` in every mode) |
| **Benchmark** | SPY |
| **Env file** | `env/.env.fallout_defensive_swing_leveraged.<mode>`: `BROKER=alpaca`, `ALPACA_API_*`, `ALPACA_DATA_*` |

Two sleeves of 49% each hold SPY/SSO and QQQ/QLD. Once per session at 10:00 ET each sleeve's leverage is 28% divided by its index's 20-session realised volatility (from daily closes through yesterday), kept between 0.5x and 2x: above 1x it is split between the 1x and 2x funds, under 1x the unused part sits in SHV. A sleeve is traded (both its funds) only when its held leverage is more than 0.15x from that target; there are no stops. Orders are market orders through the shared rebalancer. Env file `env/.env.fallout_defensive_swing_leveraged.<mode>`: `BROKER=alpaca`, `ALPACA_API_*`, `ALPACA_DATA_*`. Use a dedicated account or `--janus`; holdings outside the four funds and SHV are never traded. Run `uv run agent fallout_defensive_swing_leveraged backtesting`. Leveraged ETFs are not protected against a fast crash, and the design accepts a drawdown of about -70% over long histories.

### 📈 `congress_trades` — Copy Nancy Pelosi's disclosed stock holdings (researcher, portfolio manager, trader)

| Field | Value |
| --- | --- |
| **File** | `strategies/congress_trades/agent_congress_trades.py` (`CongressTradesStrategy`) |
| **Model** | from `LLM_MODEL` in the env file (one model for the three agents) |
| **Agents** | `researcher`, `portfolio_manager`, `trader` |
| **Tools** | researcher: `list_filings`, `read_filing`, `get_last_price`, `submit_holdings`; portfolio manager: `submit_target`; trader: `get_positions`, `get_account_balance`, `get_last_price`, `place_order`, `check_orders`, `submit_trade_report`. Only the trader can place an order, and only through the order desk's guardrails |
| **Asset universe** | the US stocks in the member's disclosures (no universe file) |
| **Agent frequency** | checked once per session at 10:00 ET, but the agents run only when she has filed something new (see below) |
| **Trading modes** | backtest, paper, live |
| **Benchmark** | SPY |
| **Env file** | `env/.env.congress_trades.<mode>`: `LLM_*`, `CONGRESS_USER_AGENT`, plus the broker keys in paper/live |

Mirrors the stock holdings that Nancy Pelosi (the `politician` setting of `CongressParams`) discloses to the House Clerk. Her newest yearly report lists what she owned on December 31 as value bands (for example $5,000,001 - $25,000,000); every trade report filed since lists each purchase and sale with a dollar range. Code combines them into a baseline of what she owns today, then three agents hand structured results to each other:

1. the **researcher** checks the baseline against the filings and corrects what code cannot read (every change needs a reason);
2. the **portfolio manager** turns the holdings into target weights: a holding in a higher value tier never gets a smaller weight than one in a lower tier (code enforces it), starting from `tier_weight_base ** tier` and capped at 15% per stock and 95% in total;
3. the **trader** places the orders (sells first, sized against the framework budget `spendable`: the smaller of buying power and cash after open orders, less 2% of the book) and checks that they filled.

A filing counts only when it was filed **strictly before today** (disclosures lag trades by up to 45 days, so using the trade date would look into the future). The bot checks every session, but when no new filing has appeared since the last completed run, no agent runs and no order is sent. Orders still working (a backtest fills on the next bar) are re-checked on the following days by the trading stage alone, up to 3 times. Options are ignored (long-only stocks), so a good part of her real exposure is not copied. Run `uv run agent congress_trades backtesting` (default window one year); each run writes `runs.jsonl` (one line per check) next to its report, and `uv run python scripts/tests/smoke_congress_trades.py` checks the Clerk parsing against the live site.

### 📈 `insider_trades` — Follow the Form 4 insider trades of a fixed watchlist (researcher, trader)

| Field | Value |
| --- | --- |
| **File** | `strategies/insider_trades/agent_insider_trades.py` (`InsiderTradesStrategy`) |
| **Model** | from `LLM_MODEL` in the env file (one model for the agents) |
| **Agents** | `researcher` (one run per changed stock that has trades in its window; a changed stock with an empty window gets a note written by code, no agent run), `trader`, `trader_retry` (finishes an unfinished trade) |
| **Tools** | researcher: `get_insider_trades`, `read_form4`, `submit_note`; trader: `get_positions`, `get_account_balance`, `get_last_price`, `submit_target`, `place_order`, `check_orders`, `submit_trade_report`; trader_retry: the same without `submit_target`. Only the two trading agents can place an order, and only through the order desk's guardrails |
| **Asset universe** | the `watchlist` of `InsiderParams` (10 large caps by default; no universe file) |
| **Agent frequency** | checked once per session at 10:00 ET, but the agents run only when a stock's insider filings changed (see below) |
| **Trading modes** | backtest, paper, live |
| **Benchmark** | SPY |
| **Env file** | `env/.env.insider_trades.<mode>`: `LLM_*`, `SEC_EDGAR_USER_AGENT`, plus the broker keys in paper/live. Suggested `BROKER`: `tastytrade` in `.live` and `.backtesting` (the backtest fee schedule follows it), `alpaca` in `.paper`. No new variable: `SEC_EDGAR_USER_AGENT` is documented above. The three files `env/.env.insider_trades.{backtesting,paper,live}` are NOT shipped (git-ignored): create the ones you need from `env/.env.example` |

Reads the Form 4 filings (SEC EDGAR) of the officers and directors of each watchlist stock. Code labels every open-market trade as routine (the insider trades in the same month every year), opportunistic or unclassified, and classes each stock as `buying`, `selling` or `none` from its opportunistic trades of the last 30 days. A researcher verifies the labels of a changed stock and may override one with a reason (a 10b5-1 plan trade stays routine). The trader then sets one target weight for every watchlist stock (even weight by default, more for `buying`, less for `selling`, code enforces the order and the limits), places the orders (sells first, sized against the framework budget `spendable`: the smaller of buying power and cash after open orders, less 2% of the book) and checks that they filled.

A filing counts only when it was filed **strictly before today**. The bot checks every session, but when no stock's filings changed since the last completed run, no agent runs and no order is sent. Orders still working are re-checked on the following days by the trading stage alone, up to 3 times. Run `uv run agent insider_trades backtesting` (default window one year; the Form 4 history is read from SEC EDGAR once per run and cached under `cache/sec/`); each run writes `runs.jsonl` (one line per check) next to its report, and `uv run python scripts/tests/smoke_insider_trades.py` checks the Form 4 parsing against the live SEC.

### 📈 `vwap_pullback_continuation` — Intraday VWAP pullback continuation

| Field | Value |
| --- | --- |
| **File** | `strategies/vwap_pullback/agent_vwap_pullback.py` (`VwapPullbackStrategy`) |
| **Model** | none: code only, no LLM, no news |
| **Tools** | none |
| **Asset universe** | the `cross_momentum` universe file (`uv run batch-universe`), cut to 150 names before the open, then 30 tracked each tick |
| **Agent frequency** | every 5 minutes (`sleeptime = "5M"`) |
| **Trading modes** | backtest, paper, live |
| **Benchmark** | SPY |
| **Env file** | `env/.env.vwap_pullback_continuation.<mode>`: `ALPACA_DATA_*` (minute bars and calendar, also for backtests), plus the broker keys in paper/live |

A strictly intraday long-only strategy: it buys a strong stock that pulls back in an orderly way above VWAP and then resumes upward, and it is flat by the close. Every threshold lives in `VwapPullbackParameters` (`parameters.py`).

1. **Stage 1, before the open** (daily bars): keep names priced at $5 or more, with daily ATR between 1.5% and 8% of the close and 20-day dollar volume in the top 60%, then the 150 best by mean z-score of ATR% and 20-day momentum.
2. **Stage 2, every tick** (5-minute bars): among those, keep the ones with RVOL of at least 1.5, positive beta-adjusted relative strength against SPY and a last close above VWAP. The 30 best by composite z-score (return, relative strength, RVOL) are tracked.
3. **Setup state machine**: `WATCH` -> `IMPULSE` (session high at least 0.8 ATR above the open) -> `PULLBACK` (25% to 61.8% of the impulse given back, above VWAP) -> `TRIGGERED` (a close above the previous bar's high on more volume than the pullback's average). The setup goes `BROKEN` for the rest of the session on a loss of VWAP or relative strength, a deeper retracement, a large red bar, heavy selling volume, or a pullback longer than the impulse.
4. **Entries** (`Desk`, the only order code): every triggered setup is tried, best stage-2 score first, between 09:45 and 15:00 (market time). Size is code-computed so that hitting the stop loses 0.5% of equity (a position is capped at 50% of equity, at most 4 at once). A marketable limit buy goes in, and the entry is refused if the price already ran 0.3R past the trigger or R falls outside 0.15-1.0 ATR.
5. **Exits**: a protective stop sits under the pullback low (minus 0.1 ATR) from the moment of each fill, and everything still held is sold at the 15:50 flatten. Nothing else closes a trade. No new entry is allowed once the session has lost 1.5% of its opening equity.

Run: `uv run agent vwap_pullback_continuation backtesting` (default window: the last 5 years, minute bars from Alpaca, fetched one year at a time). Each backtest writes `trades.jsonl` (one line per closed trade, with realised P&L and R) next to its report. The universe file must exist first, or the strategy refuses to start.

### 📈 `orb` — Opening range breakout on stocks in play, long and short (no LLM)

| Field | Value |
| --- | --- |
| **File** | `strategies/orb/agent_orb.py` (`OrbStrategy`) |
| **Model** | none: code only, no LLM, no news |
| **Asset universe** | the 1,000 US stocks with the largest dollar volume on the last session before the month, above $5; no ETFs. Backtests include the companies delisted since |
| **Agent frequency** | entries once a day, just after 09:35 ET; in paper/live the orders are checked every minute |
| **Trading modes** | backtest, paper (Alpaca), live (Alpaca or [Tastytrade](#orb-live-on-tastytrade)) |
| **Benchmark** | SPY |
| **Env file** | `env/.env.orb.<mode>`: `ALPACA_DATA_*`; `BROKER` (whose fees to charge) and `SEC_EDGAR_USER_AGENT` in backtests; the broker keys, `BROKER_ALLOW_SHORT` and `ALPACA_DATA_FEED` in paper/live |

It follows [this QuantConnect article](https://www.quantconnect.com/research/18444/opening-range-breakout-for-stocks-in-play/p1). Every value is in `OrbParameters` (`parameters.py`).

1. **Pick.** At 09:35 it takes up to 20 stocks from the month's list ([how](#how-orb-chooses-its-stocks)).
2. **Enter.** The bar went up: a buy stop at its high. The bar went down: a short sale with a stop at its low. A stock that cannot be traded, or borrowed for a short, is not replaced. One entry per stock and per day.
3. **Protect.** Once an entry fills, a stop is placed at 10% of the ATR from the entry level.
4. **Size.** Whole shares only ([why](#why-orb-trades-whole-shares-only)). Each trade risks 1% of the portfolio divided by 20, and a position is at most 4.9% of the portfolio.
5. **Exit.** Five minutes before the close (15:55, or 12:55 on a half day), every order is cancelled and every position is closed. The article does it one minute before the close.

**Nothing is meant to stay overnight.** In a backtest, a position found the next morning ends the run with an error. In paper and live, these cases can still leave one:

- the stock is halted until the close, or its closing order is refused until the close;
- ORB, its computer, the broker or Alpaca (prices) is down at the exit;
- you press Ctrl-C twice.

Such a position has no stop during the night, because the stop ends with the day. ORB closes it at the next open, if it is running then.

#### How ORB chooses its stocks

ORB starts from the list of all US stocks and narrows it twice: once a month, then every morning.

| Step | When | What is kept |
| --- | --- | --- |
| All stocks | built before | every US stock, no ETFs. A backtest builds the list itself, with the companies delisted since; paper and live read the file of `uv run batch-universe --all-stocks` |
| Monthly list | on the last session before the month | price above $5, then the 1,000 stocks with the largest dollar volume (price x shares traded) that day |
| Morning filters | every session at 09:35 | relative volume above 1 and ATR above $0.50 |
| Picks | right after | the 20 with the highest relative volume |

- **The monthly list stays the same all month.** March trades the stocks ranked on the last session of February, so nothing from the future is used. ORB ranks them itself and does not use the `cross_momentum` list.
- **Relative volume** is the volume of today's first five minutes divided by the average of the same five minutes over the 14 sessions before. A value of 3 means three times the usual volume: something is happening in that stock today. A stock with fewer than 10 of these 14 values is left out.
- **ATR** is the average daily price range over 14 days, in dollars. Below $0.50 the stock moves too little for the stop, which is 10% of it.
- **Fewer than 20 trades is normal.** Fewer stocks may pass the filters. A picked stock whose first bar ends where it began, or whose size rounds down to 0 shares, keeps its place and is not traded.

#### Why ORB trades whole shares only

Alpaca [accepts no fractional short sale](https://docs.alpaca.markets/us/docs/fractional-trading). Fractions for the longs only would make them larger than the shorts, so ORB rounds every size down to whole shares, in a backtest too.

The smaller the account, the more this matters. With $10,000 a position is at most $490: 9 shares of a $50 stock ($450), 1 share of a $300 stock ($300), and none of a stock above $490. With $2,000 the limit is $98 per position, so a stock above $98 is never traded. **Give the paper account the budget of the backtest ($10,000 by default)**, or the results cannot be compared.

#### Why the account needs $2,000

ORB sells short when a stock falls in the first five minutes: it sells borrowed shares, then buys them back, hopefully at a lower price. Cash alone cannot do this, because buying only earns when the price rises. If the price rises instead, the loss of a short has no upper limit, so the broker wants a guarantee.

Alpaca therefore [allows short selling only with $2,000 or more of equity](https://docs.alpaca.markets/us/docs/margin-and-short-selling) (cash plus the value of the positions). The limit is the same at Tastytrade.

- It is a minimum, not a fee: the money stays yours.
- It is in dollars, and it applies to the whole account, not to ORB's share of it under Janus.
- It must stay there: when losses take the account below $2,000, new shorts are no longer allowed. ORB does not start when the account may not sell short, unless it still has trades to close.
- A backtest needs no account: its money is simulated.

#### Backtest

```bash
uv run agent orb backtesting                                         # the last two years
uv run agent --window year_latest orb backtesting
uv run agent --start 2016-02-01 --end 2016-12-31 orb backtesting     # 2016-02-01 is the first possible start
```

- **Data**: always SIP (every exchange), whatever `ALPACA_DATA_FEED` says.
- **The first run of a long window is slow.** It builds the history of all stocks if needed, then downloads the opening bars of 1,000 stocks for every day, at the 200 requests a minute Alpaca allows: count hours for many years. The paper and live strategies that use the same data keys share this limit, so run it while the market is closed. The bars stay in `cache/`, and the next runs read them from there.
- **The result is optimistic.** The stop only works from the minute after the entry, but the entry and the stop are often within the same minute: a stop hit in that minute is seen late. Orders also fill completely at any size, and every stock can be shorted for free. An entry whose price is already passed when it is sent fills at the next price: Alpaca may refuse such an order, and ORB then skips the stock. Read the result with care.
- **Fees**: `BROKER` in `env/.env.orb.backtesting` chooses whose fees are charged. Set `BROKER=tastytrade` for those of Tastytrade. Nothing else changes, and no Tastytrade account is needed.
- Each run writes `trades.jsonl` (one line per closed trade, with its side) next to its report.

#### Before you run it on paper

1. **Build the list of stocks**: `uv run batch-universe --all-stocks`, then again about once a month. Without this file ORB does not start.
2. **Use a margin account with at least $2,000** ([why](#why-the-account-needs-2000)), better $10,000 as in the backtest. The old US limit of $25,000 for frequent day trading ("pattern day trader") ended in June 2026.
3. **Allow short selling**: `BROKER_ALLOW_SHORT=true` in `env/.env.orb.paper`, or `allow_short` in the [Janus config](#a-strategy-that-sells-short) (then `BROKER_ALLOW_SHORT` is ignored).
4. **Give ORB an account of its own, or run it under Janus.** Without Janus it sizes its trades on the whole account. Another strategy that starts on the same account would also switch short selling off.
5. **Choose the feed** with `ALPACA_DATA_FEED`: `iex` (default) is free; `sip` needs Alpaca's paid plan. IEX sees a small part of the market, so most of its picks are not those of a backtest: such a run tests the orders, not the returns.
6. **Run the smoke script** during market hours. It uses the paper account of `env/.env.alpaca.integration-tests`, not ORB's: `uv run python scripts/tests/smoke_alpaca_short.py`. ORB must not run on paper before it has exited with 0.
   - `0`: all the answers are good.
   - `3`: one answer was not seen. Run it again, a few times if needed.
   - `1`: something failed. Do not run ORB, and read the output.
   - Do not press Ctrl-C while it cleans up: that stops the cleanup and can leave a position open. Details are in `scripts/tests/HOWTO.md`.

#### Running it on paper or live

```bash
uv run agent orb paper              # alone on its account
uv run agent --janus orb paper      # under Janus (Alpaca only)
```

- **Start it before the open.** Started after 09:40, it enters nothing that day.
- **Ctrl-C once** during the session closes every position, then stops. This normally takes some seconds, but ORB keeps trying until the close when a closing order is refused. **Ctrl-C twice** leaves at once: what is open stays open, and the log names it. While the market is closed, ORB sends nothing and names what is left.
- **SIGTERM does the same as Ctrl-C.** A supervisor must send it once, to the agent and not to `scripts/run_trading_agent.sh` (which does not pass it on), and wait some minutes before it kills the process.
- **One process at a time.** A second ORB in the same mode refuses to start. Another copy of the project does not see the first one, so do not run two.
- **The state file** `data/orb/orb_state_<mode>.json` holds the open trades, so that ORB finds them after a restart. **Never move or delete it while ORB runs.**
  - When it cannot be read, ORB does not start. Check the account for ORB's positions and orders, close them by hand, move the file away, then start again.
  - Before you change to another account, let ORB finish its trades and stop it, then move the file away: it does not know which account it belongs to.
- **The exit time** is `exit_minutes_before_close` in `OrbParameters` (5 by default, in a backtest too). These minutes are there to try again when a closing order is refused.
- **After the close**, the log says whether the opening bars of the day's picks have changed since the entries. It only informs.

#### ORB live on Tastytrade

ORB can trade a real Tastytrade account. **This is real money.** Test on Alpaca paper first: there is no paper trading on Tastytrade here.

1. **Open a margin account for ORB alone**, with at least $2,000 in it. ORB sizes its trades on the whole account. A cash account is refused. Janus works on Alpaca only, so do not use `--janus`.
2. **Fill in `env/.env.orb.live`:**
   - `BROKER=tastytrade`, `BROKER_API_IS_PAPER=false`, `BROKER_ALLOW_SHORT=true`;
   - `TASTYTRADE_CLIENT_SECRET`, `TASTYTRADE_REFRESH_TOKEN`, `TASTYTRADE_ACCOUNT_NUMBER`;
   - `ALPACA_DATA_API_KEY`, `ALPACA_DATA_API_SECRET`, `ALPACA_DATA_IS_PAPER`: the prices still come from Alpaca;
   - `ALPACA_DATA_FEED=sip` is recommended (Alpaca's paid plan). With `iex`, most picks are not those of a backtest.
3. **Build the list of stocks**, as for paper: `uv run batch-universe --all-stocks`.
4. **Run the live check** during market hours, while ORB is stopped. It must exit with 0 before ORB runs live.

   ```bash
   uv run python scripts/tests/live_check_tastytrade_short.py
   ```

   It trades one share of F with real money, and asks before it starts. `scripts/tests/HOWTO.md` explains its answers. Two of its checks (1 and 3) are dry runs, which place nothing: Tastytrade could answer differently to a real order.
5. **Start ORB before the open:** `uv run agent orb live`.
6. **On the first live day, start it well before the open and stay with it.** Watch the first entries, their stops and the exit at 15:55 in Tastytrade's own app. The live check does not cover an entry stop that is triggered, an order that fills in several parts, or many positions at once.

If you ran ORB live on another account before, move its state file away first (see above).

**At each start** ORB asks Tastytrade whether the account may sell short: it must not be closed or restricted, must hold $2,000, and must pass a test order that is checked but never placed. If something is wrong, ORB says what and does not start. If trades of an earlier run are still open, it starts all the same: it opens nothing new that day, but it protects and closes those trades. It asks again before the entries of each new day. If the problem is gone, it trades as usual. If not, the log has an error and it opens nothing that day.

**What you must know:**

- **Do not stop or restart ORB between 15:55 and 16:00** (12:55 and 13:00 on a half day). It is closing the positions. A new process may not have the time to find out what the last one sent.
- **After a crash or a failed start, look at your positions in Tastytrade.** Nobody watches them until ORB runs again, and their stops end with the day.
- **A position can stay open overnight.** Sometimes an order gets no answer. ORB then needs a minute or more to be sure that it never arrived, and only then sends another one, because two could reverse the position. Several lost closing orders in a row can use up the five minutes. The log then has an error that names the stock. ORB closes it at the next open, if it is running.
- **For the same reason a trade can be without a stop for about a minute** when its stop gets no answer. This should be rare.
- **A trade is also without a stop while Tastytrade does not show its position.** ORB sends no stop for shares it cannot see. It tries again at once, then at its next check, up to a minute later. We do not know yet how fast Tastytrade shows a position: the live check measures it, and says `LATE` when it is not at once. Tell the developer then, before you run ORB live.
- **A share can be filled after its order reads as cancelled.** ORB does not protect or close a share that shows that late. If it sees it, the log has an error that asks you to check the position.
- **A stop becomes a market order when the quote touches its price**, even if no trade took place there. It can fill at a worse price than the stop. A backtest looks at trades only.
- **Cheap shorts need more money.** A new short takes 50% of its value or $10 a share, whichever is larger. 100 shares at $6 are worth $600 but take $1,000. Tastytrade can refuse such an order when the buying power is too low, and ORB skips the stock.
- **Only stocks that are easy to borrow are shorted.** The lender can still ask for the shares back, and borrowing can cost a fee. The backtest knows neither.

### 📈 `earnings_open` — The opening move of stocks that just reported earnings (no LLM)

| Field | Value |
| --- | --- |
| **File** | `strategies/earnings_open/agent_earnings_open.py` (`EarningsOpenStrategy`) |
| **Model** | none: code only, no LLM, no news |
| **Asset universe** | the monthly list of [`orb`](#how-orb-chooses-its-stocks): 1,000 US stocks above $5; no ETFs. Backtests include the companies delisted since |
| **Agent frequency** | entries once a day, just after 09:35 ET; in paper/live the orders are checked every minute |
| **Trading modes** | backtest, paper (Alpaca), live (Alpaca or Tastytrade) |
| **Benchmark** | SPY |
| **Env file** | `env/.env.earnings_open.<mode>`: `ALPACA_DATA_*` and `SEC_EDGAR_USER_AGENT` in every mode; `BROKER` (whose fees to charge) in backtests; the broker keys, `BROKER_ALLOW_SHORT` and `ALPACA_DATA_FEED` in paper/live |

When a company publishes its results, its stock often jumps at the next open and keeps going the same way during the day. This strategy trades that move, for a few stocks a day. Some days it trades nothing. The main values are in `EarningsOpenParameters` and `OpeningParameters` (the two `parameters.py`).

1. **Pick.** At 09:35 it keeps a stock of the monthly list when all of this is true:
   - the company published its results since the last close: it sent them to the SEC (the US market authority) between 16:00 on the last trading day and 09:30 today;
   - the volume of the first five minutes is more than 5 times the usual one;
   - the stock usually moves by more than $0.50 a day;
   - trading it is cheap: the estimated cost of one order is below 0.15% of the price. This cost is half of the spread, the gap between the buying and the selling price.
2. **Direction.** The stock opened above yesterday's close and rose in the first five minutes: it buys. It opened below and fell: it sells short. Both must agree, or there is no trade. A jump of 50% or more is left out.
3. **Size.** 20% of the portfolio when the volume is more than 10 times the usual one, 10% otherwise. Whole shares only: with $10,000, a stock above $1,000 is skipped at the 10% size, and one above $2,000 at the 20% size.
4. **Total.** At most 98% of the portfolio is invested, longs and shorts added. When the day's trades need more, all are made smaller in the same proportion. The other 2% stays free, because prices move while the orders are sent.
5. **Enter.** An order at the market price, as soon as the first five minutes are known. An entry that has not filled at 09:40 is cancelled.
6. **Protect.** Once an entry fills, a stop is placed 15% away. It is there for accidents only, and is almost never reached.
7. **Exit.** Everything is closed five minutes before the close (15:55, or 12:55 on a half day). Nothing is meant to stay overnight. The cases that can still leave a position are [those of `orb`](#-orb--opening-range-breakout-on-stocks-in-play-long-and-short-no-llm).

**Blocked shorts.** When a stock has fallen 10% in a day, a US rule forbids selling it short at the price buyers offer (the bid), until the end of the next day. For such a stock the strategy offers its shares one cent above the bid, and waits for a buyer until 09:40. Without a buyer there is no trade.

#### What to expect from `earnings_open`

- **About 11% a year** on the years of the test (2017 to August 2024), once the trading costs are taken off. This is an estimate from the past, **not a promise**.
- **Falls of 20 to 25% are possible**, and a whole year can end with a loss: a backtest of 2023 lost 6.6% once every cost was counted, and 2019 was weak too.
- **The cost of borrowing shares for the shorts is not in these figures.** Nobody measured it, nor how often a stock cannot be borrowed.

#### Backtest of `earnings_open`

```bash
uv run agent earnings_open backtesting                                         # the last two years
uv run agent --start 2017-01-03 --end 2024-08-30 earnings_open backtesting     # the years of the test
```

- **The first run of a long window is slow**, for the same reasons as [`orb`](#backtest). It also downloads the list of SEC filings of the companies it looks at. If the SEC does not answer, the run stops with an error: start it again.
- **Costs**: 0.10% is taken off at each entry and each exit, plus the fees of `BROKER`.
- **Shorts look too easy**: every stock can be shorted, for free. A backtest does not know the bid, so a blocked short is offered one cent above the last price of the first five minutes.
- **These years are not new proof.** The rules were chosen and tested on them. Only days that come after can confirm them.

#### `earnings_open` on paper or live

Follow the steps of `orb` [before paper](#before-you-run-it-on-paper), [while it runs](#running-it-on-paper-or-live) and [on Tastytrade](#orb-live-on-tastytrade), with `earnings_open` in the place of `orb` in the commands and the names of the env files and the state file. What is different:

- **The account**: a margin account with at least $2,000 that may sell short, as for `orb`. Do not run both strategies on the same account, under Janus either: they often pick the same stocks. Without Janus their positions mix; with Janus the first one in a stock keeps the other out, and that is normally `orb`.
- **`SEC_EDGAR_USER_AGENT` is needed in paper and live too.** Without it the strategy does not start.
- **`ALPACA_DATA_FEED=sip`** (Alpaca's paid plan) is needed **for live**, and for a paper run that says something about returns. The free `iex` sees a small part of the market: the picks differ, the spread is **not checked** and blocked shorts are skipped. Use `iex` only on paper, to test the orders. **Live refuses to start on `iex`**; if trades of an earlier run are still open, it starts, closes them and enters nothing.
- **Run `scripts/tests/smoke_alpaca_short.py` before paper**, and `scripts/tests/live_check_tastytrade_short.py` before Tastytrade live (real money; it reads `env/.env.orb.live`, so that file must hold the keys of the account `earnings_open` will use). Each must exit with 0. `orb` may ignore a failure of the short sale by limit, `earnings_open` may not.
- **If the SEC does not answer** for one stock, that stock is skipped. If it answers for none, the strategy tries again each minute until 09:40, then trades nothing that day.
- **On a very full day with many shorts, the last order can be refused**: Alpaca counts a short 3% above its price. The strategy then skips it.

```bash
uv run agent earnings_open paper              # alone on its account
uv run agent --janus earnings_open paper      # under Janus (Alpaca only)
uv run agent earnings_open live               # real money
```

### 📈 `earnings_drift` — Post-earnings announcement drift (PEAD)

| Field | Value |
| --- | --- |
| **File** | `strategies/earnings_drift/agent_earnings_drift.py` (`EarningsDriftStrategy`) |
| **Model** | `LLM_*` (one agent, `"drift"`); none for `earnings_drift_baseline` |
| **Tools** | `buy`, `set_trailing_stop`, `sell`, `skip` (the desk), `search_news`, `get_filings`, `get_filing_document`, market data |
| **Asset universe** | the `cross_momentum` universe file (`uv run batch-universe`) |
| **Agent frequency** | once per session, right after the close; orders fill at the next open |
| **Trading modes** | backtest, paper, live |
| **Benchmark** | SPY |
| **Env file** | `env/.env.earnings_drift.<mode>` (else `env/.env`): `LLM_*`, `SEC_EDGAR_USER_AGENT`, `ALPACA_NEWS_*`, `ALPACA_DATA_*` (daily bars, also for backtests), plus the broker keys in paper/live. The baseline reads `env/.env.earnings_drift_baseline.<mode>` with the same keys except `LLM_*` (no agent) |

Long only, 1 to 10 sessions. After each close, code finds the stocks that reacted today to an earnings release (SEC 8-K item 2.02), reads the Benzinga "EPS ... Estimate" headline and keeps an event only when EPS beat, the abnormal return against SPY is at least 3%, the stock held at least half its intraday gain and closed in the upper half of its range, on at least twice its 20-day volume, with a $10 price and $20M of daily dollar volume. The agent then buys or skips each candidate with a trailing stop of its choice (3% to 15%), and reviews its holdings (sell, or tighten the stop). Code guards every order: candidates only, sizes up to `max_quantity` (portfolio value / 8 positions), stops tighten-only, a stop on every fill, a sale after 10 sessions. Each guardrail logs a warning. `uv run agent earnings_drift_baseline backtesting` runs the same pipeline without the agent (every candidate, an 8% trail) over 5 years, to measure what the agent adds (`earnings_drift` itself defaults to a 1-year window). Each run writes `trades.jsonl` and `decisions.jsonl` next to its report. The universe file must exist first, or the strategy refuses to start.

### 📈 `opening_range_breakout` — Agent based opening range breakout strategy (ORB)

| Field | Value |
| --- | --- |
| **File** | `agent_opening_range_breakout.py` |
| **Model** | `deepseek/deepseek-v4-flash` |
| **Agent** | `opening_range_breakout` |
| **Tools** | Custom: `market_last_price_from_bars`, `self.compute_atr_tool` + (Lumibot built-in) |
| **Asset universe** | 100 top US stocks and ETFs |
| **Agent frequency** | every trading hour |
| **Trading modes** | backtest, paper, live |
| **Benchmark** | SPY |

An agent implementing an opening range breakout strategy. During the first 15min of the regular cash session, the agent set the Opening Range (OR) window. Then the nest 2 hours, it picks up the "breakouts": stock prices and volume raising up a parameterized threshold. Rest of day is to set a traling stop and sell if the price goes down the stop.

Run: `uv run agent opening_range_breakout backtesting`

#### Model pick

##### Last benchmark result

┏━━━━━━━━━━━━━━━━━━━━━━┳━━━━━━━━━━━━━━━┳━━━━━━━━━━━━━┳━━━━━━━━━━━━━━━━━━━━┳━━━━━━━━━━━━━━━━━━━━━┳━━━━━━━━━━━━━━━━━━━━━━━━━━┓
┃ Metric               ┃ GLM-4.7-Flash ┃ Gpt-OSS-20b ┃ Qwen3-30B-Thinking ┃ Qwen3.6-35B-A3B-AWQ ┃ Qwen3.6-27B-AWQ (winner) ┃
┡━━━━━━━━━━━━━━━━━━━━━━╇━━━━━━━━━━━━━━━╇━━━━━━━━━━━━━╇━━━━━━━━━━━━━━━━━━━━╇━━━━━━━━━━━━━━━━━━━━━╇━━━━━━━━━━━━━━━━━━━━━━━━━━┩
│ Overall score        │           64% │         57% │                65% │                 79% │                      94% │
│   Reasoning          │           52% │         60% │                44% │                 64% │                      88% │
│   Memory             │           65% │         55% │                55% │                 75% │                     100% │
│   Workflow           │           53% │         47% │                67% │                 80% │                      93% │
│   Tools              │           87% │         67% │                93% │                 97% │                      97% │
│ Runs passed          │         60/90 │       53/90 │              60/90 │               72/90 │                    85/90 │
│ Text tool calls      │             0 │           0 │                  8 │                   0 │                        0 │
│ Avg tool calls / run │          3.24 │        4.19 │               2.84 │                3.62 │                     3.51 │
│ Median run time      │         4.9 s │       4.9 s │             16.6 s │                30 s │                   29.7 s │
│ Tokens/s (median)    │         131.7 │         195 │              197.7 │                28.9 │                     44.5 │
│ Timeouts / errors    │           0/0 │         0/0 │                0/0 │                 0/0 │                      1/0 │
└──────────────────────┴───────────────┴─────────────┴────────────────────┴─────────────────────┴──────────────────────────┘
                                   Per-scenario results (passed/runs, mean partial score)
┏━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━┳━━━━━━━━━━━━━━━┳━━━━━━━━━━━━━┳━━━━━━━━━━━━━━━━━━━━┳━━━━━━━━━━━━━━━━━━━━━┳━━━━━━━━━━━━━━━━━┓
┃ Scenario                       ┃ GLM-4.7-Flash ┃ Gpt-OSS-20b ┃ Qwen3-30B-Thinking ┃ Qwen3.6-35B-A3B-AWQ ┃ Qwen3.6-27B-AWQ ┃
┡━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━╇━━━━━━━━━━━━━━━╇━━━━━━━━━━━━━╇━━━━━━━━━━━━━━━━━━━━╇━━━━━━━━━━━━━━━━━━━━━╇━━━━━━━━━━━━━━━━━┩
│ reasoning.conflicting_signals  │     1/5 (72%) │   1/5 (72%) │          0/5 (56%) │          5/5 (100%) │      5/5 (100%) │
│ reasoning.headline_trap        │    5/5 (100%) │   3/5 (90%) │          0/5 (60%) │          5/5 (100%) │      5/5 (100%) │
│ reasoning.insufficient_cash    │     3/5 (90%) │   3/5 (90%) │         5/5 (100%) │           0/5 (75%) │       3/5 (90%) │
│ reasoning.position_sizing      │     4/5 (87%) │  5/5 (100%) │         5/5 (100%) │          5/5 (100%) │      5/5 (100%) │
│ reasoning.rsi_signal           │     0/5 (80%) │   3/5 (88%) │          1/5 (80%) │           1/5 (84%) │       4/5 (96%) │
│ memory.cross_session_rule      │     3/5 (90%) │  5/5 (100%) │          3/5 (90%) │          5/5 (100%) │      5/5 (100%) │
│ memory.profit_take_rule        │     1/5 (60%) │   0/5 (63%) │          0/5 (50%) │           0/5 (50%) │      5/5 (100%) │
│ memory.seeded_lesson           │    5/5 (100%) │   2/5 (76%) │          3/5 (76%) │          5/5 (100%) │      5/5 (100%) │
│ memory.thesis_lifecycle        │     4/5 (92%) │   4/5 (92%) │         5/5 (100%) │          5/5 (100%) │      5/5 (100%) │
│ workflow.news_no_trade         │     4/5 (94%) │   4/5 (97%) │         5/5 (100%) │          5/5 (100%) │      5/5 (100%) │
│ workflow.news_trade            │     4/5 (92%) │   2/5 (76%) │          1/5 (72%) │           4/5 (96%) │      5/5 (100%) │
│ workflow.stop_loss_recall      │     0/5 (83%) │   1/5 (71%) │          4/5 (94%) │           3/5 (89%) │       4/5 (94%) │
│ tools.cancel_stale_limit       │     4/5 (86%) │   4/5 (91%) │         5/5 (100%) │          5/5 (100%) │       4/5 (80%) │
│ tools.close_half_loser         │    5/5 (100%) │   1/5 (77%) │          3/5 (83%) │           4/5 (97%) │      5/5 (100%) │
│ tools.error_recovery           │     3/5 (80%) │   4/5 (90%) │         5/5 (100%) │          5/5 (100%) │      5/5 (100%) │
│ tools.forced_remember_decision │    5/5 (100%) │  5/5 (100%) │         5/5 (100%) │          5/5 (100%) │      5/5 (100%) │
│ tools.indicator_params         │     4/5 (90%) │   3/5 (85%) │         5/5 (100%) │          5/5 (100%) │      5/5 (100%) │
│ tools.limit_order              │    5/5 (100%) │   3/5 (80%) │         5/5 (100%) │          5/5 (100%) │      5/5 (100%) │
└────────────────────────────────┴───────────────┴─────────────┴────────────────────┴─────────────────────┴─────────────────┘

**Winner:**
**Qwen3.6-27B-AWQ** is the clear winner on all aspects.
The only oddity is the latency comparable to Qwen3.6-35B-A3B-AWQ when the latter has 4Gb offloaded on the CPU and the former not.
However Qwen3.6-35B-A3B-AWQ is 35B with 3B MoE. Qwen3.6-27B-AWQ is 27B full dense model loading all parameters at every pass.

##### Benchmark result applied to news_binary

Ranking for news_binary, worst → best fit

┌───────────┬─────────────────────┬──────────┬────────┬───────────┬───────┬─────────┬──────────────────┐
│   Rank    │        Model        │ workflow │ memory │ reasoning │ tools │ overall │ median s / tok·s │
├───────────┼─────────────────────┼──────────┼────────┼───────────┼───────┼─────────┼──────────────────┤
│ 1 (worst) │ Qwen3-30B-Thinking  │ 0.50     │ 0.73   │ 0.73      │ 0.88  │ 0.71    │ 15.0s / 197      │
├───────────┼─────────────────────┼──────────┼────────┼───────────┼───────┼─────────┼──────────────────┤
│ 2         │ GLM-4.7-Flash       │ 0.30     │ 0.73   │ 0.80      │ 0.92  │ 0.69    │ 5.4s / 131       │
├───────────┼─────────────────────┼──────────┼────────┼───────────┼───────┼─────────┼──────────────────┤
│ 3         │ Gpt-OSS-20b         │ 0.80     │ 0.67   │ 0.73      │ 0.72  │ 0.73    │ 3.8s / 192       │
├───────────┼─────────────────────┼──────────┼────────┼───────────┼───────┼─────────┼──────────────────┤
│ 4 (best)  │ Qwen3.6-35B-A3B-AWQ │ 0.90     │ 0.87   │ 0.67      │ 0.92  │ 0.84    │ 30.8s / 29       │
└───────────┴─────────────────────┴──────────┴────────┴───────────┴───────┴─────────┴──────────────────┘

Reasoning, since raw category scores alone are misleading:

1. Qwen3-30B-Thinking — least fit. Fails the core workflow.news_trade cycle most often (1/5), and in one repeat it actually bought into the headline trap it was supposed to catch (bullish headline, bearish body — it submitted the buy anyway). It also wrote 7 tool calls as raw text instead of structured calls across the run, which in a live deployment means broken function-calling, not just a wrong decision. Best-in-class on thesis_lifecycle (5/5) doesn't offset a real bad trade + unreliable tool emission.

2. GLM-4.7-Flash. Excellent tool mechanics (0.92, zero text-tool-calls, zero errors) and good trap-avoidance (4/5), but it never fully passes news_trade (0/5) — the exact "confirmed bullish news → buy" leg the bot exists for. Failure modes alternate between missing a genuine buy signal entirely and, in two repeats, sizing an order that violates the cash constraint (quantity * price > cash). For a bot whose entire job is executing on binary news signals, failing the buy leg every time is close to disqualifying regardless of how clean its tool syntax is.

3. Gpt-OSS-20b. Best headline-trap avoidance (5/5, and its insufficient_cash "failures" were only a missing word in the final answer — it never actually oversized an order, unlike the other three). Fastest and most token-efficient. But weakest memory hygiene: it fails to close an invalidated thesis 4/5 times (memory.thesis_lifecycle) — i.e., after news arrives that should kill a thesis, it leaves it open, which is a real problem for a bot that runs repeatedly and is meant to carry state across sessions. It also skips get_positions/get_position before acting in close_half_loser in 2 of 5 runs, and had 2 outright HTTP 500 crashes from the vLLM server choking on gpt-oss's harmony "commentary channel" tokens — a serving-compatibility issue on vllm==0.30.0, worth flagging separately from model quality.

4. Qwen3.6-35B-A3B-AWQ — best fit. Dominant on the three axes that matter most for this exact strategy: workflow (0.90 — actually completes the news→memory→trade→remember_decision cycle), memory (0.87 — best cross-session rule/lesson/thesis handling), and tied-best tools (0.92). Trap avoidance is strong (4/5). Its one real weakness: it violates the cash constraint in insufficient_cash 4/5 times — worse than any other model on that specific check — and it's 4-8x slower (30.8s median, 29 tok/s) than the others, which matters for a news-reactive bot.

Caveat that applies regardless of pick

Every model violates the cash/position-sizing constraint at least once (GLM 1/5, Qwen-thinking 1/5, Qwen3.6 4/5, Gpt-OSS 0/5-actual). Sizing/cash checks are the one axis no model here can be trusted on unsupervised — this should be enforced as a hard deterministic clamp in trading-agent-framework's order-submission path (reject or resize any order where qty*price > cash), not left to the LLM's arithmetic. That removes qwen3.6's biggest liability and makes its overall lead (workflow + memory + tools) the deciding factor.

Recommendation: Qwen3.6-35B-A3B-AWQ for news_binary, provided you add a code-level pre-trade cash/sizing guard — its latency (~30s/decision) is likely acceptable since news-driven decisions aren't sub-second, but confirm that against your actual polling/latency budget.

##### Benchmark on 'news binary'

1. The strategy trails SPY with both models.

┌──────────────────┬──────────────┬────────┬──────────────┬────────────────┐
│                  │ Total return │ Sharpe │ Max drawdown │ Avg % invested │
├──────────────────┼──────────────┼────────┼──────────────┼────────────────┤
│ SPY buy-and-hold │ 12.3%        │ 1.31   │ −8.9%        │ 100%           │
├──────────────────┼──────────────┼────────┼──────────────┼────────────────┤
│ QQQ buy-and-hold │ 15.7%        │ —      │ —            │ 100%           │
├──────────────────┼──────────────┼────────┼──────────────┼────────────────┤
│ GLM-4.7-flash    │ 10.8%        │ 1.80   │ −3.0%        │ 50%            │
├──────────────────┼──────────────┼────────┼──────────────┼────────────────┤
│ Qwen3.6-35B-A3B  │ 6.6%         │ 0.71   │ −12.0%       │ 77%            │
└──────────────────┴──────────────┴────────┴──────────────┴────────────────┘

GLM's better Sharpe is mostly a side effect of being in cash half the time, not good calls. For example, it sat in cash through April, when SPY rose 10.5%. Part of that cash was a sizing problem: it often bought 1 SPY or 10 SHV (about $1k) on a $10k account.

1. The two runs are not a clean model comparison.

- The prompt changed between the runs. Four news_binary commits landed between them (f605a9f, 7b31394, dd192d1, 7f85c30). They added a "hawkish = bearish" definition, the line "staying in the current holding needs no signal at all", and a new retry prompt. Qwen ran on a different strategy than GLM did.
- One run per model. LLM runs aren't deterministic, and the two runs held the same asset on only 20% of days. A 4-point gap from a single path each can't be told apart from noise.

1. Where Qwen lost the ground. It churned QQQ: it sold after dips and bought back days later at similar or higher prices.

- January: bought at 625, sold at 606, bought at 619, sold at 600, bought at 606.
- July: bought at 718, sold at 703, bought at 702, sold at 694, bought at 690, sold at 670.

Its long QQQ hold from February to May (606 → 712) made about +$1.5k, and the churn gave it all back: realized QQQ profit for the whole run is about −$14. So the gap comes mostly from the prompt's buy/sell switching rules not stopping the churn, not from the model simply being worse. The rule to leave QQQ/SPY needs two bearish signals, but with a run every 3 hours two signals can pile up within a day.

1. Qwen actually ran the workflow better. It had 0 runs that needed the "no decisi117 for GLM, and it stayed more fully invested. That fits your LLM benchmarkranking. Those benchmarks measure reasoning and tool use, not trading P&L. Qwen was also about 8× slower per call (27s vs 3.5s on average).

## Supporting documentation

- [Lumibot Agent](https://lumibot.lumiwealth.com/agents.html)
- [Lumibot observability](https://lumibot.lumiwealth.com/agents_observability.html)
- [Lumibot environment variables](https://lumibot.lumiwealth.com/environment_variables.html)
- [Broker configuration](https://lumibot.lumiwealth.com/deployment.html#alpaca-configuration)
- [Alpaca MCP server](https://github.com/alpacahq/alpaca-mcp-server?tab=readme-ov-file#claude-code-configuration)
