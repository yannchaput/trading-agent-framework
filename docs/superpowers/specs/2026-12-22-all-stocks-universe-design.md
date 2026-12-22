# All-stocks universe with delisted companies: design

Project 1 of 2. Project 2 is the "Diamonds in the Rough" strategy, which has its own design.

Items marked **(call)** were settled by the designer, not asked for by the user, and can be changed.

## Intent

The user wants to port Lumibot's "Diamonds in the Rough" (stocks far below their high, with a turnaround catalyst) and
use its backtested returns and drawdown to decide whether it goes into the portfolio.

Today's point-in-time universe cannot support that decision:

- It keeps only stocks above $10 trading $20M a day, top 1,200. On 2026-04-01 that left 7 stocks that were 40% below
  their high and turning up.
- Its pool is today's listings. In the cache of 6,991 symbols, every last bar is from September 2026 or later, so a
  company that failed in 2023 is in no month's list. For a turnaround strategy, those are the losing trades.

## Goals

1. A second universe with no market-cap, price, volume or top-N limit, for backtests (one list per month) and for
   paper/live (one list).
2. The backtest lists include companies that were later delisted, with their prices up to their last session.
3. A holding that is delisted during a backtest is closed at a realistic value, not frozen at its last price.
4. Each run reports how many delisted companies were included and what is still missing.

## Non-goals

- `cross_momentum`, `bull_bear` and the other strategies keep their universe and files. Their backtests do get the delisting rule
  of section 5, like every backtest.
- The search tool, agents, theses, catalyst deadlines and prompts belong to project 2, as does wiring the company ID
  into the filings tools and the company name into the news source.
- No paid data. No EODHD.
- No fill model for thinly traded stocks. Project 2 reports how much of the return comes from them.

## Anti-goals

- A failure hidden by a default: missing data that silently shrinks the universe, or a bankruptcy paid at its last price.
- Knowledge of a future delisting reaching the strategy or its agents before it happens.

## What was tested (2026-12-22)

| Question | Result |
|---|---|
| Does Alpaca serve bars of dead tickers? | Yes for all 8 failures tried. Of 40 random tickers from the SEC 2022 Q4 file that are not in today's pool, 32 had November 2022 bars |
| Does Yahoo? | Only 2 of 7 found, under their later OTC tickers |
| Who lists the dead tickers? | SEC "Financial Statement Data Sets", one zip per quarter. `sub.txt` has the company ID (`cik`), name, industry code and an `instance` file name that often starts with the ticker (`big-20221029_htm.xml`). 2022 Q4 has 8 of 9 known failures, and 1,445 tickers that are not in today's pool (some are renames) |
| What does the SEC file miss? | About 40% of 2022 Q4 filers have no ticker in `instance`. First Republic does not file with the SEC |
| Alpaca inactive assets? | No use: 19,121 rows, none of the known failures |
| iShares past holdings? | No use: the date is ignored, today's list always comes back |
| Can a buyout be told from a failure? | Alpaca corporate actions had a merger for 4 of 4 buyouts. SEC submissions had an 8-K item 1.03 (bankruptcy) for 4 of 4 failures |

The zips are at `https://www.sec.gov/files/dera/data/financial-statement-data-sets/<YYYY>q<N>.zip`, about 110 MB each. They
need the `SEC_EDGAR_USER_AGENT` header (403 without it).

## Approaches

1. **A new build in its own module, Alpaca prices, behind a flag of the existing batch (picked).** The user suggested a new
   mode of the batch, and asked for approach 1 of the strategy, no volume limit and delisted stocks. `batch-universe
   --all-stocks` starts it. The pure ranking (`monthly_lists`) and the `UniverseHistory` file format are reused.
   Trade-off: a second price cache.
2. **Add options to the existing Yahoo build.** Least code, but Yahoo has almost no dead tickers, so goal 2 fails.
3. **Move every strategy to the new build.** One universe to maintain, but it changes the results of `cross_momentum` and
   `bull_bear` and makes their earlier runs not comparable.

## Design

### 1. Listings: who existed, and when

A *listing* is one company under one ticker for a period:

    ticker, cik, name, first_session, last_session

The pool is the union of:

- **Today's stocks:** the existing `build_history_pool()`, already unfiltered (about 6,900 symbols).
- **Dead tickers from the SEC file:** 10-K and 10-Q filers of every quarter from one year before the window to its end, with
  a ticker-like `instance` prefix.
- **Dead tickers from Alpaca corporate actions:** acquired companies, worthless removals, and the old symbol of a change to a
  bankruptcy ticker (`BIG` to `BIGGQ`). This recovers part of what the SEC file misses.

Rules:

- **A company counts once.** SEC rows are merged by `cik`. If the company is still listed today, only today's ticker is
  kept, because Alpaca links the history across a rename.
- **A ticker can belong to two companies over time** (`BBBY` died in 2023 and is used again today). The strategy always sees
  the plain ticker, and the date decides which company it is. Prices of the two are never joined. Bars of a dead listing
  are requested with Alpaca's `asof` set to a date when that company still used the ticker. Alpaca joins the owners of a
  ticker in one series all the same, so a series is cut after more than 90 sessions without a trade, or after a halt that
  ends more than 3 times higher.
- **Industry code 6221 (commodity trusts such as DBA) is dropped (call)**: they file 10-Ks but are funds.
- **A listing is dead** when its last bar is more than 10 sessions before the build date, the staleness the ranking already
  uses. A shorter gap is a halt.

### 2. Prices

- Alpaca daily SIP bars for the whole pool, live and dead, from one source. Earliest possible date: 2016-01-04.
- Two series per listing, in the columns `parse_yahoo_frame` already produces: adjusted `open/high/low/close/volume`, and
  `traded_close/traded_volume` as really traded. Both are needed: reverse splits are common among fallen stocks, and
  SunPower's adjusted close on 2024-01-02 is $170.80 while it traded at $4.88.
- Cached as one parquet per listing in `cache/universe_all_stocks/`, apart from the Yahoo cache. A backtest reads the cache
  and downloads nothing.
- The cache keeps the existing guarantees: a build lock, files written to a temp name then renamed, and an index that never
  claims a window its file lacks.
- Adjusted prices are adjusted up to the download date. A window download therefore replaces a listing's file and never
  appends to it.
- The file of a dead stock is final once it had been silent for more than 90 sessions at its download: a later build keeps
  it, unless it needs an earlier start. A shorter silence can be a halt, so that stock is asked for again.

### 3. Monthly lists

`monthly_lists` with zero price and volume floors and no top-N cut. A stock is listed for a month when it has at least 63
earlier sessions and traded within the last 10. No other filter. Saved as `us_stock_universe_all_history.json`.

The paper/live list is today's stocks with no filter, saved as `us_stock_universe_all.json`.

Commands:

    uv run batch-universe --all-stocks                              # paper/live list
    uv run batch-universe --all-stocks --history --start 2025-12    # monthly lists and prices

### 4. Backtest data source

A `BacktestDataSource` over the cache:

- `bars()` picks the listing that owns the ticker at `cutoff` and returns only its bars up to `cutoff`.
- `sessions()` uses the Alpaca calendar, as `AlpacaBacktestData` does.
- A ticker outside the pool (SPY, or a parking fund) is fetched from Alpaca as usual.

### 5. Closing a delisted holding

**This is core backtest behaviour, decided by the user: one rule for every backtest and every data source (Yahoo, Alpaca, the
all-stocks cache), with no option to turn it off.**

- An asset has stopped trading when its last bar is more than 10 sessions before the end of the source's data.
- How it ended is looked up only when a held asset stops trading, by one core module, and cached on disk. So a run without
  a delisted holding makes no lookup.
- The company ID comes from the listing when the source has one, else from the SEC's current ticker list.

| How it ended | Evidence | Holder receives |
|---|---|---|
| Buyout | Alpaca corporate action: cash, stock or mixed merger | Last traded price |
| Bankruptcy | 8-K item 1.03 from 30 days before to 90 days after the last session, or an Alpaca worthless removal | Zero |
| New ticker | Alpaca name change to another exchange ticker | Last traded price |
| Unknown | None of them | 45% of the last price |

- **Zero for a bankruptcy (call).** The last exchange price can be far too high: Silicon Valley Bank stopped at $106.04. Shares
  may still fetch a little over the counter, so zero is slightly pessimistic, which suits a test meant to reject.
- **45% when unknown (call).** The 55% loss is the correction Shumway and Warther (Journal of Finance, 1999) estimate for missing
  returns of Nasdaq stocks delisted for poor performance. One named constant.
- If both a merger and a bankruptcy are found, the bankruptcy wins **(call)**.

Broker behaviour:

- The holding is closed at the first clock advance after its last bar, so nothing is known early.
- Open orders on the asset are cancelled first. Later orders on it are refused with a message an agent can understand.
- The close appears in the trade ledger as a sell marked as a delisting, with no fee, and reaches the strategy's order hooks
  like any other fill. Project 2 uses that to close the thesis.
- How a holding ended is never shown before the close happens.
- A lookup that fails (network, missing credentials) does not abort a long run: the holding is closed as unknown, with a WARNING
  and the reason `lookup failed` in the ledger **(call)**.
- An earlier run that held a stock to its delisting kept it at its last price until the end. Such a run can differ from a new one.

### 6. Failures and reporting

- The build stops and saves nothing when a source fails, or when more than 1% of **today's** stocks have no bars. This is the
  existing rule.
- The newest SEC quarter may not be published yet: a 404 on the last quarter is a warning, on any other quarter an error.
- Dead tickers with no Alpaca bars are left out, counted and listed. They do not stop the build: 8 of the 40 sampled had none.
- `parameters["universe"]` in `settings.json` records the mode `all_stocks_point_in_time`, the number of live and dead
  listings, the dead tickers without bars, and the SEC filers without a readable ticker.
- The run log has one line per delisted holding: ticker, date, reason and amount received.

### 7. Known gaps

- Small filers without a ticker in the SEC file and absent from Alpaca's corporate actions.
- Companies that do not file 10-K/10-Q with the SEC: some banks, most foreign companies.
- A holding halted for more than 10 sessions at the end of the data looks dead.

The bias becomes much smaller. It does not reach zero, so a good result still has to be compared with a simple basket from the
same universe and confirmed in paper trading.

## Checks before this is done

- Unit tests with fakes only, no network. They must cover:
  - a ticker reused by a second company;
  - a rename;
  - each of the three endings;
  - an order on a dead asset;
  - no knowledge of a delisting before it happens;
  - the same delisting behaviour from the Yahoo, Alpaca and all-stocks sources;
  - unchanged results for a run in which no holding stops trading.
- A real build for 2022-06 to 2024-12. The lists must contain `SIVB` in 2023-03, `BIG`, `TUP` and `SAVE` in early 2024, and not
  after they stopped trading.
- **A measurement of the bias:** an equal-weight basket of stocks 40% below their high, with and without the dead listings, on
  the same window. One throwaway script, not kept.
- The project's quality gate.

## Left to the builder

- Module and class names, the shape of the listing file, and how dead tickers are grouped into `asof` requests.
- Reading only `sub.txt` from the zip by HTTP range, or downloading the zip and keeping only `sub.txt`.
- Where the core delisting module lives, and how the delisting fill passes through the order tracker.
- Build time is not measured. The number of Alpaca requests grows with the window, so build the window needed first.
- `data/` and `cache/` are found from the project root, so a build run inside a worktree does not see the main checkout's cache.
- CLAUDE.md: a few lines in `common/` (why there are two universes, the ticker-by-date rule) and `backtesting/` (delisting rule).
