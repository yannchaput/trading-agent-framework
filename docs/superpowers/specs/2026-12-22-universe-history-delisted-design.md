# Universe history with delisted stocks: design

Approved by the user on 2026-12-22. Items marked **(call)** were settled by the designer.

## Intent

`cross_momentum` and `bull_bear` backtest on a universe without the stocks delisted since, and download every price from Yahoo at each
run although `cache/universe_history` exists. The user wants the same build as `cache/universe_all_stocks`, with filters as the only
difference, no download when the cache is there, and one header for the live file and the history file.

## Approaches

- **A. Alpaca for every stock, through the all-stocks build (picked).** One code path. No backtest before March 2017: Alpaca starts on
  2016-01-04 and the strategies need 300 sessions before the first review.
- **B. Yahoo for listed stocks, Alpaca for delisted ones.** Keeps January 2016, but needs a second build and mixes two price sources.

## Design

1. **One header, same order, in `us_stock_universe.json` and `us_stock_universe_history.json`**: `built`, `source`, `pool_date`, `top_n`,
   `min_market_cap`, `min_price`, `min_dollar_volume`, `lookback`, `pool_size`, `unanswered`, `bars_absent`. Then `symbols` (live) or
   `months` (history). The live file loses `date`, `total_screened` and `total_passed`; readers still accept `date`.
2. **One build, two sets of filters.** All stocks: none. History: $10, $20M a day, top 1,200. Each keeps its own cache directory.
3. **A backtest reads its prices from the cache.** It builds only when a month is missing, the filters changed, or the cached prices stop
   before the end of the window. SPY, SHV, GLD and IEF are cached too, and never listed as stocks **(call)**. The Alpaca calendar is still
   asked for once per run: it is not price data **(call)**.
4. **435 days of prices before the first month (call)**, as `warmup_trading_days=300` asks for, or from 2016-01-04. The all-stocks build
   used 400, about 274 sessions, exactly what the 12-1 month return needs. Both universes get the new value at their next build.
5. **Old Yahoo price files are refused with a clear error**, never read as if they were the new ones.
6. **The `decade` and `decade_latest` windows start on 2017-03-01** (asked by the user).
7. **The Yahoo history build is deleted**, with `UniverseBacktestData`.

## Consequences accepted

- New runs are not comparable with earlier ones.
- Backtests of both strategies need `ALPACA_DATA_*` and `SEC_EDGAR_USER_AGENT`.
- Research scripts that read the Yahoo files or import the deleted functions stop working. They are not updated.
- Live `cross_momentum` must be restarted after the merge, before a live file in the new format is written.

## Non-goals

`us_stock_universe_all.json`, the rules of the strategies, the paper/live price source, extending adjusted prices in place.
