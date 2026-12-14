# fdsl: volatility-targeted leverage on the shared Rebalancer (design)

## Why

An independent review (2026-12-14) found that the shipped rule (1x/2x tier by EMA100 and a 20%/25% volatility cap,
1.5 ATR stops, buy-back) earns its excess return from leverage, not timing: Sharpe 0.91 against 0.95 for QQQ on
2016-2026, and a -72.5% drop on 1999-2015 that the decade window hides. Its stops and buy-back no longer pay
(+0.4 pt CAGR on 2016-2026, -1.0 pt on 1999-2015, same drop) yet carry most of the code.

In a daily replay, sizing each sleeve continuously by its index's volatility beat the tier on Calmar in every window,
both execution lags and 5 of 7 foreign indices, with targets from 22% to 30% forming a plateau. At a 28% target:
2016-2026 +23.1% CAGR / -33.5% drop / Calmar 0.69 against +22.4% / -38.5% / 0.58; 1999-2015 drop -68% against -71%.

User decisions (2026-12-14): the design's worst drop is accepted at about -70%; a sleeve may go under 1x (the
"never in cash by signal" rule is lifted, floor 0.5x); target 28%; market orders through the shared `Rebalancer`;
trade once per session at 10:00 ET.

## Goals, non-goals, anti-goals

- **Goal:** more CAGR than today's rule with a shallower worst drop and a higher Calmar, judged once against the
  bar below.
- **Goal:** much less code: the rule becomes four target weights handed to `common/rebalancer.py`.
- **Non-goals:** intraday reaction (the signal is daily), stops of any kind, the EMA trend filter, a third sleeve or
  another asset, futures or margin, a cash-account settlement guard.
- **Anti-goals:** tuning the target, floor, band or window after seeing the acceptance run; keeping old-rule code
  "just in case" (git keeps it).

## Approaches

1. **Rewrite fdsl in place on the shared `Rebalancer` (chosen).** Same strategy name, env files, Janus slice and
   dashboard history. Deletes the sleeve state machine, the reconciliation and the state store.
2. New strategy next to the old one: two names and ~1,150 lines of a dropped rule; the backtest already gives the
   comparison. Rejected.
3. Keep fdsl's own limit-order engine and swap only the rule: the user accepted market orders to reuse the shared
   Rebalancer. Rejected.

## The rule

Each session, at the first tick (10:00 ET), per sleeve (`spy`: SPY/SSO, `qqq`: QQQ/QLD), from the index's daily
closes of completed sessions (through yesterday, as today):

- `vol` = standard deviation of the last 20 daily log returns x sqrt(252) (as `signals.read_tier` computes it today).
- `L` = clip(`target_vol` / `vol`, 0.5, 2.0), `target_vol` = 0.28.
- Weights of the book, with `weight` = 0.49 per sleeve:
  - `L >= 1`: 1x fund `weight x (2 - L)`, 2x fund `weight x (L - 1)` (exposure `weight x L`).
  - `L < 1`: 1x fund `weight x L`, 2x fund 0. The Rebalancer parks the rest in SHV.
- The band is per sleeve, on exposure (amended 2026-12-14, before any acceptance run): a sleeve is traded only when
  its held exposure, `(1x value + 2 x 2x value) / (weight x portfolio value)`, is more than 0.15 from `L`. Then both
  funds are in the target (0 when unused) and go exactly to it; otherwise neither is traded (both passed as `keep`).
  A per-fund band left small holdings unsold and could move exposure the wrong way.
- `Rebalancer` settings: `parking_symbol` "SHV", `rebalance_band` 0, `min_trade_pct` 0.005. The 2% left over is the
  framework's `BUY_BUFFER`, kept in cash.
- When either index lacks a reading (fewer than 21 closes, or a NaN), the session has no rebalance at all, with a
  warning: the Rebalancer sells in full every held fund missing from the target, so a partial target would sell the
  sleeve without a reading. (Builder's call, simplest safe rule; a missed session is caught up the next day.)

Expected turnover from the replay: about 13 rebalances a year on the SPY sleeve and 21 on QQQ (median gap 6-7
sessions).

## Shape of the code

- `signals.py`: a pure function from a daily close series and the settings to `L` (and the `vol` behind it, for the
  log), plus a pure function from the two sleeves' `L` to the four weights.
- The strategy file: `sleeptime` "1D", `iteration_start_time` 10:00; each tick reads the two indices' daily bars,
  logs one line per sleeve (`vol`, `L`, weights), builds `target_portfolio(weights, cash_buffer=BUY_BUFFER)` and calls
  `Rebalancer.rebalance`. The Alpaca-only `ConfigurationError` stays (Janus runs on Alpaca; fees in backtests).
- Removed: `rule.py`, `reconcile.py`, `store.py` and their tests, the stop, buy-back, split and order-refresh code,
  and the parameters `ema_length`, `vol_x2`, `vol_x2_entry`, `atr_length`, `stop_atr`, `buyback_dip`, `buyback_days`,
  `limit_offset`. Added: `target_vol`, `vol_length` (20), `leverage_min` (0.5), `leverage_max` (2.0),
  `rebalance_band`, `min_trade_pct`, `parking_symbol`, `rebalance_time` "10:00".
- The old state files under `data/` are left alone (user data); the strategy no longer reads them.
- Package `CLAUDE.md` rewritten to the new decisions (the "never in cash" and stop bullets go); the strategies index
  line updated.

## Backtests

- Daily timestep (`timestep="day"`), Alpaca daily bars with the Yahoo splice before 2016-01-04 for the warm-up, as
  today's `_alpaca_with_yahoo_history`. On daily bars an order sent during a session fills at the next open, so a
  backtest trades one session later than live (live fills at 10:00 the same day). The replay found the result
  insensitive to that day (+23.0% vs +23.1% CAGR on 2016-2026).

## Acceptance (pre-registered 2026-12-14, one run, no retuning)

- **Reference:** a minute backtest of today's shipped rule (main, unchanged) on 2016-01-01 .. 2026-12-04, run before
  the rewrite; the user marks it as the dashboard's validated fdsl run in place of `2026-12-08_203358` (old rule).
- **Candidate:** one daily backtest of the new rule on the same window.
- **Pass, all of:** CAGR at or above the reference; worst drop no deeper than the reference's; Calmar above the
  reference's; in each half (2016-01-01 .. 2021-01-04 and 2021-01-04 .. 2026-12-04, split on the session equity) a
  Calmar at or above the reference's.
- **Fail:** the rewrite is not merged; the result goes to memory. No second run with other settings.
- Then a forward check on paper before the live slice changes rules.

## Tests

- Pure: `L` at, below and above the caps; NaN and short history; weights for `L` = 2, 1.5, 1, 0.7, 0.5 sum to
  `weight` per sleeve when `L >= 1` and to `weight x L` when below.
- Strategy (hand-written fakes): one rebalance per session at the first tick, with the expected `TargetPortfolio`
  (four funds, zeros included); an index without a reading means no rebalance that session and one warning; the
  non-Alpaca `ConfigurationError`.

## Left to the builder

- Whether `signals.py` keeps its name or the two functions move into the strategy module.
- How the `RebalanceParams` protocol is satisfied (a small frozen dataclass, as ray_dalio does).
- The exact log line wording.
- How long the paper forward check runs before the live slice switches: the user decides.
