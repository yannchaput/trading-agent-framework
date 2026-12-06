# fallout_defensive_swing_leveraged: direction + strength gate for the 3x tier

## Intent

The 3x tier (UPRO/TQQQ) is off because "ADX > 30" alone lost money (78 round trips, -$315 on the 1-ATR baseline).
The user's view: ADX gives the force of a trend, not its direction, so the step to 3x needs both. Find whether a
3x tier gated on strength *and* direction beats today's shipped setup (3x off), and at which ADX level.

## The rule tested

Only the step to tier 3 changes; below the EMA and the 2x tier are untouched (the `di_filter` study showed that
direction-down sessions at tier 2 are pullbacks that earn more, so gating 2x would sell good dips).

| Tier | Condition (close > EMA100) |
|---|---|
| 3 | ADX > `adx_x3` and (gate) ADX above its value 5 sessions ago and (gate) MACD above its signal |
| 2 | ADX > `adx_x2` (20) |
| 1 | otherwise |

Grid: `adx_x3` in {25, 30, 35, 40} x MACD gate on/off x ADX-rising gate on/off = 16 variants, plus the reference
(3x off). EMA, MACD and ADX lengths and `adx_x2` stay at today's defaults.

## Approaches

- **A. Daily replay, then minute confirmation (picked).** A throwaway script replays the tier rule on daily bars,
  with the 1.5 ATR stop and the buy-back at sale - 1%, on real fund bars where they exist and synthetic daily-reset
  2x/3x series (index return x k, minus the funds' fees) before. All variants run in minutes; 1999-2015 selects,
  2016-2026 checks once. The winner gets 1-2 ten-year minute backtests.
- B. Minute backtests only: 16 x ~1 h, exact fills, but Alpaca minute data starts in 2016, so selection and check
  would share one window. Rejected.

## Pass bar (user decision)

On both the selection period (1999-2015) and the check period (2016-2026):

- return above the reference (3x off) on the same period;
- worst drop no deeper than SPY's on the same period.

In the minute confirmation, on the decade window: return above the shipped +388.0% and worst drop no deeper than
SPY's (-33.8%). A variant failing any of these is a NO: the 3x tier stays off and no strategy code ships.

## Scope

- `scripts/regime/fdsl_3x_gate_spike.py` (throwaway, no tests, like the other spikes there).
- Only if a variant passes the daily replay: the two gates as `SignalParams` fields (off by default) in `signals.py`,
  with behaviour tests, then the minute runs through the strategy's parameters.
- Results table appended to this doc; outcome to memory.

## Left to the builder (my calls)

- ADX "rising" = ADX today > ADX 5 sessions ago (untested choice, not swept).
- Daily replay fills: switches at the next open; stop fills at the stop price, or the open when it gaps under;
  buy-back fills when the day's low reaches the limit. Fees: Alpaca's per-share regulatory fees ignored in the
  replay (shown as small in the Tastytrade/Alpaca comparison), fund expense ratios in the synthetic series.
- Daily data source: Yahoo (`^`-free tickers SPY, QQQ, SSO, QLD, UPRO, TQQQ, SHV), the source the other spikes use.
- Non-goals: tuning EMA/MACD lengths, the stop width, or gating the 2x tier.

## Results (2026-12-07)

Daily replay, `scripts/regime/fdsl_3x_gate_spike.py select`, 2000-01-03 .. 2015-12-31 (50/50 SPY and QQQ sleeves, 1.5 ATR
stop, buy-back at sale - 1%, 5 bps a side; funds rebuilt from the index before UPRO/TQQQ/SSO/QLD existed, tracking the
real funds within 0.8% a year over 2011-2015). Return bar: the reference (3x off) +32.5%; drop bar: SPY -55.2%.

| adx_x3 | MACD gate | ADX rising | return | worst drop | Sharpe | sessions at 3x |
|---|---|---|---|---|---|---|
| reference (3x off) | | | +32.5% | -73.9% | 0.19 | 0 |
| 25 | no / no | | +3.6% / -19.2% | -75.3% / -74.7% | 0.13 / 0.05 | 1495 / 919 |
| 25 | yes | no / yes | -34.7% / -25.3% | -73.5% / -73.1% | -0.02 / 0.01 | 798 / 672 |
| 30 | no / no | | +10.1% / -7.7% | -72.5% / -73.3% | 0.13 / 0.08 | 748 / 472 |
| 30 | yes | no / yes | -23.5% / -22.6% | -71.8% / -71.5% | 0.01 / 0.02 | 390 / 341 |
| 35 | no / no | | +12.8% / -3.8% | -73.8% / -73.2% | 0.14 / 0.09 | 349 / 230 |
| 35 | yes | no / yes | -0.3% / +0.3% | -71.7% / -71.4% | 0.10 / 0.10 | 194 / 170 |
| 40 | no / no | | +27.9% / +24.2% | -73.7% / -73.1% | 0.18 / 0.17 | 122 / 88 |
| 40 | yes | no / yes | +19.4% / +18.9% | -71.3% / -71.3% | 0.16 / 0.15 | 79 / 70 |
| SPY buy-and-hold | | | +88.6% | -55.2% | 0.30 | |

(Each "no / yes" cell pair is ADX-rising off / on.)

**Verdict: NO.** No variant beats the reference's return (the best, `adx_x3` 40 without gates, +27.9%), so the
direction gates do not rescue the 3x tier, and every gate lowers the return further. The drop bar alone also cannot be
met on this period: the shipped setup itself falls -73.9% against SPY's -55.2% (2000-02 and 2008 hit QQQ, which fell
-83%; with no leverage at all the rule still falls -62.8%). The 3x tier stays off; no strategy code was written.

Not run: the 2016-2026 check and the minute backtests (the plan ends on a selection NO). The engine was checked on
2016-2026 with the reference only: +299.2% / -28.7% against the real minute run +388.0% / -30.0% (same order, daily
against minute fills); no gated variant touched that window and its guard file was not written.
