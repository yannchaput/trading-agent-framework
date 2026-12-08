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

The plan ended there (no 2016-2026 check, no minute backtests). The user then asked for the same table on 2016-2026
anyway (below), so that window is no longer a clean holdout. The engine check on 2016-2026 with the reference only:
+299.2% / -28.7% against the real minute run +388.0% / -30.0% (same order, daily against minute fills).

## Second look: 2016-2026 (asked for after the selection NO)

Same replay, `window` mode. Bar: reference +299.2%, SPY drop -33.7% (SPY +330.7%, Sharpe 0.84).

| adx_x3 | gates (MACD / ADX rising) | return | worst drop | Sharpe | sessions at 3x |
|---|---|---|---|---|---|
| reference (3x off) | | +299.2% | -28.7% | 0.71 | 0 |
| 25 | none / rising | +213.7% / +243.5% | -33.8% / -31.8% | 0.54 / 0.62 | 1463 / 859 |
| 25 | MACD / both | +167.0% / +179.2% | -34.8% / -29.7% | 0.53 / 0.56 | 780 / 627 |
| 30 | none / rising | +292.6% / +284.4% | -31.5% / -30.2% | 0.67 / 0.68 | 770 / 492 |
| 30 | MACD / both | +259.7% / +238.6% | -30.0% / -29.9% | 0.66 / 0.64 | 435 / 375 |
| **35** | **none / rising** | **+300.8% / +322.3%** | **-28.2% / -28.4%** | 0.69 / 0.73 | 408 / 276 |
| 35 | MACD / both | +290.6% / +295.3% | -27.5% / -27.8% | 0.71 / 0.71 | 228 / 217 |
| 40 | none / rising | +272.0% / +285.4% | -28.1% / -27.6% | 0.68 / 0.71 | 182 / 144 |
| 40 | MACD / both | +253.2% / +253.2% | -27.8% / -27.8% | 0.68 / 0.68 | 108 / 108 |

Two variants pass this window (`adx_x3` 35, no MACD gate), by +1.6 and +23.1 points over the reference, and both fail
2000-2015 (+12.8% and -3.8% against +32.5%). **Still NO: no variant passes both periods.** The two windows disagree on
the rising-ADX gate (it adds 5 to 30 points here and loses 4 to 23 points in 2000-2015).

### Why 3x does not pay (`lessons` mode)

Round trips, gross, adx_x3 30 / 40, no gates (2016-2026; 2000-2015 in brackets):

| fund | trips | avg per trip | stopped | avg stop | 10 sessions after a stop: higher, avg |
|---|---|---|---|---|---|
| 2x | 199 / 188 (298 / 259) | +1.22% / +1.75% (+0.33% / +0.64%) | 30% / 31% (27% / 27%) | -4.1% / -3.9% | 66% / 66%, +1.6% / +2.2% |
| 3x | 72 / 34 (84 / 17) | +0.31% / -2.10% (+0.55% / -0.27%) | 43% / 59% (30% / 53%) | -5.2% / -5.5% | 55% / 40%, -1.3% / -5.7% (80% / 89%, +6.5% / +11.1%) |

- **A 3x entry earns less than a 2x entry** although it carries 1.5x the exposure, and it is stopped more often (43-59%
  of trips against 30%). ADX above 30-40 marks a trend already stretched, and a daily-reset 3x fund pays for chop.
  The spread of trip returns was not computed; with 34-72 trips the gap to the 2x trips may be within noise.
- **Missing the rebound is real in 2000-2015 and false in 2016-2026.** After a 3x stop the fund was higher 10 sessions
  later 80-89% of the time (+6.5% to +11.1%: bear-market rallies) in 2000-2015, but only 55% and 40% (-1.3%, -5.7%)
  in 2016-2026, where the stops mostly saved money. 2x stops are higher after 10 sessions in about 60-66% of cases in
  both periods, as the earlier study found.
- **A wider stop for 3x does not help.** 3x stop of 1.5 / 2.25 / 3 / 4.5 ATR / none (2x stays 1.5), `adx_x3` 30, 2016-2026:
  +293 / +231 / +234 / +237 / +170%, drop -32 to -36%; `adx_x3` 40: +272 / +224 / +228 / +228 / +190%. In 2000-2015 the
  width changes nothing (+0% to +10% at 30, +24% to +29% at 40, all below the reference +32.5%). The 3x stop is already
  1.5x wider in percent than the 2x one, since an ATR scales with the fund's leverage.
- **The MACD gate removes earning 3x sessions** and lowers the return in both periods; direction is already given by
  the close above the EMA100.
- **The drop that hurts is not the 3x tier's:** with 3x off, the rule falls -73.9% in 2000-2015 (-62.8% unleveraged),
  because below its EMA it holds the index whenever MACD turns up through bear-market rallies.

## Third look: the below-EMA tier-1 rule in bear rallies (`bear` mode)

Asked after the lessons above. Today, below the EMA100 a sleeve holds the index (tier 1) when MACD is above its signal,
else parks. Variants (3x off, 2x tier unchanged): **A** today, **B** always cash below the EMA, **C** index only when MACD
is above its signal *and* above zero. Bar, fixed before running: beat A on return with a drop no deeper, on both periods.

| below-EMA rule | 2000-2015: return, drop, Sharpe | 2016-2026: return, drop, Sharpe |
|---|---|---|
| A today (MACD up) | +32.5%, -73.9%, 0.19 | +299.2%, -28.7%, 0.71 |
| C MACD up and > 0 | +117.1%, -60.4%, 0.35 | +267.5%, -31.1%, 0.70 |
| B always cash | +92.6%, -61.1%, 0.31 | +261.8%, -32.1%, 0.70 |
| SPY buy-and-hold | +88.6%, -55.2%, 0.30 | +330.7%, -33.7%, 0.84 |

**Verdict: NO for B and C** (both win 2000-2015 by a wide margin, both lose 2016-2026 on return and drop).

The index in each state (open-to-open, state at the previous close), annualised over those sessions:

| | SPY 2000-15 | SPY 2016-26 | QQQ 2000-15 | QQQ 2016-26 |
|---|---|---|---|---|
| above EMA | +4.7% (2700) | +13.6% (2222) | +8.1% (2638) | +15.2% (2170) |
| below, MACD up (rally) | +7.7% (511) | +35.6% (199) | **-25.1%** (566) | +0.3% (207) |
| below, MACD down | -1.3% (814) | +8.8% (325) | +1.8% (821) | **+56.3%** (369) |

- **Bear rallies lose only in QQQ's slow bears:** QQQ rally sessions compounded -39.7% in 2000, -20.4% in 2002,
  -15.5% in 2008. SPY rally sessions earned in both periods (2020 alone +16.2%).
- **In 2016-2026 the rallies are the rebound:** dropping them (B, C) costs 32-38 points and deepens the drop. Same pattern
  as the 3x stop: what protects in a slow bear (2000-02, 2008) costs in a V-shaped one (2020, 2025).
- **Cash below the EMA does not fix 2000-2015 alone:** B still falls -61.1%, deeper than SPY; the rest of the loss is
  taken above the EMA (2x funds in rallies that cross the EMA100).
- A few episodes drive every gap (QQQ 2000/2002/2008, SPY 2020); the per-session means are noisy (a few hundred sessions each).

## Fourth look: three levers on 2016-2026 (`levers` mode)

Asked after an attribution of 2016-2026 (shipped rule, 3x off): the QQQ sleeve made +238% against QQQ +545%; parked
(tier 0) sessions missed QQQ +56%/yr; out-after-stop sessions dodged -22% to -32%/yr (the stop works); SPY 1x
sessions earned more than 2x sessions (+25.7% against +19.6%/yr), so ADX > 20 does not pick the leverage sessions.

Levers: **1 never park** (below the EMA hold 1x, the stop stays the defence); **2 leverage by volatility** (2x when the
index's 20-day realised volatility is under a cap, in place of ADX > 20); **3 decide at the close** (same information,
traded at the previous close instead of the next open; stops and buy-backs keep the session's own open and low).
Bar, fixed before running: beat today on return with a drop no deeper, in both 2016-2020 and 2021-2026.
2000-2015 for information only. 23 variants; the main ones (return, drop, Sharpe):

| variant | 2016-2020 | 2021-2026 | 2016-2026 | 2000-2015 (info) |
|---|---|---|---|---|
| A today | +82.7%, -28.7%, 0.69 | +125.0%, -28.9%, 0.74 | +299.2%, -28.7%, 0.71 | +32.5%, -73.9%, 0.19 |
| 1 never park | +105%, -39% | +203%, -38% | +540%, -39% | -15%, -80% |
| 3 at the close | +115%, -29% | +127%, -32% | +367%, -32% | +22%, -74% |
| 2 vol < 12% / 15% / 20% | +119 / +139 / +151%, -21 to -27% | +45 / +55 / +78%, -20 to -25% | +212 / +273 / +326% | +33 / +21 / +80% |
| 2 vol < 25% | +143.0%, -33.9%, 0.93 | +127.6%, -27.7%, 0.68 | +452.5%, -33.9%, 0.78 | +100.8%, -64.8%, 0.30 |
| 1+2 vol < 12% | +138.9%, -25.2%, 0.98 | +120.2%, -25.0%, 0.79 | +394.7%, -25.2%, 0.85 | -30.9%, -73.3% |
| **1+2+3 vol < 12% (only PASS)** | +131.2%, -24.9%, 0.92 | +129.3%, -26.9%, 0.85 | +418.7%, -27.0%, 0.87 | -47.6%, -77.6% |
| 1+2+3 vol < 15% | +193.5%, -26.2%, 1.06 | +95.9%, -26.5%, 0.66 | +447.6%, -26.8%, 0.83 | -22.6%, -74.3% |
| SPY | +104.9%, -33.7%, 0.86 | +113.1%, -24.5%, 0.85 | +330.7%, -33.7%, 0.84 | +88.6%, -55.2%, 0.30 |

- **One pass of 23, and fragile:** 1+2+3 at a 12% cap beats today by only 4.3 points in 2021-2026; its 15% neighbour
  loses 29 points there. One pass in 23 tries is what luck gives.
- **Every lever that adds return adds drawdown** (never park: +241 points, drop -39%; at the close: drop -32% in
  2021-2026), except the volatility cap, which cuts the drop (-20% to -27%) but loses 2021-2026 return at caps under 25%:
  2021-2026 bulls ran at 15-25% volatility, so a low cap kept them at 1x.
- **Never park + 2x only in calm markets (1+2, cap 12%) is the consistent risk-adjusted gain:** Sharpe 0.92-0.98 and
  0.79-0.85 against 0.69 and 0.74, drop -25% to -27% against -29%, in both halves, with or without lever 3. It is
  classic volatility-managed exposure. Its cost is slow bears: -31% to -48% in 2000-2015 against +32.5%.
- **Lever 3 alone** gains in 2016-2020 (the COVID V) and nearly nothing in 2021-2026; it is also the hardest to build
  (the strategy would have to decide near 15:50 on an intraday price).

## Fifth look: minute backtest of levers 1+2 (never park + 2x under 12% volatility)

`park_below_ema` False and `vol_x2` 0.12 as strategy settings (off by default, tests in `test_signals.py` and
`test_strategy.py`), decade window 2016-01-04 .. 2026-10-05, run `012853`, against the shipped rule `000937`
(same window, same code with the defaults). Lever 3 (decide at the close) was not built.

| | baseline `000937` | levers 1+2 `012853` |
|---|---|---|
| return | +388.0% | **+409.8%** |
| CAGR | 15.9% | 16.4% |
| worst drop | -30.0% | **-24.6%** |
| Sharpe | 0.82 | **0.93** |
| Calmar | 0.53 | 0.67 |
| volatility | 20.7% | 18.1% |
| correlation with SPY | 0.67 | 0.87 |

By year (return, worst drop inside the year), baseline / new: 2016 +8.4 / +5.4; 2017 +25.9 / +25.5; 2018 +0.7 / -3.2
(-14.6 / -20.5 drop); 2019 +20.3 / +27.2; **2020 +21.4 / +52.7**; 2021 +23.2 / +11.3; 2022 -26.2 / -20.9; 2023 +48.9 /
+36.6; 2024 +19.8 / +25.6; 2025 +15.3 / +22.9; **2026 +30.1 / +10.4**.
2016-2020: +100.7% / +148.6%. 2021-2026: **+143.2% / +105.0%**.

- **Passes the plan's minute bar** (return above +388.0%, drop no deeper than -33.8%), but **fails the halves bar of the
  replay** (beat today in both 2016-2020 and 2021-2026): it loses 38 points in 2021-2026.
- **The gain is one year:** without 2020 the baseline is ahead (+302% against +234% compounded over the other ten years).
  In 2020 the volatility cap cut the exposure into the crash and the never-park rule held the index through the V.
- It lagged in the calm 2016-2018 bull (SPY and QQQ volatility mostly above 12%, so the sleeves stayed at 1x), and in
  2023 and 2026 (rebounds led by high-volatility tech), and gained in 2019, 2024 and 2025.
- The daily replay said +131% / +129% for the two halves; the minute run gave +148.6% / +105.0%, so the replay was
  too kind to 2021-2026 and the lever's edge is a single-year effect.
