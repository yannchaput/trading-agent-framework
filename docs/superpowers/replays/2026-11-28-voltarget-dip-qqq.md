# Vol-scaled core + RSI(2) dip-buy on QQQ: replay record

Design: `docs/superpowers/specs/2026-11-28-voltarget-dip-qqq-spike-design.md` (committed before any run, 65701595).
Script: `scripts/regime/voltarget_dip_spike.py` (`check`, `dev`, `test`, 2026-11-29; frozen at 67ef2ef8 before the
held-out run). Raw output: `logs/voltarget_dip_dev.txt`, `logs/voltarget_dip_test.txt` (git-ignored). Data: Yahoo
adjusted closes cached in `cache/regime/voltarget_dip_yahoo.parquet`; guards `voltarget_dip_dev.pass` and
`voltarget_dip_test.done` (the held-out window is spent).

## Question

Re-entry after a fall is the open problem (every on/off exit failed). Does an always-invested QQQ book whose weight is
`min(1, 15% / 20-session vol)` (re-traded only on a 10-point move), forced to 100% while an RSI(2) < 10 dip is on (off
at RSI(2) > 70 or after 5 sessions), beat a static blend at the same average weight with a smaller drawdown than QQQ?

## The bar (fixed before the run, the same on both windows)

(a) total return > the static blend at the rule's average weight (A line); (b) max drawdown smaller than QQQ
buy-and-hold's; (c) mean dip trade after 10 bps round trip > 0. GO needs all three on dev, then on held-out.
Weight from closes up to t, held over t+1 (close-to-close), 5 bps per side on the traded share, cash = SHV, ^IRX/252
before 2007-01-11.

## Results (as printed)

**dev, 2006-01-03 to 2026-11-27 (5,259 sessions; already seen in an SPY version)**

| Row | Total | CAGR | Max DD | Sharpe | Calmar | Worst year | Avg w | Turnover/yr |
|---|---|---|---|---|---|---|---|---|
| **rule** | **+1362.8%** | +13.7% | **-34.4%** | 0.81 | 0.40 | -19.8% (2008) | 84% | 5.9 |
| QQQ buy-and-hold | +1746.5% | +15.0% | -53.4% | 0.74 | 0.28 | -41.7% (2008) | 100% | 0.0 |
| A line (static blend 84%) | +1224.8% | +13.2% | -46.7% | 0.76 | 0.28 | -35.6% (2008) | 84% | 0.0 |
| vt alone | +1233.9% | +13.2% | -30.3% | 0.92 | 0.44 | -22.5% (2008) | 80% | 1.9 |
| dip alone | +170.7% | +4.9% | -21.0% | 0.44 | 0.23 | -11.8% (2020) | 18% | 22.3 |
| info: rule, +1 session lag | +1275.2% | +13.4% | -41.2% | 0.79 | 0.32 | -30.9% (2008) | 84% | 5.9 |

Dip trades: 255, win rate 65%, mean +0.31%, median +1.10%. Bar: (a) PASS, (b) PASS, (c) PASS -> **dev PASS**.

**held-out, 1999-04-08 to 2005-12-30 (1,695 sessions; run once)**

| Row | Total | CAGR | Max DD | Sharpe | Calmar | Worst year | Avg w | Turnover/yr |
|---|---|---|---|---|---|---|---|---|
| **rule** | **+46.8%** | +5.9% | **-52.7%** | 0.35 | 0.11 | -22.9% (2001) | 67% | 13.0 |
| QQQ buy-and-hold | -26.2% | -4.4% | -83.0% | 0.07 | -0.05 | -37.4% (2002) | 100% | 0.1 |
| A line (static blend 67%) | -3.3% | -0.5% | -66.3% | 0.11 | -0.01 | -25.3% (2002) | 67% | 0.1 |
| vt alone | +21.6% | +3.0% | -43.8% | 0.26 | 0.07 | -14.9% (2001) | 57% | 1.4 |
| dip alone | +99.6% | +10.8% | -36.6% | 0.57 | 0.30 | -12.5% (2001) | 23% | 27.8 |
| info: rule, +1 session lag | +34.9% | +4.5% | -50.8% | 0.30 | 0.09 | -18.3% (2001) | 67% | 13.0 |

Dip trades: 103, win rate 61%, mean +0.62%, median +0.98%. Bar: (a) PASS, (b) PASS, (c) PASS -> **held-out PASS**.

**63 sessions after each QQQ fall >= 15% trough (rule vs buy-and-hold)**: the rule trails buy-and-hold after 12 of 14
dev troughs (COVID 2020-03-16: +10.7% vs +41.3%; 2009-03-09: +23.2% vs +42.7%) and 9 of 12 held-out troughs; it is
ahead only where the market kept falling (2008-10, 2022-03 on dev; 2000-11, 2001-01, 2002-02 on held-out).

## Verdict: GO on the pre-registered bar, with large caveats

All three conditions pass on both windows, so by the rules fixed before the run this is a GO. What the numbers say
behind the PASS:

- **The core does the drawdown work, the dip does the return work.** On dev, vt alone already beats the A line
  (+1233.9% vs +1224.8%) at a shallower drawdown (-30.3%) than the rule (-34.4%); adding the dip buys +129 points of
  return for 4 more points of drawdown. On held-out the dip alone (+99.6%, -36.6%) beats the combined rule on every
  metric: in the 2000-2002 bust short-term mean reversion paid and the core's long QQQ exposure did not.
- **The re-entry problem is not solved.** The weight is near 1 at most troughs only because a dip fires there; once
  the dip ends the core is back at a low vt while volatility is still high, so the 63 sessions after a trough lag
  buy-and-hold in 21 of 26 falls. The rule cuts the drawdown by being lighter, not by coming back in on time.
- **Bar (b) is weak on held-out**: -52.7% is "smaller than -83.0%", but it is still a 53% drawdown.
- The dip edge is sensitive to execution: one more session of lag costs 88 points on dev and 12 on held-out, and moves
  the dev drawdown from -34.4% to -41.2% (still inside both bars).
- Against buy-and-hold on dev the rule gives up 384 points (+1362.8% vs +1746.5%) for 19 points less drawdown; the
  bar does not ask it to beat buy-and-hold, and it does not.

## Limits

- One asset, one held-out regime (the dot-com bust, a falling market where any lighter book wins against QQQ); the
  held-out is now spent, no clean window is left for this rule.
- Close-to-close execution at the signal close (market-on-close); no open prices, no intraday drift of the weight;
  costs 5 bps per side, no taxes (255 + 103 short-term round trips).
- The 2006-01..2007-01 and all held-out cash use ^IRX/252, not a fund return.
- Parameters were not tuned here, but the idea was picked after a SPY 2006-2026 look; dev is not clean evidence.
- Not tested: other vol targets, bands or RSI levels; SPY or bull_bear as the core; leverage.
