# Duo Béton spike, solo (research, throwaway)

## Why

YBrain's study (`docs/studies/SWING_ACTIONS_20ANS_REDTEAM_DUO_BETON.html`, note `Duo beton YBrain comment.md`)
reports a 50/50 "Duo Béton" (ETF dual momentum + crash-managed 12-1 stock momentum): +11.6%/yr, Sharpe 0.88,
max DD -20.0% over 2006-2026 (+10.2%, Sharpe 0.80, DD -20.4% without the top-10 superstars). This spike rebuilds
it on our data, solo (no cross_momentum blend; that is a later step), and puts it through the study's own four
tests: top-10 ablation, the 5 crashes, 25 bps fees, rebalance-day offsets.

Two universes for the stock engine (user's choice "c"):

- **(a) Reproduction**: about 185 of today's large caps, 2006-2026, as the study did. Carries its survivorship
  bias; tells whether we reproduce their numbers.
- **(b) Honest**: our point-in-time monthly lists (`data/universe/us_stock_universe_history.json`, from 2016-01),
  2017-01 to 2026-11. Tells how much survives without the bias. It is the one the verdict rests on.

## Approach

One script, `scripts/regime/duo_beton_spike.py`, pandas on Yahoo adjusted daily bars, like
`voltarget_dip_spike.py` (chosen over a framework strategy through `BacktestBroker`, too slow and premature
before a GO, and over a notebook, which the repo does not use).

## The rules

**Common.** Signals on the close of the rebalance session, fills at the next session's open (Yahoo adjusted
open). Rebalance session = first session of each month + offset (0 by default; 5, 10, 15 for the offset test).
Cost on traded value per side: 10 bps base, 25 bps stress. Sharpe = annualised mean / std of daily returns,
no risk-free rate (the study's SPY Sharpe 0.65 is consistent with that). Idle cash is SHY.

**Engine A, ETF dual momentum.** SPY, QQQ, IWM, XLK, XLF, XLE, XLV, XLI, XLP, XLU, GLD, TLT, DBC, SHY.
Score = mean of the 63-, 126- and 252-session total return minus SHY's over the same span. Take the 4 best
scores (SHY excluded, its score is 0); weights = inverse 60-session volatility, normalised over the 4; a slot
whose score <= 0 gives its weight to SHY.

**Engine B, 12-1 momentum, crash-managed.** Eligible: in the universe, >= 253 sessions of bars, close >
SMA200. Score = (close[t-21] / close[t-252] - 1) / annualised 60-session volatility. Top 15, equal weight.
Overlapping tranches: 3 tranches of 1/3 each, one re-picked every month, each held 3 months (my call: the study
does not say how many). Crash brake (Barroso & Santa-Clara): exposure = min(1, 15% / realised volatility of the
unscaled book's daily returns over the prior 126 sessions); the rest in SHY.

**Duo.** 50% A + 50% B, back to 50/50 at each monthly rebalance (my call).

**Universe (a).** From the 2026-11 list, Yahoo sector and market cap; per sector the 17 largest (11 x 17 = 187,
the 2 smallest dropped). The 10 superstars (NVDA, NFLX, AVGO, TSLA, AAPL, BKNG, LRCX, AMZN, KLAC, MA) are forced
in, replacing the smallest of their sector if needed. A stock enters once it has 253 sessions (TSLA from 2011).
Bars from 2005-01 downloaded once into `cache/duo_beton/` (the universe cache starts 2013-09).

**Universe (b).** Each month, the top 500 of that month's list (lists are ordered by 63-session dollar volume;
500 as a large-cap proxy, my call), bars from `cache/universe_history/bars/`.

**Ablation.** The same 10 superstars removed from the universe (both a and b).

## Windows

- Engine A alone: 2006-01-03 to 2026-11-19 (Yahoo ETFs, no survivorship).
- (a) Duo: 2006-01-03 to 2026-06-30 (the study's cutoff), also reported to 2026-11-19.
- (b) Duo: 2017-01-03 to 2026-11-19. Engine A on the same window for the 50/50.
- Crashes, SPY peak to trough: 2007-10-09..2009-03-09, 2011-04-29..2011-10-03, 2018-09-20..2018-12-24,
  2020-02-19..2020-03-23, 2022 calendar year. Plus calendar years for the heatmap table.

## Pass bar (fixed before any result)

**Reproduction (a), reported, not judged:** "reproduced" if the 2006-2026-06 Duo CAGR is within 2 points of
11.6% and its max DD within 5 points of -20.0%.

**GO for the strategy, on (b) 2017-01..2026-11, Duo 50/50, 10 bps, offset 0. All five:**

1. Sharpe >= SPY buy-and-hold Sharpe on the same window;
2. max drawdown no deeper than -25%;
3. ex-top10: Sharpe >= 0.8 x the full-universe Sharpe;
4. 25 bps: CAGR loss <= 2 points;
5. offsets 0/5/10/15: all four CAGR > 0 and max - min <= 3 points.

GO leads to step two: the same tests with cross_momentum as the stock engine and/or as collateral when the regime
is bearish. NO: nothing is built; the result goes to memory and the study gets an answer.

## Output

Console tables: per engine and Duo, CAGR / Sharpe / max DD / sub-periods (2006-15, 2016-21, 2022-26) / crashes,
for full, ex-top10, 25 bps, each offset; calendar-year returns; the pass bar line by line. No plots.

## Known limits

- (b) still misses stocks delisted inside the window (pool = today's screener plus IWB/IWM/VTI).
- (b) has no 2008 or 2011; only Engine A is seen through them without bias.
- (a)'s 185 is a guess at a list the study never published.
- DBC starts 2006-02-06: until it has 252 sessions it is not eligible (A runs on 13 ETFs in 2006-07).
- The 2017-2026 window has been used by other spikes, but never for this strategy; the study's numbers were seen
  before these rules were written, so (a) is not a test, only a reproduction.
