# ray_dalio: from leveraged ETFs to a plain macro ETF basket

## Intent
Bring `ray_dalio` in line with the documented "Ray Dalio Idea Meritocracy Regular" strategy (BotSpot listing; prompts and
tickers from LumiBot's `ai_trading_team_ray_dalio_idea_meritocracy.py`). We had ported its leveraged sibling. The new
version replaces the old one and still decides daily.

Success: the agents beat an equal-weight basket of the same ETFs, after costs. Beating SPY is NOT the goal.

## Approaches
- **A. Official macro ETFs, extended (picked by the user).** Real diversification, smallest change.
- B. Macro + sector ETFs: mostly adds equity risk, overlaps `sector_pods`.
- C. Macro + capped stock sleeve: hard to tell macro skill from momentum.
- Dropped: the bull_bear stock universe (first request). It loses bonds, gold and the dollar, and macro data does not
  separate single stocks.

## Universe: 22 ETFs, unleveraged, long only
Official 13: SPY QQQ IWM VNQ EEM FXI TLT IEF TIP GLD DBC UUP SHV.

Added 9, each a bet the 13 cover poorly. "Explained" = share of weekly moves the other 12 (without SHV) reproduce, 2013-2026.

| ETF | Bet | Explained |
|---|---|---|
| HYG | US high-yield credit | 68% |
| EMB | emerging-market dollar debt | 68% |
| XLP, XLV, XLU | defensive sectors | 60%, 60%, 64% |
| XLE | energy companies | 73% |
| EWJ | Japan | 60% |
| INDA | India | 53% |
| DBA | agriculture | 23% |

Left out: near-copies (XLK, VTV, USMV, XLF, XLI, EFA, FXE: 86-95%), GDX/SLV/USO (follow GLD/DBC), FXF/FXY (thinly
traded), DBMF (itself an active strategy), CPER (a partnership whose exemption from the 10% US withholding on
non-US residents' sales could not be confirmed; DBC, UUP and DBA carry Alpaca's `ptp_with_exception` flag, 2026-12-22).

## Changes
1. `prompts.py`: the 22 ETFs with a one-line description each; the leverage rule is replaced by a diversification rule.
   Analysts get the official wording ("be direct", "expose weak assumptions").
2. The disagreement agent takes over the official trader's duties: justify each override of an analyst, use variable
   weights, spread across growth, duration, inflation/commodities, international/currency and defensive sleeves.
3. Agents see prices: code adds a label per ETF to the context, from completed sessions only: above or below its 200-day
   average, and up or down over 3 months. (Warmup stays at 10: the framework already loads at least 283 sessions.)
4. The disagreement agent sees the current portfolio weights (the official trader checks them) and is asked to change a
   holding when the evidence changed. Before, each day started blind, which caused heavy trading.
5. README, the package docstrings, `ray_dalio/CLAUDE.md` and the tests follow.

## Unchanged, on purpose
- Code trades the basket, not a fifth agent: the trader agent ignored the basket. This is the one departure from the docs.
- The three analysts run in parallel (they never see each other's views).
- `submit_basket` checks, 3% rebalance band, SHV as the remainder, at least 3 positions.
- Model from the env file, not GPT-6 Luna.

## Non-goals
No leverage, inverse funds, stops, volatility targeting or regime overlay. No equal-weight code in the strategy: the
reference is computed offline from the same window. No backtest is part of this change.

## Left to the builder
Exact prompt and label wording; where the trend helper lives.
