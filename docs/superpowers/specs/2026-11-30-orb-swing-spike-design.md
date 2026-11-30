# ORB swing spike (research, throwaway)

## Why

Find a strategy that makes money in the choppy late-2026 market and is a return stream separate from bull_bear.
The candidate is the opening range breakout (ORB) on stocks "in play" (Zarattini, Barbon & Aziz), adapted to how
the account is run: Tastytrade cash account, long only, whole shares, buys only with the cash it has, positions
held overnight under a stop. A few hundred dollars today, sized for several thousand.

`vwap_pullback` (intraday, same data stack) lost 43.9% over 5Y, so the edge is checked before any strategy is built.

## The rule tested

- **Universe**, ranked monthly from the cached Yahoo pool (`monthly_lists`, data before each month only): traded
  price >= $5, 63-session mean dollar volume >= $5M, top 3,000. Small caps stay in (cross_momentum's floor is $10,
  $20M, top 1,200).
- **Each session**, from Alpaca SIP five-minute bars (raw prices, 09:30-10:30): a symbol qualifies when its first
  bar is green (close > open), its daily ATR(14) at the prior close is >= $0.50, and its relative volume (first
  bar's volume / the mean first-bar volume of the 14 prior sessions, >= 10 of them present) is >= 1.
- **Entry**: at 09:35, the top free-slot candidates by relative volume get a buy stop at the first bar's high
  (cash reserved, as a cash account must); filled at the first later bar whose high reaches it, at the bar's open
  when it gaps through. Unfilled at 10:30: cancelled.
- **Exit**: only the stop. Initial stop = entry - k x ATR; after every close it rises to the highest close since
  entry - k x ATR (never lowers). A day that opens under the stop exits at the open (gap), otherwise at the stop.
- **Book**: $5,000 start, 5 slots, 1% of equity at risk per trade (shares = risk / (k x ATR)), capped at 1/5 of
  equity and by cash, whole shares. Tastytrade fees (`brokers/fees.py`), slippage 10 and 20 bps per side.
  Proceeds are usable from the next session.

## Windows

- Development 2016-02-01 to 2022-12-30: k in {1, 2, 3} is chosen here, at 20 bps.
- Holdout 2023-01-03 to 2025-12-31: run once, with that k.
- Regime 2026-10-01 to 2026-11-19 (the pool's last bar): reported, not judged (about 35 sessions).
- Correlation of daily returns with bull_bear's 5Y run `2026-11-05_012455` (2021-09-20 to 2026-10-05).

## Pass bar (fixed before any result)

GO only if, at 20 bps with the k chosen on development:

1. development CAGR >= 8% and Sharpe >= 0.7;
2. holdout CAGR > 0 and Sharpe >= 0.5;
3. correlation with bull_bear's daily returns <= 0.5.

On a GO, a second step compares the stop raised daily, hourly and continuously (five-minute bars over each
taken trade's holding period) before a strategy design. On a NO, nothing is built.

## Already decided for a strategy built on a GO

- Tastytrade live, Alpaca paper; cash account, long only, whole shares, no margin.
- No native trailing stop on Tastytrade: a resting `STOP` raised on a schedule (frequency from step two), the
  same mechanism on Alpaca paper so paper predicts live.
- The universe is refreshed by the strategy itself through `ensure_universe_history` (its own file and
  thresholds), **in the evening, never during the cash session**: the evening before a month's first session.
  On failure it keeps the previous month's list, warns, and retries the next evening; it never trades on an empty
  or partial list.

## Known limits

- The pool is today's NASDAQ screener plus IWB/IWM/VTI: stocks delisted since are missing (larger for small caps,
  flatters the result). 2016 months hold about 1,400 symbols, 2026 about 2,800.
- Day 1 after the 10:30 window is seen through Yahoo's daily low only: a low before the entry is assumed not to
  have hit the stop (afternoon lows above the morning's are invisible).
- Yahoo daily (adjusted) and Alpaca SIP (raw) are joined through each day's adjustment ratio.
