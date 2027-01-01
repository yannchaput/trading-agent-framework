# earnings_open: trade the opening move of stocks that just reported earnings

Status: approved by the user on 2027-01-01.

## 1. Why

ORB loses money: its average trade earns less than the spread it pays. The user's idea is quality over quantity: fewer trades, each
strong enough to pay its costs. On 2017 to August 2024, years not used to find the rules, ORB's stocks that had just reported earnings
passed a test whose pass mark was written beforehand ([record](../replays/2027-01-01-orb-earnings-quality.md)).

**Goals:** a strategy of its own, in backtest, paper (Alpaca) and live (Alpaca or Tastytrade), with more money in the better trades.
**Non-goals:** changing ORB's results; AI agents; holding overnight; parking idle cash in a fund; tuning the rules on 2017-2024.
**It has failed if** it holds a position overnight, trades on a filing that was not public yet, or its backtest and the test record
pick different trades without an explanation.

## 2. Rules

**[user]** marks what the user decided, **[test]** what the test fixed, **[call]** a choice of this design.

| Step | Rule |
|---|---|
| Stocks | ORB's monthly list: the 1,000 most traded above $5, delisted companies included in backtests; ATR(14) above $0.50, counted as the ATR share of the days before (approximated as the ATR over the previous close) times today's open **[test]** |
| Earnings | An 8-K with item 2.02 accepted by the SEC from 16:00 of the previous session's day to 09:30 today **[test]** |
| Volume | 09:30-09:35 volume above 5 times the mean of the 14 previous ones (at least 10 known) **[test]** |
| Cost | Estimated half spread below 0.15%, from price, opening dollar volume and the same ATR share, with the test's coefficients **[test]** |
| Direction | The first 5-minute bar goes the same way as the overnight gap: up = long, down = short. A gap of 50% or more is left out **[test]** |
| Size | **20% of the portfolio when the volume is above 10 times normal, 10% otherwise [user]** |
| Total | **At most 98% of the portfolio value invested, longs and shorts added; the other 2% is the framework's buffer [user]**. When the day's trades need more, all are reduced in the same proportion |
| Shares | Whole shares, rounded down; a stock too expensive for one share is skipped **[call]** |
| Entry | Market order, as soon as the opening bars are finished; none is sent from 09:40 on **[call]** |
| Protection | A stop 15% away from the entry level, sent once the entry has filled **[call]** |
| Exit | Everything is closed from 15:55, five minutes before an early close too; nothing overnight **[call]**, as ORB |

**Blocked shorts.** US Rule 201 forbids selling short at the bid once a stock has traded 10% below its previous close, until the end of the
next day. So when the opening bar's low, or yesterday's low, is 10% or more below the close before it, the short is sent as a limit order
at the bid + $0.01, and cancelled at 09:40 if it has not filled. The bid must be the national one (SIP feed) and within 20% of the opening
bar's close, as in the test; without one there is no entry. `Strategy.get_quote` always reads IEX, one exchange whose bid can be below the
national one, so the quote is read on the strategy's own feed. On IEX these shorts are skipped **[call]**. In a backtest, which has no
quotes, the limit is the opening bar's close + $0.01.

## 3. What was measured

All on the 2,485 trades of 2017 to August 2024, net of the half spread at entry. The first table sells the blocked shorts at the 09:35
price, so only its differences count.

| Entry, exit, protection | Net per trade |
|---|---|
| 09:35 price to the official close, no stop (the test) | 0.33% |
| Next trade to 15:55, no stop | 0.33% |
| **One minute later** to 15:55, no stop | **0.27%** |
| Next trade to 15:55, stop at 3% / 5% / 8% / 10% | 0.10% / 0.19% / 0.26% / 0.28% |
| Next trade to 15:55, **stop at 15%** | **0.33%** |
| Next trade to 15:55, stop at 1 / 1.5 / 2 ATR | 0.12% / 0.17% / 0.25% |

- **Speed is worth money**: entries should leave within 30 seconds of 09:35.
- **The stop is for a disaster only.** It is almost never reached, and a closer one costs a large part of the profit.

| Size, blocked shorts at their real fills | Per year | Worst fall | Per year at half the profit |
|---|---|---|---|
| 10% for all | 8.4% | -10.4% | 4.1% |
| **20% / 10%** | **14.8%** | **-13.5%** | **8.5%** |

**Expect less than 14.8%.** The table leaves out the half spread of the 15:55 exit (0.05% on ORB's trades) and the seconds lost at the
entry: about 0.20% a trade is left, or roughly 11% a year. About 15 sizing methods were compared on these years. Falls of 20 to 25% are
possible, and 2019 and 2023 were almost flat in the table, so a loss once the exit is paid too (2023: -6.6% in a backtest of the strategy).

## 4. Approaches

| | Way | Trade-off |
|---|---|---|
| **A (chosen by the user)** | A strategy of its own that shares ORB's order code | ORB stays true to its article, results are separate; the shared code must move first |
| B | A switch inside ORB | Fewer files, but two strategies under one name |
| C | Extend `earnings_drift` | Both are about earnings, but it holds for days, only buys and uses an AI agent: almost nothing to share |

How A shares the code **[call]**: what both need moves out of `orb/` into `common/opening/`, and both strategies use it. Copying the desk was
rejected (650 lines where each fix would be needed twice), and so was making the new strategy a subclass of `OrbStrategy`: a change of ORB's
rules would silently change this one.

## 5. Parts

```
common/opening/          moved from orb/: desk, trades, lost orders, state file, live data, backtest data, lists, bar maths
  strategy.py            OpeningStrategy: today's OrbStrategy without its choice of trades
orb/                     its parameters, its `select`, and OrbStrategy
earnings_open/           parameters.py, signals.py (pure rules), earnings.py (SEC), agent_earnings_open.py, CLAUDE.md
```

- **`OpeningStrategy`** does everything but choose: lists, opening bars, entries, minute checks, exit, state, backtest. A strategy gives
  its parameters and one method: from the day's candidates to the day's picks.
- **`Candidate`** also gets the opening volume, the previous close in today's shares, and yesterday's fall.
- **`Pick`** also says how to enter: a stop (ORB), a market order, or a limit. The desk sends that order and protects its fill as today.
  The saved state holds it too; ORB has never run on paper or live, so no old state file has to be read.
- **New in the desk:** an entry limit that has not filled is cancelled at 09:40. One that filled in part follows ORB's rule: the rest is
  cancelled at the next minute's check, and the shares held get their stop. Alpaca refuses a stop while the entry works, and a smaller
  position is better than one without protection.
- **Log lines and errors** name the running strategy, not "orb".

**Earnings.** The SEC is asked last, and only about the stocks that pass every other rule: a few a day, so about a second. It goes through
`read_earnings_events`, and a filing accepted after the clock is dropped. In a backtest the company comes from the universe's listing, never
from today's ticker list. A stock without a known company, or unknown to the SEC (404), is not traded.

**A stale answer must not pass for a fresh one.** When a refresh fails, the SEC client serves its old copy with a warning: this morning's
release would be missing unnoticed. It gets an option to raise instead, off by default, so the strategies that use it today do not change.

**Order of the work at 09:35, paper and live:** opening bars finished (not before 09:35:15, as ORB) -> price rules -> SEC -> sizes -> entries,
largest relative volume first. Leaving by 09:35:30 is a target, not a condition: the time of each entry is logged. So that one slow answer
does not hold back every entry, the SEC is asked about several stocks at once, with 5 seconds at most for each.

## 6. When something goes wrong

- **The SEC does not answer in time for a stock:** that stock is skipped with an error. When it answers for none, the selection is tried again each
  minute until 09:40. In a backtest it ends the run: a quiet day would hide it.
- **A short cannot be borrowed, or the broker refuses it:** skipped, not replaced.
- **Too many opening bars missing:** no trade that day, as ORB.
- **Lost orders, restarts, a stopped run, a refused stop:** the shared desk, unchanged.

## 7. Running it

- Name `earnings_open`, settings in `env/.env.earnings_open.<mode>`, the same variables as ORB. SEC access (`SEC_EDGAR_USER_AGENT`) is now
  needed in paper and live too. Short selling must be allowed, on a margin account with at least $2,000.
- Janus: needs `allow_short`, as ORB. ORB and this strategy must not share an account, under Janus either: they pick the same stocks, and Janus refuses the second one in a stock.
- **Backtest:** default two years, $10,000, SIP minute bars, the broker's fees, and **10 bps of slippage a side [call]**: 13 measured at the
  entry and 5 at the exit, rounded up. It also applies to the limit entries, which pay no spread in reality: blocked shorts look about
  0.10% worse than they are. Accepted, as exempting limits would change other strategies' backtests.
- **Paper needs Alpaca's paid SIP feed to say anything about returns.** On the free IEX feed the volumes cover a small part of the market,
  so the picks differ: such a run only tests the orders. The cost rule is off on IEX, with a warning: it needs the real dollar volume and would
  refuse nearly every stock. **Live refuses IEX**: it does not start, or, with trades of an earlier run still open, only closes them.
- **Before paper**, `smoke_alpaca_short.py` must exit with 0; before Tastytrade live, `live_check_tastytrade_short.py` too. Both gain a check
  of a short entry by limit. The user runs them.

## 8. How we know it works

1. **ORB is unchanged:** the same backtest before and after the move gives the same trades and the same equity, to the cent.
2. **Same trades as the test:** over 2023, at least 95% of the trades of `scripts/orb/earnings_quality.py` are picked, and every other
   difference is explained. Known causes: this strategy adjusts volumes for splits, smooths the ATR as ORB does,
   and counts a filing made on a weekend before 16:00.
3. **Tests without network** for each rule at its limit: 5x and 10x volume, 98% total with reduction, the 16:00 and 09:30 filing times, a
   Monday and a holiday, a filing after the clock, blocked and free shorts, a partly filled limit at 09:40, a restart with a limit at work.
4. **The user runs the backtests:** 2017 to August 2024, then the last two years. Neither is new evidence; both check the code. Paper trading
   is the first real one, and shows how often a short cannot be borrowed.

## 9. Left to the builder

Names inside the modules, the split of the move into commits, and the log wording.
