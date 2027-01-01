# earnings_open/ -- the opening move of stocks that just reported earnings, long and short, code only

Design: `docs/superpowers/specs/2027-01-01-earnings-open-design.md`. Orders, data, paper, live and the backtest's limits: `common/opening/CLAUDE.md`.

## The rules are frozen

- **A strategy of its own, neither a switch in orb nor a subclass of it**: orb stays true to its article, and a change of its rules must not change this one unseen.
- **Never on one account with orb, under Janus either**: they pick the same stocks, and where one of two strategies may short, Janus gives a stock to the first one only, normally orb.
- **No tuning on 2016 to 2026**: these years found the rules or tested them, so a better result on them proves nothing. Only new days can, paper trading first.
- **The rules must stay those of `scripts/orb/earnings_quality.py`**, the script that tested them. Wanted differences: volumes adjusted for splits, orb's smoothed ATR, and a release of a weekend counts at any hour.
- **The cost model's coefficients and price bases go together**: they were fitted as a whole, so a new figure in one place makes the estimate wrong, without an error.
- **The ATR share comes from the days before today only, as in the study** (approximated here as the ATR over the previous close), for the cost and for the ATR minimum, which then takes that share of today's open. After a big gap, today's price gives another answer.

## Sizes

- **The two sizes and the limit on their total are the user's choices.** What the limit leaves free is the framework's buffer for prices that move before the fill (`core/CLAUDE.md`). Longs and shorts add up, as a short costs its value too.
- **All trades of a day shrink in the same proportion** when they need more. A stock too expensive for one share is taken out first, or it would shrink the others for nothing.
- **Alpaca values a market short at 3% above the ask**, so on a full day with many shorts the last order sent, long or short, can be refused. It is then skipped.

## Blocked shorts (Rule 201)

- **The strategy judges by itself which shorts may not be sold at the bid**, and sends those one cent above it: the backtest broker does not know the rule.
- **The bid must be the national one**, read on the strategy's own feed: `Strategy.get_quote` always reads IEX, a single exchange whose bid can be lower: the order could then be at the national bid, which the rule forbids.
- **On the IEX feed these shorts and the cost rule are skipped**: there is no national bid, and the cost needs the dollar volume of the whole market; with IEX's it would refuse nearly every stock.
- **With real money the IEX feed is refused**, as nothing there stops a trade that costs more than it earns. When trades are open the strategy still starts, but only closes them: positions nobody watches are worse.
- **A bid that cannot be read costs the blocked shorts only**, never the other trades of the day.

## SEC

- **Fresh answers only** (`fresh_only`, why: `fundamentals/CLAUDE.md`).
- **The SEC is asked last, about the few stocks that pass every other rule**: every second lost at 09:35 costs money.
- **One stock without an answer is skipped; when all fail, the choice is made again each minute until the deadline**: then the SEC is down, and a day without trades would look like a quiet one. In a backtest one failure ends the run, for the same reason.
- **The list of tickers is read again each day before the open**: an old one can give a ticker its former company, and its releases.
- **That list is never used in a backtest**, as it is today's: the company comes from the universe, and a stock without one is not traded.

## Protection and costs

- **The stop is for accidents only.** It is far away on purpose: a closer one costs a large part of the profit.
- **One slippage for both sides of a trade, above the framework's default**: the spread is wide at 09:35 and narrower at the exit. Limit entries pay it too, although they cross no spread, so a backtest shows blocked shorts a little worse than they are. Accepted: an exception for limits would change the other strategies' backtests.

## Log

- **Keep the format of the "chosen" lines**: with them a run can be compared with the study's trades, filled or not. A blocked short without a usable bid is not among them, it has its own line. Quantity 0 is a share of the portfolio that was not invested, because one share cost more.
