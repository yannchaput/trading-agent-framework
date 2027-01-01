# ORB long/short, and short selling in the framework

Date: 2026-12-30. Branch: `feat/orb-long-short`. Version after this work: 0.4.2.

Marks used below: **[user]** decided by the user, **[proposed]** shown to the user and accepted with the approach,
**[call]** decided by the author while writing; the user can change it on review.

## 1. Why

The user wants to trade the opening range breakout (ORB) strategy of
[this QuantConnect article](https://www.quantconnect.com/research/18444/opening-range-breakout-for-stocks-in-play/p1)
on Alpaca, "by the book", with every gap reported. The user runs the backtest and judges the result. **[user]**

The article is long and short, and the framework cannot short today. So this is two pieces of work in one branch:
short selling as an opt-in framework feature, then the strategy on top of it.

## 2. Goals, non-goals, anti-goals

Goals:

- `uv run agent orb backtesting` (with `--window` or `--start/--end`) and `uv run agent orb paper` run the same strategy code.
- Any window from February 2016 can be tested, so that 2016, the article's only published year, can be compared.
- Shorts work in the backtest broker, on Alpaca, in the cash check, in the dashboard, and **under Janus**. **[user]**
- Version bumped to 0.4.2. **[user]**

Non-goals:

- Shorts on Tastytrade or IBKR. They stay long-only; ORB refuses to start there.
- Leverage above 1x. The article's 5% cap on 20 positions never uses its 4x setting.
- Modelling borrow fees, short dividends or margin calls. ORB holds nothing overnight.
- Tuning parameters, or the article's reader variants (1-minute range, 2,000 stocks, reversing on a stop).
- Any LLM agent.

Anti-goals:

- Any change in the behaviour, the results or the API calls of a strategy that does not short.
- A short opened by accident: by a long-only strategy selling too much, or by a sell crossing from long to short.
- A position held overnight, or left without a stop because one order failed.

## 3. Approaches considered

- **A. Teach the framework to short, off by default (chosen by the user).** One code path for backtest and paper. It changes
  shared code, so the other strategies need a proof of no change.
- **B. A separate backtest broker for shorts.** Leaves today's broker alone, but two brokers must then keep the same fill and
  cash rules, and every other shared change is still needed.
- **C. A standalone research script first.** Quickest answer, but it cannot trade on paper and is thrown away afterwards.

## 4. The strategy, by the book

Source of truth: the article's C# project. Values are in its code.

| Rule | Value |
|---|---|
| Universe | Set at the first session of each month, kept until the next: price > $5, top 1,000 by the dollar volume of the previous session, SPY excluded |
| Opening bar | 09:30-09:35, opening auction included |
| Relative volume | Volume of today's opening bar / mean volume of the previous 14 opening bars |
| ATR | 14 days, daily bars, Wilder's smoothing, through yesterday, in dollars actually traded |
| Filter, at 09:35 | Relative volume > 1 and ATR > $0.50 |
| Selection | The 20 highest relative volumes |
| Direction | Close > open: long. Close < open: short. Equal: no trade |
| Entry | Stop order at the opening bar's high (long) or low (short) |
| Stop | 10% of the ATR from the entry **level** (not from the fill price), sent once the entry has filled |
| Size | Whole shares: the smaller of `1% x portfolio / 20 / (0.1 x ATR)` and the position cap |
| Exit | At 15:55, five minutes before the close, early closes included, in a backtest too **[user]** (the article: one minute). Then: cancel every order, close everything at market. **No position is held overnight [user]** (6.4) |

A selected stock that cannot be traded (equal open and close, size under one share, not shortable) is **not replaced** by the
21st, as in the article. One entry per stock per day; no re-entry after a stop.

### Differences from the article

| Difference | Choice |
|---|---|
| ETFs: the article trades them, except SPY | Stocks only, delisted ones included **[proposed]** |
| Position cap: 5% of the portfolio | 4.9%, so that 20 positions fit beside the framework's 2% reserve **[proposed]** |
| Slippage: none in the article | The framework's 5 bps per side; `backtesting_slippage` can be set to 0 to compare **[proposed]** |
| Fees: QuantConnect's default broker | Alpaca's (`BROKER=alpaca`) |
| Capital: $10 million | $10,000 by default **[call]**. The cap is then $490, so a stock above $490 is never traded and sizes are rounded down |
| Volume history: a stock new to the universe has none for 14 days | Read for the sessions before it entered, so it can trade on day one **[call]** |

The $10,000 matters when comparing with the article: a second run with a large budget shows how much whole shares cost.

## 5. Short selling in the framework

### 5.1 The switch

- `Broker.allow_short: bool = False`. A broker that has it off behaves exactly as today.
- Backtest: `Strategy.allow_short` (class attribute, default False) is passed by the runner to `BacktestBroker` and recorded in
  `settings.json`.
- Alpaca alone on its account: `BROKER_ALLOW_SHORT=true` in the strategy's env file. `configure_account` then sets
  `no_shorting=False`.
- Janus: the Janus config decides (5.5), never the strategy's env.
- ORB refuses to start (`FatalStrategyError`, message naming the setting) when its broker does not allow shorts.

### 5.2 Every order opens or closes, never both

The position alone cannot tell what an order means: if a protective stop fills while it is being cancelled, the closing sell
sent next would find a flat position and open a short. So an order that shorts, or that belongs to a strategy that shorts, says
what it is for:

- `Order.intent`: `open`, `close`, or None. None keeps today's meaning: a buy opens, a sell closes.
- **`open`** is refused when the opposite side is held. A sell with `open` also needs `allow_short`.
- **`close`** is refused when its quantity exceeds the position on the other side minus the open closing orders. On a flat
  position it is always refused.
- ORB sets the intent on every order. A sell without intent can never open a short, whatever the settings.

One pure helper decides this from the order and the signed position. `Strategy.submit_order` (when `allow_short` is on), the
backtest broker and Janus all use it, so an Alpaca account traded without Janus is covered too.

### 5.3 Money

A short adds its proceeds to cash, so cash alone overstates what can be spent. The rule everywhere:

    free money = cash - 2 x value of the shorts
               = portfolio value - longs - shorts

- With no short this is today's `cash`, so long-only strategies see no change.
- An order that opens, long **or short**, costs its value. An order that closes costs nothing and is never refused for money: a
  cover must always go through.
- `Strategy.spendable_cash()`: unfilled opening orders of both sides are debited, entry stops included; protective stops are not.
  The positions it needs are read only when `allow_short` is on, so other strategies make no extra API call.
- `_check_buy_budget` covers every opening order, not only buys.

### 5.4 Backtest broker and Alpaca

Backtest:

- Positions keep a positive quantity and a `side`, as the brokers report them. An added short averages its entry price; a cover
  leaves it unchanged.
- The two rejection checks (submission and fill) use 5.2 and 5.3.
- Slippage already goes against the trader on both sides. The sell fees apply to the opening sale.
- A held short of a stock that stopped trading is covered at the ending price, as a long is sold.
- Every stock is assumed shortable at no cost. Alpaca gives no history of what could be borrowed. It is a known optimism, and
  so is ignoring the short-sale restriction after a 10% fall.

Alpaca:

- A short is a plain `sell` on a flat position; the request builder does not change. Alpaca refuses fractional shorts, so
  `validate_order` cannot decide it alone: the opening check refuses a fractional short.
- `is_shortable(symbol)` reads the raw `/assets/{symbol}` answer: `shortable` and `borrow_status == "easy_to_borrow"`. **Not
  `get_asset`**: Alpaca removed `easy_to_borrow` from the answer in November 2026 and the installed SDK's model still requires it.
- Shorting needs $2,000 of equity. ORB checks `shorting_enabled` at start and stops with a clear message.
- The margin multiplier stays 1, as today. Alpaca's documentation does not say whether shorts work at 1. The smoke script finds out
  and is a gate before ORB trades on paper, not before the backtest. If 2 is needed, **the user decides then**, because it applies to
  the whole account, the other Janus slices included. 5.3 still bounds the money in that case.
- `pending_cancel` is read as `CANCELED` for every broker user today. That mapping is not changed. ORB does not rely on it: before a
  closing order it waits until Alpaca reports the cancel as final, then reads the position again.

### 5.5 Janus

Several strategies share one Alpaca account, and Alpaca nets their positions per stock. Two facts shape this part:

- Alpaca rejects almost any order opposite to one already resting on the same stock (its wash trade table). ORB's protective stop
  could then block another strategy's **exit**.
- Every Janus process configures the account when it starts, so the last one started would decide whether shorts are allowed.

Design:

- **Config**: `{"name": "orb", "budget": 3000, "allow_short": true}`. Default false; anything but a JSON boolean is refused.
- **Account**: shorts are switched on when any listed strategy has `allow_short`, off otherwise. Every process computes the same
  answer from the same file. A slice may short only if its own entry says so.
- **Exclusive stocks**: a slice with `allow_short` may open a position only in a stock where no other slice has shares or open
  orders, and which the account does not hold outside the slices. While it has a position or an open order there, no other slice
  may open one in that stock. Closing is never refused by this rule. Between long-only slices nothing changes.
- **The cost of that rule**: while ORB is in a stock, normally from 09:35 to 15:59 at most, another strategy's **buy** of it is refused
  with `JanusRefusedError`. Alpaca would refuse most of those orders itself. ORB skips the stock when the other strategy was first.
- **A stopped or crashed strategy must not block the others.** Each process syncs only its own rows, so another slice's rows can be
  stale. A row that would cause a refusal is first re-read at Alpaca, with the account's real position: orders that have ended and a
  position that is gone refuse nothing. This only reads; no process writes another slice's fills. A position ORB really left open
  does keep the block, on purpose.
- **Closing sells are also checked against the account's real position** when any slice may short. Alpaca's `no_shorting` no longer
  stops an oversell on that account, so Janus must, for the long-only slices too.
- **Ledger**: `holdings` replays fills into a signed quantity. No schema change, so the live ledger file needs no migration. The
  long-only guarantee stays in the order check, which refuses to send an oversell.
- **Slice money**: rule 5.3 on the slice, and the same rule on the real account before sending an opening order.
- **`close_position` and `close_all_positions`** cover shorts with a buy.
- **Dividends** are split between long holdings only. A short held over a dividend date is logged as a warning and its charge
  stays outside the slices; ORB never holds overnight.
- The $2,000 minimum applies to the whole shared account, not to the slice.
- All of it runs inside the existing `write_lock()`, network reads outside it where they are today.

**Standalone on a shared account stays unsafe**: a long-only strategy started alone on the same account switches shorts off, as
its own settings say. So ORB needs either its own Alpaca paper account or Janus. The README says it.

### 5.6 Dashboard

`AverageCostBook` learns shorts, only when told to: today a sale with no shares held means missing history and is reported as
unmatched, and that must stay for long-only accounts.

- Backtest runs: told by `allow_short` in `settings.json` (absent in older runs: false).
- Accounts: told by a fill whose side is `sell_short`. To be confirmed on the paper account by the smoke script.
- Janus slices: told by the config.
- Each closed position shows its side; for a short, the entry and exit prices keep their columns.

## 6. The strategy's code

`packages/strategies/src/trading_agent_strategies/orb/`, registered as `orb`. Expected parts, all small:

- `parameters.py`: the values of section 4.
- `signals.py`: pure functions: ATR, relative volume, selection, direction, levels and size.
- `universe.py`: the monthly lists.
- `data.py`: puts together the general data sources of 6.2; no cache code of its own.
- `desk.py`: orders, stops, the 15:59 exit, restart.
- `agent_orb.py`: the hooks.

### 6.1 Day flow

1. Before the open: this month's list, daily bars and ATR, the previous 14 opening volumes.
2. 09:35: read the opening bars, select, send the entry stops.
3. Entry filled: send the protective stop. If its price is already passed, close at market at once.
4. 15:59: cancel all orders first, then close all positions.
5. At the close: check that nothing is held (6.4).

A backtest moves its clock in one-minute steps, as `vwap_pullback` does, or the stops would only be placed at 15:59.

Paper and live also run a check every minute, from the broker's state: a position without a stop gets one, a missed fill is
handled. An entry still partly filled at the next check has its remainder cancelled and the filled part protected, because
Alpaca refuses the protective stop while the entry rests. A backtest needs none of this and iterates once a day.

Today's picks and stop levels are saved in the state file, so that a restart during the day protects and closes the right
positions. Closed trades go to `trades.jsonl` with their side, so the long and short halves can be compared.

### 6.2 Data

- **Opening bars**: one request per day and per 500 stocks. Measured: about 1 second a day for 1,000 stocks still listed. Dead
  companies need extra requests, grouped by `asof` as `ensure_bars` does, so the real figure is higher. Cached on disk per day and
  feed, so a second run downloads nothing. A backtest cannot see a bar before 09:35 of its day.
- **Minute bars** in a backtest: only the day's selected stocks, regular hours only, cached on disk. Measured: 0.3 second a day. Only
  the current day stays in memory.
- **Memory: read in pages, from a disk cache [user]**, so that a run of any length cannot run out of memory. Two new general types in
  `src/trading_agent_framework/backtesting/data/`, usable by any strategy, with nothing about ORB in them **[user]**:
  - `DayCache` (disk): one file per day. It asks a given function only for the stocks missing from that day's file.
  - `DayPagedData` (memory): a data source that wraps another one. It serves minute bars one day at a time from a `DayCache`, drops the
    old days, and passes everything else to the wrapped source. It never returns a bar that closes after the cutoff.

  ORB uses both as they are, for the opening bars (last 15 days in memory) and for the minute bars (1 day). The existing
  `YearChunkedData` and `CachedDataSource` stay for strategies with a fixed list of stocks: a one-year page would download a full year of
  minutes for each stock picked even once, and `CachedDataSource` finds a file by ticker alone, whatever its dates or owner.
- **Prices are those traded that day** (unadjusted), for the entry level, the size and the $0.50 and $5 limits. Volumes and ATR are
  brought to the same scale with the cached daily bars (`traded_close / close`, `traded_volume / volume`): a split inside the
  14 days would otherwise look like a large relative volume. A split effective today is public before the open and is applied too.
- **Monthly lists**: `monthly_lists` with a lookback of one session, on the cached prices of the all-stocks universe, which start in
  January 2016. That universe refuses to be *built* for months before March 2017, a limit of the momentum strategies; ORB asks for
  it from March 2017 and ranks the earlier months itself. A ticker counts as the company that had it then.
- **Paper and live lists**: the file of `uv run batch-universe --all-stocks`, ranked on the last
  session before the month began, whatever the day ORB starts: the same list as a backtest, and it can be computed again. Without the file the builder
  returns None with a warning, as diamonds does.
- **Feed**: backtests use SIP for every bar (daily, opening, minute), whatever `ALPACA_DATA_FEED` says **[user]**. In paper and live, `ALPACA_DATA_FEED=iex` (default) or `sip` (needs the $99/month plan). Today's volume
  and its 14-day average always come from the same feed. **On IEX it is not the same strategy**: on
  2026-12-21, 22 and 23, only 8, 3 and 4 of the 20 stocks picked from IEX were also picked from SIP, and 12-20% of the 1,000 stocks had
  no opening bar. So paper on IEX tests the orders, stops and exits, not the returns. ORB warns about it at start.
  **[proposed]**: the user subscribes only if the backtest is good.

### 6.3 Known optimism of the backtest

Same as the article unless noted. Written in the strategy's `CLAUDE.md`:

- The stop works from the minute after the entry, so a stop crossed inside the entry minute is seen late.
- Fills are complete at any size, and every stock can be shorted (5.4).
- With a stop at 10% of the ATR, spread and slippage are a large part of the risk taken on each trade. Results must be read with the
  5 bps, not only without.

### 6.4 No position overnight

- **Backtest: guaranteed.** Every position is closed on the day it was opened. If a stock has no trade in the last minutes, or is
  halted, it is closed at its last traded price, as QuantConnect's engine does **[call]**. That is optimistic for a halt. A
  position still held after a close is a bug: the run stops with an error instead of carrying it.
- **Paper and live: nothing is kept by choice**, and the close is retried until the market shuts. Two cases cannot be prevented by any
  code: a stock halted through the close, and ORB, its computer or Alpaca being down at 15:59. What is then left is logged as an error
  and closed at the next open, or as soon as ORB runs again in market hours. This is a safety net, not part of the strategy.

## 7. Failure rules

- Data missing for one stock: that stock is skipped and logged. Opening bars missing for more than 10% of the list on SIP, or 40% on IEX: no trade that
  day, logged as an error. **[call]**
- An entry refused by the broker or Janus: logged, not retried, not replaced.
- A protective stop refused: close that position at market. At 15:59 no more checks run, so the closing hook itself
  retries a failed close every few seconds until the close.
- A cancel not confirmed: no second closing order is sent until Alpaca reports the first one ended and the position was read again. If one
  slips through, `intent=close` on a flat position is refused (5.2).
- A stock halted at 15:59, or a close that never went through: see 6.4.

## 8. Tests and proof

- TDD, hand-written fakes, no network, the project's gate (`ruff`, `pyright`, `pytest --cov` >= 80%, `interrogate`).
- **No change for the others**: the existing suite passes with no weakened test. Before and after the change, one cached
  backtest of `cross_momentum` and one of `fallout_defensive_swing` give identical trades and equity.
- Shorts: profit and loss on a rise and a fall, averaging, a cover with no free cash, refusal to cross zero, a late closing order on a flat position
  refused on both sides, proceeds not spendable.
- Janus: two slices on one stock in both orders, the switch with ORB started first and last, signed holdings, a cover at the limit, the stale rows of a
  stopped process, an oversell by a long-only slice.
- Strategy: one hand-computed day, long and short, from the opening bars to the exit; a split inside the 14 days; an early close; a stock halted through the close;
  nothing held after any session;
  a restart at midday.
- No look-ahead: an opening bar or a minute asked too early is refused.
- One short real backtest (a month of 2016) runs to the end before handing over. The user runs the real ones. **[user]**
- `scripts/tests/smoke_alpaca_short.py`, run by hand on a paper account: open a short, protect it, cover it; prints what 5.4 and 5.6
  leave to confirm.

## 9. Documentation

README (ORB, `BROKER_ALLOW_SHORT`, `ALPACA_DATA_FEED`, the Janus option, the account rule), `env/.env.example`, and the
`CLAUDE.md` of `backtesting/`, `core/`, `brokers/` and `orb/`, decisions only.

## 10. Left to the builder

File boundaries, names, cache file formats, the shape of the state file, how the minute bars are kept fast. A year should
backtest in minutes, not hours; measure it on the month above.

## 11. What the user must provide for paper

Either a separate Alpaca paper account (at least $2,000, own keys in `env/.env.orb.paper`), or `data/janus/janus_config-paper.json`
listing ORB with `allow_short`. Neither is needed for the backtest.
