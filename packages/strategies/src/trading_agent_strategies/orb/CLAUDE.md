# orb/ -- opening range breakout, long and short, code only

Source of the rules: [the QuantConnect article](https://www.quantconnect.com/research/18444/opening-range-breakout-for-stocks-in-play/p1), followed by the book. `Desk` (`common/opening/desk.py`) is the only order code.

## Differences from the article

- **Stocks only, the companies delisted since included**; the article also trades ETFs.
- **A position is capped at 4.9% of the portfolio**, not 5%: 20 of them must fit beside the framework's 2% reserve.
- **5 bps of slippage a side and Alpaca's fees**; the article has no slippage. The stop is 10% of the ATR away, so costs are a large part of what a trade risks: read the results with them.
- **The exit comes five minutes before the close**, not one: a refused close needs time to be tried again, and what is left stays overnight. The backtest does the same, to stay comparable with paper and live.
- **$10,000 instead of $10 million**: sizes are whole shares, and a stock above $490 is never traded.
- **A stock new to the monthly list can trade on its first day**: its past opening volumes are read for the sessions before it entered.

## Decisions

- **Nothing is held overnight.** In a backtest a position found the next morning is a bug and ends the run; after the last session it is an error in the log.
- **In a backtest any error at 09:35 ends the run** (`FatalStrategyError`): the executor would only log it, and the day would look like a quiet one. Paper and live must survive a bad tick.
- **A backtest iterates once a day, but its clock moves by one minute until the exit** (`max_wait_slice`): a filled entry must get its stop before the next bar. Not at night: every step of the clock keeps an equity sample in memory for the whole run.
- **The monthly lists are ranked here, not by the all-stocks universe**, which refuses months before March 2017 and ranks on 63 sessions; ORB ranks on the last session before the month.
- **Levels, sizes and the $5 and $0.50 limits use the prices traded that day; past volumes and the ATR are brought to today's shares** with `split_ratios`. Never with `traded_volume / volume` or `traded_close / close` alone: they hold splits that never happened.
- **`split_today` reads today's daily bar, so only its ratio may leave it**, and only once the market is open: a split is public by then, the rest of the bar is not.
- **A past opening volume counts only on a day the company has a daily bar**: before that, the ticker was another company's.
- **Flat bars** (`add_flat_bars`) at 09:35 and from the exit to the close: the backtest broker fills nothing without a bar, and a stock without a late trade must still be closed that day.

## Orders

- **What an order did is asked at the broker (`pull_order`), never deduced from messages alone**: a lost one is not sent again. An answer can also be older than the last message, so the larger fill of the two counts, with its own price. Only the message of an order's end needs no request: it carries every share filled.
- **A submit that failed may have been accepted, unless it raised `BrokerRefusedError`** (`brokers/CLAUDE.md`). The order is looked for by its client order id, not by comparing positions with the picks, so nobody else's shares are taken over.
- **After a refused stop the position is closed at once; after a stop without an answer nothing is sent for up to 20 seconds**: it may have filled unseen, and a second order would reverse the position. A market close without an answer is sent again sooner, once the broker does not show it: waiting could leave the position overnight.
- **The exit sends a close as soon as the cancel reads as done**, without the 20 seconds of the rest of the day. It counts on Alpaca refusing a close while the stop still works: `scripts/tests/smoke_alpaca_short.py` must prove it before any paper run. If Alpaca accepts it, both can fill and reverse the position: the wait must come back. On Tastytrade a cancel under way does not read as done, so no close leaves before the exchange has confirmed it.
- **A cancel under way is asked for again only after a minute**: Tastytrade refuses a second one, and an error on an ordinary day would hide the real ones; but a cancel that got lost would block the close for good. Alpaca shows a cancel under way as cancelled, so there it is asked for at every pass.
- **The exit's requests are counted** (a test holds the limit): Alpaca allows 200 a minute for the whole account, all strategies together.
- **On Tastytrade its resolver decides whether a lost order exists** (`brokers/CLAUDE.md`); until then the order counts as working. A minute without a stop is accepted: a second order could reverse the position.
- **Shares closed twice, and an order or position that no saved trade explains, are reported and never touched**: they cannot be told from the user's own.

## Paper and live

- **On Tastytrade, live only**: `scripts/tests/live_check_tastytrade_short.py` must exit with 0 first. It trades real money, so its name must never start with `smoke_`: `run_smoke_tests.sh` runs every such file.
- **An account that may no longer short does not stop a start while trades are open**: positions nobody watches are worse than a day without entries, so that day it only protects and closes. It asks again before the entries of each new day: one failed read must not stop them for good.
- **A run that is stopped closes everything first**, because nobody would watch the stops, nor close at the end of the day. It is done in `on_strategy_end`, never in `on_abrupt_closing`, which the framework also calls after a bad minute. Only a second Ctrl-C leaves positions open.
- **An order is in the state file before it leaves**, under its client order id: whatever moment the process dies at, the next one finds it at the broker. Without a file that can be written no entry is sent; stops and closes still are.
- **A state file that cannot be read stops the start** (so no `JsonStateStore`, which would go on with an empty state): it may name open positions. The file does not know its account, and must never be moved or deleted while ORB runs.
- **One process per state file**: two would send every entry twice. Another checkout has its own file, so the lock does not see it.
- **No order while the market is closed**: a machine that slept over the exit would queue it for the next open, unseen. `close_leftovers` closes what is left at the next open.
- **A day gets its entries once, before 09:40**: a failed selection is tried again until then, a restart after the first entry sends no other.
- **Opening bars are read until two readings agree, and not before 09:35:15**: a bar can show before its last trades are in it, and its high or low is the entry level. Sooner, two equal readings can both lack the last minute.
- **The picks' opening bars are read once more after the close, for the log only**: nothing else shows whether they were finished. Never during the session: a request that hangs would hold back a stop.
- **The order hooks run between two entries**, so that a fill does not wait for its stop until the last entry is sent.
- **A split effective today is read between the adjusted and the traded bars**, as Alpaca's adjusted bars of this morning already hold it.

## Known optimism of the backtest

- A stop works from the minute after its entry, and the two are often in the same minute: a stop crossed in it is seen late.
- A stock halted until the close is closed at its last price. Shorts: `backtesting/CLAUDE.md`.

## Known gaps

- Paper and live: a split that Alpaca has not put in its adjusted bars before the open gives that stock a wrong ATR and relative volume that day.
- Paper and live: a stock halted all day yesterday has no daily bar for it, where a backtest has a flat one: its ATR is 14/13 higher.
- Paper and live: a stock halted through the close, or a machine down at the exit, stays held overnight; its stop ends with the day.
- A split and a spin-off on the same day (`HRI`, `LQ`, `RRD`, `HTZ`) are read wrongly for up to 14 sessions.
