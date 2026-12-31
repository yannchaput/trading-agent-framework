# orb/ -- opening range breakout, long and short, code only

Source of the rules: [the QuantConnect article](https://www.quantconnect.com/research/18444/opening-range-breakout-for-stocks-in-play/p1), followed by the book. `Desk` is the only order code.

## Differences from the article

- **Stocks only, the companies delisted since included**; the article also trades ETFs.
- **A position is capped at 4.9% of the portfolio**, not 5%: 20 of them must fit beside the framework's 2% reserve.
- **5 bps of slippage a side and Alpaca's fees**; the article has no slippage. The stop is 10% of the ATR away, so costs are a large part of what a trade risks: read the results with them.
- **$10,000 instead of $10 million**: sizes are whole shares, and a stock above $490 is never traded.
- **A stock new to the monthly list can trade on its first day**: its past opening volumes are read for the sessions before it entered.

## Decisions

- **Nothing is held overnight.** The exit is one minute before the session's own close, early closes included. In a backtest a position found the next morning is a bug and ends the run (`FatalStrategyError`, which only `on_trading_iteration` can use); after the last session it is an error in the log.
- **In a backtest any error at 09:35 ends the run** (a failed download, an unreadable price file): the executor would only log it, and the day would look like a quiet one. Paper and live must survive a bad tick.
- **A backtest iterates once a day, but its clock moves by one minute until the exit** (`max_wait_slice`): a filled entry must get its stop before the next bar. Not at night: every step of the clock keeps an equity sample in memory for the whole run.
- **The monthly lists are ranked here, not by the all-stocks universe**, which refuses months before March 2017, and ranks on 63 sessions; ORB ranks on the last session before the month, from February 2016.
- **Levels, sizes and the $5 and $0.50 limits use the prices traded that day; past volumes and the ATR are brought to today's shares** with `split_ratios` and `split_today`. Never with `traded_volume / volume` or `traded_close / close`: they hold splits that never happened.
- **`split_today` reads today's daily bar, so only its ratio may leave it**, and only once the market is open: a split is public by then, the rest of the bar is not.
- **A past opening volume counts only on a day the company has a daily bar**: before that, the ticker was another company's.
- **Flat bars** (`add_flat_bars`) at 09:35 and in the last two minutes: the backtest broker fills nothing without a bar, and a stock without a late trade must still be closed that day, at its last price.
- **What an order did is asked at the broker (`pull_order`), never deduced from messages alone**: Alpaca does not send a lost one again. An answer can also be older than the last message, so the larger fill of the two counts, with its own price. Janus corrects the slice by the same rule. Only the message of an order's end needs no request: it carries every share filled.
- **A submit that failed may have been accepted, even when the broker's answer is a refusal** (the SDK sends again after a lost answer, and the second try is refused): the order is looked for by its client order id, not by comparing positions with the picks, so shares of the same stock that belong to someone else are never taken over. Nothing else is sent for the stock while the broker cannot answer.
- **The exit finishes even when the run is asked to stop**; only a second Ctrl-C leaves positions open.
- **The exit sends a close as soon as the cancel reads as done**, without the 20 seconds of the rest of the day: Alpaca refuses it while the stop still works, and time is what is missing.
- **The exit's requests are counted** (a test holds the limit): Alpaca allows 200 a minute for the whole account, all strategies together. So the order list and the positions are read once a pass, and a refused close skips passes, except in the last seconds.
- **Shares closed twice are reported, never closed by the desk**: without Janus they cannot be told from somebody else's position in the same stock.
- **One strategy per stock under Janus**: while ORB is in a stock, no other slice may open it, and ORB skips a stock another slice holds.

## Known optimism of the backtest

- A stop works from the minute after its entry, so a stop crossed inside the entry minute is seen late.
- Orders fill whole at any size, every stock can be shorted at no cost, and the short-sale restriction after a 10% fall is ignored.
- A stock halted until the close is closed at its last price.

## Known gaps

- A split and a spin-off on the same day (`HRI`, `LQ`, `RRD`, `HTZ` in 2016-2018, and a few more) are read wrongly for up to 14 sessions.
