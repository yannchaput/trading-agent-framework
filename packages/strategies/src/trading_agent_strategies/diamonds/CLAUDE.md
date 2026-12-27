# diamonds/ -- Lumibot's "Diamonds in the Rough"

A researcher looks for US stocks that fell hard and are turning around, a trader buys them. Code sets the rules and does the arithmetic; the agents judge.

## Decisions

- **Every holding waits for a dated milestone** (`milestones.py`). A story can always be stretched, a date cannot: without a verdict code sells. "Met" needs a source newer than the milestone, a pending milestone cannot be replaced, and a date moves once.
- **The deadline waits for the results.** The date is the researcher's guess, and selling just before the results defeats the milestone. Only an 8-K with item 2.02 counts: a 10-Q often follows the *previous* results by a day and would end the wait at once. An SEC error never causes a sale.
- **Code sizes positions, the agents choose stocks.** A model asked for weights kept them small: every place was taken and much of the money stayed idle. A holding is then left alone, so winners grow until the largest weight.
- **The largest holdings pay for a new stock** when cash is short, down to a full position. Otherwise the winners hold all the money and every pick is refused although a place is free. Not the weakest: they often recover after the sale.
- **A holding is never topped up**: a purchase the cash cannot cover at least half is not made, or it would keep a place for good.
- **Code sells, only the trader buys.** Sales the research or the deadline rule requires are placed even if the trader skips them or its model fails. A purchase the trader refuses stays refused; it cannot be made smaller.
- **The state file is the truth, the thesis is the reasoning.** Dates and cooldowns live in `data/diamonds/diamonds_state_<mode>.json`; the text lives in the memory's theses. Code opens or closes a thesis the trader forgot, so a holding always has exactly one.
- **A backtest stops after a few sessions in a row without research or news**, and the report refuses a run with too many. Forced sales go on without a model, so a dead server or news key leaves a book in cash, which looks like skill when the market falls. `healthy` in `decisions.jsonl` is what `scripts/diamonds/decision.py` reads.
- **State is saved right after the orders**, before any model is asked again: a crash must never send a sale twice.
- **Orders still open count as done** (`_held`). A backtest on daily bars books a session's orders at the next close, after the next session's iteration: read plainly, yesterday's purchase looks refused and yesterday's sale looks unsold.
- **No limit on size, price or volume**, on purpose. Results on the smallest stocks are optimistic: the backtest fills any quantity at the open.
- **The pool must come from the point-in-time universe of all stocks.** Fallen stocks picked from today's survivors look far better than they were.

## Contracts with other modules

- **Prices shown to an agent are those really traded that day** (`traded_close`). `close` is adjusted for later splits and would show the future; percentages use it. Never give these agents `market_data_tools` or `indicator_tools`.
- **Company names are those of the day** (`common/all_stocks/`), from the SEC's quarterly tables: a later name ("... Bitcoin Treasury") tells the future.
- **A stock is left out while its ticker would tell the future** (`SecRecords.identified`): the universe knows a company by its last ticker, and `DFDV` beside "Janover" gives the change of business away. So is one without an SEC number: nearly all of those are dead. The report's basket uses the same rule, or the two would not hold the same stocks. Not caught: companies that file no 10-K/10-Q. A sector is today's, not that day's.
- **A sector is never missing because a company is gone** (`Sectors`). Yahoo has no sector for a dead company, and a blank one would tell which stocks will disappear: those get the sector of their SEC industry code, in Yahoo's words.
- **A source must be something a tool returned in this run**: a new research tool has to go through `tracked()` or register in `Sources`, or the researcher cannot cite it. It counts only for the stock it is about.
- **A missing SEC index is silent for a day, not for all of them**: the SEC gives a closed day and a client it refuses the same answer.
- A stock whose last bar is older than the others' is halted or gone and is left out of the pool; a dead company stays on its last month's list.
