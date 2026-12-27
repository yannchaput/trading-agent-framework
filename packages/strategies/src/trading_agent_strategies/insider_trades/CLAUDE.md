# insider_trades/ -- Form 4 insider trades of a fixed watchlist

## Architecture

- A researcher (one run per changed stock with trades in its window; a changed stock with an empty window gets a note written by code) then one trader (two submits) over the Form 4 filings of `InsiderParams.watchlist`. `sleeptime="1D"` at 10:00, but `InsiderPipeline` acts only when a stock's filings changed.
- The Form 4 parser is `common/form4.py` (diamonds reads it too); `form4/` is pure except `source.py` (`Form4Source`, the only SEC I/O: `load(as_of, since)` once, `known(as_of)` cheap). The order desk is `common/trade_desk.py`'s `TradeDesk`, the run log `common/run_log.py`'s, as in congress_trades. `tools.py` also has no `from __future__ import annotations`. State: `data/insider_trades/insider_trades_state_<mode>.json`.

## Decisions

- **Every filing is keyed on its FILING date, strictly before today's market date.** A Form 4 is due two business days after the trade, so a trade-date key would look into the future in a backtest. `Form4Source.known` applies the rule and `InsiderFacts.known()` applies it again to whatever a source returns (cutoff from `strategy.clock.now()`). The signal window is `[today - signal_window_days, today)` on the filing date.
- **Only officers and directors count, and a joint filing is booked once** (first listed director/officer owner; a 10%-holder-only filing yields no trades). Only open-market `P` and `S` rows are trades; forms `4/A` and `5` and filings of another issuer are dropped.
- **Labels are per trade, by code; the researcher only verifies them.** Routine = traded in a common month in each of the `history_years` years before the trade's own year; opportunistic = traded in each but never in one common month; unclassified = a year is empty. A 10b5-1 plan trade is routine whatever the history, and an override of one is refused. Dollars and fractions of the holding are never recomputed by an agent.
- **The Form 4 history reaches back by `load_window()`, not the signal window.** A trade filed in early January was made the previous December, and its label needs `history_years` full years before THAT year; a plain `start.year - history_years` would leave the oldest year empty and mislabel the trade unclassified. Nothing may call `InsiderFacts.known()` on a new market date before `pipeline.run()` has loaded the source, so `initialize` does no facts call.
- **Only OPPORTUNISTIC trades move weights.** `submit_target` enforces in code: every watchlist stock gets one weight in `[min_weight, max_position_weight]` summing to at most `max_total_weight`; a buying stock never gets less than a none or selling one, a selling one never more than a none one; no signal anywhere means the even weight; a weight off even needs a reason.
- **Act only on change, decided in code.** With no stock changed since the last COMPLETED run and no pending trade, no agent runs. A trade the trading stage could not finish is kept as `pending_trade`, and only `trader_retry` re-runs the trading stage against the stored target (`max_trade_retries`), never resending an open order. An abandoned stage trades nothing and leaves the filings "new"; a backtest aborts with `FatalStrategyError` after `max_consecutive_abandoned`.
- **Only the trading agents can order**, through `TradeDesk` (bounded by target weights and `Strategy.spendable_cash()`, sells only of a target stock or a position this strategy ordered, sells first). The researcher has no market-data, account or order tool. Prompts take their numbers from `InsiderParams` and never state how often the strategy runs.

## Known limitations

- A ticker whose Form 4s keep failing to load keeps its stored class (including an expired buying/selling tilt) until it loads again in paper/live.
