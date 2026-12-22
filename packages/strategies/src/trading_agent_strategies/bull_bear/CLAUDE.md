# bull_bear/ -- bull vs bear debate

## Decisions

- **The review is a LangGraph graph** (`graph.py`). Each state slot has one writer. What an abandonment needs after a node raised stays on the review, not in the state, because a failed `invoke` returns no state. Plain `invoke`, so `execute` runs on the strategy thread. One `HandoffRecorder` is armed per stage, so the bull and the bear run one after the other.
- **Once a week** (Tuesday 12:00 ET); a completed Tuesday is not rerun after a restart. Code ranks with `common/scoring.py` and cross_momentum's `CONFIG` (never duplicated). `max_volatility` gates new entries only. A holding ranked worse, unranked or in cooldown is a **forced exit**: sold by code, never shown to the agents, and only once execution is reached. No agent is told what is held, and no prompt may contain `held`, `weight_pct` or `forced`.
- **Fundamentals are read by code for every candidate** as of `strategy.clock.now()`, by the same next-day rule as the researcher's SEC tools (`fundamentals/CLAUDE.md`). `runway_months` is computed by code because a prompt line alone did not stop the agents dividing cash by burn. A SEC failure gives that stock `fundamentals_unavailable` and never abandons the review.
- **Agents**: a researcher per stock, then the bull and the bear independently from the same evidence, then the judge.
  - The researcher's tool budget is enforced by `ToolBudget` and NOT stated in the prompt (a stated budget is read as a target). `search_news` is pinned to the stock being researched, because the shared tool reads empty symbols as market-wide news.
  - **Fundamentals first, news as support.** The bear rates HIGH only on fundamentals evidence or a fact the company itself reported or filed; third-party news is never high by itself, with no "lasting consequence" escape in the bear's or judge's prompt.
  - The judge rates EVERY candidate; a weak stock is always out; `max_book_size` is a ceiling, not a target; a flipped verdict needs `what_changed`. It is shown no outcomes of its past verdicts; don't add them without a test showing a gain.
- **Code builds the book** with equal weights (strength is a selection rule, not a sizing input), SHV takes the remainder, and `common/rebalancer.py` trades it. A holding the judge puts out starts a re-entry cooldown. No overlays.
- **A stage with no valid submission after the forced retry** (one fresh run, submit tool forced), unusable data, or no candidate **abandons the review with NO order, forced exits included**, so a data outage never liquidates the book. A `BrokerError`/`BacktestError` abandons it too: at stage `execution` orders may be out, so the verdicts and a cooldown per sell actually placed are stored and the day stays open (a stock sold that week is not bought back). Otherwise only the streak is stored. A backtest raises `FatalStrategyError` at 3 abandoned in a row.
- **Every agent run is bounded in three layers** (thinking budget as a high safety net, output cap as the backstop for a server that ignores the budget, compaction for the researcher only), **and a failed run is never corrected in place**: the model re-sends the same text. Prompt plus output cap must fit the window, or the cap's fallback sends the call uncapped. A looping run (`AgentLoopError`) abandons the review for the bull, bear and judge, and gets the normal forced retry for the researcher.
- **Every submitted text goes through a `LengthGate`** (`agents/CLAUDE.md`). The forced retry SHARES the first run's attempts. **Widen the hard cap, never the ask**: the model aims at the ask, so raising it moves every draft up with it.
- **State** (`STATE_VERSION` 3, accepts 1-3): older versions load without losing a verdict or rerunning a completed Tuesday.
- **`reviews.jsonl`**: `dashboard/reviews_reader.py` reads `debate_set[].held`, `forced_exits`, `targets` and `orders`, so keep those keys.

## Gotchas

- **Backtests use the point-in-time universe** (`cross_momentum/CLAUDE.md`): a holding that fell out of that month's list is unranked and force-sold. Paper/live keep the universe file.
- **Fails fast in every mode without a news source** (unless `research_news` is off): `initialize` turns any `ConfigurationError` into `FatalStrategyError`, because a backtest builds its Alpaca provider lazily and every note would otherwise be research-free. A misconfiguration surfacing DURING a review costs only that stock's note (`AgentHandle.run` wraps it as `AgentError`).
- **The fact sheet's sector is yfinance's today, even in a backtest**: a known look-ahead on a label.
