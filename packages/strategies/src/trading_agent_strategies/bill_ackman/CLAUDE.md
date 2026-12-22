# bill_ackman/ -- researcher, short seller, trader

## Architecture

- A pipeline over the fundamentals quality screen, reviewed every 5 sessions (`sleeptime="5D"`: a `D` unit counts sessions; prompts must not state the cadence, and tests that count reviews pin their own `sleeptime`): screen -> researcher -> short seller -> hysteresis -> trader -> `Rebalancer`.
- **The screen ranks by FCF yield alone**: FCF margin and margin stability have no predictive value, so they stay on `Candidate` and in the fact sheet but not in the score.
- **The agents never trade, and only their submit tools are trusted.** No agent gets an order, account, indicator or memory tool; each tool list is built explicitly in `initialize`. A submit tool validates against what the pipeline armed the recorder with and returns `{"error": ...}` so the model can correct itself in the same run; the first valid submission is final. Free text from an agent is logged and ignored. The short seller's `fail` must name a `concern`, and a verdict that differs from its `previous_verdict` must say `what_changed`. The researcher is not shown its previous ranking.

## Quality screen

- **A row is known only from the day after its `filed` date**, as in the fundamentals tools (`fundamentals/CLAUDE.md`). A fiscal year is keyed by its period END, never XBRL's `fy` (each 10-K repeats three years, all tagged with the filing's own `fy`).
- **The two caches use different freshness rules on purpose.** Annual SEC figures are point-in-time (each row has `filed`), so staleness is `fetched_at < as_of - max_age_days` with the caller's clock: a backtest never refetches. Split history is NOT point-in-time (it must match the basis of today's adjusted prices), so `SplitHistory` judges freshness by the injected aware `wall_clock`; an `as_of` rule would keep a pre-split entry forever in a backtest while prices are already adjusted for the newer split. `price_of` must return a price adjusted up to today.
- **Bump `annual_store.SCHEMA_VERSION`** whenever the tag lists or row shape in `screen/annual_figures.py` change, or a definition it imports from `fundamentals/sec.py` does. A record with a missing or different `schema` is a cache miss; without a bump a record fetched today is fresh for every past backtest date and hides the fix.
- **Debt and shares**: a latest year with no debt figure while an earlier one has it is `debt_unknown` (a changed tag must not read as zero debt). Share counts are restated for every split after the count, even after `as_of` (prices are already adjusted, so this leaks nothing), except weighted-average counts, which are already restated (`kind: cover|weighted`).
- **A hollow screen raises `FundamentalsError`**: SEC-figure failures over all symbols, and SIC/split lookup failures only with at least `hollow_min_sample` (5) symbols past that gate, so a few dotted tickers cannot abort a small screen.
- **`SplitHistory` writes its cache once per run**, in a `finally` of `QualityScreen.run`, so a hard kill mid-screen loses that run's split fetches.

## Pipeline behaviour

- **An abandoned review changes nothing.** `_run_stage` runs an agent, then once more with `force_tool=<its submit tool>` and a prompt quoting the last tool error. No valid submission after that, a `FundamentalsError`, or a `BrokerError`/`BacktestError` (stage `broker`, or `execution` once the rebalancer started) abandons the review: no counter moves, `abandoned_streak` goes up. A backtest raises `FatalStrategyError` at `max_consecutive_abandoned` (3); paper/live carry on. A `ConfigurationError` during `initialize` becomes `FatalStrategyError`.
- **Hysteresis**: at `forced_exit_fails` (2) consecutive fail verdicts (reviews, not days) code sells the holding whatever the trader submits, and a forced exit starts a re-entry cooldown (`common/cooldowns.py`; an abandoned review does not count down). Every holding in the allowed set is `required`: the trader may shrink a holding but not drop it (a trader allowed to drop survivors swapped them for newer ideas every review and churned the book). A holding rejected on a quality gate gets `fail` from code and never reaches the short seller; a data rejection still does, with a reduced fact sheet.
- `Rebalancer` counts open orders, because a backtest fills on the next bar and a shorter `sleeptime` meets pending orders.
