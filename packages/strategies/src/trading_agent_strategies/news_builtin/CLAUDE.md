# news_builtin/ -- news_binary LLM agent

> Nested `CLAUDE.md`; project-wide rules are in the root `CLAUDE.md`. Paths are relative to `packages/strategies/src/trading_agent_strategies/` unless they start with `tests/`, `scripts/` or `docs/`; a core module is named by its path under `src/trading_agent_framework/` (`agents/submit.py`, `utils/errors.py`).

## Decisions

- **The grounding gate (`grounding.py`) grounds on the attempt, not on the content.** `search_news` must have been called with `include_content=True` this run, but an empty-content response still grounds it: some days' news has no body, and demanding one makes the model retry until its budget runs out with no decision. The prompt mirrors this (an empty result means decide on the headline).
- **The refusal message must say outright that an empty result counts** and that the call itself is what's required; vaguer wording is read as demanding the article's substance, and the model stores that as a rule in memory.
- **A prose-only run that placed a trade is corrected once** (`NewsBinaryStrategy._run_agent`): a single follow-up turn reusing the same `run_id`, forced to `remember_decision`, with a fixed `Regime: / Trades: / Reason:` template that keeps the `PENDING bearish flip:` prefix the hysteresis reads. The framework never writes the decision itself, and the orders it hands the retry are only those it saw accepted (the model's prose is not proof). A second failure is logged, not retried.
