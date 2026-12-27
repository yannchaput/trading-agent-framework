# release_rank/ -- five agents rate earnings releases

## Decisions

- **Two LangGraph graphs.** `review_graph.py` is the week (rank, find releases, score, trade), one node after the other on the strategy thread. `release_graph.py` is one release (reader, then three raters in parallel, then the skeptic). The raters run on worker threads, so they hold a submit tool only and **each agent has its own recorder**.
- **Agents give labels, code gives numbers.** Only `scoring.py` turns a label into 1-5. No agent is told a score, a price, or what is held.
- **The skeptic can only lower a label, and only with a quote the release contains.** A bad quote is ignored by code, not refused: refusing it pushes the model to invent a better one.
- **The state keeps the labels of the current shortlist only**, the same way in backtest, paper and live: a new stock is added, a stock that leaves is forgotten (and rated again if it returns), a new release replaces the old labels. So a restart never changes the book by itself.
- **No cache of ratings across backtests**: the state is wiped when one starts, because the user wants to see how the agents differ between runs. `reviews.jsonl` keeps the full ratings (`new_ratings`) the week they are made, to compare runs.
- **Labels saved before a change of model or prompts stay** until the company's next release: delete the state file in paper/live to rate again.
- **An outage must never sell a holding.** A holding whose release cannot be read or scored keeps its place; the failure is not saved, so the next review tries again. More than `max_failed_releases` failures abandon the review with no order. A stock with NO recent release is different: it is left out, and sold if held.
- **The release text goes in the prompt**, not in the context, where JSON escaping would break the skeptic's exact quotes.
- **A holding is replaced only by a stock at least 2 points better** (`min_score_gain`), not once its rank slips: ratings of the same release differ by one point between runs, so a smaller gap is noise. This replaced the replay's "keep to rank 15", on its logic and not on its return.
- **The ranking is bull_bear's** (`common/momentum_ranking.py`): a change there moves both strategies.
