# sector_pods/ -- five sector pods, a risk manager and a portfolio manager

## Architecture

Rebalances 27 sector ETFs once a week (Tuesday 12:00 ET, `sleeptime="1D"`; a completed Tuesday is not rerun after a restart). The weekly flow is one LangGraph graph (`graph.py`).

- **Shared `PodsState`**: `pods` is merged across the parallel pods and `errors` is appended to; every other slot has one writer (`market_facts` writes `date`, `regime`, `holdings`, `facts`, `stress`, `outcome`). The stress reading goes only to the risk manager and PM, never the pods.
- **No agent can place an order.** Agents hand over through submit tools (`handoff.py`), each the agent's `final_tools` and an exempt tool of its `ToolBudget`. Pods get `search_news` and the macro tools, the risk manager none, the PM `search_memory` and `remember_lesson`.
- **Pods and sleeves** come from one table (`pods.py`) that prompts and checks are built from. Unspent money parks in SHV (not a sleeve; the PM never sets it); the benchmark is SPY. Every threshold is in `SectorPodsParams` (frozen, validated).
- **Texts go through a length gate** (`agents/CLAUDE.md`): stated limits quoted in prompts, hard caps never quoted, validators check the HARD caps.
- **Keep or trim.** An ETF whose pod gave no view this week (pod unavailable, or dropped for lack of history) is "unresearched": the PM may keep it at up to its current weight or cut it, never raise it.
- **Caps are enforced twice by the same function `handoff.check_weights`**: 25% per ETF, 40% per pod, 98% total, only the 27 ETFs, plus keep-or-trim. Once in the PM's submit tool (a violation goes back to the model as `{"error": ...}`) and again in `execute` (a hostile or malformed book abandons the week with no order).
- **Always invested** (the user's decision, no regime sizing): the PM's weights set the MIX, not the size. After `check_weights` accepts them, `execute` fills the book to `1 - cash_buffer` with `handoff.fill_book` (researched ETFs scaled in proportion, clipped at the caps, the excess spread over ETFs still below theirs), then re-checks. When every researched ETF is at a cap the rest stays in SHV. Target built by `common/portfolio.target_portfolio`, traded by `Rebalancer`.
- **The regime and `stress` are context only**: shown to the agents as labels (the PM prompt asks for a tilt toward `defensive_etfs`), but `check_weights`, `fill_book` and the caps are unchanged.
- **`outcome` scores last week's book** with a 5-session window, not the sessions since the previous review (**shortcut**: approximate after a holiday or an abandoned week). `portfolio_1w_pct` is the return on the whole portfolio, so SHV and cash count 0.
- **Failure handling.** `AgentNode` retries once with the submit tool forced (not after an `AgentLoopError`), else writes `UNAVAILABLE`: an unavailable pod makes its ETFs unresearched, unavailable risk shows the PM `risk: unavailable`, an unavailable PM abandons the week. Unavailable data goes straight to `execute`, which records it. A `BrokerError`/`BacktestError` in `Rebalancer.rebalance` abandons at stage `execution`, and so does a rebalance whose every order was refused while a target is off by more than the band. A rebalance that sends no order and was refused none completes with a WARNING (an unfundable buy is not a failure). An abandoned week stores only the streak and the day stays open; a backtest raises `FatalStrategyError` at 3 in a row.
- **Persistence**: `data/sector_pods/sector_pods_state_<mode>.json` (`StateStore(JsonStateStore)`): `last_completed`, `abandoned_streak`, `previous` = the last COMPLETED week's views (an abandoned week never replaces it). `reviews.jsonl` gets one record per review that reached `execute`, abandoned or not (`book` = weights traded after `fill_book`).

## Gotchas

- **Threads** (`agents/CLAUDE.md`): only the five pods run on worker threads, so they get read-only tools; every other node runs on the strategy thread through plain `invoke()`.
- **Each pod gets its OWN news and macro tool instances**: `news_tools` keeps a `RunMemo` of only the latest run id, so one instance shared between pods would reset between pods.
- **`Rebalancer.rebalance` swallows per-order errors**, so a refused order does not abandon the week; only an escaping `BrokerError`/`BacktestError` or `execute`'s own accepted-order check does.
- **Run it on an account that holds only this strategy's positions**: `Rebalancer` sells every long position not in the target (the 27 ETFs and SHV), including one left by another strategy or a smoke test.
- `initialize` fails fast (`FatalStrategyError`) without a news provider in every mode. `LLM_MAX_INPUT_TOKENS` is not required (no agent compacts).
- **The 27 ETFs are today's list**, not point-in-time.
