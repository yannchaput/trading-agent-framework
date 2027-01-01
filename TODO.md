# TODOS

## General

[x] Set the plugins claude-api and build-evals to enable evals
[ ] Set up a mlflow server for agent evaluation
[ ] Inscription Market data on massive.com
* ~~Add a parameter start/stop date and time window to the CLI for the backtest~~
* ~~Fix pyright errors (consume tokens)~~
* ~~Update claude.md so that simplify skill is always run before commit as pony-tail. Check if a hook would be possible. Add documentation by default~~
* ~~create a PR template~~
* ~~ Migrate projects to the 2nd hard drive (with the models)~~
* ~~Enable IBKR broker~~
* ~~Build a log "purge" batch for logs more than 1 month old (except backstesting). Same for 'cache' (inclusing backtesting)~~
* ~~Cache LLM calls during backtesting so reruns against the same period are deterministic and free (design spec section 1.3 -- currently every backtest rerun calls the live LLM again)~~ => Too complex
* ~~Add agent call telemetry (token counts, latency) to backtesting settings.json and `llm_stats.sqlite`, shown in the dashboard's Parameters tab (no cache hits: LLM call caching was dropped as too complex)~~
* ~~Create a batch to run all the smoke tests altogether~~
* ~~Add cash available during backtesting~~
* ~~Update pyproject.toml to make dashboard an "extra" dependency~~
* ~~Add a gloabl factory/builder for strategy in main.py~~
* ~~Handle difference of reasoning token budget payload attribute between vllm and llama.cpp~~

## BUGS & Refactoring

[x] ~~Move order refresh and error wrapping into the broker layer: `fallout_defensive_swing_leveraged` re-reads lost order events itself, and `AlpacaBroker.pull_order` lets raw SDK errors escape (its strategy catches `Exception`)~~
[x] ~~Let the framework preload daily bars for minute backtests (e.g. a `daily_assets` argument of `run_backtesting`) instead of `_preload_daily_bars` in `fallout_defensive_swing_leveraged`~~
[x] ~~Share the order-log hooks (`common/order_logging.OrderLoggingStrategy`) and the Decimal state validator (`common/json_state.py`) between the two fallout strategies~~
[ ] Update tools comments with parameters + check if tool annotation is recommended
[ ] Leverage Langchain native middleware like "Tool error " or "Tool call" limit
[x] ~~Review `uv check` errors and fix or silent them~~
[x] ~~Replace every instance variable `self.` with `self.vars` to avoid namespace collisions~~

## Evolutions
[x] Next agentic strategy 'release_rank' (cf the pdf in the studies)
[ ] [fast_decision_topstepx](https://lumibot.lumiwealth.com/agents_example_fast_decision_topstepx_futures_bot.html)
[ ] Pick undone strategies from lumibot


## Skills

[ ] Implement a skill scanning the auto memory and session traces to get a finding
[ ] Install [Alpaca skills](https://alpaca.markets/blog/alpaca-launches-skills-library-for-ai-agents/)
[x] ~~poneytail~~

## PEA Manager

[x] Review Skill with "skill-creator" and create evals
[x] ~~Tester Fable 5.2~~
[x] ~~Utiliser Fable pour revoir le skill~~

## Tests

* Test Typesafe.AI.
* [Deep Agents](https://reference.langchain.com/python/deepagents)
* [Deep Agents tutorial](https://docs.langchain.com/oss/python/deepagents/data-analysis)

## Evolutions

[ ] [Prediction Markets](https://alpaca.markets/blog/alpaca-launches-prediction-markets-for-paper-trading-on-trading-api/?utm_source=intercom&utm_medium=email&utm_campaign=alpaca-launches-prediction-markets-paper-trading) 
[ ] Upgrade the Alpaca SDK (`alpaca-py`) from 0.44 to [0.45](https://github.com/alpacahq/alpaca-py/releases/tag/v0.45.0), on its own branch after ORB is merged: check the workaround for `stop()` in `brokers/alpaca/stream.py`, look for `DeprecationWarning` in the tests, then a run on the paper account
[ ] Upgrade `websockets` from 16 to 17 (used by the Alpaca and Tastytrade streams), after ORB is merged, best together with the Alpaca SDK: read the release notes, then test both streams
[ ] Remove the IBKR code (broker, tests, scripts, docs, `ib-async` dependency) and cancel the IBKR account

### Dashboard

[ ] Enable and Update the firewall rules:
```bash
sudo ufw allow 22/tcp
sudo ufw allow 8501/tcp
sudo ufw enable
sudo ufw status verbose
sudo ufw status numbered
```
[x] Make the dashboard mobile first
[ ] Add a DNS domain
[ ] Add a certificate on that domain and enable HTTPS
[ ] Add a google authentication
[ ] Make a [widget with claude](https://claude.com/fr/resources/articles/make-widgets)
[x] ~~Plot the SPY line plot on a side by side view.~~
[x] ~~Add a column for the broker~~
[x] ~~REplace VIX, ADX etc with a "regime" indicator: 1 =bullish, neutral =0, bearish = -1~~
[x] ~~Add a column with slippage and fees in dashboard~~
[x] ~~Track P&L as an indicator and display it in the trade chart. Compute should happen at the dashboard level to track entry point (buy)~~
[x] ~~Review  Agent table pivot format to be consistent with all strategies~~
[x] ~~Dashboard: Live/Paper tabs list Alpaca strategies only; add Tastytrade accounts~~
[x] ~~Draw SPY daily P&L in the live/paper P&L plot~~

### Ollama

* Configure **Open WebUI** : 'http://localhost:3000', start with ` docker run -d -p 3000:8080 --gpus=all -v open-webui:/app/backend/data --name open-webui --restart always ghcr.io/open-webui/open-webui:ollama`
* Add a ollama model for vectorization

#### News fetch

[ ] When a ticker is not specified, we expect general, macro economic news. But Alpaca can not provide it:
```What I recommend instead
1. Backtests: use GDELT for searches without a ticker over the whole window, and keep Alpaca for searches on a specific company. The cache already runs to 21 November 2026, so only about two weeks need downloading.
2. Live and paper: GDELT also publishes new files every 15 minutes, so the same source could serve live. That is a separate, larger piece of work, and I haven't tested its speed or reliability.
```
[ ] Create an MCP server federating open-source (OSS) news sources
* ~~Update the news_search tool: all news earlier than April 2026 are fetched from GEDLT cache. After it's Alpaca.~~
* ~~Add a warning in the logs where no news are returned~~


### Cross sectional momentum

[x] ~~Add a market regime filter to cross sectional momentum strategy.if bearish -> defensive else cross momentum.~~
[x] ~~When a nex position is taken, put a stop order at 1 x ATR (confirm threshold)~~ => Poor results
[x] ~~Restrain the number of positions to a hard cap of 20: do not buy if more than 20~~ => Poor results
[x] ~~Compute the residual volatility compared to the market (cf chatgpt thread)~~

### Bull Bear

[x] ~~Test with news off~~
[x] ~~Refactor bull bear into Langgraph like "pod_sectors"~~
[x] ~~Add the "character count" guardrails before submitting a note.~~
[x] ~~Merge the trim utilities of common in handoff with the one of bull-bear in "pipeline".~~
[x] ~~Verifier si le tools search_memory a ete utilisé et pourquoi, relevance of the answer vs query~~
[x] ~~Retest a 1Y backtest with news 'off'~~
[x] ~~Bump up research_tool_budget to 5 with news on~~
[x] ~~Enable compaction of the state in langchain with middleware~~
[x] ~~Enrich logging, specifically the research agent~~
[x] ~~Show P&L in the log when a stock is sold~~

### Citadel Pod Sector

[ ] Test the same strategy with leveraged and inverse ETFs
[x] ~~Simplify Langgraph code (cf Ray Dalio)~~
[x] ~~Log the AgentRunResult~~
[x] ~~Run the fist baseline (on 1 month)~~

### Ray Dalio

[ ] Set guardrails if they are missing
[x] Optimize and fix bugs of the strategy

### ORB

Steps and limits are in the `orb` section of `README.md`.

* Backtest
[ ] Replace the `env/.env.orb.backtesting` link of the worktree with a copy (it is shared with `vwap_pullback_continuation`), then set `BROKER=tastytrade` for its fees
[ ] Run the backtest over a long window
[ ] Check the trades whose stop is within the minute of the entry: the backtest is optimistic there
[ ] Decide from the result whether to go to paper, and whether to pay for Alpaca's `sip` feed
* Paper (Alpaca)
[ ] Build the list of stocks: `uv run batch-universe --all-stocks`, then about once a month
[ ] Run `scripts/tests/smoke_alpaca_short.py` during market hours: it must exit with 0 before the paper run
[ ] Run on paper and compare with a backtest of the same days
* Live (Tastytrade margin account)
[ ] Create a new Tastytrade grant and fill in `env/.env.orb.live`
[ ] Run the live check during market hours, with ORB stopped: `scripts/tests/live_check_tastytrade_short.py` (REAL MONEY, one share of F). It must exit with 0 before ORB runs live
[ ] If the live check says `LATE`: change ORB before going live, a trade could be without a stop for up to a minute
[ ] First live day: start well before the open, watch the first entries, their stops and the 15:55 exit in the Tastytrade app
* Code
[ ] Push `feat/orb-long-short`, open the PR and merge it (after the backtest and the live check)
[x] ~~Before ORB runs live on Alpaca: after a refused stop, check that a stop accepted without an answer has not already filled before closing at market (it could reverse the position)~~
[ ] Dashboard: once an account has sold short, shares received by transfer or split and then sold show as a short
[ ] Janus: an order sent just before a crash is not booked for the strategies that do not sell short

### earnings_open

Steps and limits are in the `earnings_open` section of `README.md`.

* Setup
[ ] After the merge, install the new strategy in the main checkout: `uv sync --all-packages --extra dashboard`
[ ] Create `env/.env.earnings_open.backtesting`, then `.paper` and `.live`, from `env/.env.example`. `SEC_EDGAR_USER_AGENT` is needed in all three
* Backtest
[ ] Run the years of the test: `uv run agent --start 2017-01-03 --end 2024-08-30 earnings_open backtesting`
[ ] Then the last two years: `uv run agent earnings_open backtesting`
* Paper (Alpaca)
[ ] Pay for Alpaca's `sip` feed and set `ALPACA_DATA_FEED=sip`: on `iex` a paper run only tests the orders
[ ] Run `uv run python scripts/tests/smoke_alpaca_short.py` during market hours: it must exit with 0 before the paper run
[ ] Run on paper, and look at how often a short cannot be borrowed
* Live (Tastytrade margin account)
[ ] Set `ALPACA_DATA_FEED=sip` in `env/.env.earnings_open.live`: on `iex` it trades without checking the spread
[ ] Run `uv run python scripts/tests/live_check_tastytrade_short.py` during market hours (REAL MONEY, one share of F; it reads `env/.env.orb.live`). It must exit with 0 before the live run

### LLM benchmark

[x] Upgrade Deepseek configuration once 128Gb of RAM installed
[ ] Dataset intelligence, math and review coding
[ ] Dataset Vision
[ ] Test Muse Glimpse 1.5
[x] Qwen 4 A3 35B + upgrade hyperqwen
[ ] Gemma 4 26B A4B MoE local second model on llama.cpp
[x] Deepseek v4.1 Flash with [Unsloth](https://unsloth.ai/docs/models/deepseek-v4.1-flash#usage-guide)
* ~~Run Qwen 3.8 on both servers and compare~~
* ~~Add a cli parameter to select scenarios to run~~
* ~~Test new scenarios from bull bear and insider~~
* ~~Add mathematical and tradinc calculation problems to the scenarios~~
* ~~Implement Qwen 3.8 27B with DFlash2: [Hugging Face](https://huggingface.co/z-lab/Qwen3.8-27B-DFlash2)~~
~~Test Qwen 3.8-27B~~*
* ~~Log a frontmatter before each model benchmark~~
* ~~ Update with scenarios from bill ackman and vwap pullback continuation ~~

### NAS_KELT

* To study

### Time Machine

* https://github.com/Jakeschincariol/day-trader-skill
* Prends juste le mécanisme Time Machine parce que le reste est une strat différente

``` code
Ce qui est demandé : chaque mardi, juste avant d'envoyer les ordres, cross_momentum et bull_bear simulent le portefeuille qu'elles s'apprêtent à acheter. Elles calculent la même chose pour le portefeuille qu'elles détiennent. Deux méthodes, dans l'esprit de Time Machine :

	1.	Monte Carlo : 5 000 rejeux des 20 prochaines séances, tirés des rendements réels de l'année écoulée des titres visés, avec une graine fixe. On obtient la fourchette de résultats (le pire cas sur 20 et le cas médian), la probabilité de perdre 5 % ou 10 %, et la baisse maximale probable.
	2.	Rejeu historique : les mêmes pondérations appliquées à chaque période réelle de 20 séances de l'année écoulée, avec le pire résultat, le médian et le meilleur.

Garde-fous du brief :

	•	La simulation sert uniquement d'information : elle ne change aucune pondération et ne bloque aucun ordre.
	•	En cas d'erreur, elle produit un simple avertissement et le rééquilibrage continue.
	•	Elle est désactivée en backtest, pour que les résultats de P1 et P2 ne changent pas.
	•	Les résultats vont dans les logs et dans un fichier :
	•	pour cross_momentum, dans un nouveau previews.jsonl ;
	•	pour bull_bear, dans reviews.jsonl, à côté des verdicts du juge.

La suite :

	1.	Au retour du worker, je relis le code et je lance ruff, pyright et les tests.
	2.	Je vous propose ensuite de fusionner. Il faudra alors redémarrer les deux stratégies pour charger le nouveau code, avant mardi.
```

---

## Archives

### VWAP Pullback continuation

* ~~Add indicators on equity curve~~
* ~~Remove entry agent: it is effectless~~
* ~~Change agentic architecture for : Make the agent "agentic" in the right place (cf chatgpt)~~ => agents removed, the strategy is code only

### Bill Ackman

* ~~Update claude.md with exempt_tools and budget_tools~~
* ~~Update dashboard to display tempearature~~
* ~~Log output of each agent to understand what was their decision~~

### MIGRATION

* ~~Alpaca broker~~
* ~~Orchestration framework (scheduling, lifecycle,...)~~
* ~~Data and accountig tools~~
* ~~Agentic framework - langchain foundation~~
* ~~Tools~~
* ~~Memory~~
* ~~Account configuration (no short sell, no margin trading)~~
* ~~Backtesting (vectorbt)~~
* ~~Cache management~~ => not needed
* ~~dashboard~~
* ~~Fix `Bar.empty`, `bars.pandas_df`.~~
* ~~Add warmup_trading_days to AlpacaBacktestDataSource~~

### News sentiment analysis

* ~~Find the root cause of having the same decision to remember called several times in the same iteration: help with log and the memory database.~~
* ~~Investigate "current_regime": None and defensive posture~~
* ~~Add a log in executor to log the execution hour : usefull for intraday.~~
* ~~Log the system prompt in 'initialize' method~~
* ~~Fix prompt to avoid chineese character with GLM models~~

### Market regime

Goal: detect a regime shift at the very start (one day or less) to change the daily strategy.
Details: `docs/Market regim early detection work list.md`. Check the box once a paper is tested.

* [X] Shu, Yu & Mulvey (2024), Statistical Jump Model: [arXiv 2402.05272](https://arxiv.org/abs/2402.05272)
* [x] Yi et al. (2026), LLM proposals validated by VAR/PCMCI (lag +0.9 day, Treasuries): [arXiv 2605.30363](https://arxiv.org/abs/2605.30363)
* [x] Boukardagha (2026), Wasserstein HMM, strictly causal: [arXiv 2603.04441](https://arxiv.org/abs/2603.04441)
* [x] Theory: quickest detection in latent factor models (2026): [arXiv 2610.20366](https://arxiv.org/pdf/2610.20366)
* [x] Theory: Li et al. (2025), Sparse Jump Model + MPC: [MDPI](https://www.mdpi.com/2227-7390/13/17/2837)
* [x] Confirm the 3 high-numbered arXiv IDs (2605.30363, 2610.20366, 2610.27751) resolve
* [x] HHMM (arXiv 2007.14874): NO, misses 11/14 falls, needs look-ahead
* [x] MS-TVTP weekly exit: NO, exits ~6 weeks after the trough
* [x] Leveraged ETF switch (UPRO/TQQQ): vol-scaled and 200-day PASS, graded regime FAIL
* [x] Current SPY/VIX regime: too late to gate leverage

#### Yi et al. (2026), LLM proposals validated by VAR/PCMCI (lag +0.9 day, Treasuries)

The idea is to use a LLM or a ML model on the market crisis news to detect if sentiment dropped during those periods
* Use daily on a 2Y window
* Use intraday on the current period
* Use a tranformer sentiment analysis model from HF rather than Qwen.
* [x] Spike "news + VIX" (news drift and CUSUM, both orderings): NO. News is calm before falls and coincident with VIX; its shift at a fall start is +0.1 to +0.5 sd, too small to detect within a week. Median switch 5 sessions / -4% after the high (VIX alone does the same). Holdout 2025-2026 kept untouched. Spec: `docs/superpowers/specs/2026-11-22-news-vix-early-regime-spike-design.md`
* [ ] (Low priority after the NO above) Follow-up, pre-2020 titles (2015-2019 have no titles in GDELT): rebuild pseudo-titles from URL slugs (78% of 2017 URLs have a 5+ word slug). Validate first on 2020-2024: FinBERT score of slug vs title, and the `dev` alerts from slugs only must match the title run. Needs a slug variant of the ticker filter ("NASDAQ OLLI" without parentheses). If valid, 2015-2019 (5 falls) becomes a second untouched window.