# Diamonds in the Rough: design

Project 2 of 2. Project 1 (`2026-12-22-all-stocks-universe-design.md`, merged) built the universe with delisted companies.

Items marked **(call)** were settled by the designer, not asked for by the user, and can be changed.

## Intent

Port Lumibot's [Diamonds in the Rough](https://lumibot.lumiwealth.com/agents_example_diamonds_in_the_rough.html): agents
look through all US stocks for companies that fell far below their high and now have a real turnaround catalyst. The user
wants its **returns and drawdown, to decide whether it goes into the portfolio**.

What the user asked to change from Lumibot's version:

- No free-text notes carried from one session to the next: open theses and decisions live in the memory tool.
- Prompts follow the settings. No number of positions written in a prompt.
- The framework and its tools do the work. Other strategies are not a source of ideas, least of all congress and insider.
- No limit on market cap, price or volume.
- A stock whose catalyst never comes cannot stay in the portfolio for ever.

## What Lumibot's version does

Every day a researcher (no trading) recommends 5 to 10 stocks over several sectors, at most 20% each, with exit triggers
for picks and holdings. Its summary goes to a trader, which sells failed positions first, buys to about 95% invested, and
leaves a holding alone within 2 points of its target weight. The page gives no backtest result, no size of the fall, no
time limit on a holding, and nothing coded: every rule is a sentence in a prompt.

## What was measured (2026-12-22)

| Question | Result |
|---|---|
| How many stocks fit the idea? | About 6,000 to 6,500 have a year of prices. 1,600 to 2,000 are 40% or more below their one-year high; **350 to 480** of those are also rising. Too many to research one by one |
| How liquid are they? | Half of the 350 to 480 trade under $300,000 a day; a quarter cost under $1 |
| Is there news on them in a backtest? | GDELT has a title in the last 30 days for 33 of 40 sampled, median 3. Titles only, before 2026-04-29 |
| Do they have a company id for SEC filings? | 95% |
| What does the local model already know? | **Unknown.** Qwen does not publish Qwen4's cutoff, and it was released in December 2026 |
| How did such stocks do in the test window? | **Badly.** September 2024 to 4 December 2026, monthly equal weights, 0.05% costs, dead companies included: the pool (fallen and rising) **-28.6%**, drawdown -58.2%; at the stricter costs of the decision -46.2%, and -25.8% without stocks under $1 million a day. Since the final review, stocks whose ticker would tell the future or that have no SEC number are left out of the pool and the basket: -38.0% (drawdown -59.1%), -53.1% at the stricter costs, -25.7% without thin stocks. SPY: +35.3%, drawdown -18.8% |

## Goals

1. The strategy runs in backtest, paper and live as `diamonds_in_the_rough`.
2. Every rule that protects money is enforced in code, whatever the agents answer.
3. A backtest report that lets the user say yes or no (see "The decision").

## Non-goals

- Tuning to improve a result already seen. One set of settings, chosen before the first full run.
- Short sales, options, margin, minute bars, stop-loss orders.
- Politician trades and the quarterly 13F lists of institutions, left out by the user: both are filed up to 45 days late, so
  they would hardly change a decision.
- The rules of the insider strategy (labels, weights). Only its file reader is reused.
- Parking idle cash in a bond fund **(call)**: selling it to pay for a purchase would complicate the trader's work.
  Idle cash earns nothing in the backtest, which understates the return slightly.

## Anti-goals

- A holding without an open thesis, or a thesis without a holding.
- An agent seeing anything later than the simulated day, directly or through a price adjusted for a later split.
- A good backtest read as proof (see "What the model already knows").

## Approaches

1. **Lumibot's two agents, with the rules in code (picked by the user).** Closest to the original. The researcher hands over
   a structured list instead of a summary; the trader places orders through guarded tools.
2. One agent that researches and trades. Cheaper, but nothing separates finding an idea from judging it.
3. Researcher only, code trades. The most predictable, but no longer Lumibot's design.

## One session

Daily, at 11:00 ET **(call)**. A daily-bar backtest fills at the next session's open.

1. **Code computes the facts** from completed daily bars: the pool of fallen stocks, and for each holding its age, gain,
   weight, milestone and sessions left.
2. **Code sells what broke the deadline rule** (below).
3. **The researcher** reviews every holding and looks for new candidates, then submits one structured answer.
4. **Code checks the answer** and turns it into an order sheet.
5. **The trader** works through the sheet, and records theses and decisions in memory.
6. **Code compares** the book, the open theses and the sheet. It places the sales and trims to the maximum weight that the
   trader left out, and repairs missing theses. It never adds a purchase.

If the researcher never submits a valid answer (one forced retry), nothing is bought or sold that day except by step 2. If a
model call fails, the error leaves `on_trading_iteration`; the next session starts again.

## The deadline rule

Every holding has a **milestone**: a dated event that will show whether the turnaround is real ("Q3 results, 5 November:
positive free cash flow").

- A purchase needs a milestone due within **60 sessions**, and a source for it (a filing or a news title).
- When the milestone is met, the researcher sets the next one, again within 60 sessions, or sells. "Met" needs a source
  dated after the milestone was set. Until then the milestone cannot be replaced by another one.
- When it is missed, the stock is sold.
- Each milestone may be moved **once**, by at most **20 sessions**, and only when the company published a new date. The researcher must
  name the filing or article.
- When the date passes without a verdict ("met", "missed" or "moved"), **code sells**: more than **3 sessions** after the company's
  results, or after the date when they came earlier; more than **20 sessions** after the date when no results are published.
  Results are an 8-K with item 2.02 filed after the milestone was set (changed 2026-12-23: the first run sold three stocks
  within two days before their results). An event that is not a results date, or preliminary figures, are not told apart: any such 8-K filed before the date ends the wait
  (known limit). A holding stays while the SEC cannot be read. The researcher may sell on any day.
- A sold stock cannot be bought again for **20 sessions**, whatever the reason of the sale.

A source is a filing or a news title that the researcher's own tools returned in that run; code checks that. There is no
limit on the total holding time **(call)**: a company that keeps meeting dated milestones is the kind this strategy looks for.

Sessions are trading days. All these numbers are settings. The dates, extensions and cooldowns are kept in the strategy's
state file, because code must be able to act on them; the reasoning is in the thesis. The thesis id links the two.

## Memory

| When | What | By |
|---|---|---|
| A buy is placed | `open_thesis`: why it fell, the catalyst, the milestone and its date, the exit trigger | trader |
| A review changes something | `update_thesis` | trader |
| A sell of the whole position is placed | `close_thesis`: what happened against what was expected | trader |
| Any buy, sell or trim | `remember_decision` with the reason | trader |

The researcher can search memory but not write to it. Each holding's open thesis is put in its context by code, so it never
depends on a search. Lumibot's `last_notes` does not exist.

If the trader leaves a holding without a thesis, it is asked once more, with the missing tool forced. If it still fails,
code opens or closes the thesis with the text of the researcher's answer and logs a warning.

A buy that is refused or never fills closes its thesis at the next session. A holding closed by the delisting rule closes
its thesis with the reason of the delisting.

## The agents

Both prompts are Lumibot's, reworded for the tools and with every number rendered from the settings.

### Researcher

Tools, all read-only:

- **`search_fallen_stocks`** (new, below)
- SEC filings and statements (`fundamentals_tools`), which also list the 13D/13G filings of large holders
- `search_news`, `search_memory`
- **`get_earnings_release`** and **`get_insider_trades`** (new, see "Lumibot's evidence")
- **`get_price_history`** (new): prices as they were seen that day

It ends with `submit_research`:

- For **every holding**: `keep` or `sell`, the reason, the milestone's state (`pending`, `met`, `missed`, `moved`), and the next
  milestone when it changed.
- **New picks**, possibly none: ticker, why it fell, catalyst with its source, milestone and date,
  exit trigger. No weights: code sizes every purchase (changed 2026-12-23: the first run left 38% of the money in cash).

Refused with a message, so that the model can correct it: a missing holding; a pick outside the pool, held already or in
cooldown; more positions than allowed; a milestone in the past,
too far away or without a source.

### Trader

It receives the order sheet, not raw account figures: for each stock, the current and target weight, `buy`, `sell`, `trim`
or `leave alone`, and the exact number of shares. Local models get this arithmetic wrong.

Tools: `submit_order`, `close_position`, `get_orders`, `cancel_order`, and the memory tools. The order tools are the framework's,
with a guard in front. The trader may skip a purchase but not reduce it, and must record why. It cannot refuse a sale or a trim to
the maximum weight **(call)**: code places those if it does not. It cannot do more than the sheet:

- no stock that is not on the sheet, no short sale;
- no buy above the sheet's quantity, no buy when the maximum number of positions is reached;
- no sale of a stock the sheet says to keep.

Sells come first, and purchases are sized from the framework's `spendable_cash()`, which already counts sales on their way. In
paper and live, code waits for the sales to fill before the purchases are allowed. Only market orders are used.

## `search_fallen_stocks`

- **Pool:** the month's all-stocks list, 40% or more below the one-year high, above the 50-day average, and up over 20
  sessions. The last two are Lumibot's "early upward momentum" **(call)**.
- **Each row:** ticker, company, fall from the high, rise from the low, 20-session change, price really traded, dollars
  traded per day, whether SEC filings are available, and **forms filed in the last 5 sessions** **(call)**.
- **Arguments:** sort by newest filing (default), rise, fall or traded dollars; page of 25.

Recent filings matter because the price screen returns almost the same 400 names every day. A new 8-K or 10-Q is what
changed. The source is the SEC's daily index of filings: one small file per day, free, cached for good. A filing counts
from the session after its date, so nothing is known early.

There is no limit on price or traded dollars, as asked. The figures are shown so that the agent can weigh them.

## Lumibot's evidence

Lumibot's prompt asks for earnings news and for insider, institutional and politician buying. The first three are covered.

| Evidence | Source | Tool |
|---|---|---|
| Earnings news | The press release attached to the company's 8-K (exhibit 99, item 2.02) | `get_earnings_release` |
| Insider buying | SEC Form 4: purchases and sales on the open market by officers and directors, last 90 days | `get_insider_trades` |
| Institutional buying | SEC 13D and 13G: holders of 5% or more | `get_filings`, `get_filing_document` |

- **`get_filing_document` cannot give the release**: on an 8-K it returns the cover page only (checked on PTON and OPEN).
  The new tool reads the exhibit from the complete filing and keeps only its text in the cache.
- Everything counts from the day **after** its filing date. An amount is shown as filed, never recomputed by an agent.
- The Form 4 reader moves from the insider strategy to `common/`, unchanged.

## Prices as they were

The backtest's prices are adjusted for later splits. A stock that traded at $4.88 reads $170, which tells the agent that a
reverse split is coming and contradicts the news it reads. Every price shown to an agent is therefore rescaled so that
the last close is the price really traded that day. The framework's price, quote, bars, account and position tools are not
given to the agents, because they show the adjusted price. Percentages are the same either way.

The order sheet's share counts are in the backtest's own units.

## Changes to the framework

- `fundamentals_tools(strategy, cik_of=None)`: which company a ticker was that day. Today's list answers for `BBBY` with the
  wrong company, and not at all for a dead one.
- The backtest news source can be given the company name of a ticker at a date, for the same reason.
- `SecEdgarClient` reads the daily index of filings.
- **SEC statements stop leaking the same day.** They show the figures of a report from midnight of its filing date. Of 3,949
  10-K and 10-Q reports checked, 2,859 were filed later than 11:00 that day. Figures will count from the day after the filing
  date, for every strategy (approved by the user).

Apart from the last point, existing strategies behave as before.

## Settings

| Setting | Value | From |
|---|---|---|
| `max_positions` | 10 | Lumibot |
| `max_weight` | 20% | Lumibot |
| size of a purchase | 9.8% (98% / 10); when cash is short the largest holdings are trimmed to pay (2026-12-24) | chosen by the user after the first two runs |
| `rebalance_band` | 2 points above `max_weight` before a trim | Lumibot's 2 points |
| invested at most | 98% | framework rule; Lumibot has 95% |
| `min_fall` | 40% | **(call)** |
| `milestone_sessions` | 60 | proposed to the user |
| `extension_sessions` | 20 | proposed to the user |
| `grace_sessions` | 3 | proposed to the user |
| `results_wait_sessions` | 20 | chosen by the user after the first run |
| `cooldown_sessions` | 20 | proposed to the user |

There is no minimum number of positions **(call)**: Lumibot asks for at least 5, but holding cash is better than a pick the
researcher does not believe in.

## Paper and live

The pool comes from `us_stock_universe_all.json`. When it is over 35 days old, the strategy buys nothing and warns, but still
reviews and sells. Prices come from the broker's daily bars. The account must hold only this strategy.

## What the model already knows

Qwen4 may remember how a 2025 or 2026 turnaround ended. Names cannot be hidden, because the agents read filings and news. So
the backtest is a **one-sided test**: a bad result is a reliable no, a good one only earns paper trading. The report shows
the result per half-year; an edge that disappears in the latest months is a sign of memory. Before the full run, the model
is asked about 40 known stock events from 2024 to 2026, to see from which month it stops knowing them. That month goes in the
report, and the result after it is shown apart. It does not change the window or the pass mark.

## The decision

- **Window:** 2 September 2024 to 4 December 2026, the 2-year window of the other strategies **(call)**.
- **First, two weeks**, to read every decision and measure the time. If one full run needs more than about a day, the window is
  shortened from the start, down to 12 months at the least. If even that is too long, the user chooses between a longer
  run and searching for new stocks once a week, with holdings still reviewed daily.
- **Compared with**, over the same window and with the same costs: the plain basket of the pool (equal weights,
  monthly), and SPY.
- **Costs are shown at two levels (call).** The backtest charges the framework's 0.05% per trade, which is far too little for a
  $0.50 stock. The report applies stricter costs to the same trades, and to the basket: 0.05% above $50 million traded a day,
  0.25% above $1 million, 1% below, and never less than half a cent per share.
- The account starts with $10,000, the framework's default, so orders stay small even in thin stocks.
- **Two full runs**, because two runs with the same settings differ.
- **Reported:** return, maximum drawdown, Sharpe; how much of the return comes from stocks trading under $1 million a day;
  how holdings ended (met, missed, forced, delisted); how often the trader left the sheet; correlation with the daily
  returns of the user's `bull_bear` runs.

**Pass mark (call), fixed now, with the stricter costs.** Both runs must:

1. return more than the basket, with no deeper drawdown;
2. still return more than the basket without thin stocks: purchases of stocks that traded under $1 million a day are
   replaced by cash in the strategy, and left out of the basket.

3. return more than a mix of SPY and cash with the same volatility. The basket loses money in this window, so beating it is
   needed but not enough.

A pass means paper trading, not the portfolio.

## Left to the builder

File layout, the text of the prompts within the rules above, the format of the state file, and how the pool is computed
quickly enough for about 6,500 stocks a day.
