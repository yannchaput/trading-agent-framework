# Janus: several strategies on one Alpaca account

## Intent

The user has one Alpaca cash account and cannot open more. They want several strategies to trade it at the
same time, each with its own money, and later they will turn on margin and short selling. Janus is the
guardrail between the strategies and the broker:

- a) it keeps each strategy's budget in isolation: a strategy that loses never takes money from one that wins;
- b) it never lets the account's balance go negative, whatever the strategies ask;
- c) it applies the orders the strategies send and keeps the account consistent (a strategy sells only the
  shares it owns).

A strategy still runs standalone, as today (sector_pods on Tastytrade). The dashboard shows each strategy's own
performance, standalone or under Janus, and a Janus view with every strategy side by side.

## Goals

- Run N strategies as N processes on one Alpaca account, each seeing only its own slice of it.
- Choose the mode on the command line only: `--janus` or `--standalone` (default). No env variable, no
  strategy code change.
- One JSON config per mode lists the supervised strategies and their budgets.
- Per-strategy performance from Janus' own records, and a Janus dashboard view.
- Keep It Stupid Simple: code the user can read and understand.

## Non-goals

- No rebalancing between strategies, ever. A budget changes only when the user edits it.
- No combined backtest of several strategies: `--janus` is refused in `backtesting` mode.
- No short selling under Janus yet (refused, see below). No per-strategy margin allowance yet.
- No Janus on Tastytrade or IBKR: the config targets the Alpaca account.
- No central Janus service: each strategy process enforces the rules itself through the shared ledger.

## Anti-goals (a failure even if it "works")

- A strategy under Janus sees the whole account's cash or positions through any path (a forgotten call site).
- Two processes spend the same cash because their checks interleaved.
- A strategy sells shares another strategy owns.
- Janus quietly moves money between strategies.

## Approaches considered

- **A. Stand-in broker (picked).** `JanusBroker` implements the `Broker` interface and wraps the real Alpaca
  broker; `main.py` wraps it when `--janus` is given. Every account read and every order goes through it, so
  the 19 places where strategy or agent code calls `strategy.broker.*` directly are covered with no edit. Cost:
  forwarding the ~20 broker methods, one line each.
- **B. Strategy mixin / subclass.** Overrides `Strategy.get_cash`, `get_positions`, `submit_order`. Rejected:
  it misses the direct `broker.get_account()` calls (8 in strategies, 1 in the agents' account tool) and every
  future strategy must remember the rule; one slip and a strategy sees the whole account.
- **C. Central Janus process taking order lists.** Rejected: strategies trade step by step (sell, wait for the
  fill, buy with the money freed; place a stop after an entry fills), so every strategy would need rewriting to
  emit a batch, and a second long-running service would stop all trading when it dies.

## Design

### Command line and scripts

- `agent <strategy> <live|paper> --janus` runs supervised; `--standalone`, or no flag, runs as today. The two
  flags are mutually exclusive (argparse group) and shown in `--help`.
- `--janus` with `backtesting` exits with an error.
- `--janus` for a strategy absent from the mode's config exits with an error (never a guessed budget).
- `--standalone` (or no flag) for a strategy LISTED in the mode's config exits with an error: it would trade the
  shared account seeing all of its cash. To run it standalone, remove it from the config first.
- `scripts/run_trading_agent.sh` already forwards extra arguments; only its usage text changes.
- `scripts/run_all_strategies.sh`: each entry gets an optional third word, `"bull_bear live janus"`; missing
  means `standalone`. Read with `read -r STRATEGY_NAME MODE RUN_MODE` and passed as `--$RUN_MODE`.

### Files

- `data/janus/janus_config-<mode>.json` (`live`, `paper`): written by hand, read by Janus.

  ```json
  {"strategies": [{"name": "bull_bear", "budget": 5000}, {"name": "cross_momentum", "budget": 3000}]}
  ```

  Budgets are dollars, parsed to `Decimal`. Janus re-reads the file before every check, so raising a budget
  needs no restart.
- `data/janus/janus_ledger-<mode>.db`: SQLite, written only by code, never edited by hand. Same `sqlite3`
  pattern as `memory/store.py` and `agents/stats_store.py`.

### Ledger (SQLite)

- `orders`: one row per order Janus let through: strategy, Alpaca order identifier, client order id, symbol,
  side, quantity, limit price, status, `filled_quantity`, `avg_fill_price`, created and last-fill times.
- `dividends`: Alpaca activity id (unique), symbol, date, and one row per strategy share of it.
- A strategy's cash, shares and average cost are always **computed from its rows**, never stored as running
  totals: there is no balance for a crash to corrupt.
- A discarded strategy keeps its rows as history; it simply cannot trade once out of the config.

### One strategy's slice

- `cash = budget - cost of its buys + proceeds of its sells + its dividends` (filled parts only).
- `positions`: shares per symbol and average cost from its filled orders (average cost, like the dashboard's
  `AverageCostBook`), priced with the broker's last price.
- `portfolio_value = cash + positions at the last price`; `buying_power = cash` (no margin per slice yet).
- `JanusBroker.get_account()` returns that slice as an `AccountBalances`; `pull_positions()` returns the slice's
  `Position`s. `Strategy.spendable_cash()` and `_check_buy_budget()` then work on the slice unchanged, since the
  tracker in each process already holds only that strategy's orders.

### Submitting an order (inside one SQLite write transaction)

`JanusBroker.submit_order(order)`:

1. `BEGIN IMMEDIATE` (database-wide write lock; other processes wait on `busy_timeout`, e.g. 60 s).
2. Sync this strategy's fills into the ledger (below).
3. **Sell:** refuse (`InsufficientFundsError`-style `TradingFrameworkError`) if the quantity is more than the
   slice's shares minus its open sells. That also refuses any short sale.
4. **Buy:** refuse if its cost is above the slice's cash after the slice's open orders.
5. **Buy, account-wide:** refuse if the cost is above the real account's `buying_power`. Alpaca already holds
   back open buys in it, and it becomes the margin limit once margin is on. No credit is given for anyone's open
   sells: another strategy's ledger row may be stale (its fills are booked only when its own process wakes), so
   crediting it could count a sale already in the cash twice. (Our call: the cautious side; a buy may wait for the
   next tick after a sell fills.)
6. Send the order through the real broker, insert its row, `COMMIT`. A broker error rolls back: no row.

The lock is held while Alpaca answers (at most the 30 s request timeout), so another strategy's buy may wait
that long. A rebalance takes the lock once per order, not for the whole batch.

### Booking fills

- Pull model, on the strategy thread only (no stream-thread writes): before any read (`get_account`,
  `pull_positions`) and inside `submit_order`, Janus copies `status`, `filled_quantity`, `avg_fill_price` from the
  tracker's copy of each of this strategy's non-final orders into the ledger.
- A ledger order the tracker no longer knows (after a restart) is re-read through `broker.pull_order`.
- `close_position`, `close_all_positions` and `sell_all` must act on the slice's shares only (built as sells
  through `submit_order`), never on the account's whole position.

### Dividends

- Before the market opens, Janus reads Alpaca's `DIV` activities newer than the last one it booked and splits
  each between strategies by the shares the ledger says each held in that symbol. `INSERT OR IGNORE` on the
  activity id, so N processes booking the same dividend book it once.
- shortcut: shares are those held when Janus books it, not on the ex-date; fine for a daily run, revisit if a
  strategy trades a dividend payer around its ex-date.

### Startup checks (`--janus`)

- The strategy is in the config; the config parses; every budget is positive.
- `unallocated = account portfolio_value - sum of every configured slice's value` must be `>= 0`, else exit
  with the numbers: the budgets do not fit in the real money.
- **Unallocated absorbs every cash movement that is not a fill or a dividend** (our call): Alpaca's regulatory
  sell fees (cents), cash interest, deposits and withdrawals. Slices do not pay fees, so a slice's return is
  slightly flattering. Keep a small cushion (budgets total a little under the account value) so fee drift
  never makes `unallocated` negative; a withdrawal bigger than the cushion correctly refuses the start.
- **A strategy's budget is its starting money and its ledger starts empty.** The user confirmed there are no
  positions to take over: a strategy moves to `--janus` on an account holding none of its shares (sell them
  standalone first). Shares no slice owns count only in `unallocated`.

### Dashboard

- Live/Paper tab: a strategy listed in the mode's Janus config is read from the ledger (its orders turned into
  the existing `Fill` rows and replayed with the existing P&L code) instead of the whole account. Other
  strategies are read from their account as today.
- New **Janus** tab (Live, Paper): account value, unallocated cash, and a table with one row per strategy
  (budget, value, cash, return, max drawdown), plus each slice's returns vs SPY. Rows open the usual per-day
  P&L charts. Account credentials come from the env file of the first strategy in the config (they share the
  account), read with `dotenv_values` like the other pages.

## Constraints

- Money stays `Decimal`; the only float boundary added is the ledger-to-dashboard seam, like the backtest one.
- Strategy code runs on one thread: the ledger is written only from the strategy thread.
- No wall-clock time in strategy code: timestamps come from `strategy.clock.now()`.
- Every Alpaca order already carries `"{strategy}:{id}"` as its client order id; Janus relies on it.

## Known risks

- A standalone strategy NOT in the config but pointed at the same Alpaca account still sees all its cash. Janus
  cannot detect it; do not do that.
- Every configured strategy's env file must hold keys of the same Alpaca account. `AccountBalances` carries no
  account number, so Janus does not check it (shortcut: add the check if a second Alpaca account ever appears).
- A timed-out `submit_order` (existing accepted risk) leaves no ledger row although Alpaca may have the order;
  its fills would then be missing from the slice.

## Left to the builder

- Module layout (suggest `brokers/janus/` with `broker.py`, `ledger.py`, `config.py`), table columns and
  indexes, `busy_timeout` value, the error class for a refused order (a `TradingFrameworkError` subclass so the
  `Rebalancer` handles it), test fakes (reuse `tests/fakes.py`).
