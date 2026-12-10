# brokers/ -- orders, trackers, fees, Alpaca, IBKR and Tastytrade

> Nested `CLAUDE.md`; project-wide rules are in the root `CLAUDE.md`. Paths are relative to `src/trading_agent_framework/` unless they start with `tests/`, `scripts/`, `docs/` or `packages/`.

## Layering

- `Broker` (`base.py`) is a template method (`_conform_order` then `_submit_order`) and never imports `alpaca`. `OrderTracker` (`tracker.py`) is the thread-safe order state machine, fed concurrently by stream and polling threads.
- **Per broker, translation modules are pure** (no I/O, no client instances, no state): Alpaca `orders.py`/`account.py`/`market_data.py`, IBKR `orders.py`/`account.py`, Tastytrade `values.py`/`account.py`/`orders.py`. API calls belong in `broker.py`. Only those modules may import the SDK's request types.
- **Each SDK's thread/network code lives in one module**: IBKR `client.py` (`IbkrConnection`: every `IB` access goes through `call()` on its loop thread; never call `call()` from a function passed to `call()`, it deadlocks), Tastytrade `client.py` (all HTTP) and `stream.py` (all websocket). Event modules (`events.py`) feed `OrderTracker` only. `ib_async`, `httpx` and `websockets` are never imported by `import trading_agent_framework.brokers` (lazy `__getattr__`, imports inside builders).
- **Market data, clock and news come from Alpaca for every broker** (`AlpacaMarketData`, `AlpacaMarketClock`, `NewsProvider` via `Broker.news_provider()`).
- **Every Alpaca REST client has a 30 s timeout** (`client.REQUEST_TIMEOUT_SECONDS`; alpaca-py sets none and a stalled read hung runs for hours). It limits the wait for the next bytes, not the transfer, with no retries. **Accepted risk:** a timed-out `submit_order` is reported as failed although Alpaca may have received it, so a strategy may buy again; Alpaca has no lookup by `client_order_id` here.

## Errors and order identity

- **Never let a raw SDK/pydantic exception escape**; wrap in `BrokerError`/`OrderValidationError`/`OrderEventError`. `AlpacaBroker._submit_order` calls `order.set_error(exc)` *before* raising (lumibot compatibility; don't reorder) and keeps Alpaca's raw body as the message, because `parse_insufficient_buying_power` reads the real buying power from it. The shared `Rebalancer` catches only `TradingFrameworkError`, so a raw exception aborts a rebalance half way (sells sent, buys lost).
- **The Alpaca stream does not replay lost order events**; Tastytrade and IBKR re-read after reconnect (`reconcile`). `Broker.refresh_order(order)` is the on-demand re-read of a tracked order.
- **IBKR**: `identifier` is ours and `orderRef` carries `{strategy}:{identifier}`; orders from another `IBKR_CLIENT_ID` are tracked but cannot be cancelled or modified. While `_submit_order` waits it owns rejections; afterwards `IbkrOrderEvents` owns every transition.
- **Tastytrade**: `external-identifier` carries `{strategy}:{identifier}`, but events find orders by Tastytrade's id. A modify is cancel-and-replace with a new id; the old id is superseded from the moment the PUT is sent (its fills count, its `Cancelled` is ignored). `modify_order` returns the same `Order`.

## Tastytrade write uncertainty

- **Tastytrade does not deduplicate orders, so writes are never retried.** A submit/modify with an unknown outcome (timeout, transport failure, 5xx, 2xx without an order id) raises `BrokerUncertainError` and is never resent; the order stays `SUBMITTED` and is resolved by lookup on `external-identifier` (found: adopted; a clean miss counts only after 2 misses at least 30 s apart, `UNKNOWN_WRITE_GRACE`). Lookups run on reconnect and at pull/cancel/modify. A failed GET after retries is a plain `BrokerError`. The executor calls `Broker.settle_unknown_orders()` before every tick.
- **KNOWN LIMITATION**: the shared `Rebalancer` and cross_momentum handle `BrokerUncertainError` (order counts as sent, never resent); `vwap_pullback/desk.py`, `earnings_drift`, `congress_trades`, `TradeDesk` still read any exception as "not placed", so on Tastytrade live a timed-out stop would orphan it and a timed-out buy would be resubmitted. Each desk must catch it first before running there. `Strategy.cancel_orders` still stops at the first one.
- **Tastytrade refuses to cancel/replace an order still arriving** (`Routed`, turns `Live` ~0.2 s later; 422 `cannot_update_order`). `_write_once_arrived` resends such a 422 every 0.25 s (8 attempts) only while a re-read shows the order still arriving; any other 422 is never resent.

## Broker rules

- **Alpaca fractional orders**: MARKET, LIMIT, STOP, STOP_LIMIT, `DAY` only (never TRAIL); notional is MARKET only.
- **Tastytrade has no trailing stops** (`TRAIL` rejected, so `earnings_drift` cannot trade there). Fractional quantity works on market orders of `is-fractional-quantity-eligible` stocks only; a fractional limit/stop is rejected (a floored stop would leave the remainder unprotected), other fractions are floored to whole shares with a warning. Missing flag = not eligible. The sandbox is no guide for fractional behaviour.
- **Tastytrade sandbox**: resets daily, so `build_broker` refuses `BROKER=tastytrade` with `BROKER_API_IS_PAPER` not false (checked on the env the broker is built from, so a Janus run is judged by its Alpaca settings); it is for `scripts/tests/smoke_tastytrade_*.py` only. Its fills are not the documented synthetic ones. Its account streamer is down on Tastytrade's side, so the order smoke test reads statuses over REST (restore the stream check when it works).
- **Tastytrade margin check** refuses a margin account live; it only warns in the sandbox.
- **IBKR margin check is a heuristic and runs live only**: buying power above ~1.05x cash is read as margin. Paper's simulator reports ~6.67x cash even on a genuine cash account, so the check there is guaranteed noise.
- **IBKR blocks EU/EEA retail accounts from US-domiciled ETFs** (PRIIPs/KID): the order goes `Inactive` (error 201), and the real reason arrives only through `errorEvent`, which `_place_and_wait` captures. Smoke tests trade a plain stock for this reason.
- **Unverified on Tastytrade**: fractional sells, `Notional Market` orders, order notifications from the account streamer. Re-check with `smoke_tastytrade_orders.py` in market hours.

## Market data

- `get_last_price` is the last *trade*; use `get_quote(...).mid` for the midpoint. Live/paper trades, quotes and minute bars are IEX; daily bars are SIP with the end 16 minutes back (`SIP_DELAY`: 15 plus 1 for clock skew), so today's forming bar lags and is absent in a session's first 16 minutes. Alpaca backtests read SIP by default (`feed="iex"` for live parity); IEX is ~2-3% of volume, so thin stocks have gaps and simulated stops fill late or never, which makes backtest minute signals cleaner than live ones. Nothing is cached (200 requests/min on the free plan).

## Janus

`--janus` wraps the real broker in `JanusBroker` (one budget slice per strategy, shared SQLite ledger per mode). Contracts:

- **Under `--janus` the broker is built only from the Janus config's trading keys and the file's mode**, passed to `build_broker` as an env copy (never written to `os.environ`): one key set, one account for every Janus process. The strategy's own trading keys, `BROKER` and `BROKER_API_IS_PAPER` never connect, and there is no fallback to them.
- **The tracker is shared with the real broker**, so the executor's order hooks and `Strategy.spendable_cash` see the real orders. The caller, not `JanusBroker`, closes the ledger.
- **Every order passes `JanusBroker.submit_order` inside `ledger.write_lock()`** (check, send, book as one step across processes); never send through `janus.real` directly, or the slice and account checks are skipped.
- **The stream thread never books fills** (it only feeds `OrderTracker`): the thread that reads the account or sends an order (the strategy thread or an agent worker thread) pulls them from the tracker under `write_lock()`.
- **The ledger connection is shared across threads behind one `RLock`**: agent tools read the account from LangGraph worker threads.
- **Multi-statement ledger writes refuse to run outside `write_lock()`**: a crash half way would leave an order or dividend half booked.
- **The account check uses `buying_power` only, with no credit for open sells**: another process's open-order rows can be stale while it sleeps.
- **Open sells, protective stops included, reserve their shares**: a slice cannot sell shares its stop already covers.
- **`modify_order` re-checks the slice when a buy's limit rises**, since a higher limit costs more cash. After the replace it re-reads the old order at the broker before closing its row, so a fill still on its way to the tracker is booked.
- **A budget edited at runtime is re-checked against the account** (as `supervise` does at startup) at the next buy; the buy is refused while the budgets do not fit.
- **A dividend is split by the account's real position**: each slice gets its shares' part, shares no slice owns keep theirs unallocated. A strategy gets no part of a dividend paid before its first filled buy of that stock (the account's history before Janus is not its money). Dividends are fetched from the day before the last booked day (late postings), or from the ledger's first order day before any, and duplicates are ignored.
- **Dividends are read outside `write_lock()`, then booked in a short one**: the lock blocks every process's orders, so no network wait under it. A failed read logs a warning and is retried at the next call; it never fails a read or an order.
- **Shares no slice owns count in unallocated**, so budgets must fit inside the account value; `supervise` refuses to start otherwise.
- **A strategy listed in the config refuses `--standalone`**: two processes would trade the same money.
