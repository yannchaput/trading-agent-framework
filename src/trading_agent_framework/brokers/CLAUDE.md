# brokers/ -- orders, trackers, fees, Alpaca, IBKR and Tastytrade

## Layering

- `Broker` (`base.py`) is a template method (`_conform_order` then `_submit_order`) and never imports `alpaca`. `OrderTracker` (`tracker.py`) is the thread-safe order state machine, fed concurrently by stream and polling threads.
- **Per broker, translation modules are pure** (no I/O, no client instances, no state): Alpaca `orders.py`/`account.py`/`market_data.py`, IBKR `orders.py`/`account.py`, Tastytrade `values.py`/`account.py`/`orders.py`. API calls belong in `broker.py`. Only those modules may import the SDK's request types.
- **Each SDK's thread/network code lives in one module**: IBKR `client.py` (`IbkrConnection`: every `IB` access goes through `call()` on its loop thread; never call `call()` from a function passed to `call()`, it deadlocks), Tastytrade `client.py` (all HTTP) and `stream.py` (all websocket). Event modules (`events.py`) feed `OrderTracker` only. `ib_async`, `httpx` and `websockets` are never imported by `import trading_agent_framework.brokers` (lazy `__getattr__`, imports inside builders).
- **Market data, clock and news come from Alpaca for every broker** (`AlpacaMarketData`, `AlpacaMarketClock`, `NewsProvider` via `Broker.news_provider()`).
- **Every Alpaca REST client has a 30 s timeout** (`client.REQUEST_TIMEOUT_SECONDS`; alpaca-py sets none and a stalled read hung runs for hours). It limits the wait for the next bytes, not the transfer, with no retries. **Accepted risk:** a timed-out `submit_order` is reported as failed although Alpaca may have received it, so a strategy may buy again, unless it asks `Broker.find_lost_orders`, which looks by client order id (only the desk of orb and earnings_open does).

## Errors and order identity

- **Never let a raw SDK/pydantic exception escape**; wrap in `BrokerError`/`OrderValidationError`/`OrderEventError`. `AlpacaBroker._submit_order` calls `order.set_error(exc)` *before* raising (lumibot compatibility; don't reorder) and keeps Alpaca's raw body as the message, because `parse_insufficient_buying_power` reads the real buying power from it. The shared `Rebalancer` catches only `TradingFrameworkError`, so a raw exception aborts a rebalance half way (sells sent, buys lost).
- **Only `BrokerRefusedError` means that a new order does not exist.** `AlpacaBroker` raises it for a 403 or 422 that comes before the SDK can have sent the order twice (it waits 3 s after a 504): a later refusal can hide that the first send was accepted. `TastytradeBroker` raises it for every 4xx, as it never sends an order again. IBKR does not raise it.
- **A fill message of the Alpaca stream sets the order's total filled quantity** (`filled_qty`), never adds to it: a message lost or sent twice is repaired by the next one.
- **The Alpaca stream does not replay lost order events**; Tastytrade and IBKR re-read after reconnect (`reconcile`). `Broker.refresh_order(order)` is the on-demand re-read of a tracked order.
- **IBKR**: `identifier` is ours and `orderRef` carries `{strategy}:{identifier}`; orders from another `IBKR_CLIENT_ID` are tracked but cannot be cancelled or modified. While `_submit_order` waits it owns rejections; afterwards `IbkrOrderEvents` owns every transition.
- **Tastytrade**: `external-identifier` carries `{strategy}:{identifier}`, but events find orders by Tastytrade's id. A modify is cancel-and-replace with a new id; the old id is superseded from the moment the PUT is sent (its fills count, its `Cancelled` is ignored). `modify_order` returns the same `Order`.

## Short selling (`shorting.py`)

- **Off unless asked for, and never on IBKR**: `BROKER_ALLOW_SHORT`, or `allow_short` in the Janus config. A strategy that does not short must keep the same results, errors and API calls: new code runs only when `allow_short` is on or an order has an `intent`.
- **Every broker reports a short as a positive quantity with `side=SHORT`.** Use `signed_quantity`, never the sign of `quantity`.
- **An order opens or closes, and never crosses zero.** The position alone cannot tell: a stop that fills while it is being cancelled would turn the next closing sale into a new short. So an order of a strategy that shorts carries its `intent`; without one a buy opens and a sell closes. `refusal` is the one rule for `Strategy`, the backtest broker and Janus.
- **An opening order costs its value on both sides; a closing one is never refused for money**, or a cover could be stuck. Free money is cash less twice the shorts, because their proceeds are in the cash.
- **Tastytrade: every closing order is strict** (`strict-position-effect-validation`), because Tastytrade silently turns a close without a position into an opening order. With shorts on, an order without an intent is given the one the shared rules assume, so that its close is strict too. A replace cannot carry the flag.
- **`is_shortable` reads the raw asset**: Alpaca dropped a field that the SDK's model requires.
- **The margin multiplier stays 1 with shorts on.** Raising it counts for the whole account, Janus slices included: ask the user.

## Tastytrade write uncertainty

- **Tastytrade does not deduplicate orders, so writes are never retried.** A submit/modify with an unknown outcome (timeout, transport failure, 5xx, 2xx without an order id) raises `BrokerUncertainError` and is never resent; the order stays `SUBMITTED` and is resolved by lookup on `external-identifier` (found: adopted; a clean miss counts only after 2 misses at least 30 s apart, `UNKNOWN_WRITE_GRACE`). Lookups run on reconnect and at pull/cancel/modify. A failed GET after retries is a plain `BrokerError`. The executor calls `Broker.settle_unknown_orders()` before every tick.
- **This resolver is the only judge of an unknown order**: `find_lost_orders` hands it the orders of a dead process and never rules one out itself. Two judges could disagree, and a second closing order would reverse the position.
- **KNOWN LIMITATION**: the shared `Rebalancer` and cross_momentum handle `BrokerUncertainError` (order counts as sent, never resent), and so do the desk of orb and earnings_open and the entry buy of `earnings_drift`; its stop and exit sells, `vwap_pullback/desk.py` and `TradeDesk` (congress_trades, insider_trades) still read any exception as "not placed", so on Tastytrade live a timed-out stop would orphan it and a timed-out buy would be resubmitted. Each desk must catch it first before running there. `Strategy.cancel_orders` still stops at the first one.
- **Tastytrade refuses to cancel/replace an order still arriving** (`Routed`, turns `Live` ~0.2 s later; 422 `cannot_update_order`). `_write_once_arrived` resends such a 422 every 0.25 s (8 attempts) only while a re-read shows the order still arriving; any other 422 is never resent.

## Broker rules

- **Alpaca fractional orders**: MARKET, LIMIT, STOP, STOP_LIMIT, `DAY` only (never TRAIL); notional is MARKET only.
- **Tastytrade has no trailing stops** (`TRAIL` rejected, so `earnings_drift` cannot trade there). Fractional quantity works on market orders of `is-fractional-quantity-eligible` stocks only; a fractional limit/stop is rejected (a floored stop would leave the remainder unprotected), other fractions are floored to whole shares with a warning. Missing flag = not eligible. The sandbox is no guide for fractional behaviour.
- **Tastytrade sandbox**: resets daily, so `build_broker` refuses `BROKER=tastytrade` with `BROKER_API_IS_PAPER` not false (checked on the env the broker is built from, so a Janus run is judged by its Alpaca settings); it is for `scripts/tests/smoke_tastytrade_*.py` only. Its fills are not the documented synthetic ones.
- **Tastytrade margin check**: live needs a cash account with shorts off, so that no strategy borrows by accident, and a margin account with shorts on, as a cash one cannot short. The sandbox only warns.
- **IBKR margin check is a heuristic and runs live only**: buying power above ~1.05x cash is read as margin. Paper's simulator reports ~6.67x cash even on a genuine cash account, so the check there is guaranteed noise.
- **IBKR blocks EU/EEA retail accounts from US-domiciled ETFs** (PRIIPs/KID): the order goes `Inactive` (error 201), and the real reason arrives only through `errorEvent`, which `_place_and_wait` captures.

## Market data

- `get_last_price` is the last *trade*; use `get_quote(...).mid` for the midpoint. Live/paper trades, quotes and minute bars are IEX (`ALPACA_DATA_FEED` changes only the opening bars and bids the opening strategies read themselves); daily bars are SIP with the end 16 minutes back (`SIP_DELAY`: 15 plus 1 for clock skew), so today's forming bar lags and is absent in a session's first 16 minutes. Alpaca backtests read SIP by default (`feed="iex"` for live parity); IEX is ~2-3% of volume, so thin stocks have gaps and simulated stops fill late or never, which makes backtest minute signals cleaner than live ones. Nothing is cached (200 requests/min on the free plan).

## Janus

`--janus` wraps the real broker in `JanusBroker` (one budget slice per strategy, shared SQLite ledger per mode). Contracts:

- **The broker is built only from the Janus config's trading keys and the file's mode** (an env copy, never written to `os.environ`): one account for every Janus process. The strategy's own trading keys, `BROKER`, `BROKER_API_IS_PAPER` and `BROKER_ALLOW_SHORT` never count, with no fallback. Shorts are on for the account when any listed strategy has `allow_short`: every process sets the account up at its start, so all must reach the same answer.
- **Every order passes `JanusBroker.submit_order` inside `ledger.write_lock()`** (check, send, book as one step across processes); never send through `janus.real` directly. Multi-statement ledger writes refuse to run outside the lock.
- **The tracker is shared with the real broker**, and the stream thread never books fills: the thread that reads the account or sends an order pulls them from the tracker under the lock. `pull_order` books too: a row takes the largest fill known (tracker, broker's answer, row) with that fill's own price, because a message can be lost and an answer can be old. The ledger connection is shared across threads behind one `RLock`.
- **Between long-only slices the account check uses `buying_power` only**, with no credit for open sells (another process's open-order rows can be stale). Open sells, protective stops included, reserve their shares. `modify_order` re-checks the slice when a buy's limit rises.
- **Shares no slice owns count in unallocated**, so budgets must fit inside the account value (`supervise` refuses otherwise; a budget edited at runtime is re-checked at the next buy). A strategy in the config refuses `--standalone`.
- **One strategy per stock as soon as one of them may short**: Alpaca nets the slices' positions and refuses an order opposite to one that rests, so a short's stop could block another slice's exit. It stops opening orders only, never a close. A blocking row can be stale (each process syncs its own), so it is read again at the broker, never written.
- **An opening order reads the account, then the other slices' orders, then the positions**: an order that fills in between is counted twice, never missed.
- **While a slice may short, every closing order is also checked against the account's real position**: Alpaca no longer refuses an oversell.
- **The ledger remembers who was ever allowed to short, and `holdings` replays by that**, not by today's config: with the option switched off, past short sales would read as missing shares.
- **`sync_open_orders` books an adopted order without a row only for a slice that may short.** Known gap for the others: an order sent just before a crash is never booked.
- **Dividends** are split by the account's real position; a strategy gets none paid before its first filled buy of that stock, and the charge on a short stays outside the slices. They are read outside `write_lock()` (no network wait under it) and booked in a short lock; a failed read warns and retries, never failing an order.
