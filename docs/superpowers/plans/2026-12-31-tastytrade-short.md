# ORB live on Tastytrade Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** ORB trades a Tastytrade margin account live, long and short, without ever reversing a position by accident.

**Architecture:** `TastytradeBroker` gets the short-selling switch that `AlpacaBroker` has (`allow_short`, `is_shortable`, `shorting_problem`). Orders with an intent get Tastytrade's open/close actions and its strict flag. The ORB desk is not changed unless a test proves it must be.

**Tech Stack:** Python 3.14, uv, pytest, hand-written fakes.

**Spec:** `docs/superpowers/specs/2026-12-31-tastytrade-short-design.md`

## Global Constraints

- An order without an intent, and a broker with `allow_short` False, keep today's requests, JSON, errors and results. Existing tests stay unedited, unless one asserts the exact behaviour a task names as changed.
- Money is `Decimal`. A position's quantity is positive; check `side`.
- Writes are never retried, except the existing `_write_once_arrived` 422 case.
- No network in tests, no `MagicMock`, hand-written fakes; no `# noqa`, `# type: ignore`, `# pragma: no cover`.
- Google docstrings on public names; plain, simple functions; no new abstraction for one use.
- Never open files in `env/` (except `env/.env.example`) or `data/janus`; never run a `scripts/tests/` script or a live/paper agent; never push. Never use bare `git stash`, never `git add -A`.
- `docs/superpowers/` stays uncommitted. CLAUDE.md files hold decisions and their why only, short bullets, no results.
- Gate before each commit: `uv run --no-sync ruff check`, `ruff format --check`, `pyright`, the touched test folders. Run independent parts at the same time.
- Commit trailer: `Co-Authored-By: Claude Opus 5.6 <noreply@anthropic.com>`

## Review Focus

- A submit of a close times out and was accepted: no second close may leave, and its fills count once (Task 2).
- A stop fills while its cancel is under way: no close may leave for these shares (Task 2).
- `Filled` with only part of the fills listed, for an entry: all the shares must end up protected (Task 2).
- ORB restarts with a short, its resting `Buy to Close` stop and an entry still working (Task 2).
- `BROKER_ALLOW_SHORT=true` on a cash account, or an account Tastytrade has not approved for shorts: a clear refusal at start (Task 1).

---

### Task 1: the broker may short

**Files:**
- Modify: `src/trading_agent_framework/brokers/tastytrade/{account,orders,broker}.py`, `src/trading_agent_framework/brokers/factory.py`
- Test: `tests/brokers/tastytrade/{test_account,test_orders_build,test_broker}.py`, `tests/brokers/test_factory.py`

**Interfaces:**
- Consumes: `Broker.allow_short`, `is_opening(order)`, `refusal(...)` (`brokers/shorting.py`), `OrderIntent`.
- Produces: `TastytradeBroker.from_settings(..., allow_short: bool = False)`; `is_shortable(symbol: str) -> bool`; `shorting_problem() -> str | None`; `check_account(items, account_number, *, is_paper: bool, allow_short: bool = False) -> list[str]`.

- [ ] **Step 1: failing tests**
  - `build_order_json`: intent OPEN/buy -> `Buy to Open`; OPEN/sell -> `Sell to Open`; CLOSE/sell -> `Sell to Close`; CLOSE/buy -> `Buy to Close`. Both closing ones carry `"advanced-instructions": {"strict-position-effect-validation": True}`; the opening ones and orders without an intent have no such key, and the body of an order without an intent is exactly today's.
  - `check_account`: live, `allow_short=True`: `Margin` passes without a warning, `Cash` and an unknown type raise `ConfigurationError` naming `BROKER_ALLOW_SHORT`; `allow_short=False`: as today.
  - Factory: Tastytrade live with `BROKER_ALLOW_SHORT=true` builds a broker with `allow_short` True; IBKR is still refused; the sandbox is still refused.
  - `is_shortable`: True only for `lendability == "Easy To Borrow"`, `active` true, `is-closing-only` not true; False with shorts off (no request), for a missing field, and on a 404; `BrokerError` on another failure. Not cached: a second call asks again. Symbols go through `to_tastytrade_symbol` and are URL-encoded.
  - `shorting_problem`: shorts off -> the base sentence, no request. Then each of `is-closed`, `is-frozen`, `is-closing-only`, `is-risk-reducing-only` -> a sentence naming it; `net-liquidating-value` below 2000 -> a sentence with the equity and the $2,000; a 4xx of the dry run -> a sentence with Tastytrade's own message; all fine -> None. A failed read (5xx, timeout) raises `BrokerError`. The only POST is to `/orders/dry-run`: one share of SPY, `Sell to Open`, `Stop`, `Day`, trigger at half the last price, no `external-identifier`.
  - `close_position` / `close_all_positions`: with shorts on, a short is bought back with a market order of intent CLOSE and a long is sold with intent CLOSE; with shorts off, as today (a short raises).
- [ ] **Step 2:** run them, see them fail for the right reason.
- [ ] **Step 3:** implement. A dry run can also answer 2xx: that is a pass, its warnings are logged. Check `client.py` for how a 4xx and an unknown outcome are raised by `post`: an unknown outcome of a dry run is a failed read, not an order.
- [ ] **Step 4:** the tests pass; the whole `tests/brokers` folder passes.
- [ ] **Step 5:** commit `feat(tastytrade): short selling on a margin account`.

### Task 2: reads, lost orders and the ORB desk on Tastytrade

**Files:**
- Modify: `src/trading_agent_framework/brokers/tastytrade/{broker,orders}.py`, `packages/strategies/src/trading_agent_strategies/orb/agent_orb.py`; `packages/strategies/src/trading_agent_strategies/orb/{desk,lost_orders}.py` only if a test below proves a fault there
- Test: `tests/brokers/tastytrade/{test_broker,test_orders_parse}.py`; create `tests/strategies/orb/test_orb_tastytrade.py`

**Interfaces:**
- Consumes: Task 1; `Broker.find_lost_orders(orders: Sequence[Order]) -> list[Order]` (its contract is in `brokers/base.py`); `UnansweredOrders` in `orb/lost_orders.py`; `Desk` in `orb/desk.py`.
- Produces: `TastytradeBroker.find_lost_orders`, same contract.

- [ ] **Step 1: failing broker tests**
  - `pull_order` of an order whose Tastytrade id is known sends one `GET /accounts/{a}/orders/{id}` and no listing; an unknown one searches as today; a 404 on the direct read falls back to the search.
  - `parse_order` of a `Filled` order whose fills add up to less than its quantity: the status is not in `ENDED_ORDER_STATUSES` and `filled_quantity` is what the fills say. A complete one stays `FILL`. A notional `Filled` order stays as today.
  - `find_lost_orders`: an order found by its external identifier is registered with the events, so a later stream message or poll with the same fills does not count them twice; one the stream already adopted is returned without counting twice; one that was refused before it was sent (no client order id) costs no request; a conclusive miss returns nothing, and leaves the order in `_unknown` when it is there; a failed lookup raises `BrokerError`. It works for orders of an earlier process (from the state file, not in `_unknown`).
- [ ] **Step 2:** run, see them fail; implement; pass.
- [ ] **Step 3: desk tests on a simulated Tastytrade.** Write a small in-memory venue behind the session (REST answers and stream messages, documented rules: `Routed` -> `Live`, `Cancel Requested` -> `Cancelled`, refusal of a close larger than the uncovered position, rejection of a strict close without a position, conversion of a non-strict one into an opening order). Run the real `TastytradeBroker`, `OrbStrategy` and `Desk` against it. Reuse the harness of `tests/strategies/orb/test_orb_live.py` as far as it goes, and move shared parts instead of copying them. The tests, for a long and for a short:
  - a whole day: entry stop, fill, protective stop, exit; the venue ends flat and never converted an order;
  - at the exit the cancel stays `Cancel Requested` for 10 seconds: no close leaves before `Cancelled`, one leaves after;
  - the stop fills while its cancel is under way: no close leaves, the trade is booked as stopped;
  - the POST of an entry, of a stop and of a close times out although accepted: nothing is sent twice, the fills count once, the day ends flat;
  - the same three time out and were not accepted: nothing is sent again before the resolver has decided, then the shares are protected or closed;
  - an entry reads `Filled` with half of its fills, the rest a second later: the stops cover every share;
  - a process killed with a protected short and a working entry is started again: it follows both, and ends flat;
  - a stock that is not `Easy To Borrow` is skipped for a short and allowed for a long.
- [ ] **Step 4: random days.** A seeded loop in the scratchpad, not in the repo: at least 1,000 days with random delays, lost answers, late messages and restarts. Assert: flat at the end, or an error was logged for that stock; never a reversed position. Report the count, the seeds and every failure. Fix what it finds, with a test in the repo for each fault.
- [ ] **Step 5: decisions of Task 1's review** (tests first; `orb/agent_orb.py` may be changed for the first one)
  - ORB starts although `shorting_problem()` names an obstacle, on every broker, when the state file holds trades or orders without an answer: it logs an error with the obstacle, manages and closes them as usual, exit included, and sends no entry in that run, not even on a later day. Without any, it refuses to start as today. A `BrokerError` from the check itself is treated the same way.
  - With `allow_short` on, `TastytradeBroker` gives an order without an intent the intent of `is_opening` before it builds the body, so a plain sell is a strict close. With it off, nothing changes.
  - The $2,000 in the message of `shorting_problem` is formatted from the constant. `test_build_broker_refuses_shorting_outside_alpaca` is renamed for IBKR, without its parametrize.
- [ ] **Step 6:** commit `feat(orb): lost and late orders on Tastytrade` (more than one commit is fine).

### Task 3: shorts of a Tastytrade account in the dashboard

**Files:**
- Modify: `src/trading_agent_framework/dashboard/tastytrade_reader.py` (and `account_reader.py` only if needed)
- Test: `tests/dashboard/test_tastytrade_reader.py`

**Interfaces:**
- Consumes: `account_reader`'s rule that a fill whose `side == "sell_short"` marks an account that shorts.

- [ ] **Step 1: failing tests**: a `Sell to Open` equity transaction gives a fill with side `sell_short`; `Buy to Close` gives a buy; a short opened and covered on one day gives the right realised profit in the account's daily P&L; a short still open shows as a short position with its loss when the price rises; an account with only `Buy to Open` / `Sell to Close` reads exactly as today.
- [ ] **Step 2:** run, see them fail; if one already passes, keep it and say so. Implement; pass; `tests/dashboard` passes.
- [ ] **Step 3:** commit `feat(dashboard): shorts of a Tastytrade account`.

### Task 4: the live check script and the documentation

**Files:**
- Create: `scripts/tests/live_check_tastytrade_short.py`, `tests/scripts/` test for its pure parts if that folder or an equivalent for `smoke_alpaca_short.py` exists
- Modify: `scripts/tests/HOWTO.md`, `README.md` (the `orb` section and the Tastytrade section), `env/.env.example` if it documents `BROKER_ALLOW_SHORT`, `src/trading_agent_framework/brokers/CLAUDE.md`, `packages/strategies/src/trading_agent_strategies/orb/CLAUDE.md`

- [ ] **Step 1: the script.** Model: `scripts/tests/smoke_alpaca_short.py` (cleanup on every exit, second Ctrl-C, exit codes 0 / 3 / 1). It reads `env/.env.orb.live`, prints that it uses REAL MONEY and the last 4 characters of the account at most, and goes on only when the user types `yes`. It refuses: no terminal, market closed or in its last 10 minutes, the stock already held or on order, `shorting_problem()` not None. One share of F. Checks, each PASS, FAIL or NOT SEEN:
  1. a strict `Sell to Close` and `Buy to Close` without a position are rejected (dry run);
  2. a resting `Sell to Open` stop far below the price is accepted and can be cancelled;
  3. short one share at market, rest a `Buy to Close` stop above: is a second close refused while the stop works?
  4. cancel the stop, wait for `Cancelled`, cover, confirm flat; the same for a long;
  5. fills count once and the position shows `Short` with quantity 1.
  It must never be named `smoke_*`. Never run it.
- [ ] **Step 2: documentation.** README, simple English: how to run ORB live on Tastytrade (the env variables by name, never values; margin account with $2,000; start-up checks; the live check script must exit 0 first; paper stays on Alpaca; no Janus; `ALPACA_DATA_FEED=sip` recommended for live), how to backtest with its fees (`BROKER=tastytrade`), the $10-a-share rule, the known limits of the spec. Correct every sentence that says ORB or shorts are Alpaca only. CLAUDE.md: the strict flag and why; the resolver is the only judge of an unknown order; margin only with shorts on; the script's name rule.
- [ ] **Step 3:** the full gate; commit `docs: orb live on Tastytrade`, with the script.
