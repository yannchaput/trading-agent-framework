# ORB live on Tastytrade: short selling on a margin account

Approved in chat on 2026-12-31. Same branch as ORB (`feat/orb-long-short`), built with subagents.

## Why
The user has a dedicated Tastytrade margin account and wants ORB to trade it live. Paper stays on Alpaca.
The backtest needs no code: `BROKER=tastytrade` already charges the fees of `docs/papers/tastytrade_fees.pdf`
(checked: March 2016, 690 orders, $14.66 against $9.86 on Alpaca).

## Goals
1. `BROKER=tastytrade`, `BROKER_API_IS_PAPER=false`, `BROKER_ALLOW_SHORT=true` runs ORB live, long and short, without Janus.
2. A position is never reversed by accident, and nothing is left without the desk knowing it.
3. Every strategy without shorts keeps the same requests, JSON, errors and results on every broker.

## Not goals
Janus on Tastytrade; shorts on IBKR; hard-to-borrow stocks; borrowing fees; a Tastytrade paper mode; more leverage.

## Facts from Tastytrade's documentation (developer.tastytrade.com, read 2026-12-31)
- Leg actions: `Buy to Open`, `Sell to Open`, `Buy to Close`, `Sell to Close`.
- A closing order without a position is silently turned into an opening one, unless the order carries
  `"advanced-instructions": {"strict-position-effect-validation": true}`: then it is rejected.
- `POST /accounts/{a}/orders/dry-run` runs the validations of a live order and routes nothing. An account that may not
  short answers `short_sell_not_allowed`.
- `GET /instruments/equities/{symbol}`: `lendability` is `Easy To Borrow`, `Locate Required` or `Preborrow`; also `active`,
  `is-closing-only`.
- `GET /accounts/{a}/trading-status`: `is-closed`, `is-frozen`, `is-closing-only`, `is-risk-reducing-only`.
- `Cancel Requested` is not final; `Cancelled` means the exchange confirmed it.
- An order can read `Filled` while some of its fills are still missing from its legs: read it again.
- Writes are not deduplicated. A write without an answer is looked up by `external-identifier`, never sent again.

## Design
- **Account check**: with shorts on, live needs a margin account (a cash one is refused); with shorts off nothing changes
  (a margin account is refused live).
- **Orders**: an order with an intent gets the action of its side and intent; one with a closing intent also gets the strict
  flag. An order without an intent keeps today's JSON.
- **Which stocks**: `Easy To Borrow`, active and not closing-only. Any other or missing value: not shortable.
- **Start-up**: `shorting_problem()` names the first obstacle: shorts off, account closed, frozen, closing-only or
  risk-reducing-only, equity below $2,000, or a dry run of a one-share `Sell to Open` stop order refused by Tastytrade.
  ORB does not start then, unless saved trades are open: it manages and closes those, and enters nothing. No real order is sent.
- **Cancel**: the desk already waits for an order that reads as `CANCELLING`; on Tastytrade a stop is so until the exchange
  confirms. A test must prove that no close leaves before.
- **Orders without an answer**: Tastytrade's resolver (`_unknown`) stays the only judge of an order's fate. ORB asks it through
  `find_lost_orders`, overridden in `TastytradeBroker`. Until it has decided (about a minute), the order counts as open, so
  the money and closing checks refuse a second one for those shares. A minute without a stop, very rarely, is accepted: a second
  order would risk a reversed position.
- **Reads**: `pull_order` reads one known order directly instead of listing up to 1,000. An order that is `Filled` with fills
  missing is not reported as ended.
- **Live check script**: run by the user with real money, one share. Its name must not start with `smoke_`, because
  `run_smoke_tests.sh` runs every such file.

## Approaches considered
- Chosen: extend `TastytradeBroker`, with the switch and the rules that exist for Alpaca.
- A separate margin broker class: two copies of the delicate write-uncertainty code.
- Tastytrade's OTOCO bracket (entry and stop as one order): atomic protection, but it needs a second order model in the
  desk, and the backtest and Alpaca would behave differently.

## Known limits, to be documented
- Borrowing fees are not in the backtest; shares can be recalled.
- Opening a short takes 50% of its value or $10 a share, the larger: cheap shorts can be refused for buying power.
- A fill that Tastytrade reports after `Cancelled` is not protected by the desk.
