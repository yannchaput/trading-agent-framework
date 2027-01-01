# HOW TO

## Intent
Those scripts are intended to the framework integration testing. They allow to test every layers with their dependency.
Most of the scripts requires a broker account and shall be run during opening market hours.

## Smoke Strategy Paper
Manual paper-trading sanity check for the strategy framework.

NOT part of the automated test suite (the suite never touches the network).
Run by hand with real *paper* Alpaca credentials:

    uv run python scripts/tests/smoke_strategy_paper.py

Credentials come from env/.env.alpaca.integration-tests, the same git-ignored
file smoke_alpaca_orders.py uses. A script-local always-open clock replaces
Alpaca's calendar so the check also runs outside market hours. Outside regular
hours Alpaca may refuse to replace a queued order; the script then reports FAIL
with the broker's message -- rerun during regular hours before suspecting code.

The strategy (sleeptime 30S):
  1. iteration 1 -- logs cash and portfolio value, submits a 1-share SPY limit
     buy far below market so it rests
  2. iteration 2 -- modifies that order's limit price
  3. iteration 3 -- cancels it, waits for the cancel, then stops the run

PASS requires three iterations, a successful modify, no hook errors,
on_new_order and on_canceled_order to have fired, and on_strategy_end last. The run log lands in
logs/smoke/paper/<timestamp>_paper/paper.log (open it with VS Code's ANSI
Colors plugin). Refuses to run against a live account.

## Smoke Alpaca Fractional Limit Stop
Manual paper-trading check that Alpaca takes fractional DAY limit and stop orders.

NOT part of the automated test suite. Run by hand during US market hours (it prints SKIP and
sends nothing when the market is closed or closes in under 5 minutes):

    uv run python scripts/tests/smoke_alpaca_fractional_limit_stop.py

Same env/.env.alpaca.integration-tests as smoke_alpaca_orders.py; refuses a live account. It buys
0.5 SPY at market, sends a far buy limit then a far sell stop (one at a time), cancels them and
sells the shares. Exit 0 with a PASS line means both were accepted (exit 0 with SKIP is not a pass).
A "CLEAN BY HAND" line means something may be left on the account.

## Smoke Alpaca short selling
Manual paper-trading check of short selling on Alpaca. **`orb` and `earnings_open` must not run on paper before it has exited with 0.**

NOT part of the automated test suite. Run it by hand during US market hours, not in the last 10 minutes of the session:

    uv run python scripts/tests/smoke_alpaca_short.py

Same env/.env.alpaca.integration-tests as smoke_alpaca_orders.py; refuses a live account. The paper account needs at
least $2,000 and nothing on F (no position, no order). The script switches short selling on. It first sends a short sale
of 10 F by limit 20% above the price, which cannot fill: this proves that Alpaca accepts such an order (`earnings_open`
sends one just above the bid), shows it as working with its limit price, and cancels it. Then it shorts 10 shares of F,
protects them with a stop, then cancels the stop and covers at once. It does the same with a long. At the end it cleans
up F and switches short selling off again, so do not run it on an account where `orb` or `earnings_open` is running.

Besides that first PASS or FAIL, it answers three questions, each with PASS, FAIL or NOT SEEN:

  1. Does Alpaca refuse to cover the short while the stop is still being cancelled?
  2. Does Alpaca refuse to sell the long while the stop is still being cancelled?
  3. Do the stream's messages give the total number of shares filled so far?

If Alpaca accepts the close in 1 or 2, the stop and the close can both fill and reverse the position.

A clear refusal of the limit order, or a wrong limit price, is a FAIL and the other checks go on: when the three answers
are PASS, it concerns `earnings_open` only, and `orb` may run on paper. No answer, an unconfirmed cancel, a fill or a
position stop the run, and then neither may run.

Exit codes:

  - 0: every answer is PASS.
  - 3: at least one is NOT SEEN and none failed. The cancel ended too early, or no order filled in several parts. Run it
    again, a few times if needed. `run_smoke_tests.sh` counts it as a failure.
  - 1: an answer is FAIL, the cleanup failed, or the script could not run (market closed, F already held...).

Ctrl-C once starts the cleanup. Do not press it during the cleanup: that stops it, and the script prints what is
still open on F, to be closed by hand. After a failed run, look at the account again a few minutes later: an order or a
position can show late.

## Live check of short selling on Tastytrade
**This script trades REAL MONEY.** `orb` and `earnings_open` must not run live on Tastytrade before it has exited with 0.

NOT part of the automated test suite, and `run_smoke_tests.sh` never runs it: its name must not start with `smoke_`.
Run it by hand in a terminal, during US market hours, not in the last 10 minutes of the session, while `orb` and `earnings_open` are stopped:

    uv run python scripts/tests/live_check_tastytrade_short.py

It reads `env/.env.orb.live`, so it uses the account of `orb`. The account must have nothing on F (no position, no
order). Do not trade F yourself while it runs. It shows the last 4 characters of the account, and sends nothing before
you type `yes`.

It never holds more than one share of F. It shorts one share, protects it with a stop, cancels the stop and buys the
share back. Then it does the same with a share it buys. Each answer is PASS, FAIL, NOT SEEN or LATE:

  1. Is a closing order rejected when there is no position? Nothing is placed for this one. Without a clear yes the
     script stops here.
  2. Is a short sale stop far below the price accepted, and can it be cancelled? The same for a short sale by limit 20%
     above the price, as `earnings_open` sends just above the bid: it must show as working with its limit price, and
     leave no position. A clear refusal of this limit order, or a wrong limit price, is a FAIL and the other checks go on:
     when they are all PASS, it concerns `earnings_open` only, and `orb` may run live. No answer, an unconfirmed cancel, a
     fill or a position stop the run, and then neither may run.
  3. Is a second closing order refused while the stop works? Nothing is placed for this one either.
  4. Is the share closed once Tastytrade has confirmed the cancel of the stop?
  5. Does the position show on the right side with 1 share, and does each fill count once?

Checks 1 and 3 are dry runs: Tastytrade could answer differently to a real order.

**LATE** means that the position was missing when the script looked right after the fill, or that Tastytrade refused the
first stop because it did not see the position yet. `orb` looks at the positions before it sends a stop. When the share
is missing, it tries once more at once, and then only at its next check, up to a minute later. The trade has no stop until
then, and this could happen on every trade. The script prints how long the position took. Tell the developer before
running `orb` live.

It does not test an entry stop that is triggered, an order that fills in several parts, or many positions at once.

Exit codes:

  - 0: every answer is PASS and nothing is left on F.
  - 3: nothing failed, but at least one is NOT SEEN (run it again) or LATE (tell the developer before running `orb` live).
  - 1: an answer is FAIL, something may be left on F, you did not type `yes`, or the script could not run.

Ctrl-C once starts the cleanup. It normally takes less than half a minute. It gives up after about three minutes, or
later when Tastytrade answers slowly, and after three closing orders that failed. Do not press Ctrl-C again: that stops the
cleanup. When something may be left open, the script says how to close it in Tastytrade's own app, and what it knows. Do it
at once.

After any exit other than 0, look at F in Tastytrade's own app again a few minutes later, at the orders and at the
positions, even if the script says that nothing is left: an order that got no answer can show late.

## Smoke Alpaca Orders
Manual paper-trading sanity check for the Alpaca broker order layer.

NOT part of the automated test suite -- the suite never touches the network
(Global Constraint 7). Run this by hand, with real (paper) Alpaca credentials,
whenever you want to verify the whole order lifecycle actually works end to
end against Alpaca's live paper API rather than a fake client:

    uv run python scripts/tests/smoke_alpaca_orders.py

Credentials come from env/.env.alpaca.integration-tests -- a dedicated,
git-ignored credentials file for this script, loaded directly by path rather
than through the strategy-oriented env/.env.{strategy}.{mode} resolver, since
it isn't any particular strategy's runtime configuration.

The script:
  1. submits a 1-share LIMIT buy order for SPY, priced far below market so it
     rests instead of filling
  2. starts the trade-update stream and waits for the broker to observe it go
     `new`
  3. calls pull_orders() and confirms the submitted order is visible there
  4. cancels the order
  5. waits for the stream to report it `canceled`
  6. stops the stream and prints a PASS/FAIL summary

Refuses to run at all against a non-paper (live) account.

## Smoke Alpaca data
Manual paper-account check of the market data layer against Alpaca's live feeds (IEX; SIP daily bars).

NOT part of the automated test suite: the suite never touches the network. Run it by hand:

    uv run python scripts/tests/smoke_alpaca_data.py

Credentials come from env/.env.alpaca.integration-tests, as in smoke_alpaca_orders.py. The
script is read-only (it places no orders) and works at any time of day. It fails only on things
that must always hold: SPY has a last trade, daily bars come back full-length, regular-hours
minute bars stay inside 09:30-16:00, and the indicators return values. It also prints two things
no fake can show: what Alpaca does with an unknown symbol, and how many minute bars the
include_after_hours=False filter keeps.

## Smoke quality screen
Manual run of the fundamentals quality screen (`strategies/bill_ackman/screen/`) against real SEC EDGAR and Yahoo data.

NOT part of the automated test suite: the suite never touches the network. Run it by hand:

    uv run python scripts/tests/smoke_quality_screen.py

`SEC_EDGAR_USER_AGENT` ("<app name> <contact email>") comes from env/.env.alpaca.integration-tests, as in the
other smoke scripts, or from the environment. Without it the script prints `SKIP:` and exits 0, so
`run_smoke_tests.sh` reports it as skipped. The script is read-only. The first run downloads one SEC company-facts
payload per symbol (about 4 MB each; a full 1,200-symbol universe is about 5 GB and 10 to 20 minutes) and writes
reduced copies under cache/sec/annual/; a second run the same day makes no SEC request and finishes in seconds.
It fails only on things that must always hold: every symbol is either a candidate or rejected with a reason,
an unknown ticker is `no_data`, a bank is rejected, the two Alphabet listings never both become candidates,
at least three symbols are candidates, the known-indebted names (KO, MDLZ, HLT) that are candidates have a
reported debt figure, the utility NEE is never a candidate, and the equipment lessor URI, if a candidate, shows
a plausible operating margin. If it ever fails on the debt check, a debt tag is probably missing from
`screen/annual_figures.py` (bump `annual_store.SCHEMA_VERSION` after fixing it).

## Tastytrade sandbox
Manual checks of `TastytradeBroker` against the Tastytrade sandbox (`api.cert.tastyworks.com`). NOT part
of the automated suite. Credentials go in env/.env.alpaca.integration-tests: `TASTYTRADE_CLIENT_SECRET`,
`TASTYTRADE_REFRESH_TOKEN`, `TASTYTRADE_ACCOUNT_NUMBER` (sandbox ones) plus the `ALPACA_DATA_*` keys. The
scripts always use the sandbox, whatever `BROKER` and `BROKER_API_IS_PAPER` say, and print `SKIP:` without
credentials.

Getting sandbox credentials: open the sandbox account tool (developer.tastytrade.com, Sandbox page), create
a sandbox user and its funded account, create an OAuth application (keep its client secret), then create a
grant for it: the grant's refresh token never expires. Sandbox and production credentials never work
against each other.

The sandbox clears trades and positions every 24 hours, which is why strategies refuse to run against it
(`uv run agent ... paper` with `BROKER=tastytrade` exits): forward-test on Alpaca paper. Its fills are not the
documented synthetic ones ($1 market fills, limits under $3 filling at once): during US market hours market
orders fill at the real price and a limit buy far under the market rests `Live`.

Run the order smoke test during US market hours for the fill steps: outside them the sandbox keeps a resting
order in `Received` (the script then accepts SUBMITTED as "rests") and does not fill, so steps 4-5 are
skipped. The fill step is a market buy of 1 AAPL (about one share's worth of sandbox cash), sold again in
step 5.

The sandbox account streamer has refused every subscription with `queue-declare-failed` since about
2026-09 (a Tastytrade-side outage, https://github.com/joaquinbejar/tastytrade/issues/160): the order smoke
test does not check the stream (it would always FAIL); it prints a NOTE with the streamer's reason and runs
every step reading order statuses over REST. Restore the check once the sandbox streamer works again. Fractional and notional orders are not testable on AAPL in the sandbox (it refuses them with a
`fractional_trading_invalid_symbol` preflight error).

    uv run python scripts/tests/smoke_tastytrade_account.py   # read-only: auth, account check, balances, positions
    uv run python scripts/tests/smoke_tastytrade_orders.py    # rest, modify, cancel; PASS/FAIL per step (no fill: a cash account cannot buy and sell the same day)
    uv run python scripts/tests/probe_tastytrade_orders.py    # one-off API probe (Task 1 of the Tastytrade plan); not run by run_smoke_tests.sh

## Tools

### Smoke Fundamentals

### Smoke Macro

### Smoke News
Smoke test of the news tool.

    `uv run python scripts/tests/smoke_news.py`