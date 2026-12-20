# fallout_defensive_swing_leveraged -- design

A new, separate strategy that rides the SPY and QQQ trends with x1, x2 or x3 ETFs on Alpaca, cuts each position with
a 1 x ATR stop, buys back 1% lower after a stop, and parks a sleeve in SHV while its trend is down. No LLM. The
existing `fallout_defensive_swing` (XLP/XLU, Tastytrade) is not changed.

## 1. Why

The user wants a strategy that earns more than SPY when the market moves hard either way (a fall under way, or the
rebound after it), not one tuned for calm markets. The brief started as "VIX picks the leverage, inverse ETFs when the
VIX is high"; six throwaway spikes (section 3) moved it to a trend rule on each index, long-only, with tight stops.

Success: beats SPY buy and hold on return with a smaller worst drop, first in a minute-bar backtest of this code on
2025-01-02 .. 2026-12-04 (the spike window), then in paper trading.

## 2. Goals, non-goals, anti-goals

- **Goals:** two sleeves (SPY family, QQQ family) that each follow their own index's trend at x1/x2/x3, park in SHV
  when the trend is down; a fixed stop under every entry; a limit-order buy-back after a stop; limit orders, not
  market orders, for every buy and every planned sale; fractional quantities on Alpaca; every threshold and every
  ticker a parameter; Alpaca fees in backtests.
- **Non-goals:** inverse ETFs (tested, lost in every variant: section 3); the VIX as a signal; a take-profit; a
  trailing stop; Tastytrade (it rejects fractional limit and stop orders); more indices or sleeves; using the
  framework's market regime.
- **Anti-goals:** tuning the defaults further on the 2025-2026 window (every result is already the best of many
  tries on one window); market orders for entries or trend sales (the user's slippage concern on fast ETFs).

## 3. Research (spikes run 2026-12-04/05, scratchpad scripts, not in the repo)

Daily Yahoo bars, real ETF prices (leveraged-fund decay included), signal at the close, trade at the next open,
5 bps per side for spread and fees, stops filled at `min(open, stop)` (the same rule as `backtesting/fills._stop_fill`),
window 2025-01-02 .. 2026-12-04 (483 sessions, 3 falls). SPY buy and hold: **+26.0%, worst drop -18.8%**.

| Spike | What changed | Result (return / worst drop) |
|---|---|---|
| 1 | VIX ladder (A), VIX level + direction (C), trend EMA/ADX/MACD with (T) and without (T0) inverse, 1/3 SPY + 1/3 QQQ + 1/3 SHV | A -22..-30%, C -8..-20%, T -5..+13%, **T0 +14..+30%** (EMA50/100 ADX>20 about +29% / -10..-12%) |
| 2 | ATR stop on T and T0 (fixed / trailing, wait / re-enter next day) | Fixed 1xATR + wait best: T0 EMA100 +33.2% / -8.1%; T with inverse still 11-16 pts behind; trailing and next-day re-entry worse |
| 3 | After a stop: wait for a tier change vs DAY limit buy-back at sale - 1% | 1xATR + buy-back best: **+40.8% / -9.5%** (EMA100 ADX>20); with 2xATR the buy-back loses on all 4 settings |
| 4 | 49% SPY sleeve + 49% QQQ sleeve + 2% cash (no fixed SHV third) | **+56.4% / -12.6%**: same return per point of drop, more of both |
| 5 | Trend-down fund: SHV, SGOV, BIL, SHY, IEI, IEF, TLT, TIP, BND, cash | SHV best (+56.4%); cash +53.5%; longer bonds worse (TLT +40.6% / -17.8%); parked 14% of sleeve-days |
| 6 | x3 tier (UPRO/TQQQ), 7 ADX/MACD variants | **V1 (ADX>20 x2, ADX>30 x3) +64.8% / -14.4%** (5% of time at x3); x3 at ADX>20 +76.2% / -17.5%; MACD-gated x3 worse (+18..+51%) |

Exits in the spike-3 setting: 33 trend exits (median +3.5%, 6 losers), 33 stops (median -1.9%, all losers: the stop is
fixed under the entry, so a stop sale is a loss by design; profit comes from trend exits). Same-day buy then stop
(a day trade) in V1: 12 in 2 years, at most 2 in any 5 sessions.

Caveats the user accepted: one 2-year window with 3 falls; the defaults are the best of many cells; both clean
VIX windows are spent and this window is now seen too, so the minute backtest checks the code, not the edge. A gap
through the stop is not limited by it (a -7% SPY open is about -21% on UPRO).

## 4. Approaches

- **A. VIX level ladder** (the original brief): rejected, lost 22-30% (inverse funds bought near bottoms, ~150-190
  switches).
- **C. VIX level + direction:** rejected, lost 8-20%.
- **T. Index trend (EMA + ADX + MACD) with inverse funds below the trend:** rejected, inverse lost in every pair.
- **T0. Same trend rule, SHV instead of inverse, plus stop and buy-back:** **chosen by the user**.

## 5. The rule

Two sleeves, each driven by its own index (`signal_symbol`) and run independently:

| Sleeve | Index | x1 | x2 | x3 | Trend down |
|---|---|---|---|---|---|
| `spy` | SPY | SPY | SSO | UPRO | SHV |
| `qqq` | QQQ | QQQ | QLD | TQQQ | SHV |

All six funds and SHV are `fractionable` on Alpaca (checked 2026-12-05).

### 5.1 Tier (once per session, from daily bars up to yesterday's close)

Daily bars for the signals and the ATR are Alpaca **SIP** bars in every mode (user's decision 2026-12-05):
`strategy.get_historical_prices(symbol, n, "day")`, completed sessions only. Backtests already read SIP; paper/live
get it from the core change in 7.3. Live, the quote used to price a limit stays IEX real time (orders route to the
whole market whatever the data feed).

For the sleeve's index: `up` = close > EMA(`ema_length` = 100); ADX(`adx_length` = 14); MACD(12, 26, 9) `macd_up` =
MACD line > signal line.

| Condition (first match wins) | Tier |
|---|---|
| `up` and ADX > `adx_x3` (30) | 3 |
| `up` and ADX > `adx_x2` (20) | 2 |
| `up` | 1 |
| not `up` and `macd_up` (early re-entry) | 1 |
| otherwise | 0 (SHV) |

Indicators from `pandas-ta-classic` (already a dependency; ADX and ATR use Wilder's smoothing as in the spike).

### 5.2 Sleeve states

| State | Holds | Leaves it when |
|---|---|---|
| **INVESTED** (tier 1-3) | the tier's fund, with a stop | tier changes (switch at the open), or the stop fills -> STOPPED |
| **PARKED** (tier 0) | SHV, no stop | tier >= 1 (sell SHV, buy the fund at the open) |
| **STOPPED** | cash, a buy-back limit | buy-back fills -> INVESTED (same tier); tier changes -> follow the new tier at the open (0 -> PARKED) |

Cash while STOPPED, not SHV: the buy-back can fill at any minute and needs no prior sale (user agreed 2026-12-04).

### 5.3 Orders

- **Stop:** fixed at `entry fill price - stop_atr (1.0) x ATR(atr_length = 14)` of the fund held, ATR from daily bars
  up to the session before the entry. Never moved. A sell STOP order, DAY (Alpaca accepts fractional orders as DAY
  only), placed after each entry fill and placed again each session at the first tick while INVESTED.
- **Trend switches** (sell the old fund, buy the new one, both sleeves from the first tick of the session): marketable
  limit orders: buy limit = ask x (1 + `limit_offset`), sell limit = bid x (1 - `limit_offset`), `limit_offset` =
  0.002. The sell goes first; the buy is sized after it fills. Unfilled after `ORDER_WAIT_SECONDS`, cancel and
  re-price at the next tick, for the rest of the session.
- **Buy-back:** DAY buy limit at `stop fill price x (1 - buyback_dip)`, `buyback_dip` = 0.01, first placed at the first
  tick of the session after the stop, placed again each session at the same price while the tier is unchanged;
  canceled when the tier changes.
- **A stop already crossed when placed** (the fund opened under yesterday's stop, or an adopted position trades under
  its stop): sell at once with a marketable limit and treat it as a stop fill at that price (STOPPED, buy-back from
  that price). This matches the spike's `min(open, stop)` and the backtest's gap fill. (My call.)
- **DAY orders end at the close in every mode:** live, Alpaca expires them; in backtests the shared backtester does
  too after the core change in 7.2 (user's decision 2026-12-05). The strategy keeps no close-time cancel of its own.
- **Sizing:** a sleeve's buy = `weight` (0.49) x portfolio value, capped by `Strategy.spendable_cash()` (the
  framework's 2% `BUY_BUFFER` is the cash buffer). A buy-back reuses the sleeve's stop proceeds, capped the same way.
  (My call: sizing on portfolio value at each buy, which rebalances a little at each switch; the spike let the sleeves
  drift.)
  As built: a buy-back is sized like any buy (`weight` x portfolio value, capped), not from the stop proceeds.

### 5.4 Timing

`sleeptime = "1M"`, `iteration_start_time = 09:31` ET. The first tick of a session computes the tiers and sends the
session's orders; later ticks only check fills, place the stop after an entry fill, move a filled stop to STOPPED,
and retry unfilled switch orders. (My call: 1 minute, so an entry is unprotected for at most a minute; a 30-minute tick
would leave a x3 fund without a stop for up to 30 minutes.)

## 6. Shape of the code

New package `packages/strategies/src/trading_agent_strategies/fallout_defensive_swing_leveraged/`, started from a copy
of `fallout_defensive_swing/` (tick structure, `_wait_or_cancel`, `_send`, fee helpers, state store pattern) with the
rule rewritten:

- `signals.py` -- **pure**: `read_tier(frame, params) -> Reading | None` (the tier and the values behind it) and
  `atr(frame, length) -> Decimal | None`.
- `rule.py` -- **pure**: the frozen `Sleeve` (mode FRESH / INVESTED / PARKED / STOPPED, fund held, quantity, fund
  wanted, tier, prices, order ids, sessions) and one transition function per event: `plan_session`, `on_entry_fill`,
  `on_exit_fill`, `on_stop_fill`, plus `buyback_limit` and `stop_crossed`. FRESH = no position of its own yet, or
  between two funds.
- `reconcile.py` -- **pure**: `differences` (account against sleeves) and `is_split`.
- `store.py` -- `JsonStateStore` of the two sleeves (`data/fallout_defensive_swing_leveraged_state_<mode>.json`,
  wiped by `fresh=` in backtests), version 1.
- `agent_fallout_defensive_swing_leveraged.py` -- `FalloutDefensiveSwingLeveragedStrategy`: the tick, the orders,
  reconciliation, logging. A switch sells on one tick and buys on a later one.
- `CLAUDE.md` for the package; `builders.py` gets `build_fallout_defensive_swing_leveraged`;
  `packages/strategies/pyproject.toml` gets the entry point `fallout_defensive_swing_leveraged`; the strategies
  index `CLAUDE.md` lists it.

**Reconciliation** (every tick): the account is the truth. A sleeve fund held but the state says otherwise (on two
reads in a row): adopt it
with entry = average cost and a stop from today's ATR. Shares missing on two reads in a row: removed (an INVESTED
sleeve with nothing left is treated as stopped at the last price). A stop order missing while INVESTED: place it. An
unrecorded active order: adopt it if it is the sleeve's stop, else cancel it. A fund split (a clean ratio that the
price saved in a previous session agrees with, seen twice) rescales the quantity, entry and stop.

**Parameters** (class `parameters` dict; every value overridable):

```
sleeves: {"spy": {"signal": "SPY", "funds": {1: "SPY", 2: "SSO", 3: "UPRO"}},
          "qqq": {"signal": "QQQ", "funds": {1: "QQQ", 2: "QLD", 3: "TQQQ"}}}
park_symbol: "SHV"      weight: 0.49           ema_length: 100       adx_length: 14
adx_x2: 20              adx_x3: 30             macd: (12, 26, 9)     atr_length: 14
stop_atr: 1.0           buyback_dip: 0.01      limit_offset: 0.002   budget: 10000 (backtests)
benchmark_symbol: "SPY" backtesting_start: 2025-01-02   backtesting_end: 2026-12-04
```

Backtests run on Alpaca minute bars (`AlpacaBacktestData`, as the parent) with `BROKER=alpaca` fees.

## 7. Core changes

### 7.1 Fractional limit and stop orders on Alpaca

`brokers/alpaca/orders.py:validate_order` rejects a fractional quantity on any order type but MARKET. Alpaca now
accepts fractional LIMIT, STOP and STOP_LIMIT orders with `time_in_force=DAY`. Change: allow those types for a
fractional quantity, keep the DAY requirement, keep notional MARKET-only. Update its tests and `brokers/CLAUDE.md`.
`BacktestBroker` already accepts fractional quantities on every order type.

**Verify before relying on it:** a paper smoke test (`scripts/tests/smoke_alpaca_fractional_limit_stop.py`) sends a
fractional DAY buy limit far from the price, a fractional DAY sell stop under a held fractional position, reads both
back as accepted and cancels them. If Alpaca refuses the fractional stop, fall back to a strategy-side stop: each
1-minute tick sells with a marketable limit when the last trade is at or under the stop (and say so in the package
`CLAUDE.md`).

### 7.2 The backtester expires DAY orders at the close, as live brokers do

Today `BacktestBroker` ignores `time_in_force`: an unfilled DAY limit or stop lives on and can fill at a later
session's open, which neither Alpaca nor Tastytrade allows (both expire DAY orders at the regular close; Tastytrade's
`Day` maps from `TimeInForce.DAY` in `brokers/tastytrade/orders.py`). The rule is the broker's, not the strategy's,
and is the same whatever `BROKER` is set:

- A DAY order that is still open when its session closes is canceled (status CANCELED, `OrderEvent.CANCELED`, the
  tracker and the strategy's `on_canceled_order` hook see it as live brokers report an expiry).
- Its session is the one in progress when it was submitted, or the next one when it was submitted outside regular
  hours (an order sent at or after the close, as `earnings_drift` does, waits for the next session, as Alpaca queues
  it).
- **On daily bars, only when the session had at least one bar closing after the submission** (on minute bars it always
  expires at the close). On daily bars an order sent during a
  session has no bar left in it (the forming bar is skipped), so it keeps today's behaviour and fills at the next
  open; expiring it would make every daily-bar strategy's orders vanish.
- GTC orders are unchanged; IOC is out of scope (no strategy uses it).

Effects to check and record in `backtesting/CLAUDE.md`: `vwap_pullback` sends DAY limit buys and DAY stops
(`vwap_pullback/desk.py`), so its minute backtests change if any of them used to survive a close; `earnings_drift`
stops are GTC (unchanged) and its entries are sent at the close (next session, unchanged). Tests in
`tests/backtesting/`: expiry at the close on minute bars, no expiry on daily bars, after-hours submission expires at
the next session's close, GTC survives.

### 7.3 Alpaca daily bars on the SIP feed in every mode, for every strategy

`AlpacaMarketData.get_bars` asks for the IEX feed today (`build_bars_request`'s default), so live daily bars are an
IEX slice while backtests read SIP. Change (user's decision 2026-12-05, all strategies): **day** bars use the SIP feed
with the request's end moved 16 minutes earlier (the free plan serves SIP only for data at least 15 minutes old, plus one
for host clock skew);
**minute** bars, last trades and quotes stay IEX (they must be real time). Effects:

- vwap_pullback (stage 1, before the open) and earnings_drift read SIP daily bars live, like their backtests.
- earnings_drift reads the day's final bar after the close: its `live_bar_delay_seconds` goes from 300 to 1200 (the
  SIP bar of the session is complete only 16 minutes after the close; its orders are queued for the next open
  anyway).
- bull_bear, sector_pods and cross_momentum read Yahoo live: unchanged.
- `brokers/CLAUDE.md` "Market data" bullet updated.

## 8. Account constraints

- **A dedicated paper account** (user, 2026-12-05; not enforced by code): the account holds only this strategy, so reconciliation treats it
  as the truth. The state still saves each sleeve's quantity, so when both sleeves are parked the one SHV position is
  split by those quantities (the rest, if any, goes to the sleeve with the larger saved quantity). A later combined
  strategy with bull_bear, each with its own portfolio, is a separate design.
- **Alpaca only** (user, 2026-12-05): `initialize` raises `ConfigurationError` when `BROKER` is not `alpaca`, in every
  mode.
- **Alpaca account type:** the framework configures Alpaca with a 1x margin multiplier, a margin-type account, and
  Alpaca opens every account that way. There is no settlement guard (see the end of this section).
- **Pattern day trader rule:** under $25k of equity, Alpaca refuses a 4th day trade in 5 sessions. A same-day entry
  then stop is a day trade; the spike saw at most 2 in any 5 sessions. If Alpaca refuses a stop for that reason, log a
  warning and place it at the next session's first tick (the position is unprotected for the rest of the session).
  Known limit, not modelled in backtests.

### Settlement guard and trial 2: tried, then removed (2026-12-05)

**Context.** The user's real account was first described as a cash account, so a guard was added (df76a171): no buy
while any sale is unsettled, so a switch sold one session and bought the next. A good-faith violation is not the buy,
though: it is selling what unsettled money bought before that money settles (any ticker; the account's cash is one
pool). And [Alpaca opens every account as a margin account](https://docs.alpaca.markets/us/docs/account-plans), under
$2,000 with 1x buying power, so on Alpaca the rule very likely does not apply (inferred from the account type; no
Alpaca page says it in those words, and Alpaca support was not asked).

**Trial 2.** Buy at once, as without the guard. A position bought while any sale is unsettled gets no sale until that
sale settles: no stop order, no crossed-stop sale, no switch. Normal rules resume on the settlement session.

**Outcome**, minute backtest 2025-01-02..2026-12-04:

| | no guard (b883aa99) | trial 2 | guard | SPY |
|---|---|---|---|---|
| run (`logs/.../backtesting/2026-12-05_...`) | 111800 | 112653 | 091329 | |
| total return | +56.6% | +55.4% | +26.6% | +26.7% |
| worst drop | -14.8% | -15.8% | -15.4% | -18.8% |
| Sharpe | 1.39 | 1.35 | 0.79 | 0.79 |
| stop-order sales | 35 | 32 | 26 | |
| buys after a same-day sale | 55 | 58 | 0 | |
| same-day sales of what such a buy got | 5 | 0 | 0 | |

The last row is a count over the trade list (same-day sales only), not a broker's. No guard reproduces the first
acceptance run exactly (190 fills), so the whole drop is the guard's.

**Decision (user, 2026-12-05): remove the guard.** It was first kept, then removed because the rule does not apply on
Alpaca. For a cash account, trial 2 is the option to revisit. Its limits: one window; a locked position has no
protection for the rest of its buy day (to Monday for a Friday buy), which this window hardly tests on a 3x fund; no
tests of its own.

Its code, as a patch on top of the guard (commit b6db6454, which a squash merge leaves only in the pull request's
commits):

```diff
diff --git a/packages/strategies/src/trading_agent_strategies/fallout_defensive_swing_leveraged/agent_fallout_defensive_swing_leveraged.py b/packages/strategies/src/trading_agent_strategies/fallout_defensive_swing_leveraged/agent_fallout_defensive_swing_leveraged.py
index b3f3679f..07e268b2 100644
--- a/packages/strategies/src/trading_agent_strategies/fallout_defensive_swing_leveraged/agent_fallout_defensive_swing_leveraged.py
+++ b/packages/strategies/src/trading_agent_strategies/fallout_defensive_swing_leveraged/agent_fallout_defensive_swing_leveraged.py
@@ -291,6 +291,8 @@ class FalloutDefensiveSwingLeveragedStrategy(Strategy):
         want = sleeve.want
         assert want is not None  # `_act` sends a sleeve without one to `_buy_back`
         if sleeve.held is not None:
+            if self._locked(sleeve, today):
+                return
             limit = self._marketable_limit(sleeve.held, OrderSide.SELL)
             if limit is None:  # priced before the stop is canceled: with no price the fund stays protected
                 return
@@ -315,16 +317,22 @@ class FalloutDefensiveSwingLeveragedStrategy(Strategy):
         if quantity is not None:
             self._switch(name, sleeve, want, quantity, OrderSide.BUY, limit, atr_value)
 
+    def _unsettled_sale(self) -> date | None:
+        """The latest sale of any sleeve whose proceeds have not settled today."""
+        today = self.clock.now().astimezone(MARKET_TZ).date()
+        sales = [s.sold_session for s in self._load_all().values() if s.sold_session is not None and not settled(s.sold_session, today)]
+        return max(sales, default=None)
+
+    def _locked(self, sleeve: Sleeve, today: date) -> bool:
+        """Whether the held fund was bought with money that has not settled yet."""
+        return sleeve.locked_sale is not None and not settled(sleeve.locked_sale, today)
+
     def _buy_quantity(self, symbol: str, limit: Decimal) -> Decimal | None:
         """Shares of a sleeve's buy at `limit`: its weight of the book, capped by the spendable cash.
 
         None without cash, and while any sleeve's last sale has not settled: the account's money is one pool, so a buy
         could spend another sleeve's unsettled proceeds, and its stop would then sell what they bought.
         """
-        today = self.clock.now().astimezone(MARKET_TZ).date()
-        if any(s.sold_session is not None and not settled(s.sold_session, today) for s in self._load_all().values()):
-            self._warn_once(symbol, f"{symbol} not bought: sale proceeds not settled yet")
-            return None
         account = self.broker.get_account()
         budget = min(self.parameters["weight"] * account.portfolio_value, self.spendable_cash(account))
         quantity = (budget / limit).quantize(_SHARE_STEP, ROUND_DOWN)
@@ -365,6 +373,7 @@ class FalloutDefensiveSwingLeveragedStrategy(Strategy):
         else:
             self._log_over_fill(order, order.quantity)
             sleeve = on_entry_fill(sleeve, order.asset.symbol, order.filled_quantity, self._fill_price(order), atr_value, self._sleeve_params(name))
+            sleeve = replace(sleeve, locked_sale=self._unsettled_sale())
         self._save(name, sleeve)
         return sleeve
 
@@ -442,6 +451,7 @@ class FalloutDefensiveSwingLeveragedStrategy(Strategy):
                 return sleeve
             self._log_over_fill(order, order.quantity)
             sleeve = on_entry_fill(sleeve, symbol, order.filled_quantity, self._fill_price(order), atr_value, self._sleeve_params(name))
+            sleeve = replace(sleeve, locked_sale=self._unsettled_sale())
         sleeve = replace(sleeve, buyback_order_id=None)
         self._save(name, sleeve)
         return sleeve
@@ -462,7 +472,7 @@ class FalloutDefensiveSwingLeveragedStrategy(Strategy):
         symbol = sleeve.held
         if sleeve.mode is not Mode.INVESTED or symbol is None or sleeve.held != sleeve.want:
             return
-        if sleeve.stop_order_id is not None:
+        if sleeve.stop_order_id is not None or self._locked(sleeve, today):
             return
         assert sleeve.stop_price is not None  # an INVESTED sleeve has one
         last = self._last_price(symbol)  # None: the broker still checks a resting stop
diff --git a/packages/strategies/src/trading_agent_strategies/fallout_defensive_swing_leveraged/rule.py b/packages/strategies/src/trading_agent_strategies/fallout_defensive_swing_leveraged/rule.py
index c81518a7..c763eb86 100644
--- a/packages/strategies/src/trading_agent_strategies/fallout_defensive_swing_leveraged/rule.py
+++ b/packages/strategies/src/trading_agent_strategies/fallout_defensive_swing_leveraged/rule.py
@@ -37,6 +37,7 @@ class Sleeve:
     buyback_placed_session: date | None = None  # session of the buy-back order
     seen_price: Decimal | None = None  # price of `held` when last planned; None = none since the entry
     sold_session: date | None = None  # session of the last sale: no buy until its proceeds settle
+    locked_sale: date | None = None  # unsettled sale when `held` was bought: no sale until it settles
 
 
 @dataclass(frozen=True)
diff --git a/packages/strategies/src/trading_agent_strategies/fallout_defensive_swing_leveraged/store.py b/packages/strategies/src/trading_agent_strategies/fallout_defensive_swing_leveraged/store.py
index ccd9e2ba..6c005989 100644
--- a/packages/strategies/src/trading_agent_strategies/fallout_defensive_swing_leveraged/store.py
+++ b/packages/strategies/src/trading_agent_strategies/fallout_defensive_swing_leveraged/store.py
@@ -66,6 +66,7 @@ def _sleeve(raw: dict[str, Any]) -> Sleeve:
         buyback_placed_session=_date(raw["buyback_placed_session"]),
         seen_price=_price(raw["seen_price"]),
         sold_session=_date(raw["sold_session"]),
+        locked_sale=_date(raw["locked_sale"]),
     )
     # what the rule relies on, per mode
     owns = sleeve.held is not None and sleeve.quantity > 0
```

## 9. Testing

- Unit tests (`tests/strategies/fallout_defensive_swing_leveraged/`, hand-written fakes from `tests/fakes.py`):
  `signals.tier` on built bar frames for every row of the tier table; `rule.decide` for every state transition in
  5.2; store round-trip and invalid files; the strategy tick: switch order sequence (sell then buy, limit prices),
  stop placed after an entry fill, stop fill -> STOPPED with buy-back next session, buy-back fill -> new stop, tier
  change cancels the buy-back, reconciliation cases.
- `tests/brokers/alpaca/`: fractional LIMIT/STOP/STOP_LIMIT accepted with DAY, refused with GTC; notional still
  MARKET-only.
- **Acceptance:** a minute-bar backtest over the default window, compared with spike 6 V1 (+64.8% / -14.4%,
  38 stops, 87 switches). Expected differences: entries at 09:31 limits instead of the open, stops on minute lows,
  SIP vs Yahoo prices, sizing on portfolio value. Within 15 points of return, 5 points of worst drop and 30% on the
  stop and switch counts: accepted. Outside: find and explain the cause (a bug is fixed; a modelling difference is
  written down); never tune the defaults to close the gap. (My call.)

### Acceptance result (2026-12-05, passed)

`logs/fallout_defensive_swing_leveraged/backtesting/2026-12-05_051513_backtesting`, minute bars 2025-01-02 .. 2026-12-02, budget 10000, against the daily spike:

| | backtest | spike | tolerance |
|---|---|---|---|
| total return | +56.6% (SPY +26.7%) | +64.8% | 15 points |
| worst drop | -14.8% (SPY -18.8%) | -14.4% | 5 points |
| stop sales | 39 (35 stop orders, 4 crossed) | 38 | 30% |
| switches planned | 78 | 87 | 30% |

The run used `BROKER=tastytrade` fees, which `initialize` now refuses: a rerun uses Alpaca fees.

## 10. Left to the builder

- Whether the post-fill stop is placed from `on_filled_order` or at the next tick (within a minute either way).
- Log line wording (one line per sleeve per first tick: tier, ADX, EMA distance, state, orders sent).
- How the ask/bid is read for the marketable limits (`get_quote`), with the last trade as the fallback.
- The env file name follows the README convention (`env/.env.fallout_defensive_swing_leveraged.<mode>`).
