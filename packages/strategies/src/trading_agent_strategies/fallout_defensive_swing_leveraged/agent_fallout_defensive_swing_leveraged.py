"""fallout_defensive_swing_leveraged: each index sleeve holds a 1x, 2x or 3x ETF by trend strength, or SHV. No LLM.

Once per session every sleeve gets the fund it wants from its index's daily bars; every minute it is moved there
with marketable limit orders: the sale on one tick, the buy on a later one. A tier fund has a DAY stop under it;
after a stop sale the sleeve waits in cash for a limit buy-back.

Each tick: record the finished orders, reconcile with the account, then act sleeve by sleeve.
"""

from __future__ import annotations

from collections.abc import Generator
from contextlib import contextmanager
from dataclasses import replace
from datetime import date, datetime, time
from decimal import ROUND_DOWN, ROUND_UP, Decimal
from functools import partial
from typing import Any

import pandas as pd

from trading_agent_framework.backtesting.data.alpaca import AlpacaBacktestData
from trading_agent_framework.backtesting.data.chunked import YearChunkedData
from trading_agent_framework.backtesting.data.spliced import SplicedDailyData
from trading_agent_framework.backtesting.data.yahoo import YahooBacktestData
from trading_agent_framework.backtesting.time_window import PredefinedWindow, backtest_window
from trading_agent_framework.brokers.base import Broker
from trading_agent_framework.brokers.fees import TradingFeeFactory
from trading_agent_framework.config.env import BrokerKind, TradingMode
from trading_agent_framework.core import Strategy
from trading_agent_framework.entities import Asset, Order, OrderSide, OrderType
from trading_agent_framework.entities.position import Position
from trading_agent_framework.utils.clock import MARKET_TZ
from trading_agent_framework.utils.errors import BrokerError, ConfigurationError, TradingFrameworkError
from trading_agent_strategies.common.sessions import completed_bars
from trading_agent_strategies.fallout_defensive_swing_leveraged.reconcile import differences, is_split
from trading_agent_strategies.fallout_defensive_swing_leveraged.rule import (
    Mode,
    Sleeve,
    SleeveParams,
    buyback_limit,
    on_entry_fill,
    on_exit_fill,
    on_stop_fill,
    plan_session,
    stop_crossed,
)
from trading_agent_strategies.fallout_defensive_swing_leveraged.signals import SignalParams, atr, read_tier
from trading_agent_strategies.fallout_defensive_swing_leveraged.store import StateStore

ORDER_WAIT_SECONDS = 60  # a marketable limit fills in seconds; after this it is canceled and re-priced at a later tick
DAILY_BARS = 300  # daily history read for the indicators
_SHARE_STEP = Decimal("0.000001")
_CENT = Decimal("0.01")
_PDT_MARKS = ("pattern day", "pdt", "40310100")  # in Alpaca's body of a pattern-day-trader refusal
_TIER_LABELS = ("weak", "normal", "high", "overperforming")  # by tier, for the log


def _status(sleeve: Sleeve, today: date, params: SleeveParams) -> str:
    """The log's `status -> next action` of a sleeve just planned for `today`."""
    if sleeve.want is None:  # STOPPED
        limit = buyback_limit(sleeve, params)
        assert limit is not None and sleeve.tier is not None  # a STOPPED sleeve has both
        later = " from the next session" if sleeve.stop_session is not None and sleeve.stop_session >= today else ""
        return f"STOPPED: sold at {sleeve.sale_price:.2f} on {sleeve.stop_session}, awaiting buy-back -> limit buy {params.funds[sleeve.tier]} at {limit.quantize(_CENT, ROUND_DOWN)}{later}"
    if sleeve.held is None:
        return f"NO POSITION -> buy {sleeve.want}"
    holding = f"{sleeve.mode.name}: {sleeve.quantity:.2f} {sleeve.held}"
    if sleeve.held != sleeve.want:
        return f"{holding}, signal now wants {sleeve.want} -> sell {sleeve.held}, then buy {sleeve.want}"
    if sleeve.mode is Mode.INVESTED:
        return f"{holding}, stop {sleeve.stop_price:.2f} -> keep, place today's stop"
    return f"{holding} -> keep"


class FalloutDefensiveSwingLeveragedStrategy(Strategy):
    """Index sleeves, each in a leveraged ETF while its index trends up and in the park fund while it does not."""

    parameters = {
        # each sleeve: the index whose daily bars set its tier, and the fund it holds at each tier (1x, 2x, 3x)
        "sleeves": {
            "spy": {"signal": "SPY", "funds": {1: "SPY", 2: "SSO", 3: "UPRO"}},
            "qqq": {"signal": "QQQ", "funds": {1: "QQQ", 2: "QLD", 3: "TQQQ"}},
        },
        "park_symbol": "SHV",  # cash-like fund a sleeve holds (tier 0) while its index is in a downtrend
        "weight": Decimal("0.49"),  # of the portfolio value, per sleeve: the most a sleeve buys (also capped by spendable cash)
        "ema_length": 100,  # trend filter: the index close above or below its EMA of this many sessions
        "adx_length": 14,  # period of the ADX, which measures trend strength
        "adx_x2": 20,  # ADX above this (with the close above the EMA) raises the tier to 2
        "adx_x3": 101,  # ADX above this (with the close above the EMA) raises the tier to 3; 101 keeps the 3x funds off (ADX tops out at 100), 30 turns them on
        "macd": (12, 26, 9),  # fast, slow, signal periods: in a downtrend, MACD above its signal gives tier 1 instead of park
        "park_below_ema": True,  # False: never park, a sleeve under its EMA holds the 1x fund and only its stop defends it
        "macd_x2": False,  # True: the 2x tier also needs MACD above its signal (a trend with momentum), not only ADX or volatility
        "sma_x2": None,  # a length in sessions: the 2x tier also needs the close above its simple average (e.g. 200)
        "vol_x2": None,  # a yearly fraction (0.12 = 12%): the 2x tier needs the index's 20-session realised volatility under it, in place of ADX > adx_x2
        "atr_length": 14,  # period of the ATR, the average daily range used to size the stop
        "stop_atr": Decimal("1.5"),  # the stop sits this many ATRs under the entry fill price of the fund
        "buyback_dip": Decimal("0.01"),  # after a stop sale, the buy-back limit sits this fraction under the sale price
        "buyback_days": None,  # None: the buy-back waits for that dip however long it takes; a number: after this many calendar days the sleeve buys at the market
        "limit_offset": Decimal("0.002"),  # marketable limits are priced this fraction through the quote, so they fill at once
        "budget": 10000,  # starting cash of a backtest only; read by run_backtesting and the dashboard, unused live
        "benchmark_symbol": "SPY",  # the line the dashboard compares the strategy's return against
        "backtesting_start": backtest_window(PredefinedWindow.BASELINE_2Y_HI_TECH_FALL)[0],  # default backtest window start
        "backtesting_end": backtest_window(PredefinedWindow.BASELINE_2Y_HI_TECH_FALL)[1],  # default backtest window end
    }

    def __init__(self, broker: Broker, *, mode: TradingMode = TradingMode.PAPER, fees: TradingFeeFactory | None = None, **kwargs: Any) -> None:
        """Wire the strategy.

        Args:
            broker: Broker facade.
            mode: Trading mode.
            fees: Fee model of the backtests; the one of `BROKER` when omitted.
            kwargs: Passed to `Strategy`.
        """
        super().__init__(broker, mode=mode, **kwargs)
        self.fees = fees if fees is not None else TradingFeeFactory.from_env()
        self._frames: dict[str, pd.DataFrame] = {}  # this session's daily bars by symbol
        self._frames_session: date | None = None
        self._warned: set[str] = set()  # symbols already warned about this session
        self._found: set[tuple[str, str]] = set()  # (sleeve, symbol) with unknown shares on the last reconcile
        # each sleeve's unsettled switch order, with the ATR its stop will be set from (buys of a tier fund)
        self._switch_orders: dict[str, tuple[Order, Decimal | None]] = {}
        self._missing: set[tuple[str, str]] = set()  # (sleeve, symbol) short of shares on the last reconcile
        self._splits: set[str] = set()  # sleeves whose shares looked split on the last reconcile
        # order id -> `[sleeve] PURPOSE ` prefix of its fill lines; memory only: a restart loses the purpose
        self._purposes: dict[str, str] = {}

    def initialize(self) -> None:
        """Tick every minute from 09:31 market time and open the state file (a backtest starts from an empty one).

        Raises:
            ConfigurationError: `BROKER` is not alpaca, in any mode (in a backtest it only sets the fees).
        """
        if self.fees.broker is not BrokerKind.ALPACA:  # the fee model carries `BROKER`
            raise ConfigurationError(f"This broker {self.fees.broker} does not support one of the requested feature (fractional trade, stop order). Exiting now")
        self.sleeptime = "1M"
        self.iteration_start_time = time(9, 31)
        self.store = StateStore(self.state_file(), log=self._log, fresh=self.is_backtesting)

    def on_trading_iteration(self) -> None:
        """One tick: record the finished orders, reconcile with the account, then act on each sleeve.

        Resting stops and buy-backs are normal: a sleeve only waits for its own switch order.
        """
        today = self.clock.now().astimezone(MARKET_TZ).date()
        names = list(self.parameters["sleeves"])
        before = self._load_all()
        for name in names:
            with self._isolated(name):
                self._apply_finished(name, today)
        # shares recorded a moment ago may not show in the account yet: compared from the next tick
        after = self._load_all()
        recorded = {name for name, old in before.items() if (after[name].held, after[name].quantity) != (old.held, old.quantity)}
        park_recorded = any(self.parameters["park_symbol"] in (before[name].held, after[name].held) for name in recorded)
        reconciled = self._reconcile(today, recorded, park_recorded)
        if reconciled is None:
            return
        blocked, protect_only = reconciled
        for name in names:
            if name not in blocked and name not in self._switch_orders:
                with self._isolated(name):
                    if name in protect_only:
                        self._protect(name, self._load(name), today)
                    else:
                        self._act(name, today)

    @contextmanager
    def _isolated(self, name: str) -> Generator[None]:
        """Log an error of one sleeve instead of raising it, so the other sleeve still trades."""
        try:
            yield
        except (TradingFrameworkError, ValueError) as exc:
            self.log_error(f"[{name}] {exc}")

    def _act(self, name: str, today: date) -> None:
        """Plan the session once, then buy back, protect or switch."""
        sleeve = self._load(name)
        if sleeve.planned_session != today:
            planned = self._plan(name, sleeve, today)
            if planned is None:
                self._protect(name, self._load(name), today)  # no tier today: the held fund still needs its stop
                return
            sleeve = planned
        if sleeve.want is None:
            self._buy_back(name, sleeve, today)
        elif sleeve.held == sleeve.want:
            self._protect(name, sleeve, today)
        else:
            self._converge(name, sleeve, today)

    def on_partially_filled_order(
        self,
        position: Position | None,
        order: Order,
        price: Decimal,
        quantity: Decimal,
        multiplier: int,
    ) -> None:
        """Called on each partial fill; `quantity` is the size of this fill."""
        self._log_fill("partially filled", order, price, quantity)

    def on_filled_order(
        self,
        position: Position | None,
        order: Order,
        price: Decimal,
        quantity: Decimal,
        multiplier: int,
    ) -> None:
        """Called when an order is completely filled."""
        self._log_fill("filled", order, price, quantity)

    def _log_fill(self, word: str, order: Order, price: Decimal, quantity: Decimal) -> None:
        """Log a fill with the sleeve and purpose of its order, when they are known."""
        prefix = self._purposes.get(order.identifier, "")
        self.log_info(f"{prefix}{word}: {order.side} {quantity:.2f} {order.asset.symbol} at {price:.2f}")

    def _announce(self, name: str, purpose: str, order: Order, detail: str) -> None:
        """Log a just-submitted order with why it was sent, and remember that for its fills."""
        self._purposes[order.identifier] = f"[{name}] {purpose} "
        self.log_info(f"[{name}] {purpose} sent: {order.side} {order.quantity:.2f} {order.asset.symbol}{detail}")

    # --- signals -------------------------------------------------------------------------

    def _daily_frame(self, symbol: str) -> pd.DataFrame | None:
        """Daily bars of completed sessions, read once per session; None when there are none (retried next call)."""
        today = self.clock.now().astimezone(MARKET_TZ).date()
        if today != self._frames_session:
            self._frames, self._frames_session, self._warned = {}, today, set()
        if symbol not in self._frames:
            reason = ""
            try:
                bars = self.get_historical_prices(symbol, DAILY_BARS, "day")
            except TradingFrameworkError as exc:
                bars, reason = None, f": {exc}"
            frame = None if bars is None else completed_bars(bars.df, today)
            if frame is None or frame.empty:
                self._warn_once(symbol, f"no daily bars for {symbol}{reason}")
                return None
            self._frames[symbol] = frame
        return self._frames[symbol]

    def _warn_once(self, symbol: str, message: str) -> None:
        """Warn about `symbol`'s data once per session: the tick that hit it runs again every minute."""
        if symbol not in self._warned:
            self._warned.add(symbol)
            self.log_warning(message)

    def _plan(self, name: str, sleeve: Sleeve, today: date) -> Sleeve | None:
        """Set and save what the sleeve wants today from its index's tier; None when the bars do not allow it."""
        signal = self.parameters["sleeves"][name]["signal"]
        frame = self._daily_frame(signal)
        if frame is None:
            return None
        fast, slow, smoothing = self.parameters["macd"]
        params = SignalParams(
            ema_length=self.parameters["ema_length"],
            adx_length=self.parameters["adx_length"],
            adx_x2=self.parameters["adx_x2"],
            adx_x3=self.parameters["adx_x3"],
            macd_fast=fast,
            macd_slow=slow,
            macd_signal=smoothing,
            park_below_ema=self.parameters["park_below_ema"],
            vol_x2=self.parameters["vol_x2"],
            macd_x2=self.parameters["macd_x2"],
            sma_x2=self.parameters["sma_x2"],
        )
        reading = read_tier(frame, params)
        if reading is None:
            self._warn_once(signal, f"not enough daily bars for {signal}: {len(frame)}")
            return None
        sleeve_params = self._sleeve_params(name)
        planned = plan_session(sleeve, reading.tier, today, sleeve_params)
        if sleeve.mode is Mode.STOPPED and planned.mode is not Mode.STOPPED and sleeve.buyback_order_id is not None:
            # the tier changed: the buy-back goes before anything else, and what it filled counts
            self._cancel_if_active(sleeve.buyback_order_id)
            sleeve = self._apply_buyback(name, sleeve)
            if sleeve.buyback_order_id is not None:
                return None
            planned = plan_session(sleeve, reading.tier, today, sleeve_params)
        sleeve = planned
        if sleeve.mode is Mode.INVESTED:
            sleeve = self._remember_price(sleeve)
        self._save(name, sleeve)
        tier = reading.tier
        fund = sleeve_params.fund(tier)
        wanted = f"{tier}x {fund}" if tier >= 1 else fund
        self.log_info(
            f"[{name}] tier {tier} ({_TIER_LABELS[tier]}) = {wanted} (close {reading.close:.2f}, EMA{params.ema_length} {reading.ema:.2f}, "
            f"ADX {reading.adx:.1f}, vol {reading.vol:.1%}, MACD {'up' if reading.macd_up else 'down'}) | {_status(sleeve, today, sleeve_params)}"
        )
        return sleeve

    def _remember_price(self, sleeve: Sleeve) -> Sleeve:
        """Keep this session's price of the held fund, for the split test of a later session (once, at planning)."""
        assert sleeve.held is not None  # an INVESTED sleeve holds a fund
        last = self._last_price(sleeve.held)
        return sleeve if last is None or last <= 0 else replace(sleeve, seen_price=last)

    def _sleeve_params(self, name: str) -> SleeveParams:
        """The rule settings of one sleeve."""
        return SleeveParams(
            funds=self.parameters["sleeves"][name]["funds"],
            park=self.parameters["park_symbol"],
            stop_atr=self.parameters["stop_atr"],
            buyback_dip=self.parameters["buyback_dip"],
            buyback_days=self.parameters["buyback_days"],
        )

    def _load(self, name: str) -> Sleeve:
        """One saved sleeve; a new one when the state has none."""
        return self.store.load().get(name, Sleeve())

    def _load_all(self) -> dict[str, Sleeve]:
        """Every configured sleeve, from one read of the state; a new one for a sleeve it has none of."""
        saved = self.store.load()
        return {name: saved.get(name, Sleeve()) for name in self.parameters["sleeves"]}

    def _atr(self, symbol: str) -> Decimal | None:
        """ATR of `symbol` over completed sessions, None without enough bars."""
        frame = self._daily_frame(symbol)
        return None if frame is None else atr(frame, self.parameters["atr_length"])

    def _save(self, name: str, sleeve: Sleeve) -> None:
        """Save one sleeve, keeping the others."""
        self.store.save({**self.store.load(), name: sleeve})

    # --- orders --------------------------------------------------------------------------

    def _converge(self, name: str, sleeve: Sleeve, today: date) -> None:
        """Move the sleeve one step towards the fund it wants: sell the one it holds, or buy once it holds none.

        An order that does not fill, in whole or in part, is finished by a later tick.
        """
        want = sleeve.want
        assert want is not None  # `_act` sends a sleeve without one to `_buy_back`
        if sleeve.held is not None:
            limit = self._marketable_limit(sleeve.held, OrderSide.SELL)
            if limit is None:  # priced before the stop is canceled: with no price the fund stays protected
                return
            released = self._release_stop(name, sleeve, today)
            if released is None or released.held is None:
                return
            # the buy waits for the next tick: an account read right after the fill may not show the proceeds yet
            self._switch(name, released, released.held, released.quantity, OrderSide.SELL, limit)
            return
        if sleeve.buyback_order_id is not None:
            return  # never two buys for a sleeve
        atr_value = None
        if want != self.parameters["park_symbol"]:  # the stop distance is needed to record the buy
            atr_value = self._atr(want)
            if atr_value is None:
                self.log_warning(f"no ATR for {want}: not bought")
                return
        limit = self._marketable_limit(want, OrderSide.BUY)
        if limit is None:
            return
        quantity = self._buy_quantity(want, limit)
        if quantity is not None:
            self._switch(name, sleeve, want, quantity, OrderSide.BUY, limit, atr_value)

    def _buy_quantity(self, symbol: str, limit: Decimal) -> Decimal | None:
        """Shares of a sleeve's buy at `limit`: its weight of the book, capped by the spendable cash; None without cash."""
        account = self.broker.get_account()
        budget = min(self.parameters["weight"] * account.portfolio_value, self.spendable_cash(account))
        quantity = (budget / limit).quantize(_SHARE_STEP, ROUND_DOWN)
        if quantity <= 0:
            self.log_warning(f"no cash to buy {symbol}")
            return None
        return quantity

    def _switch(
        self,
        name: str,
        sleeve: Sleeve,
        symbol: str,
        quantity: Decimal,
        side: OrderSide,
        limit: Decimal,
        atr_value: Decimal | None = None,
    ) -> None:
        """Send one leg of a switch, wait for it and record what filled."""
        purpose = "SWITCH SELL" if side is OrderSide.SELL else "ENTRY BUY"
        order = self._send(symbol, quantity, side, limit_price=limit, name=name, purpose=purpose)
        if order is None:
            return
        self._switch_orders[name] = (order, atr_value)
        self._wait_or_cancel(order)
        self._settle(name, sleeve)

    def _settle(self, name: str, sleeve: Sleeve) -> Sleeve:
        """Record the fill of the sleeve's switch order once the order is final; until then nothing changes."""
        pending = self._switch_orders.get(name)
        if pending is None or pending[0].is_active():
            return sleeve
        order, atr_value = self._switch_orders.pop(name)
        if order.filled_quantity <= 0:
            return sleeve
        if order.side is OrderSide.SELL:
            self._log_over_fill(order, sleeve.quantity)
            sleeve = on_exit_fill(sleeve, order.filled_quantity)
        else:
            self._log_over_fill(order, order.quantity)
            sleeve = on_entry_fill(sleeve, order.asset.symbol, order.filled_quantity, self._fill_price(order), atr_value, self._sleeve_params(name))
        self._save(name, sleeve)
        return sleeve

    # --- stops and buy-backs -------------------------------------------------------------

    def _apply_finished(self, name: str, today: date) -> None:
        """Record the sleeve's switch, stop and buy-back orders that are final."""
        sleeve = self._load(name)
        # a switch order from an earlier tick, or a DAY order from an earlier session, cannot still be working:
        # its stream event may be lost
        stale = [self._switch_orders[name][0].identifier] if name in self._switch_orders else []
        placed = ((sleeve.stop_order_id, sleeve.stop_placed_session), (sleeve.buyback_order_id, sleeve.buyback_placed_session))
        stale += [order_id for order_id, session in placed if order_id and session != today]
        for order_id in stale:
            order = self.broker.get_tracked_order(order_id)
            if order is not None and order.is_active():
                self._refresh(order)
        sleeve = self._settle(name, sleeve)
        sleeve = self._apply_stop(name, sleeve, today)
        self._apply_buyback(name, sleeve)

    def _refresh(self, order: Order) -> None:
        """Take the broker's own status of a tracked order whose stream event may be lost (`Broker.refresh_order`)."""
        try:
            self.broker.refresh_order(order)
        except BrokerError as exc:
            self.log_warning(f"lookup of order {order.identifier} failed: {exc}")

    def _fetch(self, order_id: str) -> tuple[bool, Order | None]:
        """A checked lookup: `(False, None)` when it raised (the order may exist), `(True, None)` when there is none."""
        try:
            return True, self.get_order(order_id)
        except BrokerError as exc:
            self.log_warning(f"lookup of order {order_id} failed: {exc}")
            return False, None

    def _apply_stop(self, name: str, sleeve: Sleeve, today: date) -> Sleeve:
        """Record a final stop order (or crossed-stop sale) once, with what it filled, and forget its id."""
        if sleeve.stop_order_id is None:
            return sleeve
        found, order = self._fetch(sleeve.stop_order_id)
        if not found or (order is not None and order.is_active()):
            return sleeve
        if order is not None:
            if order.filled_quantity > 0 and order.asset.symbol == sleeve.held:
                self._log_over_fill(order, sleeve.quantity)
                session = sleeve.stop_placed_session or today
                sleeve = on_stop_fill(sleeve, order.filled_quantity, self._fill_price(order), session)
                sold = f"sold {order.filled_quantity:.2f} {order.asset.symbol} at {self._fill_price(order):.2f}"
                # `on_stop_fill` leaves no quantity once the whole holding is sold
                outcome = f"STOP PARTLY FILLED: {sold}, {sleeve.quantity:.2f} left" if sleeve.quantity > 0 else f"STOPPED OUT: {sold}"
                self.log_warning(f"[{name}] {outcome}")
        sleeve = replace(sleeve, stop_order_id=None)
        self._save(name, sleeve)
        return sleeve

    def _apply_buyback(self, name: str, sleeve: Sleeve) -> Sleeve:
        """Record a final buy-back order once, with what it filled, and forget its id."""
        if sleeve.buyback_order_id is None:
            return sleeve
        found, order = self._fetch(sleeve.buyback_order_id)
        if not found or (order is not None and order.is_active()):
            return sleeve
        if order is not None and order.filled_quantity > 0:
            symbol = order.asset.symbol
            atr_value = self._atr(symbol)
            if atr_value is None:
                self.log_warning(f"no ATR for {symbol}: its buy-back is not recorded yet")
                return sleeve
            self._log_over_fill(order, order.quantity)
            sleeve = on_entry_fill(sleeve, symbol, order.filled_quantity, self._fill_price(order), atr_value, self._sleeve_params(name))
        sleeve = replace(sleeve, buyback_order_id=None)
        self._save(name, sleeve)
        return sleeve

    def _fill_price(self, order: Order) -> Decimal:
        """Average fill price; the order's own price when the broker reports none."""
        price = order.avg_fill_price or order.limit_price or order.stop_price
        assert price is not None  # every order of this strategy is a limit or a stop order
        return price

    def _log_over_fill(self, order: Order, expected: Decimal | None) -> None:
        """Warn when an order filled more than it should have."""
        if expected is not None and order.filled_quantity > expected:
            self.log_warning(f"over-fill: {order.side} {order.asset.symbol} filled {order.filled_quantity}, expected at most {expected}")

    def _protect(self, name: str, sleeve: Sleeve, today: date) -> None:
        """Give an INVESTED sleeve its DAY stop, or sell at once when the price is already under it."""
        symbol = sleeve.held
        if sleeve.mode is not Mode.INVESTED or symbol is None or sleeve.held != sleeve.want:
            return
        if sleeve.stop_order_id is not None:
            return
        assert sleeve.stop_price is not None  # an INVESTED sleeve has one
        last = self._last_price(symbol)  # None: the broker still checks a resting stop
        if last is not None and stop_crossed(sleeve, last):
            limit = self._marketable_limit(symbol, OrderSide.SELL)
            under = f" (price already under stop {sleeve.stop_price:.2f})"
            order = None if limit is None else self._send(symbol, sleeve.quantity, OrderSide.SELL, limit_price=limit, name=name, purpose="STOP EXIT", note=under)
            if order is None:
                return
            # saved as the stop order: its fill is a stop fill, recorded once even after a restart
            sleeve = replace(sleeve, stop_order_id=order.identifier, stop_placed_session=today)
            self._save(name, sleeve)
            self._wait_or_cancel(order)
            self._apply_stop(name, sleeve, today)
            return
        if sleeve.stop_refused_session == today:
            return  # no resting stop today; the crossed check above still runs
        stop_price = sleeve.stop_price.quantize(_CENT, ROUND_DOWN)
        try:
            order = self.submit_order(self.create_order(symbol, sleeve.quantity, OrderSide.SELL, stop_price=stop_price))
        except TradingFrameworkError as exc:
            if any(mark in str(exc).lower() for mark in _PDT_MARKS):
                self.log_warning(f"stop of {symbol} refused by the pattern day trader rule, no resting stop until the next session: {exc}")
                self._save(name, replace(sleeve, stop_refused_session=today))
            else:
                self.log_warning(f"submitting the stop of {symbol} failed, next try at the next tick: {exc}")
            return
        self._announce(name, "STOP ORDER", order, f" if price falls to {stop_price}")
        self._save(name, replace(sleeve, stop_order_id=order.identifier, stop_placed_session=today))

    def _release_stop(self, name: str, sleeve: Sleeve, today: date) -> Sleeve | None:
        """Cancel the sleeve's stop before a switch sale.

        None when the fund must not be sold now: the stop may still be live, or it sold something (the next tick
        works from what is left).
        """
        if sleeve.stop_order_id is None:
            return sleeve
        self._cancel_if_active(sleeve.stop_order_id)
        after = self._apply_stop(name, sleeve, today)
        if after.stop_order_id is not None or after.quantity != sleeve.quantity:
            return None
        return after

    def _cancel_if_active(self, order_id: str) -> None:
        """Cancel the order when it can still fill, and wait for the answer."""
        _, order = self._fetch(order_id)
        if order is not None and order.is_active():
            self._cancel_and_wait(order)

    def _buy_back(self, name: str, sleeve: Sleeve, today: date) -> None:
        """Keep one DAY limit buy under the stop sale price working, from the session after the sale."""
        if sleeve.buyback_order_id is not None:
            _, order = self._fetch(sleeve.buyback_order_id)
            if order is not None and order.is_active() and order.filled_quantity > 0:
                self._cancel(order)  # partly filled: end it, so that what it bought gets its stop
            return
        limit = buyback_limit(sleeve, self._sleeve_params(name))
        fund = self.parameters["sleeves"][name]["funds"].get(sleeve.tier)
        if limit is None or fund is None or sleeve.stop_session is None or sleeve.stop_session >= today:
            return
        if self._atr(fund) is None:
            self.log_warning(f"no ATR for {fund}: no buy-back")
            return
        limit = limit.quantize(_CENT, ROUND_DOWN)
        quantity = self._buy_quantity(fund, limit)
        if quantity is None:
            return
        order = self._send(fund, quantity, OrderSide.BUY, limit_price=limit, name=name, purpose="BUY-BACK")
        if order is not None:
            self._save(name, replace(sleeve, buyback_order_id=order.identifier, buyback_placed_session=today))

    # --- reconciliation ------------------------------------------------------------------

    def _reconcile(self, today: date, recorded: set[str], park_recorded: bool) -> tuple[set[str], set[str]] | None:
        """Make the orders and the sleeves agree with the account, which is the truth.

        Args:
            today: Session date.
            recorded: Sleeves whose shares changed on this tick; not compared with the account yet.
            park_recorded: Same for the park fund.

        Returns:
            The sleeves that must not trade this tick, and those that may only be protected (an unknown order on the
            park fund they do not hold); None when the account cannot be read.
        """
        try:
            self.broker.sync_open_orders()  # a submit can raise after the broker accepted the order
            unknown = self._clear_unknown_orders(today)
            positions = {p.asset.symbol: p for p in self.get_positions() if p.quantity > 0}
        except TradingFrameworkError as exc:
            self.log_warning(f"the account cannot be read, nothing is done this tick: {exc}")
            return None
        sleeves = self._load_all()
        park = self.parameters["park_symbol"]
        funds = {name: set(spec["funds"].values()) for name, spec in self.parameters["sleeves"].items()}
        park_unknown = park in unknown
        blocked = {name for name, symbols in funds.items() if unknown & (symbols - {park}) or (park_unknown and sleeves[name].held == park)}
        shares_held = {symbol: p.quantity for symbol, p in positions.items()}
        in_flight = recorded | set(self._switch_orders)
        blocked |= self._reconcile_splits(sleeves, shares_held, blocked | in_flight, today)
        busy = blocked | in_flight | {n for n, s in sleeves.items() if s.stop_order_id or s.buyback_order_id}
        park_busy = park_recorded or park_unknown or any(order.asset.symbol == park for order, _ in self._switch_orders.values())
        found = differences(sleeves, shares_held, funds, park, busy, park_busy)

        missing: set[tuple[str, str]] = set()
        new: set[tuple[str, str]] = set()
        for name, symbol, shares in found:
            if name is None:
                self._warn_once(symbol, f"{shares} {symbol} in the account belong to no sleeve")
                continue
            with self._isolated(name):
                if shares < 0:
                    missing.add((name, symbol))
                    blocked.add(name)
                    if (name, symbol) in self._missing:
                        self._shares_gone(name, symbol, -shares, today)
                    else:  # one read may be stale or empty: believed only the second time
                        self.log_warning(f"[{name}] {-shares} {symbol} absent from the account: waiting for a second read")
                    continue
                sleeve = self._load(name)
                if sleeve.held not in (None, symbol):
                    self._warn_once(symbol, f"[{name}] {shares} {symbol} in the account while the sleeve holds {sleeve.held}")
                    continue
                blocked.add(name)
                new.add((name, symbol))
                if (name, symbol) in self._found:
                    self._shares_found(name, sleeve, symbol, shares, positions[symbol])
                else:  # one read may be stale: believed only the second time
                    self.log_warning(f"[{name}] {shares} {symbol} unknown in the account: waiting for a second read")
        self._missing, self._found = missing, new
        return blocked, set(funds) - blocked if park_unknown else set()

    def _reconcile_splits(self, sleeves: dict[str, Sleeve], held: dict[str, Decimal], skip: set[str], today: date) -> set[str]:
        """Rescale the INVESTED sleeves whose fund split (live only), once two reads in a row show it.

        Returns:
            The sleeves that look split: nothing else is done with them on this tick, so no stop is
            compared with a price before both are on the same scale.
        """
        seen: set[str] = set()
        for name, sleeve in sleeves.items():
            if name in skip or sleeve.mode is not Mode.INVESTED or sleeve.held is None:
                continue
            stop = self.broker.get_tracked_order(sleeve.stop_order_id) if sleeve.stop_order_id else None
            if stop is not None and stop.filled_quantity > 0:
                continue  # the stop sold some: fewer shares, not a split
            shares = held.get(sleeve.held, Decimal(0))
            if shares == sleeve.quantity:
                continue
            last = self._last_price(sleeve.held)
            assert sleeve.entry_price is not None  # an INVESTED sleeve has one
            if not is_split(sleeve.quantity, shares, sleeve.seen_price or sleeve.entry_price, last):
                continue
            seen.add(name)
            if name not in self._splits:
                self.log_warning(f"[{name}] {sleeve.held} went from {sleeve.quantity} to {shares} shares, a split? waiting for a second read")
                continue
            with self._isolated(name):
                released = self._release_stop(name, sleeve, today)  # the stop at the old price goes first
                if released is None:
                    continue
                assert released.entry_price is not None and released.stop_price is not None  # INVESTED
                scale = released.quantity / shares
                seen_price = None if released.seen_price is None else released.seen_price * scale
                scaled = replace(released, quantity=shares, entry_price=released.entry_price * scale, stop_price=released.stop_price * scale, seen_price=seen_price)
                self.log_warning(f"[{name}] {released.held} split: {released.quantity} -> {shares} shares, stop {released.stop_price} -> {scaled.stop_price}")
                self._save(name, scaled)
        self._splits = seen
        return seen

    def _clear_unknown_orders(self, today: date) -> set[str]:
        """Adopt or cancel the active orders the strategy has no record of (failed submit, restart mid-switch).

        Returns:
            The symbols that still have such an order.
        """
        sleeves = self._load_all()
        known = {order.identifier for order, _ in self._switch_orders.values()}
        known |= {order_id for s in sleeves.values() for order_id in (s.stop_order_id, s.buyback_order_id) if order_id}
        remaining: set[str] = set()
        for order in self.broker.tracker.get_active_orders():
            if order.identifier in known or not order.is_active():
                continue
            symbol = order.asset.symbol
            owner = next(
                (n for n, s in sleeves.items() if s.mode is Mode.INVESTED and s.stop_order_id is None and (s.held, s.quantity) == (symbol, order.quantity)),
                None,
            )
            if owner is not None and order.side is OrderSide.SELL and order.order_type is OrderType.STOP:
                self.log_warning(f"[{owner}] adopting the stop of {symbol} found at the broker")
                sleeves[owner] = replace(sleeves[owner], stop_order_id=order.identifier, stop_placed_session=today, stop_refused_session=None)
                self._save(owner, sleeves[owner])
                continue
            self.log_warning(f"canceling an unrecorded {order.side} {symbol} order")
            self._cancel_and_wait(order)
            if order.is_active():
                self._refresh(order)  # the confirmation may be lost
            if order.is_active():
                remaining.add(symbol)
        return remaining

    def _shares_gone(self, name: str, symbol: str, shares: Decimal, today: date) -> None:
        """Take shares the account no longer has off the sleeve; a tier fund gone entirely counts as stopped."""
        sleeve = self._load(name)
        if sleeve.mode is Mode.INVESTED:
            price = self.get_last_price(symbol)
            if price is None:
                self.log_warning(f"no price for {symbol}: its missing shares are not recorded yet")
                return
            sleeve = on_stop_fill(sleeve, shares, price, today)
        else:
            sleeve = on_exit_fill(sleeve, shares)
        self.log_warning(f"[{name}] {shares} {symbol} are gone: now {sleeve.mode.name} {sleeve.quantity}")
        self._save(name, sleeve)

    def _shares_found(self, name: str, sleeve: Sleeve, symbol: str, shares: Decimal, position: Position) -> None:
        """Give the sleeve shares it did not know of; a sleeve that held nothing adopts them and is planned again."""
        if sleeve.held == symbol:
            sleeve = replace(sleeve, quantity=sleeve.quantity + shares)
        else:
            price = position.avg_fill_price or self.get_last_price(symbol)
            atr_value = None if symbol == self.parameters["park_symbol"] else self._atr(symbol)
            if price is None:
                self.log_warning(f"no price for {symbol}: not adopted yet")
                return
            sleeve = on_entry_fill(sleeve, symbol, shares, price, atr_value, self._sleeve_params(name))
            sleeve = replace(sleeve, planned_session=None)
        self.log_warning(f"[{name}] adopting {shares} {symbol} found in the account")
        self._save(name, sleeve)

    # --- prices and order helpers ---------------------------------------------------------

    def _last_price(self, symbol: str) -> Decimal | None:
        """The last trade price; None, with a warning, when the request raises (None from the broker is not logged)."""
        try:
            return self.get_last_price(symbol)
        except TradingFrameworkError as exc:
            self.log_warning(f"no price for {symbol}: {exc}")
            return None

    def _marketable_limit(self, symbol: str, side: OrderSide) -> Decimal | None:
        """A limit just through the quote (the last trade if the quote is one-sided), in cents; None without a price."""
        buy = side is OrderSide.BUY
        try:
            quote = self.get_quote(symbol)
            if quote is None or quote.bid is None or quote.ask is None:
                price = self.get_last_price(symbol)
            else:
                price = quote.ask if buy else quote.bid
        except TradingFrameworkError as exc:
            self.log_warning(f"no price for {symbol}: {exc}")
            return None
        if price is None:
            self.log_warning(f"no price for {symbol}")
            return None
        offset = self.parameters["limit_offset"]
        return (price * (1 + offset if buy else 1 - offset)).quantize(_CENT, ROUND_UP if buy else ROUND_DOWN)

    def _send(
        self,
        symbol: str,
        quantity: Decimal,
        side: OrderSide,
        *,
        limit_price: Decimal,
        name: str,
        purpose: str,
        note: str = "",
    ) -> Order | None:
        """Submit and announce a DAY order; None, with a warning, when it raises, so the other sleeve still trades."""
        try:
            order = self.submit_order(self.create_order(symbol, quantity, side, limit_price=limit_price))
        except TradingFrameworkError as exc:
            self.log_warning(f"submitting {side} {symbol} failed (check the account): {exc}")
            return None
        self._announce(name, purpose, order, f", limit {limit_price}{note}")
        return order

    def _wait_or_cancel(self, order: Order) -> None:
        """Wait for a final status, canceling an order that takes too long."""
        if self.wait_for_order_execution(order, ORDER_WAIT_SECONDS):
            return
        self.log_warning(f"{order.side} {order.asset.symbol} not final after {ORDER_WAIT_SECONDS}s: canceling it")
        self._cancel_and_wait(order)

    def _cancel_and_wait(self, order: Order) -> None:
        """Cancel the order and, when the request went through, wait for its final status."""
        if self._cancel(order):
            self.wait_for_order_execution(order, ORDER_WAIT_SECONDS)

    def _cancel(self, order: Order) -> bool:
        """Ask for a cancel; False, with a warning, when the request raises (then the broker is asked for the status)."""
        try:
            self.cancel_order(order)
        except TradingFrameworkError as exc:
            self.log_warning(f"could not cancel {order.side} {order.asset.symbol} (it may have filled): {exc}")
            self._refresh(order)
            return False
        return True

    # --- backtesting ---------------------------------------------------------------------

    def run_backtesting(self, **overrides: Any):
        """Backtest over the class `parameters` window (or `start`/`end`) on Alpaca minute bars."""
        sleeves = self.parameters["sleeves"].values()
        symbols = dict.fromkeys(symbol for sleeve in sleeves for symbol in (sleeve["signal"], *sleeve["funds"].values()))
        defaults: dict[str, Any] = dict(
            daily_assets=[Asset(symbol) for symbol in symbols],  # the signals' and funds' daily history, from before the start
            # minute bars one year at a time (the window is two years); daily bars come from the whole window
            data_source=partial(YearChunkedData, inner=_alpaca_with_yahoo_history),
            timestep="minute",
            agent_telemetry=False,  # no agent runs
            fees=self.fees,
        )
        return super().run_backtesting(**{**defaults, **overrides})


def _alpaca_with_yahoo_history(start: datetime, end: datetime) -> SplicedDailyData:
    """Alpaca bars over `[start, end]`, with Yahoo daily bars before Alpaca's first (2016-01-04) for the indicators' warm-up."""
    return SplicedDailyData(AlpacaBacktestData(start, end), YahooBacktestData(start, end))
