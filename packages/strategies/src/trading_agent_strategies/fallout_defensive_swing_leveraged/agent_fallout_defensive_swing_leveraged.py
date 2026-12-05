"""fallout_defensive_swing_leveraged: each index sleeve holds a 1x, 2x or 3x ETF by trend strength, or SHV. No LLM.

Once per session every sleeve gets the fund it wants from its index's daily bars; every minute it is moved there
with marketable limit orders: the sale on one tick, the buy on a later one.
"""

from __future__ import annotations

from datetime import date, datetime, time, timedelta
from decimal import ROUND_DOWN, ROUND_UP, Decimal
from functools import partial
from typing import Any

import pandas as pd

from trading_agent_framework.backtesting.data.alpaca import AlpacaBacktestData
from trading_agent_framework.backtesting.data.chunked import YearChunkedData
from trading_agent_framework.brokers.base import Broker
from trading_agent_framework.brokers.fees import TradingFeeFactory
from trading_agent_framework.config.env import TradingMode
from trading_agent_framework.core import Strategy
from trading_agent_framework.entities import Asset, Order, OrderSide
from trading_agent_framework.entities.position import Position
from trading_agent_framework.utils.clock import MARKET_TZ
from trading_agent_framework.utils.errors import TradingFrameworkError
from trading_agent_strategies.common.sessions import completed_bars
from trading_agent_strategies.fallout_defensive_swing_leveraged.rule import Sleeve, SleeveParams, on_entry_fill, on_exit_fill, plan_session
from trading_agent_strategies.fallout_defensive_swing_leveraged.signals import SignalParams, atr, read_tier
from trading_agent_strategies.fallout_defensive_swing_leveraged.store import StateStore

ORDER_WAIT_SECONDS = 60  # a marketable limit fills in seconds; after this it is canceled and re-priced at a later tick
DAILY_BARS = 300  # daily history read for the indicators
_SHARE_STEP = Decimal("0.000001")
_CENT = Decimal("0.01")


class FalloutDefensiveSwingLeveragedStrategy(Strategy):
    """Index sleeves, each in a leveraged ETF while its index trends up and in the park fund while it does not."""

    parameters = {
        "sleeves": {
            "spy": {"signal": "SPY", "funds": {1: "SPY", 2: "SSO", 3: "UPRO"}},
            "qqq": {"signal": "QQQ", "funds": {1: "QQQ", 2: "QLD", 3: "TQQQ"}},
        },
        "park_symbol": "SHV",
        "weight": Decimal("0.49"),  # of the portfolio value, per sleeve
        "ema_length": 100,
        "adx_length": 14,
        "adx_x2": 20,
        "adx_x3": 30,
        "macd": (12, 26, 9),
        "atr_length": 14,
        "stop_atr": Decimal("1.0"),
        "buyback_dip": Decimal("0.01"),
        "limit_offset": Decimal("0.002"),
        "budget": 10000,
        "benchmark_symbol": "SPY",
        "backtesting_start": datetime(2025, 1, 2, tzinfo=MARKET_TZ),
        "backtesting_end": datetime(2026, 12, 4, tzinfo=MARKET_TZ),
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
        self._daily_window: tuple[datetime, datetime] | None = None  # backtests: what to preload daily bars over
        self._frames: dict[str, pd.DataFrame] = {}  # this session's daily bars by symbol
        self._frames_session: date | None = None
        self._warned: set[str] = set()  # symbols already warned about this session
        # each sleeve's unsettled switch order, with the ATR its stop will be set from (buys of a tier fund)
        self._switch_orders: dict[str, tuple[Order, Decimal | None]] = {}

    def initialize(self) -> None:
        """Tick every minute from 09:31 market time and open the state file (a backtest starts from an empty one)."""
        self.sleeptime = "1M"
        self.iteration_start_time = time(9, 31)
        self.store = StateStore(self.state_file(), log=self._log, fresh=self.is_backtesting)
        self._preload_daily_bars()

    def on_trading_iteration(self) -> None:
        """One tick, sleeve by sleeve: record a finished order, plan the session once, move to the wanted fund."""
        today = self.clock.now().astimezone(MARKET_TZ).date()
        for name in self.parameters["sleeves"]:
            sleeve = self._settle(name, self.store.load().get(name, Sleeve()))
            if name in self._switch_orders:
                continue  # its order is still active: acting now could trade twice
            if sleeve.planned_session != today:
                planned = self._plan(name, sleeve, today)
                if planned is None:
                    continue
                sleeve = planned
            self._converge(name, sleeve)

    def on_new_order(self, order: Order) -> None:
        """Called when the broker accepts an order."""
        self.log_info(f"submitted {order.side} {order.asset.symbol} {order.quantity}")

    def on_partially_filled_order(
        self,
        position: Position | None,
        order: Order,
        price: Decimal,
        quantity: Decimal,
        multiplier: int,
    ) -> None:
        """Called on each partial fill; `quantity` is the size of this fill."""
        self.log_info(f"partially filled {order.side} {order.asset.symbol} {quantity} at {price}")

    def on_filled_order(
        self,
        position: Position | None,
        order: Order,
        price: Decimal,
        quantity: Decimal,
        multiplier: int,
    ) -> None:
        """Called when an order is completely filled."""
        self.log_info(f"filled {order.side} {order.asset.symbol} {quantity} at {price}")

    # --- signals -------------------------------------------------------------------------

    def _daily_frames(self, symbols: list[str]) -> dict[str, pd.DataFrame]:
        """Daily bars of completed sessions, read once per session; a symbol without any is left out and retried."""
        today = self.clock.now().astimezone(MARKET_TZ).date()
        if today != self._frames_session:
            self._frames, self._frames_session, self._warned = {}, today, set()
        for symbol in symbols:
            if symbol in self._frames:
                continue
            reason = ""
            try:
                bars = self.get_historical_prices(symbol, DAILY_BARS, "day")
            except TradingFrameworkError as exc:
                bars, reason = None, f": {exc}"
            frame = None if bars is None else completed_bars(bars.df, today)
            if frame is None or frame.empty:
                self._warn_once(symbol, f"no daily bars for {symbol}{reason}")
            else:
                self._frames[symbol] = frame
        return {symbol: self._frames[symbol] for symbol in symbols if symbol in self._frames}

    def _warn_once(self, symbol: str, message: str) -> None:
        """Warn about `symbol`'s data once per session: the tick that hit it runs again every minute."""
        if symbol not in self._warned:
            self._warned.add(symbol)
            self.log_warning(message)

    def _plan(self, name: str, sleeve: Sleeve, today: date) -> Sleeve | None:
        """Set and save what the sleeve wants today from its index's tier; None when the bars do not allow it."""
        signal = self.parameters["sleeves"][name]["signal"]
        frame = self._daily_frames([signal]).get(signal)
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
        )
        reading = read_tier(frame, params)
        if reading is None:
            self._warn_once(signal, f"not enough daily bars for {signal}: {len(frame)}")
            return None
        sleeve = plan_session(sleeve, reading.tier, today, self._sleeve_params(name))
        self._save(name, sleeve)
        self.log_info(
            f"[{name}] tier {reading.tier} (close {reading.close:.2f}, EMA{params.ema_length} {reading.ema:.2f}, ADX {reading.adx:.1f}, "
            f"MACD {'up' if reading.macd_up else 'down'}) {sleeve.mode.name} {sleeve.held or 'cash'} {sleeve.quantity} -> want {sleeve.want or 'cash'}"
        )
        return sleeve

    def _sleeve_params(self, name: str) -> SleeveParams:
        """The rule settings of one sleeve."""
        return SleeveParams(
            funds=self.parameters["sleeves"][name]["funds"],
            park=self.parameters["park_symbol"],
            stop_atr=self.parameters["stop_atr"],
            buyback_dip=self.parameters["buyback_dip"],
        )

    def _save(self, name: str, sleeve: Sleeve) -> None:
        """Save one sleeve, keeping the others."""
        self.store.save({**self.store.load(), name: sleeve})

    # --- orders --------------------------------------------------------------------------

    def _converge(self, name: str, sleeve: Sleeve) -> Sleeve:
        """Move the sleeve one step towards the fund it wants: sell the one it holds, or buy once it holds none.

        A STOPPED sleeve wants nothing (`want` None) and is left alone. An order that does not fill, in
        whole or in part, is finished by a later tick.
        """
        want = sleeve.want
        if want is None or sleeve.held == want:
            return sleeve
        if sleeve.held is not None:
            limit = self._marketable_limit(sleeve.held, OrderSide.SELL)
            # priced before the stop is canceled: with no price the fund stays protected
            if limit is None or not self._cancel_stop(sleeve):
                return sleeve
            # the buy waits for the next tick: an account read right after the fill may not show the proceeds yet
            return self._switch(name, sleeve, sleeve.held, sleeve.quantity, OrderSide.SELL, limit)
        atr_value = None
        if want != self.parameters["park_symbol"]:  # the stop distance is needed to record the buy
            frame = self._daily_frames([want]).get(want)
            atr_value = None if frame is None else atr(frame, self.parameters["atr_length"])
            if atr_value is None:
                self.log_warning(f"no ATR for {want}: not bought")
                return sleeve
        limit = self._marketable_limit(want, OrderSide.BUY)
        if limit is None:
            return sleeve
        budget = min(self.parameters["weight"] * self.portfolio_value, self.spendable_cash())
        quantity = (budget / limit).quantize(_SHARE_STEP, ROUND_DOWN)
        if quantity <= 0:
            self.log_warning(f"no cash to buy {want}")
            return sleeve
        return self._switch(name, sleeve, want, quantity, OrderSide.BUY, limit, atr_value)

    def _switch(
        self,
        name: str,
        sleeve: Sleeve,
        symbol: str,
        quantity: Decimal,
        side: OrderSide,
        limit: Decimal,
        atr_value: Decimal | None = None,
    ) -> Sleeve:
        """Send one leg of a switch, wait for it and record what filled."""
        order = self._send(symbol, quantity, side, limit_price=limit)
        if order is None:
            return sleeve
        self._switch_orders[name] = (order, atr_value)
        self._wait_or_cancel(order)
        return self._settle(name, sleeve)

    def _settle(self, name: str, sleeve: Sleeve) -> Sleeve:
        """Record the fill of the sleeve's switch order once the order is final; until then nothing changes."""
        pending = self._switch_orders.get(name)
        if pending is None or pending[0].is_active():
            return sleeve
        order, atr_value = self._switch_orders.pop(name)
        if order.filled_quantity <= 0:
            return sleeve
        if order.side is OrderSide.SELL:
            sleeve = on_exit_fill(sleeve, order.filled_quantity)
        else:
            price = order.avg_fill_price or order.limit_price
            assert price is not None  # every switch order is a limit order
            sleeve = on_entry_fill(sleeve, order.asset.symbol, order.filled_quantity, price, atr_value, self._sleeve_params(name))
        self._save(name, sleeve)
        return sleeve

    def _cancel_stop(self, sleeve: Sleeve) -> bool:
        """Cancel the sleeve's resting stop; True when none is left and it sold nothing, so the fund can be sold."""
        stop = next((o for o in self.broker.tracker.get_active_orders() if o.identifier == sleeve.stop_order_id), None)
        if stop is None:
            return True
        self._cancel(stop)
        self.wait_for_order_execution(stop, ORDER_WAIT_SECONDS)
        return stop.is_canceled() and stop.filled_quantity == 0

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
        limit_price: Decimal | None = None,
        stop_price: Decimal | None = None,
    ) -> Order | None:
        """Submit a DAY order; None, with a warning, when it raises, so the other sleeve still trades."""
        try:
            return self.submit_order(self.create_order(symbol, quantity, side, limit_price=limit_price, stop_price=stop_price))
        except TradingFrameworkError as exc:
            self.log_warning(f"submitting {side} {symbol} failed (check the account): {exc}")
            return None

    def _wait_or_cancel(self, order: Order) -> None:
        """Wait for a final status, canceling an order that takes too long."""
        if self.wait_for_order_execution(order, ORDER_WAIT_SECONDS):
            return
        self.log_warning(f"{order.side} {order.asset.symbol} not final after {ORDER_WAIT_SECONDS}s: canceling it")
        if self._cancel(order):
            self.wait_for_order_execution(order, ORDER_WAIT_SECONDS)

    def _cancel(self, order: Order) -> bool:
        """Ask for a cancel; False, with a warning, when the request raises."""
        try:
            self.cancel_order(order)
        except TradingFrameworkError as exc:
            self.log_warning(f"could not cancel {order.side} {order.asset.symbol} (it may have filled): {exc}")
            return False
        return True

    # --- backtesting ---------------------------------------------------------------------

    def _preload_daily_bars(self) -> None:
        """Backtests only: load the signals' and funds' daily bars from before the start.

        A minute backtest's data source begins at the backtest start, so a daily read there would have no history.
        """
        from trading_agent_framework.backtesting.broker import BacktestBroker

        if self._daily_window is None or not isinstance(self.broker, BacktestBroker):
            return
        sleeves = self.parameters["sleeves"].values()
        symbols = dict.fromkeys(symbol for sleeve in sleeves for symbol in (sleeve["signal"], *sleeve["funds"].values()))
        self.broker.preload_bars([Asset(symbol) for symbol in symbols], *self._daily_window, "day")

    def run_backtesting(self, **overrides: Any):
        """Backtest over the class `parameters` window (or `start`/`end`) on Alpaca minute bars."""
        from trading_agent_framework.backtesting.warmup import warmup_calendar_days

        start, end = self.resolved_window(overrides.get("start"), overrides.get("end"))
        self._daily_window = (start - timedelta(days=warmup_calendar_days(DAILY_BARS)), end)
        defaults: dict[str, Any] = dict(
            # minute bars one year at a time (the window is two years); daily bars come from the whole window
            data_source=partial(YearChunkedData, inner=AlpacaBacktestData),
            timestep="minute",
            agent_telemetry=False,  # no agent runs
            fees=self.fees,
        )
        return super().run_backtesting(**{**defaults, **overrides})
