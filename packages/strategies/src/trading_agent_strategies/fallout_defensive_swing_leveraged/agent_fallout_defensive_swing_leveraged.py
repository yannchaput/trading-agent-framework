"""fallout_defensive_swing_leveraged: SPY and QQQ sleeves levered 0.5x to 2x by their index's volatility. No LLM.

Once per session, at 10:00, each sleeve's leverage is `target_vol / 20-session realised volatility`, held in its 1x and 2x
funds, and the shared `Rebalancer` moves the book there with market orders, parking what is left in SHV.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import date, datetime
from decimal import Decimal
from typing import Any

import pandas as pd

from trading_agent_framework.backtesting.data.alpaca import AlpacaBacktestData
from trading_agent_framework.backtesting.data.spliced import SplicedDailyData
from trading_agent_framework.backtesting.data.yahoo import YahooBacktestData
from trading_agent_framework.backtesting.time_window import PredefinedWindow, backtest_window
from trading_agent_framework.brokers.base import Broker
from trading_agent_framework.brokers.fees import TradingFeeFactory
from trading_agent_framework.config.env import BrokerKind, TradingMode
from trading_agent_framework.core import Strategy
from trading_agent_framework.entities import Asset
from trading_agent_framework.entities.order import Order
from trading_agent_framework.entities.position import Position
from trading_agent_framework.utils.clock import MARKET_TZ
from trading_agent_framework.utils.errors import ConfigurationError, TradingFrameworkError
from trading_agent_framework.utils.helpers import BUY_BUFFER
from trading_agent_strategies.common.portfolio import target_portfolio
from trading_agent_strategies.common.rebalancer import Rebalancer
from trading_agent_strategies.common.sessions import completed_bars, parse_rebalance_time
from trading_agent_strategies.fallout_defensive_swing_leveraged.signals import Reading, VolParams, read_leverage, sleeve_weights

DAILY_BARS = 60  # daily history read for the volatility


@dataclass(frozen=True)
class _RebalanceSettings:
    """The three settings `Rebalancer` reads."""

    parking_symbol: str
    rebalance_band: float
    min_trade_pct: float


class FalloutDefensiveSwingLeveragedStrategy(Strategy):
    """Index sleeves, each levered by the inverse of its index's volatility."""

    parameters = {
        # each sleeve: the index whose daily closes set its leverage, and the fund held at 1x and at 2x
        "sleeves": {
            "spy": {"signal": "SPY", "funds": {1: "SPY", 2: "SSO"}},
            "qqq": {"signal": "QQQ", "funds": {1: "QQQ", 2: "QLD"}},
        },
        "weight": Decimal("0.49"),  # of the portfolio value, per sleeve, at 1x; the sleeves' 2% left over is the cash buffer
        "target_vol": 0.28,  # yearly fraction: leverage = target_vol / the index's realised volatility
        "vol_length": 20,  # sessions of daily returns in the realised volatility
        "leverage_min": 0.5,  # the floor: under 1x the rest of the sleeve sits in `parking_symbol`
        "leverage_max": 2.0,  # the 2x fund alone
        "leverage_band": 0.15,  # a sleeve is traded only when its leverage is further than this from its target
        "min_trade_pct": 0.005,  # smallest order, of the portfolio value
        "parking_symbol": "SHV",
        "rebalance_time": "10:00",  # market time of the one tick of a session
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

    def initialize(self) -> None:
        """One tick a session at `rebalance_time`.

        Raises:
            ConfigurationError: `BROKER` is not alpaca, in any mode (in a backtest it only sets the fees).
        """
        if self.fees.broker is not BrokerKind.ALPACA:  # the fee model carries `BROKER`
            raise ConfigurationError(f"This broker {self.fees.broker} does not support one of the requested feature (fractional trade, stop order). Exiting now")
        self.sleeptime = "1D"
        self.iteration_start_time = parse_rebalance_time(self.parameters["rebalance_time"])
        # no per-fund drift band: `leverage_band` decides per sleeve, and a traded sleeve goes exactly to its target
        self._rebalancer = Rebalancer(self, _RebalanceSettings(self.parameters["parking_symbol"], 0.0, self.parameters["min_trade_pct"]))

    def on_trading_iteration(self) -> None:
        """Read both sleeves' leverage from yesterday's closes and trade the sleeves that are out of the band.

        Without a reading of every index nothing is traded: the rebalancer sells a fund missing from its target.
        """
        params = VolParams(self.parameters["target_vol"], self.parameters["vol_length"], self.parameters["leverage_min"], self.parameters["leverage_max"])
        today = self.clock.now().astimezone(MARKET_TZ).date()
        weight = float(self.parameters["weight"])
        readings: dict[str, Reading] = {}
        for name, sleeve in self.parameters["sleeves"].items():
            reading = self._reading(sleeve["signal"], today, params)
            if reading is None:
                return
            readings[name] = reading
        held = self._rebalancer.current_weights()  # only once a trade is possible: it reads the account
        weights: dict[str, float] = {}
        for name, sleeve in self.parameters["sleeves"].items():
            reading = readings[name]
            funds = sleeve_weights(reading.leverage, weight, sleeve["funds"])
            current = sum(multiple * held.get(symbol, 0.0) for multiple, symbol in sleeve["funds"].items()) / weight
            trade = abs(reading.leverage - current) > self.parameters["leverage_band"]
            listed = ", ".join(f"{symbol} {share:.1%}" for symbol, share in funds.items()) if trade else "within the band, no trade"
            self.log_info(f"[{name}: {'+'.join(sleeve['funds'].values())}] vol {reading.vol:.1%} -> L {reading.leverage:.2f}, held {current:.2f}: {listed}")
            if trade:
                weights.update(funds)
        # kept: the funds of the sleeves inside the band, and whatever else the account holds that is not this strategy's
        funds_of_all = {symbol for sleeve in self.parameters["sleeves"].values() for symbol in sleeve["funds"].values()}
        held_symbols = {position.asset.symbol for position in self.get_positions()}
        keep = (funds_of_all | held_symbols) - weights.keys() - {self.parameters["parking_symbol"]}
        self._rebalancer.rebalance(target_portfolio(weights, cash_buffer=float(BUY_BUFFER)), keep=keep)

    def on_partially_filled_order(self, position: Position | None, order: Order, price: Decimal, quantity: Decimal, multiplier: int) -> None:
        """Called on each partial fill; `quantity` is the size of this fill."""
        self._log_fill("partially filled", order, price, quantity)

    def on_filled_order(self, position: Position | None, order: Order, price: Decimal, quantity: Decimal, multiplier: int) -> None:
        """Called when an order is completely filled."""
        self._log_fill("filled", order, price, quantity)

    def _log_fill(self, word: str, order: Order, price: Decimal, quantity: Decimal) -> None:
        """Log a fill with the sleeve of its fund; the only other symbol traded is the parking one."""
        sleeve = next((name for name, sleeve in self.parameters["sleeves"].items() if order.asset.symbol in sleeve["funds"].values()), "parking")
        self.log_info(f"[{sleeve}] {word}: {order.side} {quantity:.2f} {order.asset.symbol} at {price:.2f}")

    def _reading(self, symbol: str, today: date, params: VolParams) -> Reading | None:
        """The leverage from `symbol`'s completed daily bars; None, with a warning, when they do not allow it."""
        reason = ""
        try:
            bars = self.get_historical_prices(symbol, DAILY_BARS, "day")
        except TradingFrameworkError as exc:
            bars, reason = None, f": {exc}"
        frame: pd.DataFrame | None = None if bars is None else completed_bars(bars.df, today)
        reading = None if frame is None or frame.empty else read_leverage(pd.Series(frame["close"]), params)
        if reading is None:
            self.log_warning(f"Not enough daily bars for {symbol}{reason}: no rebalance this session")
        return reading

    def run_backtesting(self, **overrides: Any):
        """Backtest over the class `parameters` window (or `start`/`end`) on Alpaca daily bars."""
        sleeves = self.parameters["sleeves"].values()
        symbols = dict.fromkeys(symbol for sleeve in sleeves for symbol in (sleeve["signal"], *sleeve["funds"].values()))
        defaults: dict[str, Any] = dict(
            daily_assets=[Asset(symbol) for symbol in (*symbols, self.parameters["parking_symbol"])],  # history from before the start
            data_source=_alpaca_with_yahoo_history,
            timestep="day",
            agent_telemetry=False,  # no agent runs
            fees=self.fees,
        )
        return super().run_backtesting(**{**defaults, **overrides})


def _alpaca_with_yahoo_history(start: datetime, end: datetime) -> SplicedDailyData:
    """Alpaca bars over `[start, end]`, with Yahoo daily bars before Alpaca's first (2016-01-04) for the volatility's warm-up."""
    return SplicedDailyData(AlpacaBacktestData(start, end), YahooBacktestData(start, end))
