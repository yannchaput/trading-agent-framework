"""OrbStrategy: the opening range breakout on stocks in play, long and short, in code only (no LLM).

At 09:35 it ranks the month's 1,000 stocks on the volume of their opening bar against its usual volume, and sends a stop
entry for the first 20. `Desk` protects each fill with a stop; one minute before the close everything is closed.
"""

from __future__ import annotations

import math
from collections.abc import Mapping
from datetime import date, datetime, time, timedelta
from decimal import Decimal
from typing import Any, cast

import pandas as pd

from trading_agent_framework.backtesting.runner import BacktestResult
from trading_agent_framework.backtesting.time_window import PredefinedWindow, backtest_window
from trading_agent_framework.brokers.alpaca.client import build_stock_data_client
from trading_agent_framework.brokers.alpaca.market_data import AlpacaStockDataClient
from trading_agent_framework.brokers.base import Broker
from trading_agent_framework.config.env import AlpacaCredentials, TradingMode
from trading_agent_framework.entities.asset import Asset
from trading_agent_framework.entities.order import Order
from trading_agent_framework.entities.position import Position
from trading_agent_framework.utils.clock import MARKET_TZ
from trading_agent_framework.utils.errors import FatalStrategyError
from trading_agent_strategies.common.all_stocks.build import AllStocks
from trading_agent_strategies.common.order_logging import OrderLoggingStrategy
from trading_agent_strategies.common.universe_history import market_day
from trading_agent_strategies.orb.data import FEED, OrbData, orb_data, split_ratios, split_today
from trading_agent_strategies.orb.desk import Desk
from trading_agent_strategies.orb.parameters import OrbParameters
from trading_agent_strategies.orb.signals import Candidate, Pick, relative_volume, select, wilder_atr
from trading_agent_strategies.orb.universe import backtest_lists, orb_stocks

ATR_BARS = 100  # daily bars read per stock: Wilder's average forgets its first value slowly
# `split_ratios` only counts a split that moved the opening price by half of it or more, so below this move a missed one is at most 4%.
SPLIT_MOVE = 0.02


class OrbStrategy(OrderLoggingStrategy):
    """The article's rules on top of `Desk`; a backtest only, for now.

    A backtest iterates once a day, at 09:35; its clock then moves by one minute until the exit, so that a filled entry
    gets its stop before the next bar.
    """

    allow_short = True
    sleeptime = "1M"  # paper and live
    iteration_start_time = time(9, 35)
    minutes_before_closing = 1  # `before_market_closes`, and so the exit; early closes included

    parameters = {
        "backtesting_start": backtest_window(PredefinedWindow.BI_YEAR_LATEST)[0],
        "backtesting_end": backtest_window(PredefinedWindow.BI_YEAR_LATEST)[1],
        "benchmark_symbol": "SPY",
        "budget": 10000,
    }

    def __init__(self, broker: Broker, *, mode: TradingMode = TradingMode.PAPER, settings: OrbParameters | None = None, **kwargs: Any) -> None:
        """Create the strategy.

        Args:
            broker: Broker the strategy trades through; it must allow shorts.
            mode: Trading mode.
            settings: Strategy values; the article's when omitted.
            **kwargs: Passed on to `Strategy`.
        """
        super().__init__(broker, mode=mode, **kwargs)
        self.settings = settings or OrbParameters()
        self.desk = Desk(self, self.settings, trade_log=lambda: self.run_file("trades.jsonl"))
        # Set by `run_backtesting`.
        self._stocks: AllStocks | None = None
        self._data: OrbData | None = None
        self._lists: dict[str, tuple[str, ...]] = {}

    # --- lifecycle -------------------------------------------------------------------

    def initialize(self) -> None:
        """Refuse a broker that cannot short."""
        if (problem := self.broker.shorting_problem()) is not None:
            raise FatalStrategyError(problem)
        if self._data is None:
            raise FatalStrategyError("ORB only runs in a backtest for now")
        self.sleeptime = "1D"

    def before_starting_trading(self) -> None:
        """Paper and live, at the open: close what a halt or an outage left from an earlier day."""
        if not self.is_backtesting:
            self.desk.close_leftovers()

    def on_trading_iteration(self) -> None:
        """09:35: pick the day's stocks and send their entries. In a backtest any failure ends the run."""
        if not self.is_backtesting:
            self.desk.enter(self._picks())
            return
        # Only this hook can end a run, so what survived a close is found the next morning.
        if held := self._held():
            raise FatalStrategyError(f"positions held overnight, although ORB closes everything: {held}")
        self.clock.max_wait_slice = 60.0  # on this run's clock only, and before the first entry is sent
        try:
            self.desk.enter(self._picks())
        except FatalStrategyError:
            raise
        except Exception as exc:  # the executor would log it and go on: a failed day would look like a quiet one
            raise FatalStrategyError(f"{type(exc).__name__}: {exc}") from exc

    def before_market_closes(self) -> None:
        """One minute before the close: cancel every order and close every position."""
        session = self.clock.next_session()  # the current one until its close
        if session is not None:
            self.desk.flatten(session.close)
        if self.is_backtesting:
            self.clock.max_wait_slice = math.inf  # each step keeps an equity sample in memory: none for nights and weekends

    def on_strategy_end(self) -> None:
        """Backtest: report a position that survived the last close, which no next morning can find."""
        if self.is_backtesting and (held := self._held()):
            self.log_error(f"positions held after the close of the last session: {held}")

    def on_filled_order(self, position: Position | None, order: Order, price: Decimal, quantity: Decimal, multiplier: int) -> None:
        """Log the fill, then let the desk protect or book the trade."""
        super().on_filled_order(position, order, price, quantity, multiplier)
        self.desk.on_filled(order, price, quantity)

    def on_canceled_order(self, order: Order) -> None:
        """Let the desk book an order that was cancelled or expired."""
        super().on_canceled_order(order)
        self.desk.on_canceled(order)

    def _held(self) -> str:
        """The symbols held, empty without any."""
        return ", ".join(sorted(position.asset.symbol for position in self.get_positions()))

    # --- the selection at 09:35 --------------------------------------------------------

    def _picks(self) -> list[Pick]:
        """The day's trades, none when too many opening bars are missing."""
        assert self._data is not None
        now = self.clock.now()
        today = market_day(now)
        assets = [Asset(ticker) for ticker in self._lists[f"{today:%Y-%m}"]]
        opening = self._data.opening.day_bars(today, assets, now)
        missing = len(assets) - len(opening)
        if missing > self.settings.max_missing_sip * len(assets):
            self.log_error(f"no opening bar for {missing} of {len(assets)} stocks, no trade today")
            return []
        picks = select(self._candidates(opening, now), self.get_portfolio_value(), self.settings)
        # One request for the day's minute bars; the broker still sees each bar only once it has closed.
        self._data.prices.load([Asset(pick.symbol) for pick in picks], now, now, "minute")
        for pick in picks:
            self.log_info(f"pick {pick.symbol}: {pick.side} {pick.quantity} at {pick.entry}, stop {pick.stop}, relative volume {pick.relative_volume:.2f}, ATR {pick.atr:.2f}")
        return picks

    def _candidates(self, opening: Mapping[Asset, pd.DataFrame], now: datetime) -> dict[str, Candidate]:
        """The figures of every stock with an opening bar today and enough history."""
        assert self._data is not None and self._stocks is not None
        today = market_day(now)
        # Twice the days plus ten covers weekends and holidays.
        sessions = self._data.opening.sessions(now - timedelta(days=2 * self.settings.volume_days + 10), now - timedelta(days=1))
        days = [market_day(session.open) for session in sessions[-self.settings.volume_days :]]
        past = {day: self._data.opening.day_bars(day, list(opening), now) for day in days}
        daily = self.get_historical_prices_for_assets(list(opening), ATR_BARS, "day")
        candidates: dict[str, Candidate] = {}
        for asset, bars in daily.items():
            first = cast(dict[str, float], opening[asset].iloc[0].to_dict())
            moved = abs(first["open"] / bars.df["traded_close"].iloc[-1] - 1) > SPLIT_MOVE
            split = split_today(self._stocks, asset.symbol, today) if moved else 1.0
            volumes = {day: frames[asset]["volume"].iloc[0] for day, frames in past.items() if asset in frames}
            candidate = _candidate(first, bars.df, volumes, split, self.settings)
            if candidate is not None:
                candidates[asset.symbol] = candidate
        return candidates

    # --- backtesting ---------------------------------------------------------------------

    def run_backtesting(self, **overrides: Any) -> BacktestResult:
        """Backtest on SIP minute bars, over the stocks that were the most traded each month, dead companies included."""
        start, end = self.resolved_window(overrides.get("start"), overrides.get("end"))
        first, last = market_day(start), market_day(end)
        client = cast(AlpacaStockDataClient, build_stock_data_client(AlpacaCredentials.for_data()))
        self._stocks = orb_stocks(first, last)
        self._data = orb_data(start, end, stocks=self._stocks, client=client, cache_dir=self.project_root / "cache")
        # From the month before the first, which is ranked on its last session, to the end of the last.
        calendar = self._data.prices.sessions(start - timedelta(days=first.day + 27), end + timedelta(days=31))
        self._lists = backtest_lists(self._stocks, [market_day(session.open) for session in calendar], first, last, self.settings)
        # Recorded in settings.json (the runner writes `dict(strategy.parameters)`).
        self.parameters["universe"] = {"mode": "orb_top_1000_monthly", "history_built": self._stocks.history.built.isoformat()}
        self.parameters["feed"] = FEED
        return super().run_backtesting(**{"data_source": self._data.prices, "timestep": "minute", "agent_telemetry": False, **overrides})


def _candidate(first: Mapping[str, float], daily: pd.DataFrame, volumes: Mapping[date, float], split: float, params: OrbParameters) -> Candidate | None:
    """One stock's figures, all in today's shares and in the dollars really traded.

    Args:
        first: Today's opening bar.
        daily: The company's daily bars through yesterday, oldest first.
        volumes: Volume of the previous opening bars, by day.
        split: Shares today for one share yesterday.
        params: Strategy values.

    Returns:
        The figures, or None without enough past opening bars or daily bars.
    """
    so_far = split_ratios(daily).cumprod()
    shares_now = so_far.iloc[-1] / so_far * split  # today's shares for one share of each session
    # A day without a daily bar is one of the company that had the ticker before.
    past = [volumes[day] * factor for stamp, factor in shares_now.items() if (day := cast(pd.Timestamp, stamp).astimezone(MARKET_TZ).date()) in volumes]
    volume = relative_volume(first["volume"], past, params.min_opening_bars)
    if volume is None:
        return None
    dollars = daily["traded_close"] / daily["close"] / shares_now  # today's dollars for one adjusted dollar of each session
    atr = wilder_atr(cast(pd.DataFrame, daily[["high", "low", "close"]]).mul(dollars, axis=0), params.atr_period)
    if atr is None:
        return None
    return Candidate(first["open"], first["high"], first["low"], first["close"], volume, atr)
