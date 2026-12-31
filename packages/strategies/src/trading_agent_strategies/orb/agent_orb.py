"""OrbStrategy: the opening range breakout on stocks in play, long and short, in code only (no LLM).

At 09:35 it ranks the month's 1,000 stocks on the volume of their opening bar against its usual volume, and sends a stop
entry for the first 20. `Desk` protects each fill with a stop; one minute before the close everything is closed (paper and
live: `exit_minutes_before_close`).

Paper and live may be stopped, killed or put to sleep at any time. Every hook therefore first asks whether the market is
open (`_open_session`), and what must not be forgotten is in the state file.
"""

from __future__ import annotations

import math
from collections.abc import Callable, Mapping
from datetime import date, datetime, time, timedelta
from decimal import Decimal
from typing import IO, Any, cast

import pandas as pd

from trading_agent_framework.backtesting.runner import BacktestResult
from trading_agent_framework.backtesting.time_window import PredefinedWindow, backtest_window
from trading_agent_framework.brokers.alpaca.client import build_stock_data_client
from trading_agent_framework.brokers.alpaca.market_data import AlpacaStockDataClient
from trading_agent_framework.brokers.base import Broker
from trading_agent_framework.config.env import AlpacaCredentials, TradingMode, alpaca_data_feed
from trading_agent_framework.entities.asset import Asset
from trading_agent_framework.entities.order import Order
from trading_agent_framework.entities.position import Position
from trading_agent_framework.utils.clock import MARKET_TZ, MarketSession
from trading_agent_framework.utils.errors import BrokerError, FatalStrategyError
from trading_agent_strategies.common.all_stocks.build import LIVE_FILE, AllStocks
from trading_agent_strategies.common.batch_us_stock_universe import default_output_dir
from trading_agent_strategies.common.order_logging import OrderLoggingStrategy
from trading_agent_strategies.common.universe_history import market_day
from trading_agent_strategies.orb.data import ATR_BARS, FEED, OrbData, orb_data, split_ratios, split_today
from trading_agent_strategies.orb.desk import Desk
from trading_agent_strategies.orb.live_data import LiveData, Morning, split_this_morning, still_changing
from trading_agent_strategies.orb.parameters import OrbParameters
from trading_agent_strategies.orb.signals import Candidate, Pick, relative_volume, select, wilder_atr
from trading_agent_strategies.orb.state import OrbState, StateFile, lock_state
from trading_agent_strategies.orb.universe import backtest_lists, orb_stocks

# `split_ratios` only counts a split that moved the opening price by half of it or more, so below this move a missed one is at most 4%.
SPLIT_MOVE = 0.02
# Paper and live: Alpaca may show an opening bar a few seconds late, or before its last trades are in it.
READ_AGAIN_EVERY = 5.0  # seconds
READ_AGAIN_FOR = timedelta(seconds=30)
PREPARE_AGAIN_AFTER = timedelta(minutes=1)
PREPARE_TRIES = 5  # before the open; then again at 09:35


class OrbStrategy(OrderLoggingStrategy):
    """The article's rules on top of `Desk`.

    A backtest iterates once a day, at 09:35; its clock then moves by one minute until the exit, so that a filled entry
    gets its stop before the next bar. Paper and live iterate every minute, to check the orders.
    """

    allow_short = True
    sleeptime = "1M"  # paper and live
    iteration_start_time = time(9, 35)
    minutes_before_closing = 1  # `before_market_closes`, and so the exit; early closes included. Paper and live: see `initialize`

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
        self.desk = Desk(self, self.settings, lambda: self.run_file("trades.jsonl"), save=self._save_state, market_is_open=self._market_is_open)
        # Set by `initialize` in paper and live.
        self._state = OrbState()
        self._state_file: StateFile | None = None
        self._lock: IO[str] | None = None  # held until the process dies
        self._live: LiveData | None = None
        self._morning: Morning | None = None
        # Set by `run_backtesting`.
        self._stocks: AllStocks | None = None
        self._data: OrbData | None = None
        self._lists: dict[str, tuple[str, ...]] = {}

    # --- lifecycle -------------------------------------------------------------------

    def initialize(self) -> None:
        """Refuse a broker that cannot short; in paper and live, take over what an earlier process left."""
        if self.is_backtesting:
            self._refuse_without_shorts()
            self.sleeptime = "1D"
            return
        self._lock = lock_state(self.state_file())
        try:
            # First, so that whatever stops the start can name the trades still open.
            self._state_file = StateFile(self.state_file(), self._log)
            self._state = self._state_file.load()
            self.desk.restore(self._state)
            self._start_paper_or_live()
        except BaseException:  # Ctrl-C included: `on_strategy_end` does not run after it
            self.desk.report_unfinished("ORB did not start", "nobody watches it until the next start")
            self._lock.close()
            raise

    def _refuse_without_shorts(self) -> None:
        """End the run when the broker cannot short."""
        if (problem := self.broker.shorting_problem()) is not None:
            raise FatalStrategyError(problem)

    def _start_paper_or_live(self) -> None:
        """The checks and the data client of paper and live, once the state is loaded."""
        self._refuse_without_shorts()
        self.minutes_before_closing = self.settings.exit_minutes_before_close
        feed = alpaca_data_feed()
        client = cast(AlpacaStockDataClient, build_stock_data_client(AlpacaCredentials.for_data()))
        self._live = LiveData(client, feed=feed, cache_dir=self.project_root / "cache", list_file=default_output_dir() / LIVE_FILE, params=self.settings)
        if feed == "iex":
            self.log_warning("opening volumes come from IEX, a small part of the market: the picks differ from a backtest's, which reads SIP. This run tests the orders, not the returns")
        self.log_warning("without Janus, ORB needs an account of its own: it sizes its trades on the whole account")
        for trade in self.desk.trades.values():
            self.log_info(f"{trade.symbol}: following the trade of {trade.day} again, {trade.held} shares {trade.side}")
        try:
            strangers = [position.asset.symbol for position in self.get_positions() if position.asset.symbol not in self.desk.trades]
        except BrokerError as exc:
            self.log_warning(f"the positions cannot be read, so those that no saved trade explains are not named: {exc}")
            return
        if strangers:
            self.log_warning(f"positions that no saved trade explains, never touched: {', '.join(sorted(strangers))}")

    def before_market_opens(self) -> None:
        """Paper and live: read what the selection needs. The first iteration does it when this failed, or was not called."""
        if self.is_backtesting:
            return
        session = self.clock.next_session()
        for _ in range(PREPARE_TRIES - 1):
            try:
                self._prepare()
                return
            except Exception as exc:  # whatever it is, as the executor does
                self.log_warning(f"the preparation failed, to be tried again: {type(exc).__name__}: {exc}")
            if session is None or self.clock.now() + PREPARE_AGAIN_AFTER >= session.open:
                return
            self.sleep(PREPARE_AGAIN_AFTER.total_seconds())
            if self.executor.stopped:
                return
        self._prepare()

    def before_starting_trading(self) -> None:
        """Paper and live, at the open: close what a halt or an outage left from an earlier day."""
        if not self.is_backtesting:
            self.desk.close_leftovers()

    def on_trading_iteration(self) -> None:
        """09:35: pick the day's stocks and send their entries. In a backtest any failure ends the run."""
        if not self.is_backtesting:
            self._check_and_enter()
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
        """The exit: cancel every order and close every position."""
        if not self.is_backtesting:
            session = self._open_session()
            if session is not None and self.clock.now() >= self._exit_time(session):
                self.desk.flatten(session.close)
            else:  # the machine slept over the exit: the next open closes what is left
                self.desk.report_unfinished()
            return
        session = self.clock.next_session()  # the current one until its close
        if session is not None:
            self.desk.flatten(session.close)
        self.clock.max_wait_slice = math.inf  # each step keeps an equity sample in memory: none for nights and weekends

    def on_strategy_end(self) -> None:
        """Paper and live: a run that stops during the day closes everything first. Backtest: report a position that survived the last close."""
        if self.is_backtesting:
            if held := self._held():
                self.log_error(f"positions held after the close of the last session: {held}")
        elif not self.desk.given_up:
            session = self._open_session()
            if session is not None:
                self.desk.flatten(session.close, interrupted=not self.executor.stopped)
            else:
                self.desk.report_unfinished()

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

    # --- paper and live ----------------------------------------------------------------

    def _open_session(self) -> MarketSession | None:
        """The session under way, None while the market is closed."""
        session = self.clock.next_session()
        return session if session is not None and session.open <= self.clock.now() else None

    def _market_is_open(self) -> bool:
        """Whether an order sent now can fill now. A backtest only sends orders during a session."""
        return self.is_backtesting or self._open_session() is not None

    def _exit_time(self, session: MarketSession) -> datetime:
        """When the session's exit begins."""
        return session.close - timedelta(minutes=self.minutes_before_closing)

    def _save_state(self) -> bool:
        """Write the state file; False when it could not be written."""
        if self._state_file is None:
            return True
        self.desk.write_to(self._state)
        return self._state_file.save(self._state)

    def _check_and_enter(self) -> None:
        """Every minute: check the trades, and send the day's entries once, before the deadline."""
        session = self._open_session()
        if session is None:
            return
        self.desk.reconcile(self._exit_time(session))
        today = market_day(self.clock.now())
        if self._state.day == today:
            return
        deadline = datetime.combine(today, self.settings.entry_deadline, MARKET_TZ)
        picks = self._picks() if self.clock.now() < deadline else []  # a failure is tried again the next minute
        if self.executor.stopped:
            return
        if self.clock.now() >= deadline:
            self.log_warning(f"it is past {deadline:%H:%M}: no entry today")
            picks = []
        self._state.day = today
        self._save_state()
        self.desk.enter(picks, until=deadline)

    def _prepare(self) -> Morning:
        """The data of before the open, read once a day."""
        assert self._live is not None
        now = self.clock.now()
        if self._morning is None or self._morning.day != market_day(now):
            month = f"{now:%Y-%m}"
            self._morning = self._live.prepare(now, self._state.month_list if self._state.month == month else [])
            self._state.month, self._state.month_list = month, self._morning.tickers
            self._save_state()
            self.log_info(f"ready: {len(self._morning.tickers)} stocks, {len(self._morning.daily)} with daily bars")
        return self._morning

    def _live_picks(self) -> list[Pick]:
        """The day's trades in paper and live."""
        assert self._live is not None
        morning = self._prepare()
        limit = self.settings.max_missing_iex if alpaca_data_feed() == "iex" else self.settings.max_missing_sip
        begun = self.clock.now()
        opening, changing = self._live.opening_bars(morning), 0
        while self.clock.now() < begun + READ_AGAIN_FOR and not self.executor.stopped:
            self.sleep(READ_AGAIN_EVERY)
            before, opening = opening, self._live.opening_bars(morning)
            changing = still_changing(before, opening)
            if not changing and self._enough(len(opening), len(morning.tickers), limit):
                break  # nothing more comes: the others did not trade
        self.log_info(f"opening bars read for {(self.clock.now() - begun).total_seconds():.0f} s: {len(opening)} of {len(morning.tickers)} stocks, {changing} stocks still changed at the last reading")
        if not self._enough(len(opening), len(morning.tickers), limit):
            self.log_error(f"no opening bar for {len(morning.tickers) - len(opening)} of {len(morning.tickers)} stocks, no trade today")
            return []
        daily = {Asset(ticker): bars for ticker, bars in morning.daily.items() if Asset(ticker) in opening}
        return self._select(_candidates(opening, morning.past, daily, lambda asset: split_this_morning(daily[asset], opening[asset]["open"].iloc[0]), self.settings))

    # --- the selection at 09:35 --------------------------------------------------------

    def _picks(self) -> list[Pick]:
        """The day's trades, none when too many opening bars are missing."""
        return self._backtest_picks() if self.is_backtesting else self._live_picks()

    @staticmethod
    def _enough(shown: int, listed: int, limit: float) -> bool:
        """Whether no more than this share of the list is without an opening bar."""
        return listed - shown <= limit * listed

    def _select(self, candidates: Mapping[str, Candidate]) -> list[Pick]:
        """The trades of these candidates, logged."""
        picks = select(candidates, self.get_portfolio_value(), self.settings)
        for pick in picks:
            self.log_info(f"pick {pick.symbol}: {pick.side} {pick.quantity} at {pick.entry}, stop {pick.stop}, relative volume {pick.relative_volume:.2f}, ATR {pick.atr:.2f}")
        return picks

    def _backtest_picks(self) -> list[Pick]:
        """The day's trades in a backtest."""
        assert self._data is not None and self._stocks is not None
        now = self.clock.now()
        today = market_day(now)
        assets = [Asset(ticker) for ticker in self._lists[f"{today:%Y-%m}"]]
        opening = self._data.opening.day_bars(today, assets, now)
        if not self._enough(len(opening), len(assets), self.settings.max_missing_sip):
            self.log_error(f"no opening bar for {len(assets) - len(opening)} of {len(assets)} stocks, no trade today")
            return []
        # Twice the days plus ten covers weekends and holidays.
        sessions = self._data.opening.sessions(now - timedelta(days=2 * self.settings.volume_days + 10), now - timedelta(days=1))
        days = [market_day(session.open) for session in sessions[-self.settings.volume_days :]]
        past = {day: self._data.opening.day_bars(day, list(opening), now) for day in days}
        daily = {asset: bars.df for asset, bars in self.get_historical_prices_for_assets(list(opening), ATR_BARS, "day").items()}
        stocks = self._stocks
        picks = self._select(_candidates(opening, past, daily, lambda asset: split_today(stocks, asset.symbol, today), self.settings))
        # One request for the day's minute bars; the broker still sees each bar only once it has closed.
        self._data.prices.load([Asset(pick.symbol) for pick in picks], now, now, "minute")
        return picks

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


def _candidates(
    opening: Mapping[Asset, pd.DataFrame], past: Mapping[date, Mapping[Asset, pd.DataFrame]], daily: Mapping[Asset, pd.DataFrame], split: Callable[[Asset], float], params: OrbParameters
) -> dict[str, Candidate]:
    """The figures of every stock with an opening bar today and enough history.

    Args:
        opening: Today's opening bars.
        past: The previous opening bars, by day.
        daily: Daily bars through yesterday.
        split: Shares today for one share yesterday; only asked when the price moved.
        params: Strategy values.
    """
    candidates: dict[str, Candidate] = {}
    for asset, bars in daily.items():
        first = cast(dict[str, float], opening[asset].iloc[0].to_dict())
        moved = abs(first["open"] / bars["traded_close"].iloc[-1] - 1) > SPLIT_MOVE
        volumes = {day: frames[asset]["volume"].iloc[0] for day, frames in past.items() if asset in frames}
        candidate = _candidate(first, bars, volumes, split(asset) if moved else 1.0, params)
        if candidate is not None:
            candidates[asset.symbol] = candidate
    return candidates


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
