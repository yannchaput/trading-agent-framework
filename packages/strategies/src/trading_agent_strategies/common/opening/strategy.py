"""OpeningStrategy: what every strategy that trades the opening does, all but choosing the trades.

Once the opening bars are finished it builds the candidates of the month's 1,000 stocks, asks `choose` for the trades and
sends their entries. `Desk` protects each fill with a stop; `exit_minutes_before_close` minutes before the close
everything is closed.

Paper and live may be stopped, killed or put to sleep at any time. Every hook therefore first asks whether the market is
open (`_open_session`), and what must not be forgotten is in the state file.
"""

from __future__ import annotations

import math
from collections.abc import Mapping
from datetime import date, datetime, time, timedelta
from decimal import Decimal
from typing import IO, Any, cast

import pandas as pd

from trading_agent_framework.backtesting.runner import BacktestResult
from trading_agent_framework.backtesting.time_window import PredefinedWindow, backtest_window
from trading_agent_framework.brokers.alpaca.client import build_stock_data_client
from trading_agent_framework.brokers.alpaca.market_data import AlpacaStockDataClient
from trading_agent_framework.brokers.base import Broker
from trading_agent_framework.config.env import AlpacaCredentials, TradingMode
from trading_agent_framework.entities.asset import Asset
from trading_agent_framework.entities.enums import OrderType
from trading_agent_framework.entities.order import Order
from trading_agent_framework.entities.position import Position
from trading_agent_framework.utils.clock import MARKET_TZ, MarketSession
from trading_agent_framework.utils.errors import BrokerError, FatalStrategyError
from trading_agent_strategies.common.all_stocks.build import LIVE_FILE, AllStocks
from trading_agent_strategies.common.batch_us_stock_universe import default_output_dir
from trading_agent_strategies.common.json_state import atomic_write_json
from trading_agent_strategies.common.opening.bars import Candidate, Pick, build_candidates, enough_bars
from trading_agent_strategies.common.opening.data import ATR_BARS, FEED, OpeningData, opening_data, split_today
from trading_agent_strategies.common.opening.desk import Desk
from trading_agent_strategies.common.opening.live_data import LiveData, Morning, alpaca_data_feed, split_this_morning
from trading_agent_strategies.common.opening.parameters import OpeningParameters
from trading_agent_strategies.common.opening.state import OpeningState, encode_state, load_state, lock_state
from trading_agent_strategies.common.opening.universe import backtest_lists, opening_stocks
from trading_agent_strategies.common.order_logging import OrderLoggingStrategy
from trading_agent_strategies.common.universe_history import market_day

PREPARE_AGAIN_AFTER = timedelta(minutes=1)
PREPARE_TRIES = 5  # before the open; then again at 09:35


class OpeningStrategy(OrderLoggingStrategy):
    """Trades the opening on top of `Desk`; a subclass gives its settings and `choose`.

    One that needs its own data may extend `_start_paper_or_live` (once, when paper or live starts) and `_prepare`
    (before the open, and again at each try of the choice).

    A backtest iterates once a day, at 09:35; its clock then moves by one minute until the exit, so that a filled entry
    gets its stop before the next bar. Paper and live iterate every minute, to check the orders.
    """

    allow_short = True
    sleeptime = "1M"  # paper and live
    iteration_start_time = time(9, 35)

    parameters = {
        "backtesting_start": backtest_window(PredefinedWindow.BI_YEAR_LATEST)[0],
        "backtesting_end": backtest_window(PredefinedWindow.BI_YEAR_LATEST)[1],
        "benchmark_symbol": "SPY",
        "budget": 10000,
    }

    def __init__(self, broker: Broker, *, mode: TradingMode = TradingMode.PAPER, settings: OpeningParameters | None = None, **kwargs: Any) -> None:
        """Create the strategy.

        Args:
            broker: Broker the strategy trades through; it must allow shorts.
            mode: Trading mode.
            settings: Strategy values; the shared ones when omitted.
            **kwargs: Passed on to `Strategy`.
        """
        super().__init__(broker, mode=mode, **kwargs)
        self.settings = settings or OpeningParameters()
        self.desk = Desk(self, self.settings, lambda: self.run_file("trades.jsonl"), save=self._save_state, market_is_open=self._market_is_open)
        # Set by `initialize` in paper and live.
        self._state = OpeningState()
        self._lock: IO[str] | None = None  # held until the process dies
        self._live: LiveData | None = None
        self._morning: Morning | None = None
        self._used_bars: dict[date, dict[Asset, pd.DataFrame]] = {}  # the opening bars of the last picks, by day, until they are read again after the close
        self._written: dict[str, Any] | None = None  # what the state file holds
        self._can_save = True
        self._no_shorts_on: date | None = None  # the last day shorting was not possible: no entries that day, asked again on the next
        # Set by `run_backtesting`.
        self._stocks: AllStocks | None = None
        self._data: OpeningData | None = None
        self._lists: dict[str, tuple[str, ...]] = {}

    # --- lifecycle -------------------------------------------------------------------

    def initialize(self) -> None:
        """Refuse a broker that cannot short, unless trades are open; in paper and live, take over what an earlier process left."""
        self.minutes_before_closing = self.settings.exit_minutes_before_close  # `before_market_closes`, and so the exit; early closes included
        if self.is_backtesting:
            self._refuse_without_shorts()
            self.sleeptime = "1D"
            return
        self._lock = lock_state(self.state_file(), self.name)
        try:
            # First, so that whatever stops the start can name the trades still open.
            self._state = load_state(self.state_file(), self.name)
            self.desk.restore(self._state)
            self._start_paper_or_live()
        except BaseException:  # Ctrl-C included: `on_strategy_end` does not run after it
            self.desk.report_unfinished(f"{self.name} did not start", "nobody watches it until the next start")
            self._lock.close()
            raise

    def _refuse_without_shorts(self) -> None:
        """End the run when the broker cannot short."""
        if (problem := self.broker.shorting_problem()) is not None:
            raise FatalStrategyError(problem)

    def _check_shorts(self) -> None:
        """End the run when the broker cannot short, but not while trades or orders of an earlier process need somebody to close them."""
        try:
            self._refuse_without_shorts()
        except (FatalStrategyError, BrokerError) as exc:
            if not (self._state.trades or self._state.sent):
                raise
            self._no_shorts_on = market_day(self.clock.now())
            self.log_error(f"{self.name} cannot sell short, so it only follows and closes the trades still open, and enters nothing today: {exc}")

    def _may_enter(self, today: date) -> bool:
        """Whether shorting is possible, asked once a day as long as the last answer was no."""
        if self._no_shorts_on is None:
            return True
        if self._no_shorts_on == today:
            return False
        self._no_shorts_on = today  # first, so that a check that fails is not made again today
        try:
            self._refuse_without_shorts()
        except (FatalStrategyError, BrokerError) as exc:
            self.log_error(f"{self.name} still cannot sell short, so it enters nothing today: {exc}")
            return False
        self._no_shorts_on = None
        self.log_info(f"{self.name} can sell short again: it enters as usual")
        return True

    def _start_paper_or_live(self) -> None:
        """The checks and the data client of paper and live, once the state is loaded."""
        self._check_shorts()
        feed = alpaca_data_feed()
        client = cast(AlpacaStockDataClient, build_stock_data_client(AlpacaCredentials.for_data()))
        self._live = LiveData(client, feed=feed, cache_dir=self.project_root / "cache", list_file=default_output_dir() / LIVE_FILE, params=self.settings)
        if feed == "iex":
            self.log_warning("opening volumes come from IEX, a small part of the market: the picks differ from a backtest's, which reads SIP. This run tests the orders, not the returns")
        self.log_warning(f"without Janus, {self.name} needs an account of its own: it sizes its trades on the whole account")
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
        """At the iteration time: pick the day's stocks and send their entries. In a backtest any failure ends the run."""
        if not self.is_backtesting:
            self._check_and_enter()
            return
        # Only this hook can end a run, so what survived a close is found the next morning.
        if held := self._held():
            raise FatalStrategyError(f"positions held overnight, although {self.name} closes everything: {held}")
        self.clock.max_wait_slice = 60.0  # on this run's clock only, and before the first entry is sent
        try:
            picks = self._backtest_picks()
            self.desk.enter(picks)
            if any(pick.entry_type is OrderType.LIMIT for pick in picks):  # no check of every minute here to cancel it; a market entry fills on the next bar
                self.sleep((self._entry_deadline() - self.clock.now()).total_seconds())
                self.desk.cancel_late_entries()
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

    def after_market_closes(self) -> None:
        """Paper and live: log which picks' opening bars changed since the entries. Not earlier: a request that hangs would hold back a stop."""
        today = market_day(self.clock.now())
        if self._live is not None and (used := self._used_bars.pop(today, None)):
            self._live.log_late_changes(today, used, self)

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

    def _entry_deadline(self) -> datetime:
        """From when on no entry is sent today, and no market or limit entry may work."""
        return datetime.combine(market_day(self.clock.now()), self.settings.entry_deadline, MARKET_TZ)

    def _save_state(self) -> bool:
        """Write the state file; False when it could not be written."""
        if self.is_backtesting:
            return True
        self.desk.write_to(self._state)
        content = encode_state(self._state)
        if content == self._written:
            return True
        could_save = self._can_save
        # A full disk is told once, not at every step.
        self._can_save = atomic_write_json(self.state_file(), content, log=self._log if could_save else None)
        if self._can_save:
            self._written = content
            if not could_save:
                self.log_info("the state file can be saved again")
        return self._can_save

    def _check_and_enter(self) -> None:
        """Every minute: check the trades, cancel the late entries past the deadline, and before it send the day's entries once."""
        session = self._open_session()
        if session is None:
            return
        exit_time = self._exit_time(session)
        self.desk.reconcile(exit_time)
        deadline = self._entry_deadline()
        if deadline <= self.clock.now() < exit_time:  # the exit cancels what still works
            self.desk.cancel_late_entries()
        today = market_day(self.clock.now())
        if self._state.day == today or not self._may_enter(today):
            return
        picks = self._live_picks() if self.clock.now() < deadline else []  # a failure is tried again the next minute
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
        """The day's trades in paper and live, none when too many opening bars are missing."""
        assert self._live is not None
        morning = self._prepare()
        opening = self._live.finished_opening_bars(morning, self, self._live.max_missing)
        if not enough_bars(len(opening), len(morning.tickers), self._live.max_missing):
            self.log_error(f"no opening bar for {len(morning.tickers) - len(opening)} of {len(morning.tickers)} stocks, no trade today")
            return []
        daily = {Asset(ticker): bars for ticker, bars in morning.daily.items() if Asset(ticker) in opening}
        candidates = build_candidates(opening, morning.past, daily, lambda asset: split_this_morning(daily[asset], opening[asset]["open"].iloc[0]), self.settings)
        picks = self.choose(candidates, list(morning.past)[-1])
        self._used_bars = {morning.day: {Asset(pick.symbol): opening[Asset(pick.symbol)] for pick in picks}}
        return picks

    # --- the choice of trades ------------------------------------------------------------

    def choose(self, candidates: Mapping[str, Candidate], previous_day: date) -> list[Pick]:
        """The trades of the day. Each strategy writes its own.

        Args:
            candidates: The stocks of the list with what is known of them at the open, by symbol.
            previous_day: The last session before today.
        """
        raise NotImplementedError

    # --- a backtest's day ----------------------------------------------------------------

    def _backtest_picks(self) -> list[Pick]:
        """The day's trades in a backtest, none when too many opening bars are missing."""
        assert self._data is not None and self._stocks is not None
        now = self.clock.now()
        today = market_day(now)
        assets = [Asset(ticker) for ticker in self._lists[f"{today:%Y-%m}"]]
        opening = self._data.opening.day_bars(today, assets, now)
        if not enough_bars(len(opening), len(assets), self.settings.max_missing_sip):
            self.log_error(f"no opening bar for {len(assets) - len(opening)} of {len(assets)} stocks, no trade today")
            return []
        # Twice the days plus ten covers weekends and holidays.
        sessions = self._data.opening.sessions(now - timedelta(days=2 * self.settings.volume_days + 10), now - timedelta(days=1))
        days = [market_day(session.open) for session in sessions[-self.settings.volume_days :]]
        past = {day: self._data.opening.day_bars(day, list(opening), now) for day in days}
        daily = {asset: bars.df for asset, bars in self.get_historical_prices_for_assets(list(opening), ATR_BARS, "day").items()}
        stocks = self._stocks
        picks = self.choose(build_candidates(opening, past, daily, lambda asset: split_today(stocks, asset.symbol, today), self.settings), days[-1])
        # One request for the day's minute bars; the broker still sees each bar only once it has closed.
        self._data.prices.load([Asset(pick.symbol) for pick in picks], now, now, "minute")
        return picks

    # --- backtesting ---------------------------------------------------------------------

    def run_backtesting(self, **overrides: Any) -> BacktestResult:
        """Backtest on SIP minute bars, over the stocks that were the most traded each month, dead companies included."""
        start, end = self.resolved_window(overrides.get("start"), overrides.get("end"))
        first, last = market_day(start), market_day(end)
        client = cast(AlpacaStockDataClient, build_stock_data_client(AlpacaCredentials.for_data()))
        self._stocks = opening_stocks(first, last)
        self._data = opening_data(start, end, stocks=self._stocks, client=client, cache_dir=self.project_root / "cache", exit_minutes=self.settings.exit_minutes_before_close)
        # From the month before the first, which is ranked on its last session, to the end of the last.
        calendar = self._data.prices.sessions(start - timedelta(days=first.day + 27), end + timedelta(days=31))
        self._lists = backtest_lists(self._stocks, [market_day(session.open) for session in calendar], first, last, self.settings)
        # Recorded in settings.json (the runner writes `dict(strategy.parameters)`).
        self.parameters["universe"] = {"mode": f"{self.name}_top_1000_monthly", "history_built": self._stocks.history.built.isoformat()}
        self.parameters["feed"] = FEED
        return super().run_backtesting(**{"data_source": self._data.prices, "timestep": "minute", "agent_telemetry": False, **overrides})
