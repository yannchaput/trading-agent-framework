"""Lean port of lumibot's `Strategy` template.

Subclasses override the lifecycle hooks (`initialize`, `on_trading_iteration`,
`before_market_opens`, ...) and the order-event hooks. Everything else is a thin
facade over the broker, so strategy code reads like lumibot strategy code.
"""

from __future__ import annotations

import copy
import logging
import math
from collections.abc import Callable, Iterable, Mapping, Sequence
from datetime import datetime, time, timedelta
from decimal import ROUND_DOWN, Decimal
from pathlib import Path
from types import SimpleNamespace
from typing import TYPE_CHECKING, Any

from trading_agent_framework.agents.config import LLMCredentials
from trading_agent_framework.agents.manager import AgentManager
from trading_agent_framework.agents.stats_store import LLMStatsStore, llm_stats_db_path
from trading_agent_framework.brokers.base import Broker
from trading_agent_framework.brokers.fees import TradingFeeFactory
from trading_agent_framework.brokers.shorting import held_quantity, is_opening, refusal, signed_quantity
from trading_agent_framework.config.env import TradingMode, find_project_root
from trading_agent_framework.core.executor import StrategyExecutor
from trading_agent_framework.core.indicators import Indicators
from trading_agent_framework.core.regime import REGIME_LABELS, REGIME_LINE, RegimeParameters, RegimeReading, classify_regime
from trading_agent_framework.core.regime_data import RegimeSource, YahooRegimeData
from trading_agent_framework.entities.asset import Asset
from trading_agent_framework.entities.bars import Bars
from trading_agent_framework.entities.enums import (
    ACTIVE_ORDER_STATUSES,
    OrderIntent,
    OrderSide,
    OrderStatus,
    OrderType,
    TimeInForce,
)
from trading_agent_framework.entities.order import Order
from trading_agent_framework.entities.position import Position
from trading_agent_framework.entities.quote import Quote
from trading_agent_framework.memory.store import MemoryStore, memory_db_path
from trading_agent_framework.utils.clock import MARKET_TZ, MarketClock
from trading_agent_framework.utils.errors import (
    BrokerError,
    ConfigurationError,
    InsufficientFundsError,
    LLMStatsError,
    OrderValidationError,
    RegimeDataError,
)
from trading_agent_framework.utils.helpers import (
    BUY_BUFFER,
    FALL_CALM_SESSIONS,
    FALL_RATIO_CALM,
    FALL_RATIO_ENTER,
    FALL_VIXY_ENTER,
    market_fall_state,
)
from trading_agent_framework.utils.log import ColorLogger, setup_strategy_logging

if TYPE_CHECKING:
    from trading_agent_framework.backtesting.data.base import BacktestDataSource
    from trading_agent_framework.backtesting.runner import BacktestResult
    from trading_agent_framework.brokers.news import NewsProvider
    from trading_agent_framework.entities.account import AccountBalances

logger = logging.getLogger(__name__)

Number = Decimal | int | float | str

# Minimum warmup of a daily backtest, in sessions (and the window of the daily preload of the benchmark and of
# `daily_assets` in other timesteps). The regime no longer needs it (it reads Yahoo SPY/VIX/VIX3M on its own), but
# strategies (for example earnings_drift's recorded 283) and the runner's daily benchmark read rely on it; removing it
# is a separate decision.
# One fixed length, not a per-call parameter: a data source keeps one daily frame per asset and `load()` skips an asset
# it already holds, so the first load fixes the history every later read sees (the benchmark is loaded first). One
# window per run gives every asset the same history, and a stable `CachedDataSource` file name for the same start/end.
DAILY_WARMUP_FLOOR = 283

_FINAL_STATUSES = frozenset(OrderStatus) - ACTIVE_ORDER_STATUSES


def _to_asset(asset: Asset | str) -> Asset:
    """Coerce a symbol string to an `Asset`, passing an `Asset` through."""
    return asset if isinstance(asset, Asset) else Asset(asset)


def _to_decimal(value: Number) -> Decimal:
    """Coerce a number to `Decimal` via `str`, avoiding float binary artefacts."""
    return value if isinstance(value, Decimal) else Decimal(str(value))


def _is_stop(order: Order) -> bool:
    """A stop, stop-limit or trailing-stop order: it may never trigger."""
    return order.stop_price is not None or order.trail_price is not None or order.trail_percent is not None


def _to_optional_decimal(value: Number | None) -> Decimal | None:
    """Like `_to_decimal`, but `None` stays `None`."""
    return None if value is None else _to_decimal(value)


def _format_duration(delta: timedelta) -> str:
    """HH:MM:SS, with hours allowed past 24 (a weekend wait reads 65:30:00)."""
    total = max(0, int(delta.total_seconds()))
    hours, rest = divmod(total, 3600)
    minutes, seconds = divmod(rest, 60)
    return f"{hours:02d}:{minutes:02d}:{seconds:02d}"


class Strategy:
    """Base class for strategies, with lumibot's hook names and signatures."""

    # Time between on_trading_iteration() calls. Accepted: a positive int (minutes) or "<n><unit>", unit S (seconds),
    # M or T (minutes), H (hours), D (one iteration every n sessions), any case: 5, "30S", "5M", "2H", "1D"
    sleeptime: int | str = "1M"
    # Triggers before_market_opens() hook 60 minutes before the session opens (e.g., 9:00 AM ET for a 10 AM open)
    minutes_before_opening: int = 60
    # Triggers before_market_closes() hook 1 minute before the session closes (e.g., 3:59 PM ET for a 4 PM close)
    minutes_before_closing: int = 1
    # Triggers after_market_closes() hook immediately when the session closes (no delay)
    minutes_after_closing: int = 0
    # First on_trading_iteration() of each session at this market time (America/New_York); None = at the open.
    # The other hooks keep their times; a start at or after the closing window skips that session's iterations.
    iteration_start_time: time | None = None
    # A dict (strategies record e.g. `parameters["universe"]`): __init__ always replaces this class default with a
    # per-instance copy, so the class-level dict is never mutated.
    parameters: dict[str, Any] = {}

    # Whether a backtest lets this strategy sell short; in paper and live the broker's own settings decide.
    allow_short: bool = False
    # backtesting defaults (Strategy.run_backtesting()), overridable per call. The call's argument wins, then
    # `parameters["backtesting_start"|"backtesting_end"|"budget"|"benchmark_symbol"|"slippage"|"warmup_trading_days"]`,
    # then these. Strategies set their window, budget and warmup in `parameters`; slippage is 5 bps per side unless
    # a strategy sets `backtesting_slippage` (or a test sets it to 0).
    backtesting_start: datetime | None = None
    backtesting_end: datetime | None = None
    budget: Decimal = Decimal("10000")
    benchmark_symbol: str = "SPY"
    backtesting_slippage: Decimal = Decimal("0.0005")

    # Agent call telemetry (tokens, latency, tool calls per model call) -> `memory/<strategy>/<mode>/llm_stats.sqlite`.
    # Off here for paper/live (opt in with `agent_telemetry = True`); `run_backtesting(agent_telemetry=True)` turns it on per run.
    agent_telemetry: bool = False

    # Market regime (1 bullish, 0 neutral, -1 bearish), estimated once per session from Yahoo's SPY, VIX and VIX3M daily
    # closes (`core/regime.py`), whatever `benchmark_symbol` and the mode. Information only: logged, and charted in
    # backtests. Override to change the thresholds.
    regime_params: RegimeParameters = RegimeParameters()

    def __init__(
        self,
        broker: Broker,
        *,
        mode: TradingMode = TradingMode.PAPER,
        parameters: Mapping[str, Any] | None = None,
        clock: MarketClock | None = None,
        project_root: Path | None = None,
    ) -> None:
        """Wire the strategy to its broker, clock, parameters and project root.

        Args:
            broker: Broker facade every order, quote and account call goes through.
            mode: Trading mode the strategy starts in.
            parameters: Overrides merged over the class-level `parameters` defaults.
            clock: Market clock; defaults to the broker's own clock.
            project_root: Project directory for logs and memory; discovered when omitted.
        """
        self.broker = broker
        self.trading_mode = mode
        # Copy all parameters passed to __init__ into self.parameters, overriding class-level defaults
        # This attribute only accepts framework dependant parameters.
        self.parameters = {**type(self).parameters, **(parameters or {})}
        self.clock = clock if clock is not None else broker.clock
        self.project_root = project_root or find_project_root()
        # A container for strategy-specific variables that can be set and read by the user; not persisted.
        # It is not used by the framework.
        self.vars = SimpleNamespace()  # Store all strategy specific parameters
        self.first_iteration = True
        self._log = ColorLogger(logger, self.name)
        self._indicators: Indicators | None = None
        self._memory: MemoryStore | None = None
        self._memory_mode: TradingMode | None = None
        self._agents: AgentManager | None = None
        # Name of the run directory (`<ts>_<mode>`), set by the runners; tags every llm_stats row.
        self.run_id: str | None = None
        # Latest market regime; None until `_refresh_regime` could compute one (the executor calls it every session).
        self.regime: int | None = None
        # The full reading behind `regime` (score, SPY/VIX levels), set together with it. Information only.
        self.regime_reading: RegimeReading | None = None
        # Early-warning "market fall" flag (`in_market_fall`: VIX/VIX3M or a VIXY jump), set together with `regime`;
        # None until the first refresh with enough history. Information only: nothing trades on it.
        self.market_fall: bool | None = None
        self._regime_history_warned = False
        # Where the regime's SPY/VIX/VIX3M/VIXY closes come from; no network until the first refresh. Assignable in tests.
        self.regime_source: RegimeSource = YahooRegimeData()
        self.executor = StrategyExecutor(self)

    @property
    def name(self) -> str:
        """Strategy name, taken from the broker (it prefixes every client order id)."""
        return self.broker.strategy_name

    @property
    def is_backtesting(self) -> bool:
        """Whether the strategy runs in backtesting mode."""
        return self.trading_mode is TradingMode.BACKTESTING

    @property
    def indicators(self) -> Indicators:
        """pandas-ta-classic indicators over this strategy's bars, e.g. `indicators.sma(a, length=20)`."""
        if self._indicators is None:
            self._indicators = Indicators(self)
        return self._indicators

    @property
    def memory(self) -> MemoryStore:
        """Agent memory for this strategy and trading mode (lumibot's `strategy.memory`).

        Opened lazily at `memory/<strategy>/<mode>/memory.sqlite`; a backtest run starts empty.
        """
        if self._memory is None or self._memory_mode is not self.trading_mode:
            root = self.project_root if self.project_root is not None else find_project_root()
            self._memory = MemoryStore(
                memory_db_path(root, self.name, self.trading_mode),
                strategy_name=self.name,
                now=self.clock.now,
                fresh=self.is_backtesting,
            )
            self._memory_mode = self.trading_mode
        return self._memory

    @property
    def agents(self) -> AgentManager:
        """This strategy's LLM agents (lumibot's `strategy.agents`); built on first use."""
        if self._agents is None:
            self._agents = AgentManager(LLMCredentials.from_env)
            if self.agent_telemetry:
                self._agents.enable_telemetry(now=lambda: self.clock.now(), store=self._open_llm_stats_store())
        return self._agents

    def agent_telemetry_summary(self) -> dict[str, dict[str, Any]]:
        """Per-agent totals of the model calls recorded so far; empty when telemetry is off or no agent ran."""
        return self._agents.telemetry_summary() if self._agents is not None else {}

    def _open_llm_stats_store(self) -> LLMStatsStore | None:
        """Opened like `memory`: `llm_stats.sqlite` per strategy and mode, wiped when a backtest starts.

        Telemetry is observational, so an unusable database only costs the per-call rows (warned about),
        and a strategy run outside a runner (no `run_id`) keeps its in-memory totals only.
        """
        if self.run_id is None:
            return None
        try:
            return LLMStatsStore(llm_stats_db_path(self.project_root, self.name, self.trading_mode), run_id=self.run_id, fresh=self.is_backtesting)
        except LLMStatsError as exc:
            self.log_warning(f"LLM stats database unavailable, per-call agent telemetry will not be saved: {exc}")
            return None

    # --- lifecycle hooks -------------------------------------------------------

    def initialize(self) -> None:
        """Called once before trading starts; receives matching `parameters` as kwargs."""
        ...

    def on_trading_iteration(self) -> None:
        """Called every `sleeptime` while the market is open."""
        ...

    def before_market_opens(self) -> None:
        """Called `minutes_before_opening` before each session opens."""
        ...

    def before_starting_trading(self) -> None:
        """Called when each session opens, before its first iteration."""
        ...

    def before_market_closes(self) -> None:
        """Called `minutes_before_closing` before each session closes."""
        ...

    def after_market_closes(self) -> None:
        """Called `minutes_after_closing` after each session closes."""
        ...

    def on_strategy_end(self) -> None:
        """Called once when the run ends (stop, interrupt, or no more sessions)."""
        ...

    def on_bot_crash(self, error: BaseException) -> None:
        """Called when a hook raises; like lumibot, defaults to `on_abrupt_closing()`."""
        self.on_abrupt_closing()

    def on_abrupt_closing(self) -> None:
        """Called on Ctrl+C / SIGTERM, and by the default `on_bot_crash`."""
        ...

    # --- order-event hooks -----------------------------------------------------

    def on_new_order(self, order: Order) -> None:
        """Called when the broker accepts an order."""
        ...

    def on_canceled_order(self, order: Order) -> None:
        """Called when an order is canceled or expires."""
        ...

    def on_partially_filled_order(
        self,
        position: Position | None,
        order: Order,
        price: Decimal,
        quantity: Decimal,
        multiplier: int,
    ) -> None:
        """Called on each partial fill; `quantity` is the size of this fill."""
        ...

    def on_filled_order(
        self,
        position: Position | None,
        order: Order,
        price: Decimal,
        quantity: Decimal,
        multiplier: int,
    ) -> None:
        """Called when an order is completely filled."""
        ...

    # --- logging ---------------------------------------------------------------

    def log_debug(self, message: object) -> str:
        """Log `message` at DEBUG level and return the formatted text."""
        return self._log.log_debug(message, stacklevel=2)

    def log_info(self, message: object) -> str:
        """Log `message` at INFO level and return the formatted text."""
        return self._log.log_info(message, stacklevel=2)

    def log_warning(self, message: object) -> str:
        """Log `message` at WARNING level and return the formatted text."""
        return self._log.log_warning(message, stacklevel=2)

    def log_error(self, message: object) -> str:
        """Log `message` at ERROR level and return the formatted text."""
        return self._log.log_error(message, stacklevel=2)

    def log_critical(self, message: object) -> str:
        """Log `message` at CRITICAL level and return the formatted text."""
        return self._log.log_critical(message, stacklevel=2)

    # --- control -------------------------------------------------------------------

    def sleep(self, seconds: float) -> None:
        """Pause for `seconds` of clock time; order hooks still fire meanwhile."""
        self.executor.wait_until(self.get_datetime() + timedelta(seconds=seconds))

    def stop(self) -> None:
        """End the run once the current hook returns; `on_strategy_end` still runs."""
        self.executor.stop()

    def add_line(
        self,
        name: str,
        value: Number,
        *,
        color: str | None = None,
        style: str = "solid",
        plot_name: str = "default_plot",
    ) -> None:
        """Record a charted value at the current simulated time (lumibot-compatible signature).

        No-op outside backtesting.
        """
        if not self.is_backtesting:
            return
        from trading_agent_framework.backtesting.broker import BacktestBroker
        from trading_agent_framework.backtesting.ledger import IndicatorLine

        if not isinstance(self.broker, BacktestBroker):
            return
        self.broker.ledger.record_line(
            IndicatorLine(
                time=self.clock.now(),
                name=name,
                value=_to_decimal(value),
                color=color,
                style=style,
                plot_name=plot_name,
            )
        )

    def _refresh_regime(self) -> None:
        """Estimate the market regime and the market-fall early warning from Yahoo's SPY, VIX, VIX3M and VIXY closes; once per session.

        Reads the closes strictly before today's session date, so a mid-session start sees the same data as the
        morning refresh. Information only: a log line, and an `add_line` point in backtests. Any failure keeps the
        previous value, because a regime estimate must never cost a session. It also sets `regime_reading` and
        `market_fall` (the `in_market_fall` rule on the same slice) together with `regime`.

        `reading` is a `RegimeReading` from `classify_regime`, the state machine's output on the last close. Its
        `score` (0 to 4) counts the stress conditions met (VIX inverted, VIX spike, SPY below its SMA, SPY well
        off its high); `regime` maps that score through the hysteresis rules, so it can differ from what the score
        alone suggests. `episode_low` is the lowest SPY close of the current bearish episode, or None.
        """
        params = self.regime_params
        session = self.clock.now().astimezone(MARKET_TZ).date()
        try:
            series = self.regime_source.closes_before(session, params.min_bars)
            reading = classify_regime(series.spy, series.vix, series.vix3m, params)
            # VIXY is optional: a non-positive close counts as missing and must not stop the regime (VIX and VIX3M stay strict)
            vixy = tuple(v if v > 0 else math.nan for v in series.vixy) if series.vixy else (math.nan,) * len(series)
            market_fall, calm_sessions, fall_started = market_fall_state(series.vix, series.vix3m, vixy) if reading else (None, 0, False)
        except (RegimeDataError, ValueError) as exc:
            self.log_warning(f"Market regime not refreshed (still {self.regime}): {exc}")
            return
        if reading is None:
            if not self._regime_history_warned:
                self._regime_history_warned = True
                self.log_warning(f"Market regime unavailable: fewer than {params.min_bars} daily closes of SPY/VIX/VIX3M before {session}")
            return
        # Regular market regime detection : to log and display in the dashboard
        self.regime = reading.regime
        self.regime_reading = reading
        self.market_fall = market_fall
        episode = f", episode low {reading.episode_low:.2f}" if reading.episode_low is not None else ""
        self.log_info(
            f"Market regime {reading.regime:+d} ({REGIME_LABELS[reading.regime]}): score {reading.score}/4, "
            f"SPY {reading.spy:.2f} vs SMA{params.sma_window} {reading.sma:.2f}, "
            f"{reading.spy / reading.high - 1:+.1%} vs {params.high_window}-session high {reading.high:.2f}, "
            f"VIX {reading.vix:.2f} vs VIX3M {reading.vix3m:.2f}, "
            f"VIX {reading.vix / reading.vix_median:.2f}x its {params.vix_median_window}-day median{episode}"
        )
        # Fall detection: VIX/VIX3M inverted or VIXY jumped up (VIXY is optional, so a missing close does not stop the regime).
        # The entry readings decide only out of a fall (or on the session that started it); in a fall only the exit counts.
        ratio = reading.vix / reading.vix3m
        vixy_change = vixy[-1] / vixy[-6] - 1 if len(vixy) > 5 else math.nan
        vixy_text = "" if math.isnan(vixy_change) else f", VIXY {vixy_change:+.1%} over 5 sessions (>= {FALL_VIXY_ENTER:+.0%})"
        entry = f" | Entry condition: VIX/VIX3M {ratio:.2f} (>= {FALL_RATIO_ENTER:.2f}){vixy_text}"
        calm = f"calm session {calm_sessions}/{FALL_CALM_SESSIONS}"
        if not market_fall:
            message = f"Market fall warning OFF{entry}"
        elif fall_started:
            message = f"Market fall warning ON{entry} | Exit condition: VIX/VIX3M < {FALL_RATIO_CALM:.2f}, {calm}"
        else:
            message = f"Market fall warning ON | Exit condition: VIX/VIX3M {ratio:.2f} (< {FALL_RATIO_CALM:.2f}), {calm}"
        # ON is a warning so a run's log shows when the strategy is in defensive mode
        (self.log_warning if self.market_fall else self.log_info)(message)
        self.add_line(REGIME_LINE, reading.regime, color="#d1d4dc", plot_name=REGIME_LINE)

    def wait_for_order_execution(self, order: Order, timeout: float | None = None) -> bool:
        """Wait until `order` is filled, canceled, expired or rejected; False on timeout/stop.

        Needs the broker's trade stream (the runners start it). Order hooks keep firing
        while waiting. A modified order is replaced: wait on the order `modify_order` returned.
        """
        return self.wait_for_orders_execution([order], timeout)

    def wait_for_orders_execution(self, orders: Sequence[Order], timeout: float | None = None) -> bool:
        """Block until every order is in a final status or `timeout` seconds of clock time pass; return whether all finished."""
        return self.executor.wait_for(lambda: all(order.status in _FINAL_STATUSES for order in orders), timeout)

    # --- accounting --------------------------------------------------------------

    def get_datetime(self) -> datetime:
        """Current time according to the strategy clock (simulated in backtests)."""
        return self.clock.now()

    def get_cash(self) -> Decimal:
        """Cash available in the account."""
        return self.broker.get_account().cash

    def get_portfolio_value(self) -> Decimal:
        """Total account value: cash plus positions."""
        return self.broker.get_account().portfolio_value

    @property
    def cash(self) -> Decimal:
        """Cash available in the account (property form of `get_cash`)."""
        return self.get_cash()

    @property
    def portfolio_value(self) -> Decimal:
        """Total account value (property form of `get_portfolio_value`)."""
        return self.get_portfolio_value()

    def get_positions(self) -> list[Position]:
        """All open positions held at the broker."""
        return self.broker.pull_positions()

    def get_position(self, asset: Asset | str) -> Position | None:
        """The open position in `asset`, or `None` when flat."""
        symbol = _to_asset(asset).symbol
        return next((p for p in self.get_positions() if p.asset.symbol == symbol), None)

    def get_orders(self) -> list[Order]:
        """Every order the broker's tracker knows about."""
        return self.broker.tracker.get_all_tracked_orders()

    def get_order(self, identifier: str) -> Order | None:
        """Look an order up by identifier, tracker first, then the broker; `None` when unknown."""
        tracked = self.broker.get_tracked_order(identifier)
        return tracked if tracked is not None else self.broker.pull_order(identifier)

    # --- market data -----------------------------------------------------------------

    def get_last_price(self, asset: Asset | str) -> Decimal | None:
        """Last traded price; for the quote midpoint use `get_quote(asset).mid`."""
        return self.broker.get_last_price(_to_asset(asset))

    def get_last_prices(self, assets: Iterable[Asset | str]) -> dict[Asset, Decimal | None]:
        """Last traded price for each asset; `None` where no price is available."""
        return self.broker.get_last_prices([_to_asset(asset) for asset in assets])

    def get_quote(self, asset: Asset | str) -> Quote | None:
        """Latest bid/ask quote for `asset`, or `None` when unavailable."""
        return self.broker.get_quote(_to_asset(asset))

    def get_historical_prices(
        self,
        asset: Asset | str,
        length: int,
        timestep: str = "day",
        *,
        include_after_hours: bool = True,
    ) -> Bars | None:
        """The last `length` "minute" or "day" bars, oldest first; None without data."""
        target = _to_asset(asset)
        bars = self.broker.get_bars([target], length, timestep, include_after_hours=include_after_hours)
        return bars.get(target)

    def get_historical_prices_for_assets(
        self,
        assets: Iterable[Asset | str],
        length: int,
        timestep: str = "day",
        *,
        include_after_hours: bool = True,
    ) -> dict[Asset, Bars]:
        """Fetch the last `length` bars of `timestep` for several assets in one call."""
        return self.broker.get_bars(
            [_to_asset(asset) for asset in assets],
            length,
            timestep,
            include_after_hours=include_after_hours,
        )

    # --- trading -----------------------------------------------------------------

    def create_order(
        self,
        asset: Asset | str,
        quantity: Number,
        side: OrderSide | str,
        *,
        limit_price: Number | None = None,
        stop_price: Number | None = None,
        trail_price: Number | None = None,
        trail_percent: Number | None = None,
        time_in_force: TimeInForce | str = TimeInForce.DAY,
        intent: OrderIntent | str | None = None,
    ) -> Order:
        """Build (not submit) an order; the type follows from the prices given (a trail makes a trailing stop).

        `intent` says whether the order opens or closes a position; None means a buy opens and a sell closes.
        """
        limit = _to_optional_decimal(limit_price)
        stop = _to_optional_decimal(stop_price)
        trail = _to_optional_decimal(trail_price)
        trail_pct = _to_optional_decimal(trail_percent)
        if trail is not None or trail_pct is not None:
            if limit is not None or stop is not None:
                raise OrderValidationError("a trailing stop takes a trail_price or trail_percent, not a limit_price or stop_price")
            order_type = OrderType.TRAIL
        elif limit is not None and stop is not None:
            order_type = OrderType.STOP_LIMIT
        elif limit is not None:
            order_type = OrderType.LIMIT
        elif stop is not None:
            order_type = OrderType.STOP
        else:
            order_type = OrderType.MARKET
        is_stop_limit = order_type is OrderType.STOP_LIMIT
        return Order(
            strategy_name=self.name,
            asset=_to_asset(asset),
            side=OrderSide(side),
            order_type=order_type,
            quantity=_to_decimal(quantity),
            time_in_force=TimeInForce(time_in_force),
            limit_price=None if is_stop_limit else limit,
            stop_price=stop,
            stop_limit_price=limit if is_stop_limit else None,
            trail_price=trail,
            trail_percent=trail_pct,
            intent=None if intent is None else OrderIntent(intent),
        )

    def spendable_cash(self, account: AccountBalances | None = None) -> Decimal:
        """Money a new opening order may spend: the smaller of buying power and cash (after open orders), less 2% of the book.

        Open orders count for their unfilled part only (a filled part is already in cash): a sell credits its
        limit price (market: last price; a stop or trailing stop credits nothing, it may never trigger), a buy
        costs its limit price (market: last price). Negative when the book is fully invested.
        The account is read BEFORE the orders: a sell filling in between is then counted nowhere, never twice.
        With a broker that may short, cash is replaced by the portfolio value less the longs and the shorts,
        an opening order of either side costs (a stop: at its stop price) and a closing one counts for nothing.
        The open orders are then read before the positions: an order filling in between is counted twice.

        Args:
            account: An account snapshot the caller just read, used instead of reading it again (the open
                orders are still read after it, so the order above holds). None reads the account.
        """
        if account is None:
            account = self.broker.get_account()
        if not self.broker.allow_short:
            return self._spendable(account, self.broker.tracker.get_active_orders(), [])
        orders = self._snapshot_open_orders()  # before the positions
        return self._spendable(account, orders, self.broker.pull_positions())

    def _snapshot_open_orders(self) -> list[Order]:
        """Copies of the open orders: a fill arriving later does not change what they have left to fill."""
        return [copy.copy(order) for order in self.broker.tracker.get_active_orders()]

    def _spendable(self, account: AccountBalances, orders: Sequence[Order], positions: Sequence[Position]) -> Decimal:
        """`spendable_cash` from reads already made; `positions` is empty for a long-only broker."""
        held = {p.asset.symbol: signed_quantity(p) for p in positions}
        open_orders = [(order, self._opens(order, held.get(order.asset.symbol, Decimal(0)))) for order in orders]
        # A closing stop is never priced: it credits nothing (below). An opening one still costs money, so it is.
        unpriced = {o.asset for o, opens in open_orders if o.quantity is not None and self._own_price(o, opens) is None and (opens or not _is_stop(o))}
        last_prices = self.get_last_prices(unpriced) if unpriced else {}  # one batched lookup, not one per order
        net_credit = Decimal(0)
        for order, opens in open_orders:
            value = self._unfilled_value(order, self._own_price(order, opens) or last_prices.get(order.asset))
            if opens:
                net_credit -= value
            elif not self.broker.allow_short and not _is_stop(order):
                net_credit += value  # never with shorts: a position already gone would count twice
        cash = account.portfolio_value - self._positions_value(positions) if self.broker.allow_short else account.cash
        return min(account.buying_power, cash + net_credit) - BUY_BUFFER * account.portfolio_value

    def _opens(self, order: Order, held: Decimal) -> bool:
        """Whether an open order costs money; `held` is the signed position in its stock."""
        if not self.broker.allow_short:
            return order.side is OrderSide.BUY
        # Orders adopted after a restart have no intent: one against the held position is closing, whatever it says.
        against_held = held < 0 if order.side is OrderSide.BUY else held > 0
        return not against_held and is_opening(order)

    def _positions_value(self, positions: Sequence[Position]) -> Decimal:
        """Longs plus shorts, each at its current price, else the last price, else its average price."""
        unknown = [p.asset for p in positions if p.current_price is None]
        last_prices = self.get_last_prices(unknown) if unknown else {}
        return sum((abs(p.quantity) * (p.current_price or last_prices.get(p.asset) or p.avg_fill_price or Decimal(0)) for p in positions), Decimal(0))

    def _unfilled_value(self, order: Order, price: Decimal | None) -> Decimal:
        """Estimated money of the part of `order` still to fill at `price`; zero without a price estimate."""
        if order.quantity is None:
            return order.notional or Decimal(0)  # a partly filled notional order counts in full: rare, the broker is the last check
        return (order.quantity - order.filled_quantity) * price if price is not None else Decimal(0)

    def _own_price(self, order: Order, opens: bool) -> Decimal | None:
        """The price the order itself carries (an opening stop's stop price with shorts), `None` when it has none."""
        if self.broker.allow_short and opens and order.stop_price is not None:
            return order.stop_price
        return order.limit_price or order.stop_limit_price

    def _check_buy_budget(self, order: Order, account: AccountBalances | None, orders: Sequence[Order] | None, positions: Sequence[Position]) -> None:
        """Raise `InsufficientFundsError` when an opening order with a quantity costs more than the real money.

        The money is `spendable_cash()` plus the buffer. `account` and `orders` are None when not read yet.
        """
        if order.quantity is None:
            return
        price = self._own_price(order, True) or self.get_last_price(order.asset)
        if price is None:
            return
        cost = order.quantity * price
        if account is None:
            account = self.broker.get_account()
        if orders is None:
            orders = self.broker.tracker.get_active_orders()
        spendable = self._spendable(account, orders, positions)
        # Sizing keeps the buffer back, the check does not: the buffer absorbs price drift between sizing and sending.
        if cost <= spendable + BUY_BUFFER * account.portfolio_value:
            return
        max_quantity = (spendable / price).quantize(Decimal("0.000001"), rounding=ROUND_DOWN) if spendable > 0 else Decimal(0)
        raise InsufficientFundsError(
            f"{order.side} {order.quantity.normalize():f} {order.asset.symbol} needs ~${cost:,.2f}, spendable is ${spendable:,.2f} "
            f"(cash after open orders, {BUY_BUFFER:.0%} of the book kept back): at most {max_quantity.normalize():f} shares",
            spendable=spendable,
            max_quantity=max_quantity,
        )

    def _check_short_rules(self, order: Order) -> None:
        """The checks of a broker that may short: open-or-close rules for every order, money for opening ones.

        Open orders are read once, then the positions once: an order filling in between is counted twice, so
        a close is refused rather than oversold and money is never missed. The account is read for an opening
        order only, so a close never depends on it.
        """
        opens = is_opening(order)
        account = self.broker.get_account() if opens else None
        orders = self._snapshot_open_orders()  # before the positions
        # Used by a closing order only, whose side is the closing side: every open order on it is a closing one.
        open_closing = sum(((o.quantity or Decimal(0)) - o.filled_quantity for o in orders if o.asset == order.asset and o.side is order.side), Decimal(0))
        positions = self.broker.pull_positions()
        held = held_quantity(positions, order.asset.symbol)
        if reason := refusal(order, held, open_closing, allow_short=self.broker.allow_short):
            raise OrderValidationError(reason)
        if opens:
            self._check_buy_budget(order, account, orders, positions)

    def submit_order(self, order: Order) -> Order:
        """Check and submit one order, and return it.

        Raises:
            InsufficientFundsError: An opening order costs more than `spendable_cash()` allows.
            OrderValidationError: With a broker that may short, the open-or-close rules refuse the order.
        """
        if self.broker.allow_short:
            self._check_short_rules(order)
        elif order.side is OrderSide.BUY and order.intent is not OrderIntent.CLOSE:  # a short can outlive the setting
            self._check_buy_budget(order, None, None, [])
        return self.broker.submit_order(order)

    def submit_orders(self, orders: Sequence[Order]) -> list[Order]:
        """Submit several orders and return them in the same order; each buy sees the ones before it as open orders."""
        return [self.submit_order(order) for order in orders]

    def cancel_order(self, order: Order) -> None:
        """Cancel one open order."""
        self.broker.cancel_order(order)

    def cancel_orders(self, orders: Iterable[Order]) -> None:
        """Cancel each of the given orders."""
        for order in orders:
            self.cancel_order(order)

    def cancel_open_orders(self) -> None:
        """Cancel every order that is still active."""
        self.cancel_orders(self.broker.tracker.get_active_orders())

    def modify_order(self, order: Order, limit_price: Number | None = None, stop_price: Number | None = None) -> Order:
        """Change an open order's prices; returns the replacement order (new identifier)."""
        return self.broker.modify_order(
            order,
            limit_price=_to_optional_decimal(limit_price),
            stop_price=_to_optional_decimal(stop_price),
        )

    def sell_all(self, cancel_open_orders: bool = True) -> list[Order]:
        """Close every position, optionally cancelling open orders first; return the closing orders."""
        return self.broker.close_all_positions(cancel_orders=cancel_open_orders)

    def close_position(self, asset: Asset | str, fraction: Number = 1) -> Order | None:
        """Close `fraction` (default all) of the position in `asset`; `None` when there is nothing to close."""
        return self.broker.close_position(_to_asset(asset), _to_decimal(fraction))

    def close_positions(self, assets: Iterable[Asset | str] | None = None) -> list[Order]:
        """Close each given asset's position; `None` means every position currently held."""
        targets = [p.asset for p in self.get_positions()] if assets is None else assets
        orders = [self.close_position(asset) for asset in targets]
        return [order for order in orders if order is not None]

    # --- runners (the lumibot-agent `WrappingStrategy` entry points) -------------------

    def run_strategy(self) -> None:
        """Run the strategy in its current trading mode."""
        if self.trading_mode is TradingMode.LIVE:
            self.run_live_trading()
        elif self.trading_mode is TradingMode.PAPER:
            self.run_paper_trading()
        else:
            self.run_backtesting()

    def run_file(self, name: str) -> Path | None:
        """`<name>` in this run's log directory (`logs/<strategy>/<mode>/<run_id>/`); None outside a runner (no run id), which disables the log."""
        if self.run_id is None:
            return None
        return self.project_root / "logs" / self.name / self.trading_mode.value / self.run_id / name

    def state_file(self, name: str | None = None, kind: str = "state") -> Path:
        """`data/<name>/<name>_<kind>_<mode>.json` (`name` defaults to the strategy's): the persisted state, one file per kind and mode."""
        name = name or self.name
        return self.project_root / "data" / name / f"{name}_{kind}_{self.trading_mode.value}.json"

    def run_paper_trading(self) -> None:
        """Run against the paper broker account."""
        self._run_trading(TradingMode.PAPER)

    def run_live_trading(self) -> None:
        """Run against the live broker account."""
        self._run_trading(TradingMode.LIVE)

    def resolved_window(self, start: datetime | None = None, end: datetime | None = None) -> tuple[datetime, datetime]:
        """The backtest window: each bound as given, else `parameters["backtesting_start"/"backtesting_end"]`, else the class attribute.

        A bound of `None` counts as not given. `run_backtesting` and the strategies that need the window before it runs (a
        universe pre-step, a no-look-ahead cutoff) all read it here, so they cannot disagree about which window is simulated.
        """
        resolved_start = start if start is not None else self.parameters.get("backtesting_start", self.backtesting_start)
        resolved_end = end if end is not None else self.parameters.get("backtesting_end", self.backtesting_end)
        if resolved_start is None or resolved_end is None:
            raise ConfigurationError("run_backtesting needs start/end, either as arguments or as backtesting_start/backtesting_end class attributes")
        return resolved_start, resolved_end

    def run_backtesting(
        self,
        *,
        start: datetime | None = None,
        end: datetime | None = None,
        budget: Number | None = None,
        data_source: BacktestDataSource | Callable[[datetime, datetime], BacktestDataSource] | None = None,
        preload_assets: Sequence[Asset] = (),
        daily_assets: Sequence[Asset] = (),
        benchmark: str | None = None,
        timestep: str = "day",
        fees: TradingFeeFactory | None = None,
        slippage: Number | None = None,
        risk_free_rate: float = 0.0,
        warmup_trading_days: int | None = None,
        news_source: NewsProvider | None = None,
        agent_telemetry: bool = True,
    ) -> BacktestResult:
        """Run this strategy against simulated time and simulated fills.

        `start`, `end`, `budget`, `benchmark`, `slippage` and `warmup_trading_days` resolve as: the argument, then
        `self.parameters` (`backtesting_start`, `backtesting_end`, `budget`, `benchmark_symbol`, `slippage`,
        `warmup_trading_days`), then the class attributes `backtesting_start`/`backtesting_end`/`budget`/
        `benchmark_symbol`/`backtesting_slippage` (warmup: 0).

        Args:
            start: first simulated datetime (inclusive)
            end: last simulated datetime (inclusive)
            budget: starting cash for the backtest
            data_source: source of historical market data. One of:
                - omitted/`None` -- defaults to `YahooBacktestData`, constructed with
                  the warmup-widened `[start, end]` window described below.
                - a class/callable taking `(start, end)` -- called with that same
                  widened window, e.g. `data_source=YahooBacktestData` or
                  `data_source=AlpacaBacktestData` (both default their remaining
                  constructor args -- Alpaca's client/trading_client are built from
                  `AlpacaCredentials.for_data()` (`ALPACA_DATA_*`) when omitted).
                - an already-built `BacktestDataSource` instance -- used as given,
                  NOT widened for warmup (construct it with your own window first).
                No on-disk cache by default -- wrap the result in
                `backtesting.CachedDataSource` for repeat runs.
            preload_assets: extra assets (e.g. a strategy's universe) to batch-fetch
                up front alongside the benchmark, in the same warmup-widened
                `load(...)` call `run_backtest` already makes -- avoids a strategy
                having to construct and preload its own data source just to avoid
                the per-ticker lazy-fetch path.
            daily_assets: assets whose daily bars the strategy reads, with as much history before `start` as the
                benchmark gets (`DAILY_WARMUP_FLOOR` sessions). A minute run loads them with the benchmark in one daily
                `load(...)` (its data source otherwise begins at `start`, so a daily read would have no history); a daily
                run adds them to `preload_assets`. Only for symbols known up front: one picked per session is read lazily.
            benchmark: symbol to use for the backtest's benchmark performance (e.g SPY)
            timestep: "minute" or "day" bars for the backtest
            fees: the broker fee model (`brokers/fees.py`) charged on every fill -- different
                for buys and sells, per order. Defaults to `TradingFeeFactory.from_env()`: the
                broker named by `BROKER` in the backtest env file (Alpaca when unset).
            slippage: per-trade slippage (default 5 bps, `backtesting_slippage`)
            risk_free_rate: annualized risk-free rate (default 0.0) for Sharpe ratio calculation. The annual rate we get by placing the money.
            warmup_trading_days: (default `parameters["warmup_trading_days"]`, else 0) extra trading days of history to make available before
                `start` so a strategy's indicators aren't starved near `backtesting_start`.
                Computed once, here, via `backtesting.warmup.warmup_calendar_days`, and used both
                to construct a `data_source` class/callable and to widen `run_backtest`'s own eager
                preload call -- an explicit `data_source` instance is used as given and is not
                widened by this method. With `timestep="day"` the warmup is raised to at least
                `DAILY_WARMUP_FLOOR` (283). For any other timestep it is NOT raised (that would
                widen every minute download); instead the benchmark's daily frame alone is
                preloaded over that window. (The market regime reads Yahoo on its own and needs neither.)
            news_source: where the news tool gets historical news (a `NewsProvider`). Defaults to the
                GDELT cache before 2026-04-29 and an Alpaca provider (built lazily from `ALPACA_NEWS_*`) from then on
                (`backtesting/news.py`); the tool's own
                `strategy.clock.now()` cutoff still applies, so no future article leaks.
            agent_telemetry: record every LLM call (tokens, latency, tool calls) -- per-agent totals go to
                `settings.json["agents"]` and each call to `memory/<strategy>/backtesting/llm_stats.sqlite`,
                which is wiped when the run starts (default `True`).
        """
        from trading_agent_framework.backtesting.data.base import BacktestDataSource as _BacktestDataSource
        from trading_agent_framework.backtesting.data.yahoo import YahooBacktestData
        from trading_agent_framework.backtesting.runner import run_backtest
        from trading_agent_framework.backtesting.warmup import warmup_calendar_days

        resolved_start, resolved_end = self.resolved_window(start, end)
        resolved_budget = _to_decimal(budget if budget is not None else self.parameters.get("budget", self.budget))
        resolved_benchmark = benchmark or self.parameters.get("benchmark_symbol", self.benchmark_symbol)
        resolved_slippage = _to_decimal(slippage if slippage is not None else self.parameters.get("slippage", self.backtesting_slippage))
        warmup = warmup_trading_days if warmup_trading_days is not None else self.parameters.get("warmup_trading_days", 0)
        resolved_fees = fees if fees is not None else TradingFeeFactory.from_env()  # before any data source is built: a bad BROKER fails fast
        # Daily runs: the warmup itself is raised to `DAILY_WARMUP_FLOOR`. Other timesteps: raising it would widen
        # every minute download, so the warmup stays as asked and only the benchmark's daily frame is preloaded.
        resolved_warmup = max(warmup, DAILY_WARMUP_FLOOR) if timestep == "day" else warmup
        warmup_start = resolved_start - timedelta(days=warmup_calendar_days(resolved_warmup))
        if data_source is None:
            resolved_source = YahooBacktestData(warmup_start, resolved_end)
        elif isinstance(data_source, _BacktestDataSource):
            resolved_source = data_source
        else:
            resolved_source = data_source(warmup_start, resolved_end)
        if timestep == "day":
            preload_assets = [*preload_assets, *daily_assets]
        else:
            floor_start = resolved_start - timedelta(days=warmup_calendar_days(DAILY_WARMUP_FLOOR))
            daily = dict.fromkeys([Asset(resolved_benchmark), *daily_assets])  # the benchmark once, in order
            resolved_source.load(list(daily), floor_start, resolved_end, "day")
        return run_backtest(
            self,
            start=resolved_start,
            end=resolved_end,
            budget=resolved_budget,
            data_source=resolved_source,
            preload_assets=preload_assets,
            benchmark=resolved_benchmark,
            timestep=timestep,
            fees=resolved_fees,
            slippage=resolved_slippage,
            risk_free_rate=risk_free_rate,
            warmup_trading_days=resolved_warmup,
            news_source=news_source,
            agent_telemetry=agent_telemetry,
        )

    def _run_trading(self, mode: TradingMode) -> None:
        """Run the live or paper loop, refusing a mode that does not match the broker account."""
        if self.broker.is_paper != (mode is TradingMode.PAPER):
            account_kind = "paper" if self.broker.is_paper else "live"
            raise ConfigurationError(f"Refusing to run strategy {self.name!r} in {mode} mode against a {account_kind} broker account")
        self.trading_mode = mode
        log_file = setup_strategy_logging(self.name, mode, project_root=self.project_root)
        self.run_id = log_file.parent.name
        self._log_startup_banner(mode, log_file)
        self.executor.run()

    def _log_startup_banner(self, mode: TradingMode, log_file: Path) -> None:
        """Log the run header: mode, log directory, account kind, parameters and market state."""
        self.log_info(f"======== {mode.value.upper()} TRADING MODE ========")
        self.log_info(f"Logs will be saved to: {log_file.parent}")
        self.log_info(f"Broker account: {'PAPER' if self.broker.is_paper else 'LIVE'}")
        self.log_info(f"Parameters: {dict(self.parameters)}")
        self._log_market_conditions()
        try:
            self.log_info(f"Initial cash: {self.get_cash()}")
            for position in self.get_positions():
                self.log_info(f"Position: {position.quantity} {position.asset}")
        except BrokerError as exc:
            self.log_warning(f"Could not fetch account/position info: {exc}")

    def _log_market_conditions(self) -> None:
        """Log the next market session, or a warning when the calendar is unavailable."""
        try:
            session = self.clock.next_session()
        except BrokerError as exc:
            self.log_warning(f"Market calendar unavailable: {exc}")
            return
        if session is None:
            self.log_warning("No upcoming market session")
            return
        now = self.clock.now()
        if session.open > now:
            self.log_info(f"{_format_duration(session.open - now)} until market opens")
        else:
            self.log_info("Market is open")
        self.log_info(f"{_format_duration(session.close - now)} until market closes")
