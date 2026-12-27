"""ReleaseRankStrategy: hold the 10 strongest momentum stocks whose latest earnings release reads best.

Once a week, on Tuesday at 12:00 ET, code ranks the universe by cross_momentum's score, five agents label the earnings
releases of the 30 strongest stocks, and code holds the 10 best scores with equal weights. No agent places an order.
See docs/superpowers/specs/2026-12-26-release-rank-replay-design.md.
"""

from __future__ import annotations

from collections.abc import Sequence
from datetime import date, timedelta
from functools import partial
from typing import TYPE_CHECKING, Any

from trading_agent_framework.agents.config import LLMCredentials
from trading_agent_framework.backtesting.data.yahoo_daily_bars import BarsSource, YahooDailyBars
from trading_agent_framework.backtesting.time_window import PredefinedWindow, backtest_window
from trading_agent_framework.brokers.base import Broker
from trading_agent_framework.config.env import TradingMode
from trading_agent_framework.entities.asset import Asset
from trading_agent_framework.fundamentals.edgar_client import default_client
from trading_agent_framework.utils.clock import MARKET_TZ
from trading_agent_framework.utils.errors import ConfigurationError, FatalStrategyError
from trading_agent_strategies.common.all_stocks.build import ensure_universe_history, universe_parameters
from trading_agent_strategies.common.all_stocks.data import AllStocksBacktestData
from trading_agent_strategies.common.all_stocks.sec_records import past_records
from trading_agent_strategies.common.daily_bars import DailyBars, GateBars, YahooBars
from trading_agent_strategies.common.order_logging import OrderLoggingStrategy
from trading_agent_strategies.common.rebalancer import Rebalancer
from trading_agent_strategies.common.run_log import RunLog
from trading_agent_strategies.common.sessions import parse_rebalance_time
from trading_agent_strategies.common.universe_history import UniverseHistory, market_day, month_universe, window_symbols
from trading_agent_strategies.cross_momentum.parameters import CONFIG
from trading_agent_strategies.release_rank.parameters import ReleaseRankParams
from trading_agent_strategies.release_rank.prompts import PROMPT_VERSION
from trading_agent_strategies.release_rank.release_graph import ReleaseGraph
from trading_agent_strategies.release_rank.releases import ReleaseSource
from trading_agent_strategies.release_rank.review_graph import ReleaseRankReview
from trading_agent_strategies.release_rank.store import ScoreStore, StateStore

if TYPE_CHECKING:
    from trading_agent_framework.backtesting.runner import BacktestResult


class ReleaseRankStrategy(OrderLoggingStrategy):
    """One review a week (`ReleaseRankReview`); every other session does nothing."""

    sleeptime = "1D"

    parameters = {
        "backtesting_start": backtest_window(PredefinedWindow.BI_YEAR_LATEST)[0],
        "backtesting_end": backtest_window(PredefinedWindow.BI_YEAR_LATEST)[1],
        "benchmark_symbol": "SPY",
        "warmup_trading_days": 300,  # the 12-month return needs 274 completed sessions, as cross_momentum
        "budget": 10000,
    }

    def __init__(
        self,
        broker: Broker,
        *,
        mode: TradingMode = TradingMode.PAPER,
        universe: Sequence[str] = (),
        settings: ReleaseRankParams | None = None,
        bars_source: BarsSource | None = None,
        **kwargs: Any,
    ) -> None:
        """Create the strategy.

        Args:
            broker: Broker the strategy trades through.
            mode: Trading mode.
            universe: The stocks ranked in paper and live; a backtest uses the list of each month instead.
            settings: The settings; the defaults when omitted.
            bars_source: Daily bars for paper and live (injected in tests); Yahoo when omitted.
            **kwargs: Passed on to `Strategy`.
        """
        super().__init__(broker, mode=mode, **kwargs)
        self.settings = settings or ReleaseRankParams()
        if not universe and self.trading_mode is not TradingMode.BACKTESTING:
            raise ConfigurationError("ReleaseRankStrategy needs a universe in paper and live trading (run `uv run batch-universe`)")
        # Recorded in settings.json, so runs with other settings can be told apart.
        self.parameters = {
            **self.parameters,
            "shortlist_size": self.settings.shortlist_size,
            "book_size": self.settings.book_size,
            "keep_rank": self.settings.keep_rank,
            "stock_weight": self.settings.stock_weight,
            "prompt_version": PROMPT_VERSION,
        }
        self.iteration_start_time = parse_rebalance_time(self.settings.rebalance_time)
        self.universe = [symbol for symbol in universe if symbol != self.settings.parking_symbol]
        self._history: UniverseHistory | None = None  # the monthly lists of a backtest, set by `run_backtesting`
        self._bars_source = bars_source
        self.review: ReleaseRankReview | None = None

    # --- lifecycle -------------------------------------------------------------------------------

    def initialize(self) -> None:
        """Build the agents and the weekly review; a missing setting stops the strategy here rather than every week."""
        try:
            self.review = self._build_review()
        except ConfigurationError as exc:
            raise FatalStrategyError(str(exc)) from exc
        self.log_info(f"ReleaseRankStrategy initialized: review on weekday {self.settings.rebalance_weekday} at {self.iteration_start_time}")

    def on_trading_iteration(self) -> None:
        """Run the weekly review on its day. A backtest stops when too many in a row were abandoned (a dead server)."""
        if self.review is None:
            raise FatalStrategyError("ReleaseRankStrategy.on_trading_iteration ran before initialize() built the review")
        if self._today().weekday() != self.settings.rebalance_weekday or self.review.completed_today():
            return
        outcome = self.review.run()
        if self.is_backtesting and outcome.abandoned_streak >= self.settings.max_consecutive_abandoned:
            raise FatalStrategyError(f"{outcome.abandoned_streak} reviews abandoned in a row, aborting the backtest (see the log for the stage and the error)")

    def run_backtesting(self, **overrides: Any) -> BacktestResult:
        """Backtest on the stocks as they were listed each month, delisted ones included, and their cached daily bars."""
        start, end = self.resolved_window(overrides.get("start"), overrides.get("end"))
        stocks = ensure_universe_history(market_day(start), market_day(end))
        self._history = stocks.history
        self.parameters["universe"] = universe_parameters(stocks)
        records = past_records(default_client(self.project_root), market_day(start), market_day(end), stocks)
        parking, benchmark = self.settings.parking_symbol, overrides.get("benchmark", self.parameters["benchmark_symbol"])
        symbols = [*window_symbols(stocks.history, start, end, exclude={parking}), parking, benchmark]
        defaults: dict[str, Any] = {
            "data_source": partial(AllStocksBacktestData, stocks=stocks, records=records),
            "preload_assets": [Asset(symbol=symbol) for symbol in dict.fromkeys(symbols)],
            "timestep": "day",
            "agent_telemetry": True,
        }
        return super().run_backtesting(**{**defaults, **overrides})

    # --- the parts of the review -----------------------------------------------------------------

    def _build_review(self) -> ReleaseRankReview:
        params = self.settings
        releases = ReleaseSource(default_client(self.project_root), company_id=self.broker.company_id, max_age=timedelta(days=params.max_release_age_days))
        scores = ScoreStore(self.project_root / "cache" / "release_rank" / "scores.jsonl", model=LLMCredentials.from_env().default_model, prompts=PROMPT_VERSION)
        return ReleaseRankReview(
            strategy=self,
            params=params,
            state=StateStore(self.state_file("release_rank"), fresh=self.is_backtesting),
            log=RunLog(self.run_file("reviews.jsonl"), what="review log"),
            rebalancer=Rebalancer(self, params),
            universe_on=self._universe_on,
            bars=self._daily_bars(),
            momentum=CONFIG,
            release_of=releases.newest,
            score=ReleaseGraph(self.agents, params).score,
            scores=scores,
        )

    def _today(self) -> date:
        return self.clock.now().astimezone(MARKET_TZ).date()

    def _universe_on(self, day: date) -> list[str]:
        """The stocks to rank on `day`: the list of its month in a backtest, `universe` otherwise."""
        if self._history is None:
            return self.universe
        return month_universe(self._history, day, exclude={self.settings.parking_symbol})

    def _daily_bars(self) -> DailyBars:
        """The backtest's own bars, or one Yahoo batch per review in paper and live."""
        if self.is_backtesting:
            return GateBars(lambda symbol, length: self.get_historical_prices(symbol, length, "day"), today=self._today, warn=self._warn)
        return YahooBars(
            self._bars_source or YahooDailyBars(),
            today=self._today,
            sleep=self.sleep,
            warn=self._warn,
            retry_delays=self.settings.yahoo_retry_delays,
            min_coverage=self.settings.min_yahoo_coverage,
        )

    def _warn(self, message: str) -> None:
        self.log_warning(message)
