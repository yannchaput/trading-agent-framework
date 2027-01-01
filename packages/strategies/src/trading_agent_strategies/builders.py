"""Strategy builders: one per CLI strategy name, registered as `trading_agent_framework.strategies` entry points.

Each builder takes `(broker, mode, parameters)` and returns the strategy, or None (with a warning) when a universe file it needs is missing.
"""

import logging
from collections.abc import Callable, Mapping
from typing import Any

from trading_agent_framework.backtesting.time_window import PredefinedWindow, backtest_window
from trading_agent_framework.brokers.base import Broker
from trading_agent_framework.config.env import TradingMode
from trading_agent_framework.core import Strategy
from trading_agent_strategies.bill_ackman import BillAckmanStrategy
from trading_agent_strategies.bull_bear import BullBearStrategy
from trading_agent_strategies.common.all_stocks.build import LIVE_FILE
from trading_agent_strategies.common.batch_us_stock_universe import default_output_dir
from trading_agent_strategies.congress_trades import CongressTradesStrategy
from trading_agent_strategies.cross_momentum import CrossMomentumStrategy
from trading_agent_strategies.cross_momentum.utils import load_cross_momentum_universe
from trading_agent_strategies.diamonds import DiamondsStrategy
from trading_agent_strategies.earnings_drift import EarningsDriftStrategy
from trading_agent_strategies.earnings_drift.parameters import DriftParams
from trading_agent_strategies.earnings_open import EarningsOpenStrategy
from trading_agent_strategies.fallout_defensive_swing import FalloutDefensiveSwingStrategy
from trading_agent_strategies.fallout_defensive_swing_leveraged import FalloutDefensiveSwingLeveragedStrategy
from trading_agent_strategies.insider_trades import InsiderTradesStrategy
from trading_agent_strategies.news_builtin import NewsBinaryStrategy
from trading_agent_strategies.orb import OrbStrategy
from trading_agent_strategies.ray_dalio import RayDalioStrategy
from trading_agent_strategies.release_rank import ReleaseRankStrategy
from trading_agent_strategies.sector_pods import SectorPodsStrategy
from trading_agent_strategies.vwap_pullback import VwapPullbackStrategy

logger = logging.getLogger(__name__)


def _build_with_universe(strategy_class: Callable[..., Strategy], broker: Broker, mode: TradingMode, *, point_in_time: bool = False, **kwargs: Any) -> Strategy | None:
    """Build a strategy that trades the shared stock universe; None (with a warning) when its file is missing.

    `point_in_time` opts a strategy in to the universe history: in a backtest it is built with no universe at all, and
    its `run_backtesting` loads the history (today's file, which holds today's winners, is never read). Paper/live,
    and every strategy that does not opt in, keep the file.
    """
    if point_in_time and mode is TradingMode.BACKTESTING:
        return strategy_class(broker=broker, mode=mode, **kwargs)
    universe = load_cross_momentum_universe()
    if not universe:
        logger.warning("Universe file not found — run `uv run batch-universe` before executing this strategy.")
        return None
    return strategy_class(broker=broker, mode=mode, universe=universe, **kwargs)


def _build_with_stock_list(strategy_class: Callable[..., Strategy], broker: Broker, mode: TradingMode, parameters: Mapping[str, Any]) -> Strategy | None:
    """Build a strategy that trades all stocks; None (with a warning) in paper/live while their list was never built."""
    if mode is not TradingMode.BACKTESTING and not (default_output_dir() / LIVE_FILE).exists():
        logger.warning("Stock list not found — run `uv run batch-universe --all-stocks` before executing this strategy.")
        return None
    return strategy_class(broker=broker, mode=mode, parameters=parameters)


def build_cross_momentum(broker: Broker, mode: TradingMode, parameters: Mapping[str, Any]) -> Strategy | None:
    """Build the cross-momentum strategy over the point-in-time universe."""
    return _build_with_universe(CrossMomentumStrategy, broker, mode, point_in_time=True, parameters=parameters)


def build_news_binary(broker: Broker, mode: TradingMode, parameters: Mapping[str, Any]) -> Strategy | None:
    """Build the news-binary strategy."""
    return NewsBinaryStrategy(broker=broker, mode=mode, parameters=parameters)


def build_vwap_pullback_continuation(broker: Broker, mode: TradingMode, parameters: Mapping[str, Any]) -> Strategy | None:
    """Build the VWAP-pullback strategy over the universe."""
    return _build_with_universe(VwapPullbackStrategy, broker, mode, parameters=parameters)


def build_bill_ackman(broker: Broker, mode: TradingMode, parameters: Mapping[str, Any]) -> Strategy | None:
    """Build the Bill Ackman strategy over the universe."""
    return _build_with_universe(BillAckmanStrategy, broker, mode, parameters=parameters)


def build_bull_bear(broker: Broker, mode: TradingMode, parameters: Mapping[str, Any]) -> Strategy | None:
    """Build the bull/bear strategy over the point-in-time universe."""
    return _build_with_universe(BullBearStrategy, broker, mode, point_in_time=True, parameters=parameters)


def build_release_rank(broker: Broker, mode: TradingMode, parameters: Mapping[str, Any]) -> Strategy | None:
    """Build the release-rank strategy over the point-in-time universe."""
    return _build_with_universe(ReleaseRankStrategy, broker, mode, point_in_time=True, parameters=parameters)


def build_diamonds_in_the_rough(broker: Broker, mode: TradingMode, parameters: Mapping[str, Any]) -> Strategy | None:
    """Build the diamonds strategy over all stocks."""
    return _build_with_stock_list(DiamondsStrategy, broker, mode, parameters)


def build_orb(broker: Broker, mode: TradingMode, parameters: Mapping[str, Any]) -> Strategy | None:
    """Build the opening range breakout strategy over all stocks."""
    return _build_with_stock_list(OrbStrategy, broker, mode, parameters)


def build_earnings_open(broker: Broker, mode: TradingMode, parameters: Mapping[str, Any]) -> Strategy | None:
    """Build the strategy of the opening after earnings over all stocks."""
    return _build_with_stock_list(EarningsOpenStrategy, broker, mode, parameters)


def build_ray_dalio(broker: Broker, mode: TradingMode, parameters: Mapping[str, Any]) -> Strategy | None:
    """Build the ray_dalio strategy (a fixed macro ETF universe: no universe file)."""
    return RayDalioStrategy(broker=broker, mode=mode, parameters=parameters)


def build_sector_pods(broker: Broker, mode: TradingMode, parameters: Mapping[str, Any]) -> Strategy | None:
    """Build the sector-pods strategy (a fixed ETF universe: no universe file)."""
    return SectorPodsStrategy(broker=broker, mode=mode, parameters=parameters)


def build_fallout_defensive_swing(broker: Broker, mode: TradingMode, parameters: Mapping[str, Any]) -> Strategy | None:
    """Build the fallout_defensive_swing strategy (a fixed ETF mix: no universe file)."""
    return FalloutDefensiveSwingStrategy(broker=broker, mode=mode, parameters=parameters)


def build_fallout_defensive_swing_leveraged(broker: Broker, mode: TradingMode, parameters: Mapping[str, Any]) -> Strategy | None:
    """Build the fallout_defensive_swing_leveraged strategy (fixed index ETFs: no universe file)."""
    return FalloutDefensiveSwingLeveragedStrategy(broker=broker, mode=mode, parameters=parameters)


def build_congress_trades(broker: Broker, mode: TradingMode, parameters: Mapping[str, Any]) -> Strategy | None:
    """Build the congress-trades strategy."""
    return CongressTradesStrategy(broker=broker, mode=mode, parameters=parameters)


def build_insider_trades(broker: Broker, mode: TradingMode, parameters: Mapping[str, Any]) -> Strategy | None:
    """Build the insider-trades strategy."""
    return InsiderTradesStrategy(broker=broker, mode=mode, parameters=parameters)


def build_earnings_drift(broker: Broker, mode: TradingMode, parameters: Mapping[str, Any]) -> Strategy | None:
    """Build the earnings-drift strategy over the universe."""
    return _build_with_universe(EarningsDriftStrategy, broker, mode, parameters=parameters)


def build_earnings_drift_baseline(broker: Broker, mode: TradingMode, parameters: Mapping[str, Any]) -> Strategy | None:
    """The code-only baseline over 5 years: every gated candidate, the default trail, no LLM."""
    start, end = backtest_window(PredefinedWindow.YEAR)
    return _build_with_universe(
        EarningsDriftStrategy,
        broker,
        mode,
        settings=DriftParams(agent_enabled=False),
        parameters={"backtesting_start": start, "backtesting_end": end, **parameters},
    )
