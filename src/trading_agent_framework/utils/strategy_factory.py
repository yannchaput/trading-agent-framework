"""A module to create a strategy instance from a strategy name and parameters."""

import logging
from collections.abc import Callable, Mapping
from enum import StrEnum, auto
from importlib.metadata import EntryPoint, entry_points
from typing import Any

from trading_agent_framework.backtesting.time_window import PredefinedWindow, backtest_window
from trading_agent_framework.brokers.base import Broker
from trading_agent_framework.config.env import TradingMode
from trading_agent_framework.core import Strategy
from trading_agent_framework.utils.errors import ConfigurationError
from trading_agent_strategies.bill_ackman import BillAckmanStrategy
from trading_agent_strategies.bull_bear import BullBearStrategy
from trading_agent_strategies.congress_trades import CongressTradesStrategy
from trading_agent_strategies.cross_momentum import CrossMomentumStrategy
from trading_agent_strategies.cross_momentum.utils import load_cross_momentum_universe
from trading_agent_strategies.earnings_drift import EarningsDriftStrategy
from trading_agent_strategies.earnings_drift.parameters import DriftParams
from trading_agent_strategies.fallout_defensive_swing import FalloutDefensiveSwingStrategy
from trading_agent_strategies.insider_trades import InsiderTradesStrategy
from trading_agent_strategies.news_builtin import NewsBinaryStrategy
from trading_agent_strategies.ray_dalio import RayDalioStrategy
from trading_agent_strategies.sector_pods import SectorPodsStrategy
from trading_agent_strategies.vwap_pullback import VwapPullbackStrategy

StrategyBuilder = Callable[[Broker, TradingMode, Mapping[str, Any]], Strategy | None]

STRATEGY_ENTRY_POINT_GROUP = "trading_agent_framework.strategies"

logger = logging.getLogger(__name__)


def available_strategies() -> dict[str, EntryPoint]:
    """Map each installed strategy name to its entry point, importing nothing.

    Returns:
        dict[str, EntryPoint]: The entry points of the `trading_agent_framework.strategies` group by strategy name.

    Raises:
        ConfigurationError: A name is registered twice with different targets (the same registration twice is fine).
    """
    found: dict[str, EntryPoint] = {}
    for entry_point in entry_points(group=STRATEGY_ENTRY_POINT_GROUP):
        if found.setdefault(entry_point.name, entry_point) != entry_point:
            raise ConfigurationError(f"strategy {entry_point.name!r} is registered twice with different targets: {found[entry_point.name].value} and {entry_point.value}")
    return found


class Strategies(StrEnum):
    """Names of the strategies that can be started from the command line."""

    BILL_ACKMAN = auto()
    BULL_BEAR = auto()
    CONGRESS_TRADES = auto()
    CROSS_MOMENTUM = auto()
    EARNINGS_DRIFT = auto()
    EARNINGS_DRIFT_BASELINE = auto()
    FALLOUT_DEFENSIVE_SWING = auto()
    INSIDER_TRADES = auto()
    NEWS_BINARY = auto()
    RAY_DALIO = auto()
    SECTOR_PODS = auto()
    VWAP_PULLBACK_CONTINUATION = auto()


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


def _build_cross_momentum(broker: Broker, mode: TradingMode, parameters: Mapping[str, Any]) -> Strategy | None:
    """Build the cross-momentum strategy over the point-in-time universe."""
    return _build_with_universe(CrossMomentumStrategy, broker, mode, point_in_time=True, parameters=parameters)


def _build_news_binary(broker: Broker, mode: TradingMode, parameters: Mapping[str, Any]) -> Strategy | None:
    """Build the news-binary strategy."""
    return NewsBinaryStrategy(broker=broker, mode=mode, parameters=parameters)


def _build_vwap_pullback(broker: Broker, mode: TradingMode, parameters: Mapping[str, Any]) -> Strategy | None:
    """Build the VWAP-pullback strategy over the universe."""
    return _build_with_universe(VwapPullbackStrategy, broker, mode, parameters=parameters)


def _build_bill_ackman(broker: Broker, mode: TradingMode, parameters: Mapping[str, Any]) -> Strategy | None:
    """Build the Bill Ackman strategy over the universe."""
    return _build_with_universe(BillAckmanStrategy, broker, mode, parameters=parameters)


def _build_bull_bear(broker: Broker, mode: TradingMode, parameters: Mapping[str, Any]) -> Strategy | None:
    """Build the bull/bear strategy over the point-in-time universe."""
    return _build_with_universe(BullBearStrategy, broker, mode, point_in_time=True, parameters=parameters)


def _build_ray_dalio(broker: Broker, mode: TradingMode, parameters: Mapping[str, Any]) -> Strategy | None:
    """Build the ray_dalio strategy (a fixed leveraged-ETF universe: no universe file)."""
    return RayDalioStrategy(broker=broker, mode=mode, parameters=parameters)


def _build_sector_pods(broker: Broker, mode: TradingMode, parameters: Mapping[str, Any]) -> Strategy | None:
    """Build the sector-pods strategy (a fixed ETF universe: no universe file)."""
    return SectorPodsStrategy(broker=broker, mode=mode, parameters=parameters)


def _build_fallout_defensive_swing(broker: Broker, mode: TradingMode, parameters: Mapping[str, Any]) -> Strategy | None:
    """Build the fallout_defensive_swing strategy (a fixed ETF mix: no universe file)."""
    return FalloutDefensiveSwingStrategy(broker=broker, mode=mode, parameters=parameters)


def _build_congress_trades(broker: Broker, mode: TradingMode, parameters: Mapping[str, Any]) -> Strategy | None:
    """Build the congress-trades strategy."""
    return CongressTradesStrategy(broker=broker, mode=mode, parameters=parameters)


def _build_insider_trades(broker: Broker, mode: TradingMode, parameters: Mapping[str, Any]) -> Strategy | None:
    """Build the insider-trades strategy."""
    return InsiderTradesStrategy(broker=broker, mode=mode, parameters=parameters)


def _build_earnings_drift(broker: Broker, mode: TradingMode, parameters: Mapping[str, Any]) -> Strategy | None:
    """Build the earnings-drift strategy over the universe."""
    return _build_with_universe(EarningsDriftStrategy, broker, mode, parameters=parameters)


def _build_earnings_drift_baseline(broker: Broker, mode: TradingMode, parameters: Mapping[str, Any]) -> Strategy | None:
    """The code-only baseline over 5 years: every gated candidate, the default trail, no LLM."""
    start, end = backtest_window(PredefinedWindow.YEAR)
    return _build_with_universe(
        EarningsDriftStrategy,
        broker,
        mode,
        settings=DriftParams(agent_enabled=False),
        parameters={"backtesting_start": start, "backtesting_end": end, **parameters},
    )


# Every Strategies member has a builder (pinned by a test), so build_strategy needs no "unknown" branch.
_STRATEGY_BUILDERS: dict[Strategies, StrategyBuilder] = {
    Strategies.BILL_ACKMAN: _build_bill_ackman,
    Strategies.BULL_BEAR: _build_bull_bear,
    Strategies.CONGRESS_TRADES: _build_congress_trades,
    Strategies.CROSS_MOMENTUM: _build_cross_momentum,
    Strategies.EARNINGS_DRIFT: _build_earnings_drift,
    Strategies.EARNINGS_DRIFT_BASELINE: _build_earnings_drift_baseline,
    Strategies.FALLOUT_DEFENSIVE_SWING: _build_fallout_defensive_swing,
    Strategies.INSIDER_TRADES: _build_insider_trades,
    Strategies.NEWS_BINARY: _build_news_binary,
    Strategies.RAY_DALIO: _build_ray_dalio,
    Strategies.SECTOR_PODS: _build_sector_pods,
    Strategies.VWAP_PULLBACK_CONTINUATION: _build_vwap_pullback,
}


def build_strategy(strategy: Strategies, broker: Broker, mode: TradingMode, window: PredefinedWindow | None = None) -> Strategy | None:
    """Build a strategy instance from a strategy name, Broker and trading mode.

    Args:
        strategy (Strategies): The strategy name.
        broker (Broker): The broker instance.
        mode (TradingMode): The trading mode.
        window (PredefinedWindow | None): Backtest window replacing the strategy's own default; None keeps the default.

    Returns:
        Strategy | None: The strategy instance, or None if it needs a universe file that does not exist.
    """
    parameters: dict[str, Any] = {}
    if window is not None:
        parameters["backtesting_start"], parameters["backtesting_end"] = backtest_window(window)
    return _STRATEGY_BUILDERS[strategy](broker, mode, parameters)
