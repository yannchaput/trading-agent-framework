"""Create a strategy instance from its name: the strategies are found through the `trading_agent_framework.strategies` entry points."""

from collections.abc import Callable, Mapping
from datetime import datetime
from importlib.metadata import EntryPoint, entry_points
from typing import Any

from trading_agent_framework.backtesting.time_window import PredefinedWindow, backtest_window
from trading_agent_framework.brokers.base import Broker
from trading_agent_framework.config.env import TradingMode
from trading_agent_framework.core import Strategy
from trading_agent_framework.utils.errors import ConfigurationError

StrategyBuilder = Callable[[Broker, TradingMode, Mapping[str, Any]], Strategy | None]

STRATEGY_ENTRY_POINT_GROUP = "trading_agent_framework.strategies"
NO_STRATEGIES_MESSAGE = "no strategies installed: run uv sync --package trading-agent-strategies"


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


def build_strategy(name: str, broker: Broker, mode: TradingMode, window: PredefinedWindow | tuple[datetime, datetime] | None = None) -> Strategy | None:
    """Build a strategy instance from a strategy name, Broker and trading mode.

    Args:
        name (str): The strategy name, as registered in the entry-point group.
        broker (Broker): The broker instance.
        mode (TradingMode): The trading mode.
        window (PredefinedWindow | tuple[datetime, datetime] | None): Backtest window, or explicit (start, end), replacing the strategy's own
            default; None keeps the default.

    Returns:
        Strategy | None: The strategy instance, or None if it needs a universe file that does not exist.

    Raises:
        ConfigurationError: No strategy is installed, the name is unknown, or the strategy's module fails to import.
    """
    strategies = available_strategies()
    if not strategies:
        raise ConfigurationError(NO_STRATEGIES_MESSAGE)
    if name not in strategies:
        raise ConfigurationError(f"Invalid strategy name: {name}")
    try:
        builder: StrategyBuilder = strategies[name].load()
    except ImportError as exc:
        raise ConfigurationError(f"strategy {name} failed to load: {exc}") from exc
    parameters: dict[str, Any] = {}
    if window is not None:
        parameters["backtesting_start"], parameters["backtesting_end"] = window if isinstance(window, tuple) else backtest_window(window)
    return builder(broker, mode, parameters)
