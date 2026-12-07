from datetime import datetime
from importlib.metadata import EntryPoint
from types import SimpleNamespace
from typing import Any

import pytest

from trading_agent_framework.backtesting.time_window import PredefinedWindow, backtest_window
from trading_agent_framework.config.env import TradingMode
from trading_agent_framework.utils import strategy_factory
from trading_agent_framework.utils.clock import MARKET_TZ
from trading_agent_framework.utils.errors import ConfigurationError
from trading_agent_framework.utils.strategy_factory import STRATEGY_ENTRY_POINT_GROUP, available_strategies, build_strategy

BROKER: Any = object()  # the fake builders below never touch it


def _entry_point(name: str, value: str = "no_such_module:build") -> EntryPoint:
    return EntryPoint(name=name, value=value, group=STRATEGY_ENTRY_POINT_GROUP)


def _install(monkeypatch: pytest.MonkeyPatch, *entry_points: EntryPoint) -> None:
    monkeypatch.setattr(strategy_factory, "entry_points", lambda group: list(entry_points))


def test_available_strategies_lists_names_without_importing_anything(monkeypatch: pytest.MonkeyPatch) -> None:
    _install(monkeypatch, _entry_point("bull_bear"), _entry_point("ray_dalio"))

    assert list(available_strategies()) == ["bull_bear", "ray_dalio"]


def test_the_same_registration_twice_is_not_an_error(monkeypatch: pytest.MonkeyPatch) -> None:
    _install(monkeypatch, _entry_point("bull_bear", "a:build"), _entry_point("bull_bear", "a:build"))

    assert list(available_strategies()) == ["bull_bear"]


def test_two_targets_for_one_name_is_an_error(monkeypatch: pytest.MonkeyPatch) -> None:
    _install(monkeypatch, _entry_point("bull_bear", "a:build"), _entry_point("bull_bear", "b:build"))

    with pytest.raises(ConfigurationError, match="bull_bear"):
        available_strategies()


def _available(monkeypatch: pytest.MonkeyPatch, **loaders: Any) -> None:
    """Replace the installed strategies by fake entry points whose `load()` is the given callable."""
    monkeypatch.setattr(strategy_factory, "available_strategies", lambda: {name: SimpleNamespace(load=load) for name, load in loaders.items()})


def test_build_strategy_calls_the_builder_with_the_window_parameters(monkeypatch: pytest.MonkeyPatch) -> None:
    seen: list[dict[str, Any]] = []

    def build(broker: object, mode: TradingMode, parameters: dict[str, Any]) -> None:
        seen.append(dict(parameters))

    _available(monkeypatch, demo=lambda: build)

    assert build_strategy("demo", BROKER, TradingMode.BACKTESTING) is None
    assert build_strategy("demo", BROKER, TradingMode.BACKTESTING, PredefinedWindow.MONTH) is None
    start, end = backtest_window(PredefinedWindow.MONTH)
    assert seen == [{}, {"backtesting_start": start, "backtesting_end": end}]


def test_build_strategy_takes_explicit_dates_as_the_window(monkeypatch: pytest.MonkeyPatch) -> None:
    seen: list[dict[str, Any]] = []
    _available(monkeypatch, demo=lambda: lambda broker, mode, parameters: seen.append(dict(parameters)))
    window = (datetime(2024, 9, 2, tzinfo=MARKET_TZ), datetime(2026, 11, 14, tzinfo=MARKET_TZ))

    build_strategy("demo", BROKER, TradingMode.BACKTESTING, window)

    assert seen == [{"backtesting_start": window[0], "backtesting_end": window[1]}]


def test_no_strategies_installed_raises_with_the_install_hint(monkeypatch: pytest.MonkeyPatch) -> None:
    _available(monkeypatch)

    with pytest.raises(ConfigurationError, match="uv sync --package trading-agent-strategies"):
        build_strategy("bull_bear", BROKER, TradingMode.BACKTESTING)


def test_an_unknown_name_raises(monkeypatch: pytest.MonkeyPatch) -> None:
    _available(monkeypatch, demo=lambda: None)

    with pytest.raises(ConfigurationError, match="Invalid strategy name: nope"):
        build_strategy("nope", BROKER, TradingMode.BACKTESTING)


def test_a_strategy_that_fails_to_import_raises_naming_it(monkeypatch: pytest.MonkeyPatch) -> None:
    def broken() -> None:
        raise ImportError("No module named 'pypdf'")

    _available(monkeypatch, demo=broken)

    with pytest.raises(ConfigurationError, match="demo.*pypdf"):
        build_strategy("demo", BROKER, TradingMode.BACKTESTING)
