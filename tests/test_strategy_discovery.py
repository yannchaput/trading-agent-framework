from importlib.metadata import EntryPoint

import pytest

from trading_agent_framework.utils import strategy_factory
from trading_agent_framework.utils.errors import ConfigurationError
from trading_agent_framework.utils.strategy_factory import STRATEGY_ENTRY_POINT_GROUP, available_strategies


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
