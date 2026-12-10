from __future__ import annotations

import json
import os
from collections.abc import Mapping
from pathlib import Path

import pytest
from tests.fakes import FakeBroker, FakeClock, FakeTradingClient, et, make_alpaca_account

from trading_agent_framework.brokers.alpaca.broker import AlpacaBroker
from trading_agent_framework.brokers.base import Broker
from trading_agent_framework.brokers.janus.broker import JanusBroker
from trading_agent_framework.brokers.janus.config import config_path
from trading_agent_framework.brokers.janus.setup import supervise
from trading_agent_framework.config.env import TradingMode
from trading_agent_framework.utils.errors import ConfigurationError

MODE = TradingMode.PAPER
KEYS = {"ALPACA_API_KEY": "janus-key", "ALPACA_API_SECRET": "janus-secret"}


def _write_config(root: Path, budgets: dict[str, int], credentials: dict[str, str] | None = KEYS) -> Path:
    path = config_path(root, MODE)
    path.parent.mkdir(parents=True, exist_ok=True)
    data: dict[str, object] = {"strategies": [{"name": name, "budget": budget} for name, budget in budgets.items()]}
    if credentials is not None:
        data["credentials"] = credentials
    path.write_text(json.dumps(data))
    return path


def _alpaca() -> AlpacaBroker:
    client = FakeTradingClient()
    client.account_response = make_alpaca_account()  # worth $25,000.25
    return AlpacaBroker("bull_bear", client, clock=FakeClock(et(2026, 12, 9, 10)))


class Builder:
    """Stands in for `build_broker`: records the env mapping it was given and returns `broker`."""

    def __init__(self, broker: Broker | None = None) -> None:
        self.broker = broker or _alpaca()
        self.envs: list[Mapping[str, str] | None] = []

    def __call__(self, env: Mapping[str, str] | None) -> Broker:
        self.envs.append(env)
        return self.broker


@pytest.mark.parametrize("budgets", [None, {"other": 1000}])
def test_supervise_standalone_returns_broker_unchanged(tmp_path: Path, budgets: dict[str, int] | None) -> None:
    if budgets is not None:
        _write_config(tmp_path, budgets)
    build = Builder()

    assert supervise(build, "bull_bear", MODE, janus=False, project_root=tmp_path) is build.broker
    assert build.envs == [None]  # the strategy's own env file


def test_supervise_standalone_ignores_janus_credentials(tmp_path: Path) -> None:
    _write_config(tmp_path, {"other": 1000}, credentials=None)
    build = Builder()

    assert supervise(build, "bull_bear", MODE, janus=False, project_root=tmp_path) is build.broker


def test_supervise_standalone_refused_when_listed(tmp_path: Path) -> None:
    path = _write_config(tmp_path, {"bull_bear": 1000})
    build = Builder()

    with pytest.raises(ConfigurationError, match=f"remove it from {path} to run it standalone"):
        supervise(build, "bull_bear", MODE, janus=False, project_root=tmp_path)
    assert build.envs == []  # refused before any broker connects


def test_supervise_standalone_refused_with_a_broken_config_names_it(tmp_path: Path) -> None:
    path = config_path(tmp_path, MODE)
    path.parent.mkdir(parents=True)
    path.write_text("{")

    with pytest.raises(ConfigurationError, match=f"Janus config {path} is broken.*standalone run reads it"):
        supervise(Builder(), "bull_bear", MODE, janus=False, project_root=tmp_path)


def test_supervise_janus_wraps_alpaca_broker(tmp_path: Path) -> None:
    config = _write_config(tmp_path, {"bull_bear": 10000, "other": 10000})
    real = _alpaca()

    broker = supervise(Builder(real), "bull_bear", MODE, janus=True, project_root=tmp_path)

    assert isinstance(broker, JanusBroker)
    try:
        assert broker.real is real
        assert broker.config == config
        assert broker.fetch_dividends == real.pull_dividends
    finally:
        broker.ledger.close()


def test_supervise_janus_builds_from_the_config_keys(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    _write_config(tmp_path, {"bull_bear": 10000})
    monkeypatch.setenv("ALPACA_API_KEY", "strategy-key")
    monkeypatch.setenv("BROKER", "tastytrade")
    monkeypatch.setenv("BROKER_API_IS_PAPER", "false")
    monkeypatch.setenv("ALPACA_DATA_API_KEY", "data-key")
    build = Builder()

    broker = supervise(build, "bull_bear", MODE, janus=True, project_root=tmp_path)
    broker.ledger.close()

    [env] = build.envs
    assert env is not None
    assert (env["ALPACA_API_KEY"], env["ALPACA_API_SECRET"]) == ("janus-key", "janus-secret")
    assert (env["BROKER"], env["BROKER_API_IS_PAPER"]) == ("alpaca", "true")  # the paper config's endpoint
    assert env["ALPACA_DATA_API_KEY"] == "data-key"  # market data keys stay the strategy's
    assert os.environ["ALPACA_API_KEY"] == "strategy-key"  # the Janus keys never reach the process env


def test_supervise_janus_refuses_without_credentials(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    _write_config(tmp_path, {"bull_bear": 10000}, credentials=None)
    monkeypatch.setenv("ALPACA_API_KEY", "strategy-key")
    monkeypatch.setenv("ALPACA_API_SECRET", "strategy-secret")
    build = Builder()

    with pytest.raises(ConfigurationError, match="needs a `credentials` object"):
        supervise(build, "bull_bear", MODE, janus=True, project_root=tmp_path)
    assert build.envs == []  # no fallback to the strategy's own keys


def test_supervise_janus_refuses_non_alpaca(tmp_path: Path) -> None:
    _write_config(tmp_path, {"bull_bear": 1000})

    with pytest.raises(ConfigurationError, match="Janus runs on Alpaca only"):
        supervise(Builder(FakeBroker(FakeClock(et(2026, 12, 9, 10)), "bull_bear")), "bull_bear", MODE, janus=True, project_root=tmp_path)


def test_supervise_janus_refuses_missing_config(tmp_path: Path) -> None:
    with pytest.raises(ConfigurationError, match="Cannot read the Janus config"):
        supervise(Builder(), "bull_bear", MODE, janus=True, project_root=tmp_path)


def test_supervise_janus_refuses_missing_strategy(tmp_path: Path) -> None:
    _write_config(tmp_path, {"other": 1000})
    build = Builder()

    with pytest.raises(ConfigurationError, match="'bull_bear' is not in the Janus config"):
        supervise(build, "bull_bear", MODE, janus=True, project_root=tmp_path)
    assert build.envs == []


def test_supervise_janus_refuses_budgets_above_account(tmp_path: Path) -> None:
    _write_config(tmp_path, {"bull_bear": 20000, "other": 6000})

    with pytest.raises(ConfigurationError) as excinfo:
        supervise(Builder(), "bull_bear", MODE, janus=True, project_root=tmp_path)

    message = str(excinfo.value)
    assert "25000.25" in message
    assert "bull_bear $20000" in message
    assert "other $6000" in message
