from __future__ import annotations

import json
from pathlib import Path

import pytest
from tests.fakes import FakeBroker, FakeClock, FakeTradingClient, et, make_alpaca_account

from trading_agent_framework.brokers.alpaca.broker import AlpacaBroker
from trading_agent_framework.brokers.janus.broker import JanusBroker
from trading_agent_framework.brokers.janus.config import config_path
from trading_agent_framework.brokers.janus.setup import supervise
from trading_agent_framework.config.env import TradingMode
from trading_agent_framework.utils.errors import ConfigurationError

MODE = TradingMode.PAPER


def _write_config(root: Path, budgets: dict[str, int]) -> Path:
    path = config_path(root, MODE)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps({"strategies": [{"name": name, "budget": budget} for name, budget in budgets.items()]}))
    return path


def _alpaca() -> AlpacaBroker:
    client = FakeTradingClient()
    client.account_response = make_alpaca_account()  # worth $25,000.25
    return AlpacaBroker("bull_bear", client, clock=FakeClock(et(2026, 12, 9, 10)))


@pytest.mark.parametrize("budgets", [None, {"other": 1000}])
def test_supervise_standalone_returns_broker_unchanged(tmp_path: Path, budgets: dict[str, int] | None) -> None:
    if budgets is not None:
        _write_config(tmp_path, budgets)
    broker = _alpaca()

    assert supervise(broker, "bull_bear", MODE, janus=False, project_root=tmp_path) is broker


def test_supervise_standalone_refused_when_listed(tmp_path: Path) -> None:
    path = _write_config(tmp_path, {"bull_bear": 1000})

    with pytest.raises(ConfigurationError, match=f"remove it from {path} to run it standalone"):
        supervise(_alpaca(), "bull_bear", MODE, janus=False, project_root=tmp_path)


def test_supervise_standalone_refused_with_a_broken_config_names_it(tmp_path: Path) -> None:
    path = config_path(tmp_path, MODE)
    path.parent.mkdir(parents=True)
    path.write_text("{")

    with pytest.raises(ConfigurationError, match=f"Janus config {path} is broken.*standalone run reads it"):
        supervise(_alpaca(), "bull_bear", MODE, janus=False, project_root=tmp_path)


def test_supervise_janus_wraps_alpaca_broker(tmp_path: Path) -> None:
    config = _write_config(tmp_path, {"bull_bear": 10000, "other": 10000})
    real = _alpaca()

    broker = supervise(real, "bull_bear", MODE, janus=True, project_root=tmp_path)

    assert isinstance(broker, JanusBroker)
    try:
        assert broker.real is real
        assert broker.config == config
        assert broker.fetch_dividends == real.pull_dividends
    finally:
        broker.ledger.close()


def test_supervise_janus_refuses_non_alpaca(tmp_path: Path) -> None:
    _write_config(tmp_path, {"bull_bear": 1000})

    with pytest.raises(ConfigurationError, match="Janus runs on Alpaca only"):
        supervise(FakeBroker(FakeClock(et(2026, 12, 9, 10)), "bull_bear"), "bull_bear", MODE, janus=True, project_root=tmp_path)


def test_supervise_janus_refuses_missing_config(tmp_path: Path) -> None:
    with pytest.raises(ConfigurationError, match="Cannot read the Janus config"):
        supervise(_alpaca(), "bull_bear", MODE, janus=True, project_root=tmp_path)


def test_supervise_janus_refuses_missing_strategy(tmp_path: Path) -> None:
    _write_config(tmp_path, {"other": 1000})

    with pytest.raises(ConfigurationError, match="'bull_bear' is not in the Janus config"):
        supervise(_alpaca(), "bull_bear", MODE, janus=True, project_root=tmp_path)


def test_supervise_janus_refuses_budgets_above_account(tmp_path: Path) -> None:
    _write_config(tmp_path, {"bull_bear": 20000, "other": 6000})

    with pytest.raises(ConfigurationError) as excinfo:
        supervise(_alpaca(), "bull_bear", MODE, janus=True, project_root=tmp_path)

    message = str(excinfo.value)
    assert "25000.25" in message
    assert "bull_bear $20000" in message
    assert "other $6000" in message
