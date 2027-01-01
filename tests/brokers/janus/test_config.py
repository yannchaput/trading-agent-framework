from __future__ import annotations

import json
from decimal import Decimal
from pathlib import Path

import pytest

from trading_agent_framework.brokers.janus.config import config_path, janus_trading_env, ledger_path, load_budgets, load_short_strategies
from trading_agent_framework.config.env import TradingMode
from trading_agent_framework.utils.errors import ConfigurationError


def test_load_budgets_reads_decimal_budgets(tmp_path: Path) -> None:
    path = tmp_path / "janus.json"
    path.write_text('{"strategies": [{"name": "bull_bear", "budget": 5000}, {"name": "cross_momentum", "budget": 3000.5}]}')

    assert load_budgets(path) == {"bull_bear": Decimal("5000"), "cross_momentum": Decimal("3000.5")}


@pytest.mark.parametrize(
    "text",
    [
        None,
        "{",
        "{}",
        '{"strategies": [{"name": "a", "budget": 1}, {"name": "a", "budget": 2}]}',
        '{"strategies": [{"name": "a", "budget": 0}]}',
        '{"strategies": [{"name": "a", "budget": -1}]}',
        '{"strategies": [{"name": "a", "budget": "abc"}]}',
    ],
    ids=["missing", "invalid-json", "no-strategies", "duplicate", "zero", "negative", "not-a-number"],
)
def test_load_budgets_rejects_bad_files(tmp_path: Path, text: str | None) -> None:
    path = tmp_path / "janus.json"
    if text is not None:
        path.write_text(text)

    with pytest.raises(ConfigurationError) as excinfo:
        load_budgets(path)
    assert str(path) in str(excinfo.value)


def test_paths_follow_the_mode(tmp_path: Path) -> None:
    assert config_path(tmp_path, TradingMode.LIVE) == tmp_path / "data/janus/janus_config-live.json"
    assert ledger_path(tmp_path, TradingMode.PAPER).name == "janus_ledger-paper.db"


SECRET = "s3cr3t"
TASTYTRADE = {"TASTYTRADE_CLIENT_SECRET": SECRET, "TASTYTRADE_REFRESH_TOKEN": SECRET, "TASTYTRADE_ACCOUNT_NUMBER": SECRET}
NO_CREDENTIALS = object()  # leaves the `credentials` key out of the file


def _config(tmp_path: Path, credentials: object) -> Path:
    path = tmp_path / "janus.json"
    data: dict[str, object] = {"strategies": [{"name": "bull_bear", "budget": 5000}]}
    if credentials is not NO_CREDENTIALS:
        data["credentials"] = credentials
    path.write_text(json.dumps(data))
    return path


def test_janus_trading_env_reads_alpaca_keys_and_mode(tmp_path: Path) -> None:
    path = _config(tmp_path, {"ALPACA_API_KEY": "k", "ALPACA_API_SECRET": "s"})

    assert janus_trading_env(path, TradingMode.PAPER) == {"BROKER": "alpaca", "BROKER_API_IS_PAPER": "true", "ALPACA_API_KEY": "k", "ALPACA_API_SECRET": "s", "BROKER_ALLOW_SHORT": "false"}
    assert janus_trading_env(path, TradingMode.LIVE)["BROKER_API_IS_PAPER"] == "false"


@pytest.mark.parametrize(
    "credentials",
    [
        NO_CREDENTIALS,
        None,
        {},
        {"ALPACA_API_KEY": SECRET},
        {"ALPACA_API_KEY": "k", "ALPACA_API_SECRET": "  "},
        {"ALPACA_API_KEY": 123, "ALPACA_API_SECRET": SECRET},
        {"ALPACA_API_KEY": None, "ALPACA_API_SECRET": SECRET},
        {"ALPACA_API_KEY": "k", "ALPACA_API_SECRET": SECRET, "ALPACA_API_SCRET": SECRET},
        {"ALPACA_API_KEY": "k", "ALPACA_API_SECRET": SECRET, "TASTYTRADE_CLIENT_SECRET": SECRET},
        TASTYTRADE,
        [SECRET],
        {"ALPACA_API_KEY": "k", "ALPACA_API_SECRET": "s", SECRET: "x"},
    ],
    ids=["missing", "null", "empty", "key-without-secret", "blank-secret", "number", "key-null", "unknown-key", "both-brokers", "tastytrade", "not-an-object", "key-pasted-as-a-name"],
)
def test_janus_trading_env_refuses_without_printing_a_key(tmp_path: Path, credentials: object) -> None:
    path = _config(tmp_path, credentials)

    with pytest.raises(ConfigurationError) as excinfo:
        janus_trading_env(path, TradingMode.PAPER)
    assert str(path) in str(excinfo.value)
    assert SECRET not in str(excinfo.value)


def test_janus_trading_env_says_tastytrade_is_not_supported(tmp_path: Path) -> None:
    with pytest.raises(ConfigurationError, match="Janus does not support Tastytrade yet"):
        janus_trading_env(_config(tmp_path, TASTYTRADE), TradingMode.LIVE)


def test_load_budgets_ignores_credentials(tmp_path: Path) -> None:
    path = _config(tmp_path, {"ALPACA_API_KEY": "k", "ALPACA_API_SECRET": "s"})

    assert load_budgets(path) == {"bull_bear": Decimal(5000)}


def _shorts_config(tmp_path: Path, **orb: object) -> Path:
    path = tmp_path / "janus.json"
    strategies = [{"name": "orb", "budget": 3000, **orb}, {"name": "bull_bear", "budget": 5000}]
    path.write_text(json.dumps({"strategies": strategies, "credentials": {"ALPACA_API_KEY": "k", "ALPACA_API_SECRET": "s"}}))
    return path


@pytest.mark.parametrize(("orb", "expected"), [({}, set()), ({"allow_short": False}, set()), ({"allow_short": True}, {"orb"})], ids=["absent", "false", "true"])
def test_allow_short_lists_the_strategies_and_switches_the_account_on(tmp_path: Path, orb: dict[str, object], expected: set[str]) -> None:
    path = _shorts_config(tmp_path, **orb)

    assert load_short_strategies(path) == expected
    assert janus_trading_env(path, TradingMode.PAPER)["BROKER_ALLOW_SHORT"] == ("true" if expected else "false")


@pytest.mark.parametrize("value", ["yes", "true", 1, 0, None], ids=["yes", "text-true", "one", "zero", "null"])
def test_allow_short_must_be_a_json_boolean(tmp_path: Path, value: object) -> None:
    path = _shorts_config(tmp_path, allow_short=value)

    for read in (load_short_strategies, lambda p: janus_trading_env(p, TradingMode.PAPER)):
        with pytest.raises(ConfigurationError, match="`allow_short` of 'orb' must be true or false") as excinfo:
            read(path)
        assert str(path) in str(excinfo.value)
