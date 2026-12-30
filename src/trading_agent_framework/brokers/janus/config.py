"""Janus file locations and the budget config (`data/janus/janus_config-<mode>.json`)."""

from __future__ import annotations

import json
from decimal import Decimal, InvalidOperation
from pathlib import Path
from typing import Any

from trading_agent_framework.config.env import TASTYTRADE_CREDENTIALS, TradingMode
from trading_agent_framework.utils.errors import ConfigurationError


def janus_dir(project_root: Path) -> Path:
    """The folder holding the Janus config and ledger files: `<project_root>/data/janus`."""
    return project_root / "data" / "janus"


def config_path(project_root: Path, mode: TradingMode) -> Path:
    """The budget config of one trading mode: `data/janus/janus_config-<mode>.json`."""
    return janus_dir(project_root) / f"janus_config-{mode.value}.json"


def ledger_path(project_root: Path, mode: TradingMode) -> Path:
    """The SQLite ledger of one trading mode: `data/janus/janus_ledger-<mode>.db`."""
    return janus_dir(project_root) / f"janus_ledger-{mode.value}.db"


ALPACA_KEYS = ("ALPACA_API_KEY", "ALPACA_API_SECRET")


def _read_json(path: Path) -> dict[str, Any]:
    """The config file as a JSON object (floats as `Decimal`).

    Raises:
        ConfigurationError: On a missing file, invalid JSON or a top level that is not an object.
    """
    try:
        data = json.loads(path.read_text(), parse_float=Decimal)
    except (OSError, json.JSONDecodeError) as exc:
        raise ConfigurationError(f"Cannot read the Janus config {path}: {exc}") from exc
    if not isinstance(data, dict):
        raise ConfigurationError(f"Janus config {path} is not a JSON object.")
    return data


def janus_trading_env(path: Path, mode: TradingMode) -> dict[str, str]:
    """The trading entries of the env a Janus broker is built from: the config's Alpaca keys and the file's mode.

    Every Janus process of a mode reads the same keys and the same `allow_short` options, so they all trade the
    same account with the same setting. The entries replace the strategy's own `BROKER`, `BROKER_API_IS_PAPER`,
    `BROKER_ALLOW_SHORT` and `ALPACA_API_*`; messages never print a key.

    Args:
        path: The mode's Janus config (`config_path`).
        mode: The trading mode the file belongs to; it picks the paper or live endpoint.

    Returns:
        `BROKER`, `BROKER_API_IS_PAPER`, `BROKER_ALLOW_SHORT` ("true" when any listed strategy may short),
        `ALPACA_API_KEY` and `ALPACA_API_SECRET`.

    Raises:
        ConfigurationError: The file is unreadable, or its `credentials` object is missing, empty, holds an unknown
            name, a blank or non-text value, an incomplete key set or both brokers' keys, or Tastytrade keys; or its
            `strategies` are invalid (`load_short_strategies`).
    """
    credentials = _read_json(path).get("credentials")
    if not isinstance(credentials, dict) or not credentials:
        raise ConfigurationError(f"Janus config {path} needs a `credentials` object with {' and '.join(ALPACA_KEYS)}.")
    unknown = set(credentials) - set(ALPACA_KEYS) - set(TASTYTRADE_CREDENTIALS)
    if unknown:
        # The names are not printed: a key pasted in the name slot would land in the terminal and the logs.
        raise ConfigurationError(f"Janus config {path}: {len(unknown)} unknown credential name(s); the only names are {' and '.join(ALPACA_KEYS)}.")
    if any(name in credentials for name in TASTYTRADE_CREDENTIALS):
        if any(name in credentials for name in ALPACA_KEYS):
            raise ConfigurationError(f"Janus config {path} holds both Alpaca and Tastytrade keys: keep one broker's keys.")
        raise ConfigurationError(f"Janus does not support Tastytrade yet: use Alpaca keys in {path}.")
    for name in ALPACA_KEYS:
        value = credentials.get(name)
        if not isinstance(value, str) or not value.strip():
            raise ConfigurationError(f"Janus config {path}: `{name}` is missing or blank.")
    is_paper = "true" if mode is TradingMode.PAPER else "false"
    allow_short = "true" if load_short_strategies(path) else "false"
    keys = {name: credentials[name] for name in ALPACA_KEYS}
    return {"BROKER": "alpaca", "BROKER_API_IS_PAPER": is_paper, "BROKER_ALLOW_SHORT": allow_short, **keys}


def load_budgets(path: Path) -> dict[str, Decimal]:
    """Read the budget of every strategy from a Janus config file.

    The file looks like `{"strategies": [{"name": "bull_bear", "budget": 5000}, ...]}`.

    Args:
        path: The JSON config file.

    Returns:
        Strategy name -> budget in dollars (exact `Decimal`).

    Raises:
        ConfigurationError: On a missing file, invalid JSON, a missing `strategies` list,
            a duplicate name, or a budget that is not a positive number.
    """
    strategies = _read_json(path).get("strategies")
    if not isinstance(strategies, list):
        raise ConfigurationError(f"Janus config {path} has no `strategies` list.")

    budgets: dict[str, Decimal] = {}
    for entry in strategies:
        name = entry.get("name") if isinstance(entry, dict) else None
        if not isinstance(name, str) or not name:
            raise ConfigurationError(f"Janus config {path}: every strategy needs a `name`, got {entry!r}.")
        if name in budgets:
            raise ConfigurationError(f"Janus config {path}: strategy {name!r} is listed twice.")
        budget = entry.get("budget")
        try:
            if isinstance(budget, bool):  # JSON true would otherwise read as 1
                raise InvalidOperation
            amount = Decimal(str(budget))
        except InvalidOperation:
            amount = Decimal(0)
        if not amount.is_finite() or amount <= 0:
            raise ConfigurationError(f"Janus config {path}: budget of {name!r} must be a positive number, got {budget!r}.")
        budgets[name] = amount
    return budgets


def load_short_strategies(path: Path) -> frozenset[str]:
    """The strategies whose Janus config entry has `"allow_short": true` (absent means false).

    Args:
        path: The JSON config file.

    Returns:
        Their names.

    Raises:
        ConfigurationError: The file is refused by `load_budgets`, or an `allow_short` is not a JSON boolean.
    """
    load_budgets(path)  # validates the entries and their names
    shorts = set()
    for entry in _read_json(path)["strategies"]:
        allow_short = entry.get("allow_short", False)
        if not isinstance(allow_short, bool):
            raise ConfigurationError(f"Janus config {path}: `allow_short` of {entry['name']!r} must be true or false, got {allow_short!r}.")
        if allow_short:
            shorts.add(entry["name"])
    return frozenset(shorts)
