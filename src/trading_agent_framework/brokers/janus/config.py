"""Janus file locations and the budget config (`data/janus/janus_config-<mode>.json`)."""

from __future__ import annotations

import json
from decimal import Decimal, InvalidOperation
from pathlib import Path

from trading_agent_framework.config.env import TradingMode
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
    try:
        data = json.loads(path.read_text(), parse_float=Decimal)
    except (OSError, json.JSONDecodeError) as exc:
        raise ConfigurationError(f"Cannot read the Janus config {path}: {exc}") from exc
    strategies = data.get("strategies") if isinstance(data, dict) else None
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
