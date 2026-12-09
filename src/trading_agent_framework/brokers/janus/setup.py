"""Startup of a live/paper run: wrap the broker in a `JanusBroker` (`--janus`) or check a standalone run.

Imported only by `main.py`: it imports `AlpacaBroker`, which pulls in the Alpaca SDK.
"""

from __future__ import annotations

from decimal import Decimal
from pathlib import Path

from trading_agent_framework.brokers.alpaca.broker import AlpacaBroker
from trading_agent_framework.brokers.base import Broker
from trading_agent_framework.brokers.janus.broker import JanusBroker, slice_values
from trading_agent_framework.brokers.janus.config import config_path, ledger_path, load_budgets
from trading_agent_framework.brokers.janus.ledger import JanusLedger
from trading_agent_framework.config.env import TradingMode
from trading_agent_framework.utils.errors import ConfigurationError


def supervise(broker: Broker, strategy: str, mode: TradingMode, janus: bool, project_root: Path) -> Broker:
    """Return the broker the strategy trades through.

    Args:
        broker: The real broker built for the strategy.
        strategy: The strategy name.
        mode: Live or paper (never backtesting).
        janus: Run under Janus (`--janus`) instead of alone on the account.
        project_root: The repo root holding `data/janus/`.

    Returns:
        `broker` unchanged for a standalone run, else a `JanusBroker` around it. The ledger stays open
        until the process exits.

    Raises:
        ConfigurationError: Under Janus, the broker is not Alpaca, the config is missing or invalid, it does not
            list the strategy, or the budgets do not fit in the account. Standalone, an existing config lists the
            strategy (two processes would trade the same money) or cannot be read.
    """
    config = config_path(project_root, mode)
    if not janus:
        if not config.exists():
            return broker
        try:
            budgets = load_budgets(config)
        except ConfigurationError as exc:
            # Fail-safe: an unreadable config may list this strategy.
            raise ConfigurationError(f"The Janus config {config} is broken; a standalone run reads it to check the strategy is not supervised by Janus. Fix it first. ({exc})") from exc
        if strategy in budgets:
            raise ConfigurationError(f"{strategy!r} is in the Janus config: remove it from {config} to run it standalone.")
        return broker

    if not isinstance(broker, AlpacaBroker):
        raise ConfigurationError(f"Janus runs on Alpaca only, not {broker.name}.")
    budgets = load_budgets(config)
    if strategy not in budgets:
        raise ConfigurationError(f"Strategy {strategy!r} is not in the Janus config {config}.")
    ledger = JanusLedger(ledger_path(project_root, mode))
    try:
        account_value = broker.get_account().portfolio_value
        values = slice_values(broker, ledger, budgets)
        if account_value < sum(values.values(), Decimal(0)):  # the unallocated part would be negative
            slices = ", ".join(f"{name} ${value}" for name, value in values.items())
            raise ConfigurationError(f"The Janus budgets do not fit in the account: account value ${account_value}, slices {slices}.")
    except Exception:
        ledger.close()  # a refused start hands no ledger back, so nobody else could close it
        raise
    return JanusBroker(broker, ledger, config, broker.pull_dividends)
