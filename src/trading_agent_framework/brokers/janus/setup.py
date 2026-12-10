"""Startup of a live/paper run: build the broker, wrapped in a `JanusBroker` (`--janus`) or checked for a standalone run.

Imported only by `main.py`: it imports `AlpacaBroker`, which pulls in the Alpaca SDK.
"""

from __future__ import annotations

import os
from collections.abc import Callable, Mapping
from decimal import Decimal
from pathlib import Path

from trading_agent_framework.brokers.alpaca.broker import AlpacaBroker
from trading_agent_framework.brokers.base import Broker
from trading_agent_framework.brokers.janus.broker import JanusBroker, slice_values
from trading_agent_framework.brokers.janus.config import config_path, janus_trading_env, ledger_path, load_budgets
from trading_agent_framework.brokers.janus.ledger import JanusLedger
from trading_agent_framework.config.env import TradingMode
from trading_agent_framework.utils.errors import ConfigurationError

BrokerBuilder = Callable[[Mapping[str, str] | None], Broker]
"""Builds the real broker from an env mapping (None: the process env, i.e. the strategy's env file)."""


def supervise(build: BrokerBuilder, strategy: str, mode: TradingMode, janus: bool, project_root: Path) -> Broker:
    """Build the broker the strategy trades through.

    Under Janus the real broker is built from the Janus config's trading keys and mode, so every Janus process
    of a mode trades the same account; the strategy's own trading keys never connect. Every check that needs no
    broker runs before one is built.

    Args:
        build: Builds the real broker (`build_broker` for the strategy).
        strategy: The strategy name.
        mode: Live or paper (never backtesting).
        janus: Run under Janus (`--janus`) instead of alone on the account.
        project_root: The repo root holding `data/janus/`.

    Returns:
        The broker built from the strategy's env file for a standalone run, else a `JanusBroker` around the one
        built from the Janus keys. The ledger stays open until the process exits.

    Raises:
        ConfigurationError: Under Janus, the config is missing or invalid, it does not list the strategy, its
            credentials are refused (`janus_trading_env`), the broker is not Alpaca, or the budgets do not fit in
            the account. Standalone, an existing config lists the strategy (two processes would trade the same
            money) or cannot be read.
    """
    config = config_path(project_root, mode)
    if not janus:
        if config.exists():
            try:
                budgets = load_budgets(config)
            except ConfigurationError as exc:
                # Fail-safe: an unreadable config may list this strategy.
                raise ConfigurationError(f"The Janus config {config} is broken; a standalone run reads it to check the strategy is not supervised by Janus. Fix it first. ({exc})") from exc
            if strategy in budgets:
                raise ConfigurationError(f"{strategy!r} is in the Janus config: remove it from {config} to run it standalone.")
        return build(None)

    budgets = load_budgets(config)
    if strategy not in budgets:
        raise ConfigurationError(f"Strategy {strategy!r} is not in the Janus config {config}.")
    # A copy: the Janus keys replace the strategy's trading entries without reaching os.environ.
    broker = build({**os.environ, **janus_trading_env(config, mode)})
    if not isinstance(broker, AlpacaBroker):
        raise ConfigurationError(f"Janus runs on Alpaca only, not {broker.name}.")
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
