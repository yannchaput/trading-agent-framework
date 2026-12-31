"""Paper/live broker selection from the strategy env file (`BROKER=alpaca|ibkr|tastytrade`).

Backtests never come here (`main.py` gives them a `PlaceholderBroker`); they read `BROKER` only
for fees, via `brokers/fees.py`. Broker classes are imported inside the builders, so importing
this module stays as light as `brokers/__init__.py`.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping
from functools import partial

from trading_agent_framework.brokers.base import Broker
from trading_agent_framework.config.env import AlpacaCredentials, BrokerKind, BrokerSettings, IbkrSettings, TastytradeSettings
from trading_agent_framework.utils.errors import ConfigurationError

BrokerBuilder = Callable[[str, BrokerSettings, Mapping[str, str] | None], Broker]


def _build_alpaca(strategy_name: str, settings: BrokerSettings, env: Mapping[str, str] | None) -> Broker:
    from trading_agent_framework.brokers.alpaca.broker import AlpacaBroker

    return AlpacaBroker.from_credentials(
        strategy_name,
        trading=AlpacaCredentials.for_trading(env),
        data=AlpacaCredentials.for_data(env),
        news=lambda: AlpacaCredentials.for_news(env),
        allow_short=settings.allow_short,
    )


def _build_ibkr(strategy_name: str, settings: BrokerSettings, env: Mapping[str, str] | None) -> Broker:
    from trading_agent_framework.brokers.ibkr.broker import IbkrBroker

    return IbkrBroker.from_settings(
        strategy_name,
        IbkrSettings.from_env(settings.is_paper, env),
        data=AlpacaCredentials.for_data(env),
        news=lambda: AlpacaCredentials.for_news(env),
    )


def _build_tastytrade(strategy_name: str, settings: BrokerSettings, env: Mapping[str, str] | None) -> Broker:
    from trading_agent_framework.brokers.tastytrade.broker import TastytradeBroker

    build = partial(
        TastytradeBroker.from_settings,
        strategy_name,
        TastytradeSettings.from_env(settings.is_paper, env),
        data=AlpacaCredentials.for_data(env),
        news=lambda: AlpacaCredentials.for_news(env),
    )
    return build(allow_short=True) if settings.allow_short else build()


BUILDERS: dict[BrokerKind, BrokerBuilder] = {
    BrokerKind.ALPACA: _build_alpaca,
    BrokerKind.IBKR: _build_ibkr,
    BrokerKind.TASTYTRADE: _build_tastytrade,
}


def build_broker(strategy_name: str, *, env: Mapping[str, str] | None = None) -> Broker:
    """The paper/live broker named by `BROKER` (default `alpaca`), connected and checked.

    Raises:
        ConfigurationError: The settings name the Tastytrade sandbox, which clears trades and positions every 24 hours
            (the manual smoke scripts build their sandbox client themselves), a broker without a builder, or short
            selling asked of IBKR.
    """
    settings = BrokerSettings.from_env(env)
    if settings.allow_short and settings.kind is BrokerKind.IBKR:
        raise ConfigurationError(f"BROKER_ALLOW_SHORT=true is supported with BROKER=alpaca or tastytrade only, not {settings.kind.value}")
    if settings.kind is BrokerKind.TASTYTRADE and settings.is_paper:
        raise ConfigurationError(
            "BROKER=tastytrade with BROKER_API_IS_PAPER=true is the Tastytrade sandbox, which clears trades and positions "
            "every 24 hours: forward-test on Alpaca paper (BROKER=alpaca) and use BROKER=tastytrade with "
            "BROKER_API_IS_PAPER=false for live trading only"
        )
    builder = BUILDERS.get(settings.kind)
    if builder is None:
        raise ConfigurationError(f"BROKER={settings.kind.value} is not supported yet")
    return builder(strategy_name, settings, env)
