from __future__ import annotations

import pytest
from tests.fakes import FakeBroker, FakeClock, FakeTastytradeSession, et

from trading_agent_framework.brokers import factory
from trading_agent_framework.config.env import BrokerKind, BrokerSettings
from trading_agent_framework.utils.errors import ConfigurationError


def _fake_broker(strategy_name: str) -> FakeBroker:
    return FakeBroker(FakeClock(et(2026, 9, 22, 10)), strategy_name=strategy_name)


def test_build_broker_dispatches_on_broker(monkeypatch: pytest.MonkeyPatch) -> None:
    calls: list[tuple[str, BrokerSettings]] = []

    def build(strategy_name, settings, env):
        calls.append((strategy_name, settings))
        return _fake_broker(strategy_name)

    monkeypatch.setitem(factory.BUILDERS, BrokerKind.ALPACA, build)

    broker = factory.build_broker("news_binary", env={"BROKER_API_IS_PAPER": "false"})

    assert broker.strategy_name == "news_binary"
    assert calls == [("news_binary", BrokerSettings(kind=BrokerKind.ALPACA, is_paper=False))]


@pytest.mark.parametrize("paper", [None, "true"])
def test_build_broker_refuses_the_tastytrade_sandbox(monkeypatch: pytest.MonkeyPatch, paper: str | None) -> None:
    monkeypatch.setitem(factory.BUILDERS, BrokerKind.TASTYTRADE, lambda *a: pytest.fail("a sandbox broker was built"))
    env = {"BROKER": "tastytrade"} | ({} if paper is None else {"BROKER_API_IS_PAPER": paper})

    with pytest.raises(ConfigurationError, match="Tastytrade sandbox"):
        factory.build_broker("news_binary", env=env)


def test_build_broker_reports_a_broker_without_a_builder(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delitem(factory.BUILDERS, BrokerKind.IBKR, raising=False)

    with pytest.raises(ConfigurationError, match="BROKER=ibkr is not supported"):
        factory.build_broker("s", env={"BROKER": "ibkr"})


def test_the_alpaca_builder_reads_trading_and_data_credentials_but_not_news(monkeypatch: pytest.MonkeyPatch) -> None:
    from trading_agent_framework.brokers.alpaca.broker import AlpacaBroker

    captured: dict[str, object] = {}

    def fake_from_credentials(cls, strategy_name, *, trading, data, news, with_stream=True, allow_short=False):
        captured.update(trading=trading, data=data, news=news)
        return _fake_broker(strategy_name)

    monkeypatch.setattr(AlpacaBroker, "from_credentials", classmethod(fake_from_credentials))
    env = {"ALPACA_API_KEY": "k", "ALPACA_API_SECRET": "s", "ALPACA_DATA_API_KEY": "dk", "ALPACA_DATA_API_SECRET": "ds"}

    factory.build_broker("s", env=env)

    assert captured["trading"].api_key == "k"
    assert captured["data"].api_key == "dk"
    with pytest.raises(ConfigurationError, match="ALPACA_NEWS_API_KEY"):
        captured["news"]()  # read lazily: missing news credentials only fail when news is used


def test_the_ibkr_builder_passes_settings_and_alpaca_data_credentials(monkeypatch: pytest.MonkeyPatch) -> None:
    from trading_agent_framework.brokers.ibkr.broker import IbkrBroker

    captured: dict[str, object] = {}

    def fake_from_settings(cls, strategy_name, settings, *, data, news, connection=None, market_data=None):
        captured.update(settings=settings, data=data, news=news)
        return _fake_broker(strategy_name)

    monkeypatch.setattr(IbkrBroker, "from_settings", classmethod(fake_from_settings))
    env = {"BROKER": "ibkr", "BROKER_API_IS_PAPER": "false", "IBKR_CLIENT_ID": "3", "ALPACA_DATA_API_KEY": "dk", "ALPACA_DATA_API_SECRET": "ds"}

    factory.build_broker("s", env=env)

    settings = captured["settings"]
    assert (settings.port, settings.client_id, settings.is_paper) == (4001, 3, False)
    assert captured["data"].api_key == "dk"


def test_the_ibkr_builder_does_not_need_alpaca_trading_keys(monkeypatch: pytest.MonkeyPatch) -> None:
    from trading_agent_framework.brokers.ibkr.broker import IbkrBroker

    monkeypatch.setattr(IbkrBroker, "from_settings", classmethod(lambda cls, name, settings, **kwargs: _fake_broker(name)))

    broker = factory.build_broker("s", env={"BROKER": "ibkr", "ALPACA_DATA_API_KEY": "dk", "ALPACA_DATA_API_SECRET": "ds"})

    assert broker.strategy_name == "s"


def test_the_tastytrade_builder_passes_settings_and_alpaca_data_credentials(monkeypatch: pytest.MonkeyPatch) -> None:
    from trading_agent_framework.brokers.tastytrade.broker import TastytradeBroker

    captured: dict[str, object] = {}

    def fake_from_settings(cls, strategy_name, settings, *, data, news, session=None, market_data=None, allow_short=False):
        captured.update(settings=settings, data=data, news=news)
        return _fake_broker(strategy_name)

    monkeypatch.setattr(TastytradeBroker, "from_settings", classmethod(fake_from_settings))
    env = {
        "BROKER": "tastytrade",
        "BROKER_API_IS_PAPER": "false",
        "TASTYTRADE_CLIENT_SECRET": "secret",
        "TASTYTRADE_REFRESH_TOKEN": "refresh",
        "TASTYTRADE_ACCOUNT_NUMBER": "5WT00001",
        "ALPACA_DATA_API_KEY": "dk",
        "ALPACA_DATA_API_SECRET": "ds",
    }

    factory.build_broker("s", env=env)

    settings = captured["settings"]
    assert (settings.account_number, settings.is_paper) == ("5WT00001", False)
    assert captured["data"].api_key == "dk"


@pytest.mark.parametrize("kind", ["ibkr"])
def test_build_broker_refuses_shorting_outside_alpaca(monkeypatch: pytest.MonkeyPatch, kind: str) -> None:
    monkeypatch.setitem(factory.BUILDERS, BrokerKind(kind), lambda *a: pytest.fail("a broker was built"))
    env = {"BROKER": kind, "BROKER_API_IS_PAPER": "false", "BROKER_ALLOW_SHORT": "true"}

    with pytest.raises(ConfigurationError, match="BROKER_ALLOW_SHORT"):
        factory.build_broker("s", env=env)


@pytest.mark.parametrize("kind", ["alpaca", "ibkr", "tastytrade"])
def test_build_broker_accepts_shorting_off_for_every_broker(monkeypatch: pytest.MonkeyPatch, kind: str) -> None:
    monkeypatch.setitem(factory.BUILDERS, BrokerKind(kind), lambda name, settings, env: _fake_broker(name))

    broker = factory.build_broker("s", env={"BROKER": kind, "BROKER_API_IS_PAPER": "false", "BROKER_ALLOW_SHORT": "false"})

    assert broker.strategy_name == "s"


def test_the_alpaca_builder_passes_allow_short(monkeypatch: pytest.MonkeyPatch) -> None:
    from trading_agent_framework.brokers.alpaca.broker import AlpacaBroker

    captured: dict[str, object] = {}

    def fake_from_credentials(cls, strategy_name, **kwargs):
        captured.update(kwargs)
        return _fake_broker(strategy_name)

    monkeypatch.setattr(AlpacaBroker, "from_credentials", classmethod(fake_from_credentials))
    env = {"ALPACA_API_KEY": "k", "ALPACA_API_SECRET": "s", "ALPACA_DATA_API_KEY": "dk", "ALPACA_DATA_API_SECRET": "ds", "BROKER_ALLOW_SHORT": "true"}

    factory.build_broker("s", env=env)

    assert captured["allow_short"] is True


TASTYTRADE_SHORT_ENV = {
    "BROKER": "tastytrade",
    "BROKER_API_IS_PAPER": "false",
    "BROKER_ALLOW_SHORT": "true",
    "TASTYTRADE_CLIENT_SECRET": "secret",
    "TASTYTRADE_REFRESH_TOKEN": "refresh",
    "TASTYTRADE_ACCOUNT_NUMBER": "5WT00001",
    "ALPACA_DATA_API_KEY": "dk",
    "ALPACA_DATA_API_SECRET": "ds",
}


def test_build_broker_builds_a_tastytrade_broker_that_may_short(monkeypatch: pytest.MonkeyPatch) -> None:
    from trading_agent_framework.brokers.tastytrade import broker as tastytrade

    session = FakeTastytradeSession()
    session.responses[("GET", "/customers/me/accounts")] = {"items": [{"account": {"account-number": "5WT00001", "margin-or-cash": "Margin", "is-closed": False}}]}
    monkeypatch.setattr(tastytrade, "TastytradeSession", lambda settings: session)

    broker = factory.build_broker("s", env=TASTYTRADE_SHORT_ENV)

    assert isinstance(broker, tastytrade.TastytradeBroker)
    assert broker.allow_short


def test_build_broker_refuses_the_tastytrade_sandbox_with_shorts_too() -> None:
    with pytest.raises(ConfigurationError, match="Tastytrade sandbox"):
        factory.build_broker("s", env=TASTYTRADE_SHORT_ENV | {"BROKER_API_IS_PAPER": "true"})
