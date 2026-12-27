from __future__ import annotations

import json
import logging
import threading
from collections.abc import Callable
from datetime import time, timedelta
from decimal import Decimal
from pathlib import Path
from typing import Any, cast

import pytest
from tests.fakes import FakeBroker, FakeClock, FakeNewsProvider, et, make_bars_frame

from trading_agent_framework.agents.manager import AgentManager
from trading_agent_framework.agents.results import AgentRunResult
from trading_agent_framework.config.env import TradingMode
from trading_agent_framework.core.strategy import Strategy
from trading_agent_framework.entities.account import AccountBalances
from trading_agent_framework.entities.asset import Asset
from trading_agent_framework.entities.enums import PositionSide
from trading_agent_framework.entities.position import Position
from trading_agent_framework.utils.errors import AgentError, BrokerError, ConfigurationError
from trading_agent_strategies.ray_dalio import RayDalioStrategy
from trading_agent_strategies.ray_dalio.prompts import ANALYSTS, CONTEXT, DISAGREEMENT, SYSTEM_PROMPTS, TASK_PROMPTS, UNIVERSE

_NAMES = (*ANALYSTS, DISAGREEMENT)
_TOOLS = ("get_fred_snapshot", "get_fred_latest", "get_fred_series", "search_news", "get_account_balance", "get_positions", "get_last_price", "submit_basket")


_RISING = "above its 200-day average, up over 3 months"


class _FakeHandle:
    def __init__(self, name: str, order: list[str]) -> None:
        self.name, self.order = name, order
        self.runs: list[tuple[str, dict[str, Any]]] = []
        self.thread: int | None = None
        self.error: Exception | None = None
        self.tools: dict[str, Callable[..., Any]] = {}
        self.script: Callable[[dict[str, Callable[..., Any]]], None] | None = None  # what the agent does with its tools

    def run(self, task_prompt: str, *, context: dict[str, Any]) -> AgentRunResult:
        self.runs.append((task_prompt, context))
        self.thread = threading.get_ident()
        self.order.append(self.name)
        if self.error is not None:
            raise self.error
        if self.script is not None:
            self.script(self.tools)
        return AgentRunResult(output=f"{self.name} view", tool_calls=[])


class _FakeAgents:
    def __init__(self) -> None:
        self.created: list[dict[str, Any]] = []
        self.order: list[str] = []
        self.handles = {name: _FakeHandle(name, self.order) for name in _NAMES}

    def create(self, **kwargs: Any) -> _FakeHandle:
        self.created.append(kwargs)
        handle = self.handles[kwargs["name"]]
        handle.tools = {tool.__name__: tool for tool in kwargs["tools"]}
        return handle

    def __getitem__(self, name: str) -> _FakeHandle:
        return self.handles[name]


def _strategy(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, *, news: bool = True, held: dict[str, int] | None = None, mode: TradingMode = TradingMode.PAPER) -> tuple[RayDalioStrategy, _FakeAgents]:
    """A paper strategy with fake agents. The book is worth 10,000; every fund costs 50 and SHV 100; `held` maps a symbol to shares."""
    monkeypatch.setenv("FRED_API_KEY", "key")
    monkeypatch.setenv("SEC_EDGAR_USER_AGENT", "test test@example.com")
    broker = FakeBroker(FakeClock(et(2026, 9, 14, 10)), strategy_name="ray_dalio")
    broker.news = FakeNewsProvider() if news else None
    broker.last_prices = {symbol: Decimal(50) for symbol in UNIVERSE} | {"SHV": Decimal(100), "TQQQ": Decimal(50)}  # TQQQ: a holding of the old leveraged version
    broker.positions = [Position(strategy_name="ray_dalio", asset=Asset(symbol), quantity=Decimal(shares), side=PositionSide.LONG) for symbol, shares in (held or {}).items()]
    invested = sum(shares * 50 for shares in (held or {}).values())
    broker.account = AccountBalances(cash=Decimal(10_000 - invested), portfolio_value=Decimal(10_000), buying_power=Decimal(1_000_000))
    broker.bar_frames["SPY"] = make_bars_frame(range(1, 251), start=et(2025, 1, 1))  # the only ETF with a price history
    strategy = RayDalioStrategy(broker, mode=mode, project_root=tmp_path)
    agents = _FakeAgents()
    strategy._agents = cast(AgentManager, agents)
    return strategy, agents


def _tools(agents: _FakeAgents) -> dict[str, dict[str, Any]]:
    return {c["name"]: {t.__name__: t for t in c["tools"]} for c in agents.created}


def _submits(basket: dict[str, float]) -> Callable[[dict[str, Callable[..., Any]]], None]:
    """An agent script: call `submit_basket` with `basket`."""

    def run(tools: dict[str, Callable[..., Any]]) -> None:
        tools["submit_basket"](weights=basket, reason="test")

    return run


_BASKET = {"SPY": 0.4, "GLD": 0.3, "SHV": 0.3}


def _session(strategy: RayDalioStrategy, day: int, month: int = 9) -> None:
    """Run the iteration of that day of 2026, in September unless told otherwise (the 15th and the 22nd are Tuesdays)."""
    clock = cast(FakeClock, strategy.clock)
    clock.advance((et(2026, month, day, 11) - clock.now()).total_seconds())
    strategy.on_trading_iteration()


def _record_targets(strategy: RayDalioStrategy, monkeypatch: pytest.MonkeyPatch) -> list[tuple[int, dict[str, float]]]:
    """Replace the rebalance: (day of the month, target weights) of every one asked for."""
    targets: list[tuple[int, dict[str, float]]] = []
    monkeypatch.setattr(strategy._rebalancer, "rebalance", lambda target: targets.append((strategy.clock.now().day, dict(target.weights))))
    return targets


def _raise_broker_error(target: Any) -> None:
    raise BrokerError("no connection")


def _bought(strategy: RayDalioStrategy) -> set[str]:
    return {order.asset.symbol for order in cast(FakeBroker, strategy.broker).submitted if order.side.value == "buy"}


def _sold(strategy: RayDalioStrategy) -> set[str]:
    return {order.asset.symbol for order in cast(FakeBroker, strategy.broker).submitted if order.side.value == "sell"}


def test_initialize_creates_the_four_agents_with_lumibots_prompts(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    strategy, agents = _strategy(tmp_path, monkeypatch)

    strategy.initialize()

    assert [c["name"] for c in agents.created] == list(_NAMES)
    assert all(c["system_prompt"] == SYSTEM_PROMPTS[c["name"]] for c in agents.created)
    assert strategy.sleeptime == "1D"


def test_only_the_disagreement_agent_can_submit_a_basket(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    strategy, agents = _strategy(tmp_path, monkeypatch)
    strategy.initialize()
    tools = _tools(agents)

    assert [name for name, agent_tools in tools.items() if "submit_basket" in agent_tools] == [DISAGREEMENT]
    assert not any("submit_order" in agent_tools for agent_tools in tools.values())


def test_no_agent_can_read_the_account(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    strategy, agents = _strategy(tmp_path, monkeypatch)
    strategy.initialize()

    assert not any({"get_positions", "get_account_balance"} & set(agent_tools) for agent_tools in _tools(agents).values())


def test_each_agent_gets_its_own_news_and_macro_tool_instances(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    strategy, agents = _strategy(tmp_path, monkeypatch)
    strategy.initialize()
    tools = _tools(agents)

    for tool in ("search_news", "get_fred_snapshot"):
        instances = [tools[name][tool] for name in _NAMES]
        assert all(a is not b for i, a in enumerate(instances) for b in instances[i + 1 :])


def test_every_tool_a_prompt_names_is_in_that_agents_tools(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    strategy, agents = _strategy(tmp_path, monkeypatch)
    strategy.initialize()
    tools = _tools(agents)

    for name in _NAMES:
        text = SYSTEM_PROMPTS[name] + TASK_PROMPTS[name]
        assert all(tool in tools[name] for tool in _TOOLS if tool in text), name


def test_an_iteration_runs_analysts_then_disagreement(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    strategy, agents = _strategy(tmp_path, monkeypatch)
    strategy.initialize()

    strategy.on_trading_iteration()

    trends = {symbol: "no price history" for symbol in UNIVERSE if symbol != "SHV"} | {"SPY": _RISING}
    base = {"date": "2026-09-14", **CONTEXT, "trends": trends}
    views = {"growth": "growth_agent view", "inflation": "inflation_agent view", "liquidity": "debt_liquidity_agent view"}
    for name in _NAMES:
        assert len(agents[name].runs) == 1 and agents[name].runs[0][0] == TASK_PROMPTS[name]
    for name in ANALYSTS:
        assert agents[name].runs[0][1] == base
    assert agents[DISAGREEMENT].runs[0][1] == {**base, "last_basket": {}, **views}
    assert agents.order[-1] == DISAGREEMENT and set(agents.order[:3]) == set(ANALYSTS)


def test_todays_partial_bar_does_not_change_the_trend(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    strategy, agents = _strategy(tmp_path, monkeypatch)
    frame = make_bars_frame([*range(1, 251), 1], start=et(2026, 9, 14) - timedelta(days=250))  # the last bar is dated today and crashed
    cast(FakeBroker, strategy.broker).bar_frames["SPY"] = frame
    strategy.initialize()

    strategy.on_trading_iteration()

    assert agents["growth_agent"].runs[0][1]["trends"]["SPY"] == _RISING


def test_a_failed_price_fetch_costs_only_that_label(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    strategy, agents = _strategy(tmp_path, monkeypatch)
    cast(FakeBroker, strategy.broker).bar_frames["GLD"] = make_bars_frame(range(1, 251), start=et(2025, 1, 1))
    fetch = strategy.get_historical_prices

    def failing_for_spy(symbol: str, *args: Any) -> Any:
        if symbol == "SPY":
            raise BrokerError("no data")
        return fetch(symbol, *args)

    monkeypatch.setattr(strategy, "get_historical_prices", failing_for_spy)
    strategy.initialize()

    strategy.on_trading_iteration()

    trends = agents[DISAGREEMENT].runs[0][1]["trends"]
    assert trends["SPY"] == "no price history" and trends["GLD"] == _RISING


def test_only_the_disagreement_agent_sees_its_last_basket(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    strategy, agents = _strategy(tmp_path, monkeypatch, held={"TLT": 40})
    strategy.initialize()
    agents[DISAGREEMENT].script = _submits(_BASKET)

    _session(strategy, 14)
    _session(strategy, 15)

    assert [context["last_basket"] for _, context in agents[DISAGREEMENT].runs] == [{}, _BASKET]  # what it said, not the TLT it holds
    assert all("last_basket" not in context for name in ANALYSTS for _, context in agents[name].runs)


def test_an_analyst_error_stops_the_iteration_before_any_order(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    strategy, agents = _strategy(tmp_path, monkeypatch)
    strategy.initialize()
    agents["inflation_agent"].error = AgentError("boom")
    agents[DISAGREEMENT].script = _submits({"SPY": 0.4, "GLD": 0.3, "SHV": 0.3})

    with pytest.raises(AgentError, match="boom"):
        strategy.on_trading_iteration()

    assert agents[DISAGREEMENT].runs == [] and cast(FakeBroker, strategy.broker).submitted == []


def test_initialize_fails_without_a_news_provider(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    strategy, _ = _strategy(tmp_path, monkeypatch, news=False)

    with pytest.raises(ConfigurationError, match="news provider"):
        strategy.initialize()


def test_backtesting_preloads_each_etf_once(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    strategy, _ = _strategy(tmp_path, monkeypatch)
    seen: dict[str, Any] = {}
    monkeypatch.setattr(Strategy, "run_backtesting", lambda self, **kwargs: seen.update(kwargs))

    strategy.run_backtesting()

    assert [a.symbol for a in seen["preload_assets"]] == list(UNIVERSE)  # SPY, the benchmark, is in it
    assert seen["timestep"] == "day" and seen["agent_telemetry"] is True


def test_disagreement_and_rebalance_run_on_the_strategy_thread(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    strategy, agents = _strategy(tmp_path, monkeypatch)
    strategy.initialize()
    agents[DISAGREEMENT].script = _submits({"SPY": 0.4, "GLD": 0.3, "SHV": 0.3})
    threads: list[int] = []
    rebalance = strategy._rebalancer.rebalance
    monkeypatch.setattr(strategy._rebalancer, "rebalance", lambda target: (threads.append(threading.get_ident()), rebalance(target))[1])

    strategy.on_trading_iteration()

    assert agents[DISAGREEMENT].thread == threading.get_ident()
    assert threads == [threading.get_ident()]


def test_a_holding_the_basket_leaves_out_is_sold(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    strategy, agents = _strategy(tmp_path, monkeypatch, held={"TLT": 40})  # 2,000 of TLT
    strategy.initialize()
    agents[DISAGREEMENT].script = _submits({"SPY": 0.4, "GLD": 0.3, "SHV": 0.3})

    strategy.on_trading_iteration()

    assert _sold(strategy) == {"TLT"}


def test_a_leveraged_fund_left_from_the_old_version_is_sold(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    strategy, agents = _strategy(tmp_path, monkeypatch, held={"TQQQ": 40})
    strategy.initialize()
    agents[DISAGREEMENT].script = _submits({"SPY": 0.4, "GLD": 0.3, "SHV": 0.3})

    strategy.on_trading_iteration()

    assert _sold(strategy) == {"TQQQ"}


def test_the_book_is_fully_invested_without_shv(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    strategy, agents = _strategy(tmp_path, monkeypatch, held={"SHV": 60})  # 6,000 of SHV at 100
    strategy.initialize()
    agents[DISAGREEMENT].script = _submits(_BASKET)

    strategy.on_trading_iteration()

    assert _bought(strategy) == {"SPY", "GLD"} and _sold(strategy) == {"SHV"}


def test_code_trades_on_tuesday_towards_the_average_of_the_baskets(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    strategy, agents = _strategy(tmp_path, monkeypatch)
    strategy.initialize()
    targets = _record_targets(strategy, monkeypatch)

    for day, basket in ((14, {"SPY": 0.5, "GLD": 0.4, "SHV": 0.1}), (15, _BASKET), (16, _BASKET), (21, _BASKET), (22, {"TLT": 0.5, "GLD": 0.4, "SHV": 0.1})):
        agents[DISAGREEMENT].script = _submits(basket)
        _session(strategy, day)

    assert [day for day, _ in targets] == [14, 22]  # the first session, then the next week's Tuesday
    assert targets[1][1] == pytest.approx({"SPY": 0.98 * 1.7 / 3.9, "GLD": 0.98 * 1.7 / 3.9, "TLT": 0.98 * 0.5 / 3.9})


def test_only_the_last_ten_baskets_count(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    strategy, agents = _strategy(tmp_path, monkeypatch)
    strategy.initialize()
    targets = _record_targets(strategy, monkeypatch)
    agents[DISAGREEMENT].script = _submits({"TLT": 0.5, "IEF": 0.4, "SHV": 0.1})
    _session(strategy, 1)
    agents[DISAGREEMENT].script = _submits(_BASKET)

    for day in (2, 3, 4, 7, 8, 9, 10, 11, 14, 15):
        _session(strategy, day)

    assert targets[-1][0] == 15 and set(targets[-1][1]) == {"SPY", "GLD"}


def test_a_restart_keeps_the_baskets_and_does_not_trade_twice(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    first, agents = _strategy(tmp_path, monkeypatch)
    first.initialize()
    agents[DISAGREEMENT].script = _submits(_BASKET)
    _session(first, 14)

    second, agents = _strategy(tmp_path, monkeypatch)
    second.initialize()
    targets = _record_targets(second, monkeypatch)
    agents[DISAGREEMENT].script = _submits({"SPY": 0.4, "TLT": 0.3, "SHV": 0.3})
    _session(second, 15)
    _session(second, 22)

    assert agents[DISAGREEMENT].runs[0][1]["last_basket"] == _BASKET
    assert [day for day, _ in targets] == [22] and "GLD" in targets[0][1]


def test_baskets_older_than_thirty_days_are_ignored_after_a_long_stop(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    strategy, agents = _strategy(tmp_path, monkeypatch)
    strategy.initialize()
    targets = _record_targets(strategy, monkeypatch)
    agents[DISAGREEMENT].script = _submits({"TLT": 0.5, "IEF": 0.4, "SHV": 0.1})
    _session(strategy, 14)
    agents[DISAGREEMENT].script = _submits({"EEM": 0.5, "IEF": 0.4, "SHV": 0.1})
    _session(strategy, 15)
    agents[DISAGREEMENT].script = _submits(_BASKET)

    _session(strategy, 15, month=10)  # 31 days after the first basket, 30 after the second

    assert set(targets[-1][1]) == {"EEM", "IEF", "SPY", "GLD"}
    _session(strategy, 24, month=11)
    assert agents[DISAGREEMENT].runs[-1][1]["last_basket"] == {}  # the agent is not shown an old basket either
    assert set(targets[-1][1]) == {"SPY", "GLD"}


def test_the_baskets_are_saved_in_the_data_folder(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    strategy, agents = _strategy(tmp_path, monkeypatch)
    strategy.initialize()
    agents[DISAGREEMENT].script = _submits(_BASKET)

    _session(strategy, 15)

    saved = json.loads((tmp_path / "data" / "ray_dalio" / "ray_dalio_state_paper.json").read_text(encoding="utf-8"))
    assert saved == {"version": 1, "baskets": {"2026-09-15": _BASKET}, "traded_on": "2026-09-15"}


def test_a_failed_rebalance_is_tried_again_the_next_session(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    strategy, agents = _strategy(tmp_path, monkeypatch)
    strategy.initialize()
    agents[DISAGREEMENT].script = _submits(_BASKET)
    _session(strategy, 8)
    with monkeypatch.context() as patch, pytest.raises(BrokerError):
        patch.setattr(strategy._rebalancer, "rebalance", _raise_broker_error)
        _session(strategy, 15)
    targets = _record_targets(strategy, monkeypatch)

    _session(strategy, 16)

    assert [day for day, _ in targets] == [16]


def test_a_backtest_starts_without_the_last_runs_baskets(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    for _ in range(2):
        strategy, agents = _strategy(tmp_path, monkeypatch, mode=TradingMode.BACKTESTING)
        strategy.initialize()
        agents[DISAGREEMENT].script = _submits(_BASKET)
        _session(strategy, 14)

        assert agents[DISAGREEMENT].runs[0][1]["last_basket"] == {}


def test_the_daily_run_starts_at_eleven(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    strategy, _ = _strategy(tmp_path, monkeypatch)
    strategy.initialize()

    assert strategy.iteration_start_time == time(11, 0)


def test_an_accepted_basket_and_its_reason_are_logged(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture) -> None:
    strategy, agents = _strategy(tmp_path, monkeypatch)
    strategy.initialize()
    agents[DISAGREEMENT].script = _submits({"SPY": 0.4, "GLD": 0.3, "SHV": 0.3})

    with caplog.at_level(logging.INFO):
        strategy.on_trading_iteration()

    assert any("basket" in text and "SPY" in text and "test" in text for text in caplog.messages)  # `_submits` gives the reason "test"


def test_no_basket_means_no_order_and_a_warning(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture) -> None:
    strategy, _ = _strategy(tmp_path, monkeypatch, held={"TLT": 40})
    strategy.initialize()

    with caplog.at_level(logging.WARNING):
        strategy.on_trading_iteration()

    assert cast(FakeBroker, strategy.broker).submitted == [] and "no basket submitted" in caplog.text


def test_a_session_without_a_basket_trades_on_the_earlier_ones(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture) -> None:
    strategy, agents = _strategy(tmp_path, monkeypatch)
    strategy.initialize()
    targets = _record_targets(strategy, monkeypatch)
    agents[DISAGREEMENT].script = _submits(_BASKET)
    _session(strategy, 14)
    agents[DISAGREEMENT].script = None  # the agent submits nothing this time

    with caplog.at_level(logging.WARNING):
        _session(strategy, 22)

    assert [day for day, _ in targets] == [14, 22] and targets[0][1] == targets[1][1] and "no basket submitted" in caplog.text
