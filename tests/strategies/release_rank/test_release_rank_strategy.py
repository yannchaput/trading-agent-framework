"""The strategy class: its settings, its agents, the weekly schedule and the point-in-time backtest."""

from __future__ import annotations

from datetime import date, datetime
from pathlib import Path
from typing import Any, cast

import pytest
from tests.fakes import FakeBroker, FakeClock, et

from trading_agent_framework.agents.manager import AgentManager
from trading_agent_framework.config.env import TradingMode
from trading_agent_framework.core import Strategy
from trading_agent_framework.utils.errors import ConfigurationError, FatalStrategyError
from trading_agent_strategies.common.all_stocks import backtest as all_stocks_backtest
from trading_agent_strategies.common.all_stocks.build import AllStocks
from trading_agent_strategies.common.pipeline import RunOutcome
from trading_agent_strategies.common.universe_history import UniverseHistory
from trading_agent_strategies.release_rank import ReleaseRankStrategy
from trading_agent_strategies.release_rank.parameters import ReleaseRankParams

TUESDAY, MONDAY = et(2026, 10, 6, 12), et(2026, 10, 5, 12)
HISTORY = UniverseHistory(built=date(2026, 11, 3), pool_date=date(2026, 10, 30), top_n=1200, min_price=10.0, min_dollar_volume=2e7, lookback=63, months={"2026-10": ("AAA", "BBB", "SHV")})


class FakeAgents:
    def __init__(self) -> None:
        self.created: list[dict[str, Any]] = []

    def create(self, **settings: Any) -> object:
        self.created.append(settings)
        return object()


class FakeReview:
    def __init__(self, *outcomes: RunOutcome) -> None:
        self.outcomes = list(outcomes)
        self.runs = 0

    def completed_today(self) -> bool:
        return self.runs > 0 and not self.outcomes

    def run(self) -> RunOutcome:
        self.runs += 1
        return self.outcomes.pop(0)


@pytest.fixture(autouse=True)
def _environment(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("SEC_EDGAR_USER_AGENT", "TestApp test@example.com")
    monkeypatch.setenv("LLM_BASE_URL", "http://localhost:1")
    monkeypatch.setenv("LLM_MODEL", "test-model")


def _strategy(tmp_path: Path, mode: TradingMode = TradingMode.PAPER, now: datetime = TUESDAY) -> tuple[ReleaseRankStrategy, FakeAgents]:
    universe = [] if mode is TradingMode.BACKTESTING else ["AAA", "SHV"]
    strategy = ReleaseRankStrategy(FakeBroker(FakeClock(now), strategy_name="release_rank"), mode=mode, universe=universe, bars_source=cast(Any, object()), project_root=tmp_path)
    agents = FakeAgents()
    strategy._agents = cast(AgentManager, agents)
    return strategy, agents


def test_initialize_creates_five_agents_that_hold_only_their_submit_tool(tmp_path: Path) -> None:
    strategy, agents = _strategy(tmp_path)

    strategy.initialize()

    tools = {agent["name"]: [tool.__name__ for tool in agent["tools"]] for agent in agents.created}
    assert tools == {"reader": ["submit_facts"], "demand": ["submit_rating"], "cash": ["submit_rating"], "edge": ["submit_rating"], "skeptic": ["submit_cuts"]}


def test_a_missing_sec_identity_stops_the_strategy_at_the_start(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("SEC_EDGAR_USER_AGENT")
    strategy, _ = _strategy(tmp_path)

    with pytest.raises(FatalStrategyError, match="SEC_EDGAR_USER_AGENT"):
        strategy.initialize()


def test_paper_and_live_need_a_universe(tmp_path: Path) -> None:
    with pytest.raises(ConfigurationError, match="universe"):
        ReleaseRankStrategy(FakeBroker(FakeClock(TUESDAY), strategy_name="release_rank"), mode=TradingMode.PAPER, project_root=tmp_path)


def test_the_review_runs_on_tuesday_only_and_once(tmp_path: Path) -> None:
    done = RunOutcome(completed=True, abandoned_streak=0)
    monday, _ = _strategy(tmp_path, now=MONDAY)
    monday.review = review = cast(Any, FakeReview(done))
    monday.on_trading_iteration()
    assert review.runs == 0

    tuesday, _ = _strategy(tmp_path)
    tuesday.review = review = cast(Any, FakeReview(done))
    tuesday.on_trading_iteration()
    tuesday.on_trading_iteration()
    assert review.runs == 1


def test_three_abandoned_reviews_in_a_row_stop_a_backtest_but_never_live(tmp_path: Path) -> None:
    third = RunOutcome(completed=False, abandoned_streak=3)
    backtest, _ = _strategy(tmp_path, TradingMode.BACKTESTING)
    backtest.review = cast(Any, FakeReview(third))
    with pytest.raises(FatalStrategyError, match="3 reviews"):
        backtest.on_trading_iteration()

    live, _ = _strategy(tmp_path)
    live.review = cast(Any, FakeReview(third))
    live.on_trading_iteration()


def test_a_backtest_trades_the_stocks_of_the_time(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    built = AllStocks(HISTORY, [], tmp_path, {"live": 2, "dead": 1})
    runs: list[dict[str, Any]] = []
    monkeypatch.setattr(all_stocks_backtest, "ensure_universe_history", lambda start, end: built)
    monkeypatch.setattr(all_stocks_backtest, "past_records", lambda *args: None)
    monkeypatch.setattr(Strategy, "run_backtesting", lambda self, **kwargs: runs.append(kwargs))
    strategy, _ = _strategy(tmp_path, TradingMode.BACKTESTING)

    strategy.run_backtesting(start=et(2026, 10, 1), end=et(2026, 10, 20))

    assert [asset.symbol for asset in runs[0]["preload_assets"]] == ["AAA", "BBB", "SHV", "SPY"]
    assert strategy._universe_on(date(2026, 10, 6)) == ["AAA", "BBB"]
    assert strategy.parameters["universe"]["dead"] == 1


@pytest.mark.parametrize(
    "wrong",
    [{"book_size": 20}, {"book_size": 40, "stock_weight": 0.02}, {"min_score_gain": 0}, {"stock_weight": 0.2}, {"rebalance_band": 0.1}, {"cash_buffer": 0.0}, {"rebalance_weekday": 6}],
)
def test_contradictory_settings_are_refused(wrong: dict[str, Any]) -> None:
    with pytest.raises(ValueError, match="ReleaseRankParams"):
        ReleaseRankParams(**wrong)
