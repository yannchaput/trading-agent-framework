from __future__ import annotations

from pathlib import Path

import pytest
from tests.fakes import FakeBroker, FakeClock, et

from trading_agent_framework.backtesting.time_window import PredefinedWindow, backtest_window
from trading_agent_framework.config.env import TradingMode
from trading_agent_framework.utils.strategy_factory import available_strategies, build_strategy
from trading_agent_strategies import builders
from trading_agent_strategies.bill_ackman import BillAckmanStrategy
from trading_agent_strategies.bull_bear import BullBearStrategy
from trading_agent_strategies.congress_trades import CongressTradesStrategy
from trading_agent_strategies.cross_momentum import CrossMomentumStrategy
from trading_agent_strategies.diamonds import DiamondsStrategy
from trading_agent_strategies.earnings_drift import EarningsDriftStrategy
from trading_agent_strategies.earnings_open import EarningsOpenStrategy
from trading_agent_strategies.insider_trades import InsiderTradesStrategy
from trading_agent_strategies.news_builtin import NewsBinaryStrategy
from trading_agent_strategies.orb import OrbStrategy
from trading_agent_strategies.ray_dalio import RayDalioStrategy
from trading_agent_strategies.release_rank import ReleaseRankStrategy
from trading_agent_strategies.vwap_pullback import VwapPullbackStrategy


def _broker(strategy: str) -> FakeBroker:
    return FakeBroker(FakeClock(et(2026, 9, 14, 10)), strategy_name=strategy)


def _universe_of(strategy: object) -> list[str]:
    # CrossMomentumStrategy keeps it in `vars` (minus the sleeve assets); the others expose `universe`
    return strategy.vars.universe if isinstance(strategy, CrossMomentumStrategy) else strategy.universe  # type: ignore[attr-defined]


def _set_universe(monkeypatch: pytest.MonkeyPatch, universe: list[str]) -> None:
    monkeypatch.setattr(builders, "load_cross_momentum_universe", lambda: universe)


def test_the_installed_strategy_names_are_the_cli_names() -> None:
    assert set(available_strategies()) == {
        "bill_ackman",
        "bull_bear",
        "congress_trades",
        "cross_momentum",
        "diamonds_in_the_rough",
        "earnings_drift",
        "earnings_drift_baseline",
        "earnings_open",
        "fallout_defensive_swing",
        "fallout_defensive_swing_leveraged",
        "insider_trades",
        "news_binary",
        "orb",
        "ray_dalio",
        "release_rank",
        "sector_pods",
        "vwap_pullback_continuation",
    }


def test_every_strategy_entry_point_loads_a_builder() -> None:
    for name, entry_point in available_strategies().items():
        assert callable(entry_point.load()), name


def test_news_binary_returns_the_strategy() -> None:
    strategy = build_strategy("news_binary", _broker("news_binary"), TradingMode.BACKTESTING)

    assert isinstance(strategy, NewsBinaryStrategy)
    assert strategy.is_backtesting


def test_orb_returns_the_strategy() -> None:
    strategy = build_strategy("orb", _broker("orb"), TradingMode.BACKTESTING)

    assert isinstance(strategy, OrbStrategy)
    assert strategy.is_backtesting


def test_ray_dalio_returns_the_strategy() -> None:
    strategy = build_strategy("ray_dalio", _broker("ray_dalio"), TradingMode.BACKTESTING)

    assert isinstance(strategy, RayDalioStrategy)
    assert strategy.is_backtesting


@pytest.mark.parametrize(("name", "strategy"), [("diamonds_in_the_rough", DiamondsStrategy), ("earnings_open", EarningsOpenStrategy), ("orb", OrbStrategy)])
def test_a_strategy_on_all_stocks_needs_their_list_except_in_a_backtest(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture, name: str, strategy: type) -> None:
    monkeypatch.setattr(builders, "default_output_dir", lambda: tmp_path)
    broker = _broker(name)

    assert build_strategy(name, broker, TradingMode.PAPER) is None
    assert "batch-universe --all-stocks" in caplog.text
    assert isinstance(build_strategy(name, broker, TradingMode.BACKTESTING), strategy)
    (tmp_path / "us_stock_universe_all.json").write_text("{}")
    assert isinstance(build_strategy(name, broker, TradingMode.PAPER), strategy)


def test_congress_trades_returns_the_strategy_without_needing_a_universe_file(monkeypatch: pytest.MonkeyPatch) -> None:
    _set_universe(monkeypatch, [])

    strategy = build_strategy("congress_trades", _broker("congress_trades"), TradingMode.BACKTESTING)

    assert isinstance(strategy, CongressTradesStrategy)
    assert strategy.is_backtesting


def test_insider_trades_returns_the_strategy_without_needing_a_universe_file(monkeypatch: pytest.MonkeyPatch) -> None:
    _set_universe(monkeypatch, [])

    strategy = build_strategy("insider_trades", _broker("insider_trades"), TradingMode.BACKTESTING)

    assert isinstance(strategy, InsiderTradesStrategy)
    assert strategy.is_backtesting


@pytest.mark.parametrize(
    ("name", "strategy_class"),
    [
        ("bill_ackman", BillAckmanStrategy),
        ("earnings_drift", EarningsDriftStrategy),
        ("earnings_drift_baseline", EarningsDriftStrategy),
        ("vwap_pullback_continuation", VwapPullbackStrategy),
    ],
)
def test_universe_strategies_receive_the_universe(monkeypatch: pytest.MonkeyPatch, name: str, strategy_class: type) -> None:
    _set_universe(monkeypatch, ["AAA", "BBB"])

    strategy = build_strategy(name, _broker(name), TradingMode.BACKTESTING)

    assert isinstance(strategy, strategy_class)
    assert _universe_of(strategy) == ["AAA", "BBB"]
    assert strategy.is_backtesting


@pytest.mark.parametrize(
    "name",
    [
        "bill_ackman",
        "earnings_drift",
        "earnings_drift_baseline",
        "vwap_pullback_continuation",
    ],
)
def test_universe_strategies_return_none_and_warn_without_a_universe(monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture, name: str) -> None:
    _set_universe(monkeypatch, [])

    with caplog.at_level("WARNING"):
        assert build_strategy(name, _broker(name), TradingMode.BACKTESTING) is None

    assert "batch-universe" in caplog.text


def test_earnings_drift_variants(monkeypatch: pytest.MonkeyPatch) -> None:
    _set_universe(monkeypatch, ["AAA"])
    agent = build_strategy("earnings_drift", _broker("earnings_drift"), TradingMode.BACKTESTING)
    baseline = build_strategy("earnings_drift_baseline", _broker("earnings_drift_baseline"), TradingMode.BACKTESTING)

    assert isinstance(agent, EarningsDriftStrategy) and agent.settings.agent_enabled
    assert isinstance(baseline, EarningsDriftStrategy) and not baseline.settings.agent_enabled
    for strategy in (agent, baseline):  # each builder picks its own window; the length is a parameter, so only its shape is pinned
        start, end = strategy.parameters["backtesting_start"], strategy.parameters["backtesting_end"]
        assert start.tzinfo is not None and end.tzinfo is not None  # run_backtest refuses naive bounds
        assert start < end


# --- cross_momentum backtests take their universe from the history, not from the universe file ------------------


def test_backtest_mode_builds_cross_momentum_without_the_universe_file(monkeypatch: pytest.MonkeyPatch) -> None:
    def fail() -> list[str]:
        raise AssertionError("a point-in-time backtest must not read today's universe file")

    monkeypatch.setattr(builders, "load_cross_momentum_universe", fail)

    strategy = build_strategy("cross_momentum", _broker("cross_momentum"), TradingMode.BACKTESTING)

    assert isinstance(strategy, CrossMomentumStrategy)
    assert strategy.is_backtesting
    assert strategy.vars.universe == []  # filled from the history by run_backtesting


def test_paper_mode_still_gives_cross_momentum_the_universe_file(monkeypatch: pytest.MonkeyPatch) -> None:
    _set_universe(monkeypatch, ["AAA", "BBB"])

    strategy = build_strategy("cross_momentum", FakeBroker(FakeClock(et(2026, 9, 14, 10)), strategy_name="cross_momentum", is_paper=True), TradingMode.PAPER)

    assert isinstance(strategy, CrossMomentumStrategy)
    assert strategy.vars.universe == ["AAA", "BBB"]


def test_paper_mode_still_needs_the_universe_file_for_cross_momentum(monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture) -> None:
    _set_universe(monkeypatch, [])

    with caplog.at_level("WARNING"):
        assert build_strategy("cross_momentum", FakeBroker(FakeClock(et(2026, 9, 14, 10)), strategy_name="cross_momentum", is_paper=True), TradingMode.PAPER) is None

    assert "batch-universe" in caplog.text


def test_backtest_mode_builds_bull_bear_without_the_universe_file(monkeypatch: pytest.MonkeyPatch) -> None:
    def fail() -> list[str]:
        raise AssertionError("a point-in-time backtest must not read today's universe file")

    monkeypatch.setattr(builders, "load_cross_momentum_universe", fail)

    strategy = build_strategy("bull_bear", _broker("bull_bear"), TradingMode.BACKTESTING)

    assert isinstance(strategy, BullBearStrategy)
    assert strategy.is_backtesting
    assert strategy.universe == []  # filled from the history by run_backtesting


def test_release_rank_reads_the_universe_file_in_paper_but_never_in_a_backtest(monkeypatch: pytest.MonkeyPatch) -> None:
    broker = FakeBroker(FakeClock(et(2026, 9, 14, 10)), strategy_name="release_rank", is_paper=True)
    _set_universe(monkeypatch, ["AAA", "BBB"])
    paper = build_strategy("release_rank", broker, TradingMode.PAPER)
    backtest = build_strategy("release_rank", _broker("release_rank"), TradingMode.BACKTESTING)

    assert isinstance(paper, ReleaseRankStrategy) and paper.universe == ["AAA", "BBB"]
    assert isinstance(backtest, ReleaseRankStrategy) and backtest.universe == []


def test_paper_mode_still_gives_bull_bear_the_universe_file(monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture) -> None:
    broker = FakeBroker(FakeClock(et(2026, 9, 14, 10)), strategy_name="bull_bear", is_paper=True)
    _set_universe(monkeypatch, ["AAA", "BBB"])
    strategy = build_strategy("bull_bear", broker, TradingMode.PAPER)
    assert isinstance(strategy, BullBearStrategy) and strategy.universe == ["AAA", "BBB"]

    _set_universe(monkeypatch, [])
    with caplog.at_level("WARNING"):
        assert build_strategy("bull_bear", broker, TradingMode.PAPER) is None
    assert "batch-universe" in caplog.text


@pytest.mark.parametrize("name", ["bill_ackman", "earnings_drift", "vwap_pullback_continuation"])
def test_the_other_universe_strategies_still_need_the_file_in_a_backtest(monkeypatch: pytest.MonkeyPatch, name: str) -> None:
    _set_universe(monkeypatch, [])

    assert build_strategy(name, _broker(name), TradingMode.BACKTESTING) is None


# --- a window overrides the one a strategy defaults to ---------------------------------------------------------


@pytest.mark.parametrize("name", sorted(available_strategies()))
def test_a_window_replaces_every_strategys_default_window(monkeypatch: pytest.MonkeyPatch, name: str) -> None:
    _set_universe(monkeypatch, ["AAA"])
    start, end = backtest_window(PredefinedWindow.MONTH)

    strategy = build_strategy(name, _broker(name), TradingMode.BACKTESTING, PredefinedWindow.MONTH)

    assert strategy is not None
    assert (strategy.parameters["backtesting_start"], strategy.parameters["backtesting_end"]) == (start, end)


def test_without_a_window_a_strategy_keeps_its_default(monkeypatch: pytest.MonkeyPatch) -> None:
    _set_universe(monkeypatch, ["AAA"])
    start, end = backtest_window(PredefinedWindow.BI_YEAR_LATEST)

    strategy = build_strategy("ray_dalio", _broker("ray_dalio"), TradingMode.BACKTESTING)

    assert strategy is not None
    assert (strategy.parameters["backtesting_start"], strategy.parameters["backtesting_end"]) == (start, end)
