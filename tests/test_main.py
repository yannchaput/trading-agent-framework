from __future__ import annotations

from datetime import datetime
from pathlib import Path

import pytest

from trading_agent_framework import main as main_module
from trading_agent_framework.backtesting.time_window import PredefinedWindow
from trading_agent_framework.config.env import TradingMode
from trading_agent_framework.utils.clock import MARKET_TZ


@pytest.fixture(autouse=True)
def _strategies_installed(monkeypatch: pytest.MonkeyPatch) -> None:
    """The names `main` finds; a test that needs another set patches `available_strategies` again."""
    monkeypatch.setattr(main_module, "available_strategies", lambda: {"bull_bear": None, "news_binary": None})


def test_no_strategies_installed_exits_with_the_install_hint(monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]) -> None:
    monkeypatch.setattr(main_module, "available_strategies", dict)
    monkeypatch.setattr("sys.argv", ["agent", "bull_bear", "backtesting"])

    with pytest.raises(SystemExit) as excinfo:
        main_module.main()

    assert excinfo.value.code == 1
    assert "uv sync --package trading-agent-strategies" in capsys.readouterr().out


def test_an_unknown_strategy_name_exits(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr("sys.argv", ["agent", "nope", "backtesting"])

    with pytest.raises(SystemExit) as excinfo:
        main_module.main()

    assert excinfo.value.code == 1


def test_backtesting_mode_builds_a_placeholder_and_never_a_live_broker(monkeypatch: pytest.MonkeyPatch) -> None:
    from rich.console import Console

    from trading_agent_framework.backtesting.placeholder import PlaceholderBroker

    seen: list[object] = []
    monkeypatch.setattr(main_module, "find_project_root", lambda: None)
    monkeypatch.setattr(main_module, "load_strategy_env", lambda *args, **kwargs: None)
    monkeypatch.setattr(main_module, "build_broker", lambda *a, **k: pytest.fail("a live broker was built for a backtest"))
    monkeypatch.setattr(main_module, "build_strategy", lambda strategy, broker, mode, window: seen.append(broker))

    main_module._run_strategy(Console(), TradingMode.BACKTESTING, "news_binary")

    [broker] = seen
    assert isinstance(broker, PlaceholderBroker)
    assert broker.strategy_name == "news_binary"


def test_a_configuration_error_exits_cleanly_in_paper_mode(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    from rich.console import Console

    from trading_agent_framework.utils.errors import ConfigurationError

    def refuse(strategy_name: str, *, env: object = None):
        raise ConfigurationError("Missing or blank ALPACA_API_KEY / ALPACA_API_SECRET environment variables")

    monkeypatch.setattr(main_module, "find_project_root", lambda: tmp_path)  # no Janus config there: standalone
    monkeypatch.setattr(main_module, "load_strategy_env", lambda *args, **kwargs: None)
    monkeypatch.setattr(main_module, "build_broker", refuse)

    with pytest.raises(SystemExit) as excinfo:
        main_module._run_strategy(Console(), TradingMode.PAPER, "news_binary")

    assert excinfo.value.code == 1


@pytest.mark.parametrize("mode", [TradingMode.PAPER, TradingMode.LIVE])
def test_a_strategy_never_runs_against_the_tastytrade_sandbox(monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str], tmp_path: Path, mode: TradingMode) -> None:
    from rich.console import Console

    from trading_agent_framework.brokers import factory

    monkeypatch.setattr(main_module, "find_project_root", lambda: tmp_path)  # no Janus config there: standalone
    monkeypatch.setattr(main_module, "load_strategy_env", lambda *args, **kwargs: None)
    monkeypatch.setitem(factory.BUILDERS, factory.BrokerKind.TASTYTRADE, lambda *a: pytest.fail("a sandbox broker was built for a strategy"))
    monkeypatch.setenv("BROKER", "tastytrade")
    monkeypatch.delenv("BROKER_API_IS_PAPER", raising=False)

    with pytest.raises(SystemExit) as excinfo:
        main_module._run_strategy(Console(width=500), mode, "news_binary")

    assert excinfo.value.code == 1
    assert "Tastytrade sandbox" in capsys.readouterr().out


def test_live_tastytrade_is_not_refused(monkeypatch: pytest.MonkeyPatch) -> None:
    from rich.console import Console
    from tests.fakes import FakeBroker, FakeClock, et

    built: list[str] = []
    monkeypatch.setattr(main_module, "find_project_root", lambda: None)
    monkeypatch.setattr(main_module, "load_strategy_env", lambda *args, **kwargs: None)
    monkeypatch.setattr(main_module, "build_broker", lambda name, env=None: built.append(name) or FakeBroker(FakeClock(et(2026, 10, 15, 10)), strategy_name=name))
    monkeypatch.setattr(main_module, "supervise", lambda build, *a, **k: build(None))
    monkeypatch.setattr(main_module, "build_strategy", lambda strategy, broker, mode, window: None)
    monkeypatch.setenv("BROKER", "tastytrade")
    monkeypatch.setenv("BROKER_API_IS_PAPER", "false")

    main_module._run_strategy(Console(width=500), TradingMode.LIVE, "news_binary")

    assert built == ["news_binary"]


def _run_main(monkeypatch: pytest.MonkeyPatch, *argv: str) -> list[tuple[str, TradingMode, PredefinedWindow | tuple[datetime, datetime] | None]]:
    calls: list[tuple[str, TradingMode, PredefinedWindow | tuple[datetime, datetime] | None]] = []
    monkeypatch.setattr("sys.argv", ["agent", *argv])
    monkeypatch.setattr(main_module, "_run_strategy", lambda console, mode, strategy, window=None, janus=False: calls.append((strategy, mode, window)))
    main_module.main()
    return calls


def test_window_option_reaches_the_run_wherever_it_sits(monkeypatch: pytest.MonkeyPatch) -> None:
    before = _run_main(monkeypatch, "--window", "2y_latest", "bull_bear", "backtesting")
    after = _run_main(monkeypatch, "bull_bear", "backtesting", "--window", "2y_latest")

    expected = [("bull_bear", TradingMode.BACKTESTING, PredefinedWindow.BI_YEAR_LATEST)]
    assert before == expected
    assert after == expected


def test_without_the_window_option_the_run_gets_none(monkeypatch: pytest.MonkeyPatch) -> None:
    assert _run_main(monkeypatch, "bull_bear", "backtesting") == [("bull_bear", TradingMode.BACKTESTING, None)]


def test_start_and_end_reach_the_run_as_market_midnights(monkeypatch: pytest.MonkeyPatch) -> None:
    calls = _run_main(monkeypatch, "bull_bear", "backtesting", "--start", "2024-09-02", "--end", "2026-11-14")

    window = (datetime(2024, 9, 2, tzinfo=MARKET_TZ), datetime(2026, 11, 14, tzinfo=MARKET_TZ))
    assert calls == [("bull_bear", TradingMode.BACKTESTING, window)]


@pytest.mark.parametrize(
    "argv",
    [
        ["--start", "2024-09-02"],
        ["--end", "2026-11-14"],
        ["--window", "2y", "--start", "2024-09-02", "--end", "2026-11-14"],
        ["--start", "02/09/2024", "--end", "2026-11-14"],
        ["--start", "2026-11-14", "--end", "2024-09-02"],
    ],
)
def test_a_bad_start_end_combination_exits_before_the_run(monkeypatch: pytest.MonkeyPatch, argv: list[str]) -> None:
    monkeypatch.setattr("sys.argv", ["agent", *argv, "bull_bear", "backtesting"])
    monkeypatch.setattr(main_module, "_run_strategy", lambda *a, **k: pytest.fail("the run started"))

    with pytest.raises(SystemExit) as excinfo:
        main_module.main()

    assert excinfo.value.code != 0


def test_an_unknown_window_exits_and_lists_the_valid_ones(monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]) -> None:
    monkeypatch.setattr("sys.argv", ["agent", "--window", "bi_year_latest", "bull_bear", "backtesting"])

    with pytest.raises(SystemExit) as excinfo:
        main_module.main()

    assert excinfo.value.code != 0
    assert "2y_latest" in capsys.readouterr().err


@pytest.mark.parametrize("mode", [TradingMode.PAPER, TradingMode.LIVE])
def test_a_window_is_refused_outside_backtesting(monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str], mode: TradingMode) -> None:
    from rich.console import Console

    monkeypatch.setattr(main_module, "find_project_root", lambda: pytest.fail("the run started despite --window"))
    monkeypatch.setattr(main_module, "build_broker", lambda *a, **k: pytest.fail("a broker was built despite --window"))

    with pytest.raises(SystemExit) as excinfo:
        main_module._run_strategy(Console(width=500), mode, "bull_bear", PredefinedWindow.MONTH)

    assert excinfo.value.code == 1
    assert "backtesting" in capsys.readouterr().out


def test_the_window_reaches_build_strategy(monkeypatch: pytest.MonkeyPatch) -> None:
    from rich.console import Console

    seen: list[PredefinedWindow | None] = []
    monkeypatch.setattr(main_module, "find_project_root", lambda: None)
    monkeypatch.setattr(main_module, "load_strategy_env", lambda *args, **kwargs: None)
    monkeypatch.setattr(main_module, "build_strategy", lambda strategy, broker, mode, window: seen.append(window))

    main_module._run_strategy(Console(), TradingMode.BACKTESTING, "bull_bear", PredefinedWindow.MONTH)

    assert seen == [PredefinedWindow.MONTH]


def test_janus_and_standalone_together_is_a_usage_error(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr("sys.argv", ["agent", "--janus", "--standalone", "bull_bear", "paper"])
    monkeypatch.setattr(main_module, "_run_strategy", lambda *a, **k: pytest.fail("the run started"))

    with pytest.raises(SystemExit) as excinfo:
        main_module.main()

    assert excinfo.value.code == 2


def test_janus_is_refused_in_backtesting(monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]) -> None:
    monkeypatch.setattr("sys.argv", ["agent", "bull_bear", "backtesting", "--janus"])
    monkeypatch.setattr(main_module, "find_project_root", lambda: pytest.fail("the run started despite --janus"))

    with pytest.raises(SystemExit) as excinfo:
        main_module.main()

    assert excinfo.value.code == 1
    assert "--janus applies to live and paper only" in capsys.readouterr().out


@pytest.mark.parametrize(("flags", "janus"), [(["--janus"], True), (["--standalone"], False), ([], False)])
def test_the_janus_flag_reaches_supervise(monkeypatch: pytest.MonkeyPatch, flags: list[str], janus: bool) -> None:
    from tests.fakes import FakeBroker, FakeClock, et

    seen: list[tuple[str, TradingMode, bool]] = []

    def supervise(build, strategy, mode, janus, project_root):
        seen.append((strategy, mode, janus))
        return build(None)

    monkeypatch.setattr("sys.argv", ["agent", "bull_bear", "paper", *flags])
    monkeypatch.setattr(main_module, "find_project_root", lambda: None)
    monkeypatch.setattr(main_module, "load_strategy_env", lambda *args, **kwargs: None)
    monkeypatch.setattr(main_module, "build_broker", lambda name, env=None: FakeBroker(FakeClock(et(2026, 12, 9, 10)), strategy_name=name))
    monkeypatch.setattr(main_module, "supervise", supervise)
    monkeypatch.setattr(main_module, "build_strategy", lambda strategy, broker, mode, window: None)
    monkeypatch.delenv("BROKER", raising=False)

    main_module.main()

    assert seen == [("bull_bear", TradingMode.PAPER, janus)]


def test_janus_skips_the_tastytrade_sandbox_guard(monkeypatch: pytest.MonkeyPatch) -> None:
    # Under --janus the broker comes from the Janus config's Alpaca keys: the strategy's BROKER does not apply.
    from tests.fakes import FakeBroker, FakeClock, et

    seen: list[bool] = []

    def supervise(build, strategy, mode, janus, project_root):
        seen.append(janus)
        return FakeBroker(FakeClock(et(2026, 12, 9, 10)), strategy_name=strategy)

    monkeypatch.setattr("sys.argv", ["agent", "--janus", "bull_bear", "paper"])
    monkeypatch.setattr(main_module, "find_project_root", lambda: None)
    monkeypatch.setattr(main_module, "load_strategy_env", lambda *args, **kwargs: None)
    monkeypatch.setattr(main_module, "supervise", supervise)
    monkeypatch.setattr(main_module, "build_strategy", lambda strategy, broker, mode, window: None)
    monkeypatch.setenv("BROKER", "tastytrade")
    monkeypatch.setenv("BROKER_API_IS_PAPER", "true")

    main_module.main()

    assert seen == [True]


def test_main_hands_supervise_a_builder_for_the_strategy(monkeypatch: pytest.MonkeyPatch) -> None:
    from tests.fakes import FakeBroker, FakeClock, et

    built: list[tuple[str, object]] = []
    env = {"ALPACA_API_KEY": "janus-key"}

    def build_broker(strategy_name, *, env=None):
        built.append((strategy_name, env))
        return FakeBroker(FakeClock(et(2026, 12, 9, 10)), strategy_name=strategy_name)

    monkeypatch.setattr("sys.argv", ["agent", "--janus", "bull_bear", "paper"])
    monkeypatch.setattr(main_module, "find_project_root", lambda: None)
    monkeypatch.setattr(main_module, "load_strategy_env", lambda *args, **kwargs: None)
    monkeypatch.setattr(main_module, "build_broker", build_broker)
    monkeypatch.setattr(main_module, "supervise", lambda build, *a, **k: build(env))
    monkeypatch.setattr(main_module, "build_strategy", lambda strategy, broker, mode, window: None)
    monkeypatch.delenv("BROKER", raising=False)

    main_module.main()

    assert built == [("bull_bear", env)]


def test_help_lists_janus_and_standalone(monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]) -> None:
    monkeypatch.setattr("sys.argv", ["agent", "--help"])

    with pytest.raises(SystemExit):
        main_module.main()

    out = capsys.readouterr().out
    assert "--janus" in out
    assert "--standalone" in out
