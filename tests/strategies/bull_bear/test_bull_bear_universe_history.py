"""bull_bear backtests trade the point-in-time universe history, never today's universe file.

`run_backtesting` first makes sure the history covers the window (a failure stops the run before it starts), records
it in `parameters` (so `settings.json` shows it) and preloads the union of the window's lists; the review then asks
for the list of each review's date.
"""

from __future__ import annotations

import json
from dataclasses import replace
from datetime import date, datetime
from pathlib import Path
from typing import Any, cast

import pytest
from tests.backtesting.fakes import FakeBacktestDataSource
from tests.fakes import FakeBroker, FakeClock, FakeNewsProvider, et
from tests.strategies.bull_bear.test_bull_bear_strategy import _FakeAgents
from tests.strategies.common.all_stocks.all_stocks_helpers import cached_universe

from trading_agent_framework.agents.manager import AgentManager
from trading_agent_framework.config.env import TradingMode
from trading_agent_framework.core import Strategy
from trading_agent_framework.entities.asset import Asset
from trading_agent_framework.utils.clock import MARKET_TZ
from trading_agent_framework.utils.errors import ConfigurationError, FatalStrategyError, UniverseHistoryError
from trading_agent_strategies.bull_bear import agent_bull_bear
from trading_agent_strategies.bull_bear.agent_bull_bear import BullBearStrategy
from trading_agent_strategies.common.all_stocks import backtest as all_stocks_backtest
from trading_agent_strategies.common.all_stocks import sec_records
from trading_agent_strategies.common.all_stocks.build import AllStocks
from trading_agent_strategies.common.all_stocks.data import AllStocksBacktestData
from trading_agent_strategies.common.all_stocks.listings import Listing
from trading_agent_strategies.common.sector_provider import SectorProvider
from trading_agent_strategies.common.universe_history import UniverseHistory


def _history(**months: tuple[str, ...]) -> UniverseHistory:
    """`_history(m2024_02=("A", "B"))`: the key's underscore form stands for "2024-02"."""
    return UniverseHistory(
        built=date(2026, 11, 3),
        pool_date=date(2026, 10, 30),
        top_n=1200,
        min_price=5.0,
        min_dollar_volume=20_000_000.0,
        lookback=63,
        months={key[1:].replace("_", "-"): symbols for key, symbols in months.items()},
    )


@pytest.fixture(autouse=True)
def _sec_user_agent(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("SEC_EDGAR_USER_AGENT", "TestApp test@example.com")


HISTORY = _history(m2024_02=("A", "B", "SHV"), m2024_03=("B", "C"))


def _strategy(mode: TradingMode, now: datetime | None = None, **kwargs: Any) -> BullBearStrategy:
    if mode is not TradingMode.BACKTESTING:
        kwargs.setdefault("bars_source", object())
    return BullBearStrategy(FakeBroker(FakeClock(now or et(2024, 2, 1, 7), []), "bull_bear"), mode=mode, **kwargs)


# --- the review reads the list of the review's month --------------------------------------------------------


@pytest.mark.parametrize(("review_date", "expected"), [(date(2024, 2, 13), ["A", "B"]), (date(2024, 3, 12), ["B", "C"])])  # SHV is parking, never a stock
def test_a_backtest_ranks_the_month_list_of_each_review_date(review_date: date, expected: list[str]) -> None:
    strategy = _strategy(TradingMode.BACKTESTING)
    strategy._history = HISTORY

    assert strategy._universe_on(review_date) == expected


def test_a_month_missing_from_the_history_aborts_the_run_instead_of_abandoning_a_review() -> None:
    strategy = _strategy(TradingMode.BACKTESTING)
    strategy._history = HISTORY

    with pytest.raises(FatalStrategyError, match="2024-04"):
        strategy._universe_on(date(2024, 4, 9))


@pytest.mark.parametrize("mode", [TradingMode.PAPER, TradingMode.LIVE])
def test_paper_and_live_rank_the_universe_they_were_built_with(mode: TradingMode) -> None:
    strategy = _strategy(mode, universe=["AAA", "SHV", "BBB"])

    assert strategy._universe_on(date(2026, 10, 6)) == ["AAA", "BBB"] == strategy._universe_on(date(2027, 1, 5))


def test_the_review_is_wired_to_the_per_date_list(tmp_path: Path) -> None:
    strategy = _strategy(TradingMode.BACKTESTING, project_root=tmp_path, sector_of=lambda symbol: "Technology", fundamentals_of=lambda symbol, as_of: {})
    strategy.broker.news = FakeNewsProvider()
    strategy._agents = cast(AgentManager, _FakeAgents())
    strategy._history = HISTORY

    strategy.initialize()

    assert strategy.review is not None
    assert strategy.review._universe_on(date(2024, 3, 12)) == ["B", "C"]


# --- construction -----------------------------------------------------------------------------------------------


def test_a_backtest_can_be_built_without_a_universe() -> None:
    assert _strategy(TradingMode.BACKTESTING).universe == []


@pytest.mark.parametrize("mode", [TradingMode.PAPER, TradingMode.LIVE])
def test_paper_and_live_still_refuse_to_run_without_a_universe(mode: TradingMode) -> None:
    with pytest.raises(ConfigurationError, match="universe"):
        _strategy(mode)
    with pytest.raises(ConfigurationError, match="universe"):
        _strategy(mode, universe=[])


# --- run_backtesting --------------------------------------------------------------------------------------------


class _Edgar:
    """B reported as Abiomed in 2024; only A is still listed, and C's ticker belongs to another company today."""

    def get_filers_table(self, year: int, quarter: int) -> str:
        row = "2\tABIOMED INC\t3841\t10-Q\t20240208\tb-20231231_htm.xml" if (year, quarter) == (2024, 1) else ""
        return f"cik\tname\tsic\tform\tfiled\tinstance\n{row}".rstrip()

    def tickers_by_cik(self) -> dict[str, set[str]]:
        return {"0000000001": {"A"}, "0000000009": {"C"}}

    def get_submissions_payload(self, cik: str, *, as_of: datetime) -> dict[str, Any]:
        return {"sic": "3841"}


class Recorder:
    """Stands in for `ensure_universe_history` and for `Strategy.run_backtesting`."""

    def __init__(self, error: Exception | None = None) -> None:
        self.error = error
        self.ensure_calls: list[tuple[date, date]] = []
        self.runs: list[dict[str, Any]] = []
        self.built = AllStocks(HISTORY, [], Path(), {"live": 3, "dead": 2})

    def ensure(self, start: date, end: date) -> AllStocks:
        self.ensure_calls.append((start, end))
        if self.error is not None:
            raise self.error
        return self.built

    def run(self, strategy: Any, **kwargs: Any) -> str:
        self.runs.append(kwargs)
        return "result"


def _recorder(monkeypatch: pytest.MonkeyPatch, error: Exception | None = None) -> Recorder:
    recorder = Recorder(error)
    monkeypatch.setattr(all_stocks_backtest, "ensure_universe_history", recorder.ensure)
    monkeypatch.setattr(agent_bull_bear, "default_client", lambda root: _Edgar())
    monkeypatch.setattr(Strategy, "run_backtesting", lambda self, **kwargs: recorder.run(self, **kwargs))
    monkeypatch.setattr(sec_records, "read_renames", lambda *args: {})
    return recorder


def _runnable() -> BullBearStrategy:
    return _strategy(TradingMode.BACKTESTING, parameters={"backtesting_start": datetime(2024, 2, 5, tzinfo=MARKET_TZ), "backtesting_end": datetime(2024, 3, 29, tzinfo=MARKET_TZ)})


def test_run_backtesting_ensures_the_history_over_the_window(monkeypatch: pytest.MonkeyPatch) -> None:
    recorder = _recorder(monkeypatch)
    strategy = _runnable()

    assert strategy.run_backtesting() == "result"

    assert recorder.ensure_calls == [(date(2024, 2, 5), date(2024, 3, 29))]
    assert strategy._history is HISTORY


def test_run_backtesting_takes_the_window_from_the_overrides(monkeypatch: pytest.MonkeyPatch) -> None:
    recorder = _recorder(monkeypatch)

    _runnable().run_backtesting(start=datetime(2024, 3, 4, tzinfo=MARKET_TZ), end=datetime(2024, 3, 22, tzinfo=MARKET_TZ))

    assert recorder.ensure_calls == [(date(2024, 3, 4), date(2024, 3, 22))]
    assert recorder.runs[0]["start"] == datetime(2024, 3, 4, tzinfo=MARKET_TZ)


def test_bull_bear_backtest_preloads_the_union_and_records_the_universe(monkeypatch: pytest.MonkeyPatch) -> None:
    recorder = _recorder(monkeypatch)
    strategy = _runnable()

    strategy.run_backtesting()

    assert [asset.symbol for asset in recorder.runs[0]["preload_assets"]] == ["A", "B", "C", "SHV", "SPY"]  # the union, the parking symbol once, the benchmark
    assert strategy.parameters["universe"] == {
        "mode": "point_in_time",
        "history_built": "2026-11-03",
        "pool_date": "2026-10-30",
        "top_n": 1200,
        "pool_size": 0,
        "unanswered_count": 0,
        "bars_absent_count": 0,
        "live": 3,
        "dead": 2,
    }
    json.dumps(strategy.parameters["universe"])  # strictly serialisable: settings.json writes parameters out


def test_a_bull_bear_backtest_reads_every_price_from_the_cache(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    recorder = _recorder(monkeypatch)
    recorder.built = cached_universe(tmp_path, HISTORY, date(2023, 1, 2), date(2024, 3, 29))
    _runnable().run_backtesting()
    download = FakeBacktestDataSource()
    window = datetime(2023, 1, 2, tzinfo=MARKET_TZ), datetime(2024, 3, 29, tzinfo=MARKET_TZ)
    source = recorder.runs[0]["data_source"](*window, inner=download)
    assert isinstance(source, AllStocksBacktestData)

    source.load(recorder.runs[0]["preload_assets"], *window, "day")

    assert all(source.bars(asset, et(2024, 3, 1), 300, "day") for asset in recorder.runs[0]["preload_assets"])
    assert (download.load_calls, download.bars_calls) == ([], [])


def test_bull_bear_backtest_records_the_pool_counts_of_the_history(monkeypatch: pytest.MonkeyPatch) -> None:
    recorder = _recorder(monkeypatch)
    recorder.built = replace(recorder.built, history=replace(HISTORY, pool_size=5400, unanswered=("U1",), bars_absent=("B1", "B2")))
    strategy = _runnable()

    strategy.run_backtesting()

    universe = strategy.parameters["universe"]
    assert (universe["pool_size"], universe["unanswered_count"], universe["bars_absent_count"]) == (5400, 1, 2)


def test_a_failing_history_stops_the_bull_bear_backtest(monkeypatch: pytest.MonkeyPatch) -> None:
    recorder = _recorder(monkeypatch, UniverseHistoryError("no pool"))

    with pytest.raises(UniverseHistoryError, match="no pool"):
        _runnable().run_backtesting()

    assert recorder.runs == []


# --- what the agents are told about a company that is gone ------------------------------------------------------


def test_a_backtest_searches_the_news_of_a_gone_company_under_its_name_of_that_day(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    recorder = _recorder(monkeypatch)
    gone = Listing("B@2024-03-20", "B@2024-03-20", "B", "0000000002", "B CORP", date(2023, 1, 2), date(2024, 3, 20))
    recorder.built = replace(recorder.built, listings=[gone])
    _runnable().run_backtesting()

    source = recorder.runs[0]["data_source"](et(2024, 2, 5), et(2024, 3, 29), inner=FakeBacktestDataSource())

    assert source.company_name(Asset("B"), et(2024, 3, 12)) == "ABIOMED INC"  # its 10-Q of 2024-02-08


def test_the_sector_does_not_tell_which_companies_will_disappear(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(agent_bull_bear, "default_client", lambda root: _Edgar())
    monkeypatch.setattr(SectorProvider, "get_sector", lambda self, symbol: {"A": "Energy", "C": "Utilities"}.get(symbol, "UNKNOWN"))
    owners = {"A": "0000000001", "B": "0000000002", "C": "0000000003"}
    strategy = _strategy(TradingMode.BACKTESTING)
    monkeypatch.setattr(strategy.broker, "company_id", owners.get)
    cast(FakeBroker, strategy.broker).news = FakeNewsProvider()
    strategy._agents = cast(AgentManager, _FakeAgents())
    strategy.initialize()
    assert strategy.review is not None
    sector_of = strategy.review._sector_of

    assert sector_of("A") == "Energy"  # still listed: Yahoo's
    assert sector_of("B") == "Healthcare"  # gone: its SEC industry code, never "UNKNOWN"
    assert sector_of("C") == "Healthcare"  # another company has the ticker today: not that one's sector


def test_paper_and_live_ask_yahoo_for_the_sector(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(SectorProvider, "get_sector", lambda self, symbol: "Energy")
    strategy = _strategy(TradingMode.PAPER, universe=["A"])
    cast(FakeBroker, strategy.broker).news = FakeNewsProvider()
    strategy._agents = cast(AgentManager, _FakeAgents())
    strategy.initialize()
    assert strategy.review is not None

    assert strategy.review._sector_of("A") == "Energy"


@pytest.mark.parametrize(("mode", "expected"), [(TradingMode.BACKTESTING, "SQUARE, INC."), (TradingMode.PAPER, "BLOCK, INC.")])
def test_only_a_backtest_asks_the_broker_for_the_name_of_the_day(mode: TradingMode, expected: str, monkeypatch: pytest.MonkeyPatch) -> None:
    edgar: Any = _Edgar()
    edgar.ticker_to_cik = lambda symbol: "0001512673"
    edgar.get_company_facts_payload = lambda cik, *, as_of: {"entityName": "BLOCK, INC."}
    monkeypatch.setattr(agent_bull_bear, "default_client", lambda root: edgar)
    strategy = _strategy(mode, universe=["XYZ"])
    monkeypatch.setattr(strategy.broker, "company_name", lambda symbol: "SQUARE, INC.", raising=False)
    cast(FakeBroker, strategy.broker).news = FakeNewsProvider()
    strategy._agents = cast(AgentManager, _FakeAgents())
    strategy.initialize()
    assert strategy.review is not None

    assert strategy.review._fundamentals_of("XYZ", et(2024, 2, 6))["company"] == expected


def test_the_researchers_statements_are_read_under_the_ticker_of_the_time(monkeypatch: pytest.MonkeyPatch) -> None:
    edgar: Any = _Edgar()
    edgar.ticker_to_cik = lambda symbol: f"today's {symbol}"
    asked: list[str] = []
    edgar.get_company_facts_payload = lambda cik, *, as_of: asked.append(cik) or {}
    monkeypatch.setattr(agent_bull_bear, "default_client", lambda root: edgar)
    strategy = _strategy(TradingMode.BACKTESTING)
    monkeypatch.setattr(strategy.broker, "company_id", lambda symbol: {"XYZ": "square"}.get(symbol), raising=False)
    cast(FakeBroker, strategy.broker).news = FakeNewsProvider()
    agents = _FakeAgents()
    strategy._agents = cast(AgentManager, agents)
    strategy.initialize()
    assert strategy.review is not None
    strategy.review._symbol_of["SQ"] = "XYZ"
    researcher = next(created for created in agents.created if created["name"] == "researcher")
    statement = next(tool for tool in researcher["tools"] if tool.__name__ == "get_income_statement")

    assert statement("SQ")["symbol"] == "SQ"
    statement("AMD")
    assert asked == ["square", "today's AMD"]
