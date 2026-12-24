from __future__ import annotations

import json
from collections.abc import Callable
from datetime import date, datetime, timedelta
from decimal import Decimal
from functools import partial
from pathlib import Path
from typing import Any, cast

import pandas as pd
import pytest
from scripts.diamonds import decision
from tests.backtesting.fakes import FakeBacktestDataSource
from tests.fakes import FakeBroker, FakeClock, FakeNewsProvider, FakeRegimeSource
from tests.strategies.common.all_stocks.all_stocks_helpers import market_sessions, weekdays
from tests.strategies.diamonds.test_diamonds_strategy import FELL, Script, _Agents, _buys, _pick, _picks, _review

from trading_agent_framework.agents.manager import AgentManager
from trading_agent_framework.backtesting.delistings import BANKRUPTCY, EndingLookup
from trading_agent_framework.config.env import TradingMode
from trading_agent_framework.entities.asset import Asset
from trading_agent_framework.utils.errors import FundamentalsNotFoundError
from trading_agent_strategies.common.all_stocks import data as all_stocks_data
from trading_agent_strategies.common.all_stocks import sec_records
from trading_agent_strategies.common.all_stocks.build import AllStocks
from trading_agent_strategies.common.all_stocks.data import AllStocksBacktestData
from trading_agent_strategies.common.all_stocks.listings import Listing
from trading_agent_strategies.common.all_stocks.sec_records import SecRecords
from trading_agent_strategies.common.sector_provider import SectorProvider
from trading_agent_strategies.common.universe_history import UniverseHistory
from trading_agent_strategies.diamonds import DiamondsStrategy, agent_diamonds
from trading_agent_strategies.diamonds.companies import PastCompanies

DAYS = weekdays(date(2024, 1, 2), date(2025, 2, 14))
WINDOW = [day for day in DAYS if day >= date(2025, 1, 20)]  # 20 sessions
DEAD_LAST = date(2025, 1, 24)
SUB_HEADER = "cik\tname\tsic\tform\tfiled\tinstance"


class _Edgar:
    """Two names over time for company 1, and no daily index."""

    def get_filers_table(self, year: int, quarter: int) -> str:
        rows = {
            (2024, 2): "1\tACME ROCKETS INC\t3760\t10-Q\t20240510\tacme-20240331_htm.xml",
            (2025, 1): "1\tACME BITCOIN TREASURY INC\t3760\t10-K\t20250203\tacme-20241231_htm.xml",
        }
        if (year, quarter) == (2024, 3):
            raise FundamentalsNotFoundError("not published")
        return "\n".join([SUB_HEADER, rows.get((year, quarter), "")]).rstrip()

    def tickers_by_cik(self) -> dict[str, set[str]]:
        return {"0000000001": {"ACME"}}

    def get_submissions_payload(self, cik: str, *, as_of: datetime) -> dict[str, Any]:
        return {"sic": {"0000000002": "2834"}[cik]}

    def get_daily_index(self, day: date) -> str:
        raise FundamentalsNotFoundError("no index")


def _frame(days: list[date], closes: list[float], *, split: float = 1.0) -> pd.DataFrame:
    """Bars whose traded price is `split` times lower than the adjusted one."""
    index = pd.DatetimeIndex([session.close for session in market_sessions(days)], name="timestamp")
    frame = pd.DataFrame({name: closes for name in ("open", "high", "low", "close")} | {"volume": 1000.0}, index=index)
    return frame.assign(traded_close=frame["close"] / split, traded_volume=frame["volume"] * split)


@pytest.fixture
def stocks(tmp_path: Path) -> AllStocks:
    """ACME, still listed and split since, and DEAD, which stops trading inside the window; both fell and rise again."""
    (tmp_path / "bars").mkdir()
    closes = [100.0] * (len(DAYS) - len(FELL)) + FELL
    dead_days = [day for day in DAYS if day <= DEAD_LAST]
    _frame(DAYS, closes, split=10).to_parquet(tmp_path / "bars" / "ACME.parquet")
    _frame(dead_days, closes[: len(dead_days)]).to_parquet(tmp_path / "bars" / "DEAD@2025-01-24.parquet")
    listings = [
        Listing("ACME", "ACME", "ACME", "0000000001", "ACME", DAYS[0], DAYS[-1]),
        Listing("DEAD@2025-01-24", "DEAD@2025-01-24", "DEAD", "0000000002", "DEAD CO", DAYS[0], DEAD_LAST),
    ]
    history = UniverseHistory(DAYS[-1], DAYS[-1], 0, 0.0, 0.0, 63, {"2025-01": ("ACME", "DEAD"), "2025-02": ("ACME", "DEAD")})
    return AllStocks(history, listings, tmp_path, {"live": 1, "dead": 1})


@pytest.fixture
def source(stocks: AllStocks) -> Callable[..., AllStocksBacktestData]:
    inner = FakeBacktestDataSource()
    inner.set_sessions(market_sessions(DAYS))
    inner.set_bars(Asset("SPY"), _frame(DAYS, [400.0 + day % 7 for day in range(len(DAYS))]))
    return partial(AllStocksBacktestData, inner=inner)


def test_a_backtest_buys_holds_and_loses_a_dead_company(
    tmp_path: Path, stocks: AllStocks, source: Callable[..., AllStocksBacktestData], monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.setenv("SEC_EDGAR_USER_AGENT", "test test@example.com")
    monkeypatch.setenv("BROKER", "alpaca")
    monkeypatch.setattr(agent_diamonds, "ensure_all_stocks", lambda start, end: stocks)
    monkeypatch.setattr(all_stocks_data, "AllStocksBacktestData", source)
    monkeypatch.setattr(agent_diamonds, "default_client", lambda root: _Edgar())
    monkeypatch.setattr(sec_records, "read_renames", lambda *args: {})
    monkeypatch.setattr(EndingLookup, "__call__", lambda *_: BANKRUPTCY)
    monkeypatch.setattr(SectorProvider, "get_sector", lambda self, symbol: "Technology" if symbol == "ACME" else "UNKNOWN")
    agents, pools = _Agents(), []
    monkeypatch.setattr(AgentManager, "create", lambda self, **kwargs: agents.create(**kwargs))
    monkeypatch.setattr(AgentManager, "__getitem__", lambda self, name: agents[name])
    due = {"due": "2025-03-10"}

    def first(tools: dict[str, Callable[..., Any]]) -> None:
        pools.append(tools["search_fallen_stocks"]()["stocks"])
        tools["search_news"](symbols="ACME", start="2025-01-01", end="2025-01-20")
        assert tools["submit_research"](reviews=[], picks=[_pick("ACME") | due, _pick("DEAD") | due]).keys() != {"error"}

    def buy_both(tools: dict[str, Callable[..., Any]]) -> None:
        for symbol in ("ACME", "DEAD"):
            line = next(line for line in agents["trader"].runs[-1]["context"]["order_sheet"] if line["symbol"] == symbol)
            _buys(symbol, line["shares"])(tools)

    def review_all(tools: dict[str, Callable[..., Any]]) -> None:
        pools.append(tools["search_fallen_stocks"]()["stocks"])
        held = [holding["symbol"] for holding in agents["researcher"].runs[-1]["context"]["holdings"]]
        _picks(reviews=tuple(_review(symbol) for symbol in held))(tools)

    agents["researcher"].scripts = [first, *[review_all] * (len(WINDOW) - 1)]
    trader: list[Script | Exception] = [buy_both]
    agents["trader"].scripts = trader
    start = market_sessions(WINDOW)[0].open - timedelta(hours=1)
    strategy = DiamondsStrategy(FakeBroker(FakeClock(start), "diamonds"), mode=TradingMode.BACKTESTING, project_root=tmp_path)
    strategy.regime_source = FakeRegimeSource()
    article = {"headline": "Acme wins a big contract", "created_at": "2025-01-10T08:00:00Z", "symbols": ["ACME", "DEAD"], "source": "x", "url": "", "summary": "", "content": ""}
    news = FakeNewsProvider({"ACME": [article]})

    result = strategy.run_backtesting(start=start, end=market_sessions(WINDOW)[-1].close, budget=Decimal(10_000), news_source=news)

    trades = pd.read_parquet(result.run_dir / "trades.parquet")
    assert list(zip(trades["symbol"], trades["side"], strict=True)) == [("ACME", "buy"), ("DEAD", "buy"), ("DEAD", "sell")]
    assert len(agents["researcher"].runs) == len(WINDOW)  # one accepted answer a session, no retry
    assert [thesis["symbol"] for thesis in strategy.memory.search("", kind="thesis", status="open")["results"]] == ["ACME"]
    assert "stopped trading" in strategy.memory.search("", kind="thesis", status="closed")["results"][0]["text"]
    shown = {row["symbol"]: row for row in pools[0]}
    assert shown["ACME"]["company"] == "ACME ROCKETS INC"  # not the name it took in February
    assert shown["DEAD"]["company"] == "DEAD CO"
    assert (shown["ACME"]["sector"], shown["DEAD"]["sector"]) == ("Technology", "Healthcare")  # nothing says that DEAD will be gone
    assert shown["ACME"]["price"] < 10  # the price of that day, not the split-adjusted one
    assert [row["symbol"] for row in pools[-1]] == ["ACME"]  # DEAD is on the February list, but trades no more
    decisions = [json.loads(line) for line in (result.run_dir / "decisions.jsonl").read_text().splitlines()]
    assert len(decisions) == len(WINDOW)
    assert [end for record in decisions for end in record["ended"]] == [{"symbol": "DEAD", "how": "delisted"}]
    universe = json.loads((result.run_dir / "settings.json").read_text())["parameters"]["universe"]
    assert (universe["mode"], universe["dead"]) == ("all_stocks_point_in_time", 1)

    frames = decision.load_frames(stocks, DAYS[-1])
    decision.report(
        result.run_dir, stocks, frames, lambda key: 0.0, {}, date(2025, 1, 31), SecRecords(cast(Any, _Edgar()), WINDOW[0], WINDOW[-1], {}, stocks.listings)
    )  # it stops when its replay differs from the backtest
    printed = capsys.readouterr().out
    assert "How holdings ended: {'delisted': 1}" in printed
    assert "Sessions without research: 0 of 20" in printed
    assert "3 of 3 trades" in printed  # both stocks are thin


def test_a_company_is_named_as_it_was_that_day(stocks: AllStocks, source: Callable[..., AllStocksBacktestData]) -> None:
    sessions = {day: session.close for day, session in zip(DAYS, market_sessions(DAYS), strict=True)}
    records = SecRecords(cast(Any, _Edgar()), WINDOW[0], WINDOW[-1], {}, stocks.listings)
    companies = PastCompanies(stocks.history, source(sessions[WINDOW[0]], sessions[WINDOW[-1]], stocks=stocks, records=records), records)

    assert companies.name("ACME", sessions[date(2025, 2, 3)]) == "ACME ROCKETS INC"  # filed that day: known the next
    assert companies.name("ACME", sessions[date(2025, 2, 4)]) == "ACME BITCOIN TREASURY INC"
    assert companies.name("ZZZ", sessions[date(2025, 2, 4)]) is None
    assert (companies.still_listed("ACME", sessions[date(2025, 1, 21)]), companies.still_listed("DEAD", sessions[date(2025, 1, 21)])) == (True, False)
    assert companies.cik("DEAD", sessions[date(2025, 1, 21)]) == "0000000002"
    assert companies.symbols(date(2025, 1, 21)) == ["ACME", "DEAD"]


def _filings(*rows: tuple[int, str, str]) -> Any:
    """An SEC client whose tables hold these 10-Q filings (company, day, ticker in the file name); company 1 now has the tickers DFDV and DFDVW."""

    class _Client:
        def get_filers_table(self, year: int, quarter: int) -> str:
            chosen = [row for row in rows if (int(row[1][:4]), (int(row[1][4:6]) + 2) // 3) == (year, quarter)]
            return "\n".join([SUB_HEADER, *(f"{cik}\tCO {cik}\t3760\t10-Q\t{day}\t{ticker}-20240331_htm.xml" for cik, day, ticker in chosen)])

        def tickers_by_cik(self) -> dict[str, set[str]]:
            return {"0000000001": {"DFDV", "DFDVW"}}

    return _Client()


@pytest.mark.parametrize(
    ("rows", "known"),
    [
        pytest.param([(1, "20240510", "jnvr"), (1, "20250203", "dfdv")], False, id="its files still show the old ticker"),
        pytest.param([(1, "20240510", "jnvr")], False, id="no file with the new ticker yet"),
        pytest.param([(1, "20240510", "jnvr"), (1, "20250131", "dfdv")], True, id="already renamed"),
        pytest.param([(1, "20240510", "dfdvw")], True, id="another ticker it still has"),
        pytest.param([], True, id="no file at all"),
        pytest.param([(cik, "20240510", "tmb") for cik in range(1, 12)], True, id="a filing agent's mark"),
        pytest.param([(1, "20240501", "jnvr"), *((cik, "20240510", "tmb") for cik in range(1, 12))], False, id="the old ticker, then a filing agent's mark"),
    ],
)
def test_a_ticker_taken_later_is_not_shown(rows: list[tuple[int, str, str]], known: bool) -> None:
    """DFDV was JNVR until 2025: its ticker beside its old name tells what it will become."""
    records = SecRecords(_filings(*rows), date(2025, 1, 2), date(2025, 2, 14), {}, [])

    assert records.identified("0000000001", "DFDV", date(2025, 2, 3)) is known
    assert not records.identified(None, "DFDV", date(2025, 2, 3))
