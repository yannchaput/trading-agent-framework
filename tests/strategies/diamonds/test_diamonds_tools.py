from __future__ import annotations

import inspect
from collections.abc import Callable
from datetime import date, datetime
from pathlib import Path
from typing import Any

import pandas as pd
from tests.fakes import FakeBroker, FakeClock, FakeNewsProvider, et

from trading_agent_framework.agents.tools import fundamentals_tools, news_tools
from trading_agent_framework.core.strategy import Strategy
from trading_agent_framework.utils.errors import FundamentalsError, FundamentalsNotFoundError
from trading_agent_strategies.diamonds.desk import OrderDesk
from trading_agent_strategies.diamonds.handoff import ResearchRecorder, research_tool
from trading_agent_strategies.diamonds.parameters import DiamondsParams
from trading_agent_strategies.diamonds.pool import PoolRow
from trading_agent_strategies.diamonds.tools import Sources, diamond_tools, recent_forms, results_day, tracked

NOW = et(2025, 5, 8, 11)  # 15:00 UTC
FORM4 = Path(__file__).parents[1] / "common" / "fixtures"
CIK = "0000320193"


class _Edgar:
    """The SEC client's calls the tools make, from dictionaries."""

    def __init__(self) -> None:
        self.rows: list[dict[str, str]] = []
        self.pages: dict[str, dict[str, list[str]]] = {}  # older filings, by page name; each reaches the end of 2025
        self.texts: dict[str, str] = {}
        self.releases: dict[str, str | None] = {}
        self.indexes: dict[date, str] = {}
        self.index_days: list[date] = []

    def file(self, form: str, accession: str, accepted: str, *, items: str = "", document: str = "xslF345X05/f.xml") -> None:
        self.rows.append({"form": form, "accessionNumber": accession, "filingDate": accepted[:10], "acceptanceDateTime": accepted, "items": items, "primaryDocument": document, "reportDate": ""})

    def get_submissions_payload(self, cik: str, **_: Any) -> dict[str, Any]:
        assert cik == CIK
        rows = sorted(self.rows, key=lambda row: row["acceptanceDateTime"], reverse=True)
        return {
            "filings": {
                "recent": {name: [row[name] for row in rows] for name in ("form", "accessionNumber", "filingDate", "acceptanceDateTime", "items", "primaryDocument", "reportDate")},
                "files": [{"name": name, "filingTo": "2025-12-31"} for name in self.pages],
            }
        }

    def get_submissions_page(self, name: str) -> dict[str, Any]:
        return self.pages[name]

    def get_filing_text(self, cik: str, accession: str, document: str) -> str:
        assert document == "f.xml"  # the raw file, not the rendered page
        return self.texts[accession]

    def get_press_release(self, cik: str, accession: str) -> str | None:
        return self.releases[accession]

    def get_daily_index(self, day: date) -> str:
        self.index_days.append(day)
        if day not in self.indexes:
            raise FundamentalsNotFoundError(f"no index for {day}")
        return self.indexes[day]


def _row(symbol: str, *, rise: float = 0.5, forms: tuple[str, ...] = ()) -> PoolRow:
    return PoolRow(symbol, fall=0.612, rise=rise, change_20=0.1, price=4.88, dollars_per_day=281_234.5, company=f"{symbol} Inc", forms=forms)


def _cik_of(symbol: str) -> str:
    if symbol != "AAPL":
        raise FundamentalsError(f"no SEC company known for {symbol}")
    return CIK


def _strategy() -> tuple[Strategy, FakeBroker]:
    broker = FakeBroker(FakeClock(NOW), strategy_name="diamonds")
    return Strategy(broker), broker


def _tools(edgar: Any, *, pool: list[PoolRow] | None = None, sources: Sources | None = None, broker: FakeBroker | None = None) -> dict[str, Callable[..., dict[str, Any]]]:
    strategy = Strategy(broker) if broker else _strategy()[0]
    tools = diamond_tools(strategy, pool=lambda: pool or [], cik_of=_cik_of, sector_of=lambda symbol: "Technology", sources=sources or Sources(), edgar=edgar, params=DiamondsParams())
    return {tool.__name__: tool for tool in tools}


def test_the_search_shows_companies_with_new_reports_first_and_25_per_page() -> None:
    pool = [_row(f"S{i:02}", rise=i) for i in range(28)] + [_row("OLD", forms=("2025-05-01 10-Q",)), _row("NEW", forms=("2025-05-07 8-K", "2025-05-02 4")), _row("OWN", forms=("2025-05-07 144",))]
    search = _tools(_Edgar(), pool=pool)["search_fallen_stocks"]

    first, second = search(), search(page=2)

    assert [row["symbol"] for row in first["stocks"]][:4] == ["NEW", "OLD", "OWN", "S27"]
    assert (len(first["stocks"]), len(second["stocks"]), first["total"], first["pages"]) == (25, 6, 31, 2)
    assert first["stocks"][0] == {
        "symbol": "NEW", "company": "NEW Inc", "sector": "Technology", "fall_from_high_pct": 61, "rise_from_low_pct": 50, "change_20_sessions_pct": 10,
        "price": 4.88, "dollars_traded_per_day": 281_000, "new_forms": ["2025-05-07 8-K", "2025-05-02 4"],
    }  # fmt: skip


def test_the_search_can_be_sorted_and_says_which_orders_exist() -> None:
    search = _tools(_Edgar(), pool=[_row("LOW", rise=0.1), _row("HIGH", rise=2.0)])["search_fallen_stocks"]

    assert [row["symbol"] for row in search(sort="rise")["stocks"]] == ["HIGH", "LOW"]
    assert "newest filing, rise, fall, traded dollars" in search(sort="cheapest")["error"]


def test_the_forms_of_the_last_sessions_exclude_today() -> None:
    edgar = _Edgar()
    line = "{form}   X INC   320193   20250507   edgar/data/320193/a.txt"
    edgar.indexes = {date(2025, 5, 7): line.format(form="8-K"), date(2025, 5, 2): line.format(form="8-K") + "\n" + line.format(form="4")}
    warnings: list[str] = []

    forms = recent_forms(edgar, date(2025, 5, 8), 5, warnings.append)

    assert forms == {CIK: ("2025-05-07 8-K", "2025-05-02 8-K", "2025-05-02 4")}
    assert edgar.index_days == [date(2025, 5, day) for day in (7, 6, 5, 2, 1)]
    assert warnings == []  # the SEC is closed on holidays


def test_a_day_that_cannot_be_read_is_a_warning() -> None:
    class _Down(_Edgar):
        def get_daily_index(self, day: date) -> str:
            if day == date(2025, 5, 6):
                raise FundamentalsError("gateway time-out")
            return super().get_daily_index(day)

    edgar = _Down()
    edgar.indexes = {date(2025, 5, 7): "8-K   X INC   320193   20250507   edgar/data/320193/a.txt"}
    warnings: list[str] = []

    assert recent_forms(edgar, date(2025, 5, 8), 5, warnings.append) == {CIK: ("2025-05-07 8-K",)}
    assert len(warnings) == 1 and "2025-05-06" in warnings[0]


def test_no_index_at_all_is_one_warning() -> None:
    """The SEC gives the same answer for a holiday and for a client it refuses."""
    warnings: list[str] = []

    assert recent_forms(_Edgar(), date(2025, 5, 8), 5, warnings.append) == {}
    assert len(warnings) == 1 and "none of the last 5 sessions" in warnings[0]


def test_price_history_is_in_the_prices_of_that_day() -> None:
    _, broker = _strategy()
    index = pd.DatetimeIndex([et(2025, 5, 6, 16), et(2025, 5, 7, 16), et(2025, 5, 8, 16)])
    closes = [85.4, 170.8, 999.0]
    columns = dict.fromkeys(("open", "high", "low", "close"), closes)
    broker.bar_frames["AAPL"] = pd.DataFrame({**columns, "volume": 100.0, "traded_close": [2.44, 4.88, 28.5], "traded_volume": 3500.0}, index=index)

    answer = _tools(_Edgar(), broker=broker)["get_price_history"]("aapl", sessions=2)

    assert [(row["date"], row["close"]) for row in answer["prices"]] == [("2025-05-06", 2.44), ("2025-05-07", 4.88)]


def test_price_history_of_an_unknown_stock_is_an_error() -> None:
    assert "error" in _tools(_Edgar())["get_price_history"]("NOPE")


def test_only_results_published_since_the_milestone_count() -> None:
    edgar = _Edgar()
    edgar.file("8-K", "0001-25-000001", "2025-02-01T12:00:00.000Z", items="2.02,9.01")
    edgar.file("8-K", "0001-25-000002", "2025-05-06T12:00:00.000Z", items="5.02")
    edgar.file("10-Q", "0001-25-000003", "2025-05-07T12:00:00.000Z")
    edgar.file("8-K", "0001-25-000004", "2025-05-08T20:30:00.000Z", items="2.02")  # tonight

    assert results_day(edgar, "AAPL", CIK, date(2025, 1, 31), NOW) == date(2025, 2, 1)
    assert results_day(edgar, "AAPL", CIK, date(2025, 2, 1), NOW) is None


def test_results_filed_in_the_evening_count_on_the_day_the_sec_gives_them() -> None:
    edgar = _Edgar()
    edgar.file("8-K", "0001-25-000001", "2025-05-06T21:45:00.000Z", items="2.02")  # 17:45 in New York, after the SEC's 17:30
    edgar.rows[0]["filingDate"] = "2025-05-07"

    assert results_day(edgar, "AAPL", CIK, date(2025, 5, 6), NOW) == date(2025, 5, 7)


def test_results_the_sec_moved_to_an_older_page_are_found() -> None:
    edgar = _Edgar()
    edgar.file("8-K", "0001-26-000001", "2026-02-01T12:00:00.000Z", items="2.02")  # the recent list starts after this backtest day
    edgar.pages["older.json"] = {"form": ["8-K"], "items": ["2.02"], "acceptanceDateTime": ["2025-02-01T12:00:00.000Z"], "accessionNumber": ["0001-25-000001"], "filingDate": ["2025-02-01"]}

    assert results_day(edgar, "AAPL", CIK, date(2025, 1, 31), NOW) == date(2025, 2, 1)


def test_the_earnings_release_is_the_latest_one_known_now() -> None:
    edgar, sources = _Edgar(), Sources()
    edgar.file("8-K", "0001-25-000001", "2025-02-01T12:00:00.000Z", items="2.02,9.01")
    edgar.file("8-K", "0001-25-000002", "2025-05-07T21:00:00.000Z", items="2.02,9.01")
    edgar.file("8-K", "0001-25-000003", "2025-05-08T10:00:00.000Z", items="5.02")
    edgar.file("8-K", "0001-25-000004", "2025-05-08T20:30:00.000Z", items="2.02")  # tonight
    edgar.releases["0001-25-000002"] = "Revenue rose. " * 1_000

    answer = _tools(edgar, sources=sources)["get_earnings_release"]("AAPL")

    assert (answer["accession_number"], answer["filing_date"], len(answer["text"]), answer["truncated"]) == ("0001-25-000002", "2025-05-07", 8_000, True)
    assert sources.seen == {"AAPL": {"0001-25-000002": date(2025, 5, 7)}}


def test_a_missing_earnings_release_is_said_plainly() -> None:
    edgar = _Edgar()
    assert "no earnings release" in _tools(edgar)["get_earnings_release"]("AAPL")["error"]
    edgar.file("8-K", "0001-25-000001", "2025-02-01T12:00:00.000Z", items="2.02")
    edgar.releases["0001-25-000001"] = None
    assert "no press release attached" in _tools(edgar)["get_earnings_release"]("AAPL")["error"]
    assert "no SEC company" in _tools(edgar)["get_earnings_release"]("BBBY")["error"]


def test_insider_trades_are_the_open_market_ones_known_now() -> None:
    edgar, sources = _Edgar(), Sources()
    sale, purchase = (FORM4 / "sale_ceo.xml").read_text(), (FORM4 / "purchase_director.xml").read_text()
    for accession, accepted, text in (
        ("0002-25-000001", "2025-05-05T20:00:00.000Z", purchase),
        ("0002-25-000002", "2025-05-06T20:00:00.000Z", sale),
        ("0002-25-000003", "2025-05-08T20:00:00.000Z", sale),  # tonight
        ("0002-25-000004", "2025-01-05T20:00:00.000Z", sale),  # over 90 days ago
        ("0002-25-000005", "2025-05-02T20:00:00.000Z", "<html>busy</html>"),
    ):
        edgar.file("4", accession, accepted)
        edgar.texts[accession] = text

    answer = _tools(edgar, sources=sources)["get_insider_trades"]("AAPL")

    assert [(trade["action"], trade["filed"]) for trade in answer["trades"]] == [("sold", "2025-05-06"), ("bought", "2025-05-05")]
    assert [answer["dollars_sold"], answer["dollars_bought"]] == [trade["dollars"] for trade in answer["trades"]]
    assert answer["unreadable_filings"] == 1
    assert set(sources.seen["AAPL"]) == {"0002-25-000001", "0002-25-000002"}


def test_insider_trades_the_sec_moved_to_an_older_page_are_found_once() -> None:
    edgar = _Edgar()
    edgar.file("4", "0002-25-000002", "2025-05-06T20:00:00.000Z")
    row = {"form": "4", "items": "", "primaryDocument": "xslF345X05/f.xml", "reportDate": ""}
    older = [
        row | {"accessionNumber": accession, "acceptanceDateTime": f"{day}T20:00:00.000Z", "filingDate": day}
        for accession, day in (("0002-25-000002", "2025-05-06"), ("0002-25-000001", "2025-05-05"), ("0002-25-000000", "2025-01-05"))  # on both lists; only here; over 90 days ago
    ]
    edgar.pages["older.json"] = {name: [filing[name] for filing in older] for name in older[0]}
    edgar.texts = dict.fromkeys(("0002-25-000002", "0002-25-000001"), (FORM4 / "sale_ceo.xml").read_text())

    answer = _tools(edgar)["get_insider_trades"]("AAPL")

    assert [trade["filed"] for trade in answer["trades"]] == ["2025-05-06", "2025-05-05"]


def test_no_insider_trade_is_an_answer() -> None:
    answer = _tools(_Edgar())["get_insider_trades"]("AAPL")

    assert (answer["trades"], answer["dollars_bought"], answer["dollars_sold"]) == ([], 0, 0)


def test_filings_and_titles_returned_to_the_researcher_become_sources() -> None:
    strategy, broker = _strategy()
    edgar: Any = _Edgar()
    sources = Sources()
    edgar.file("10-Q", "0001-25-000009", "2025-05-01T20:00:00.000Z")
    broker.news = FakeNewsProvider({"AAPL": [{"id": 1, "headline": "Apple  Wins a Contract", "created_at": datetime(2025, 5, 8, 2).isoformat() + "+00:00", "symbols": ["AAPL", "BRK.B"]}]})
    originals = [*fundamentals_tools(strategy, client=edgar, cik_of=_cik_of), *news_tools(strategy)]
    tools = {tool.__name__: tool for tool in tracked(originals, sources)}

    tools["get_filings"]("AAPL")
    tools["search_news"](symbols="AAPL")

    title = {"apple wins a contract": date(2025, 5, 7)}  # 22:00 in New York
    assert sources.seen == {"AAPL": {"0001-25-000009": date(2025, 5, 1)} | title, "BRK-B": title}  # Alpaca writes BRK.B
    assert [inspect.signature(tool) for tool in tools.values()] == [inspect.signature(tool) for tool in originals]


def test_every_tool_has_a_schema_the_model_can_be_given() -> None:
    from langchain_core.tools import StructuredTool

    strategy, _ = _strategy()
    edgar: Any = _Edgar()
    originals = [*_tools(edgar).values(), *tracked(news_tools(strategy), Sources()), research_tool(ResearchRecorder(DiamondsParams())), *OrderDesk(strategy).tools()]

    schemas = {tool.__name__: StructuredTool.from_function(tool).args for tool in originals}

    assert set(schemas["get_price_history"]) == {"symbol", "sessions"}
    assert set(schemas["search_news"]) == {"symbols", "start", "end", "limit", "include_content"}
    assert set(schemas["submit_research"]) == {"reviews", "picks"}
    assert all("\n" not in (tool.__doc__ or "") for tool in originals)


def test_sources_are_forgotten_between_runs() -> None:
    sources = Sources()
    seen = sources.seen
    sources.add("AAPL", "A  Title", date(2025, 5, 1))
    sources.clear()

    assert seen == {} and seen is sources.seen
