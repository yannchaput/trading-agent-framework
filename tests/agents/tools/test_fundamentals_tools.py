from __future__ import annotations

from typing import Any

import pytest
from tests.fakes import FakeBroker, FakeClock, et

from trading_agent_framework.agents.tools.fundamentals import fundamentals_tools
from trading_agent_framework.core.strategy import Strategy
from trading_agent_framework.utils.errors import FundamentalsError

_CIK = "0000320193"
_DEFAULT = object()  # what the fake records when a tool passes no `max_age_days`, so the client's own default applies


class _FakeEdgarClient:
    def __init__(self) -> None:
        self.company_facts: dict[str, object] = {"facts": {"us-gaap": {}}}
        self.submissions: dict[str, object] = {"filings": {"recent": {}}}
        self.pages: dict[str, dict[str, list[str]]] = {}
        self.pages_read: list[str] = []
        self.filing_text = "<p>Annual report text</p>"
        self.raises: FundamentalsError | None = None
        self.ciks: list[str] = []  # the company of every payload and document read
        self.freshness_args: list[tuple[str, object, object]] = []  # (endpoint, as_of, max_age_days) of every payload read

    def ticker_to_cik(self, symbol: str) -> str:
        if self.raises is not None:
            raise self.raises
        return _CIK

    def get_company_facts_payload(self, cik: str, *, as_of: object = None, max_age_days: object = _DEFAULT) -> dict[str, object]:
        self.ciks.append(cik)
        self.freshness_args.append(("companyfacts", as_of, max_age_days))
        return self.company_facts

    def get_submissions_payload(self, cik: str, *, as_of: object = None, max_age_days: object = _DEFAULT) -> dict[str, object]:
        self.ciks.append(cik)
        self.freshness_args.append(("submissions", as_of, max_age_days))
        return self.submissions

    def get_submissions_page(self, name: str) -> dict[str, list[str]]:
        self.pages_read.append(name)
        return self.pages[name]

    def get_filing_text(self, cik: str, accession_number: str, primary_document: str) -> str:
        return self.filing_text


def _strategy() -> Strategy:
    return Strategy(FakeBroker(FakeClock(et(2026, 9, 14, 10))))


def _tools(client: _FakeEdgarClient) -> dict[str, object]:
    return {tool.__name__: tool for tool in fundamentals_tools(_strategy(), client=client)}  # type: ignore


def test_returns_five_tools_with_one_line_docstrings() -> None:
    tools = fundamentals_tools(_strategy(), client=_FakeEdgarClient())  # type: ignore
    assert [t.__name__ for t in tools] == [  # type: ignore
        "get_company_facts",
        "get_income_statement",
        "get_balance_sheet",
        "get_filings",
        "get_filing_document",
    ]
    for tool in tools:
        assert len(tool.__doc__.splitlines()) == 1  # type: ignore


def test_get_company_facts_returns_symbol_cik_and_compact_facts() -> None:
    client = _FakeEdgarClient()
    client.company_facts = {"facts": {"us-gaap": {"NetIncomeLoss": {"units": {"USD": [{"val": 10, "filed": "2026-01-01", "form": "10-K"}]}}}}}
    tools = _tools(client)

    result = tools["get_company_facts"]("aapl")  # type: ignore

    assert result["symbol"] == "AAPL"
    assert result["cik"] == _CIK
    assert "NetIncomeLoss" in result["facts"]


def test_a_backtest_reads_the_company_that_used_the_ticker_then(monkeypatch: pytest.MonkeyPatch) -> None:
    """The SEC's ticker list is today's: a delisted company is missing from it, or its ticker is another company's."""
    client = _FakeEdgarClient()
    client.raises = FundamentalsError("No SEC CIK found for ticker 'TWTR'")
    strategy = _strategy()
    monkeypatch.setattr(strategy.broker, "company_id", {"TWTR": "0001418091"}.get)
    facts, income, balance, filings, document = fundamentals_tools(strategy, client=client)

    results = [facts("TWTR"), income("TWTR"), balance("TWTR"), filings("TWTR"), document("TWTR", "a1")]

    assert client.ciks == ["0001418091"] * 5
    assert [result.get("error") for result in results] == [None] * 4 + ["unknown accession_number 'a1'"]


def test_get_company_facts_returns_error_on_unknown_ticker() -> None:
    client = _FakeEdgarClient()
    client.raises = FundamentalsError("No SEC CIK found for ticker 'ZZZZ'")
    tools = _tools(client)

    assert tools["get_company_facts"]("ZZZZ") == {"error": "No SEC CIK found for ticker 'ZZZZ'"}  # type: ignore


def test_get_income_statement_returns_values_for_the_symbol() -> None:
    client = _FakeEdgarClient()
    client.company_facts = {"facts": {"us-gaap": {"NetIncomeLoss": {"units": {"USD": [{"val": 10, "filed": "2026-01-01", "form": "10-K", "end": "2025-12-31", "accn": "a1"}]}}}}}
    tools = _tools(client)

    result = tools["get_income_statement"]("AAPL")  # type: ignore

    assert result["symbol"] == "AAPL"
    assert result["values"]["net_income"]["value"] == 10


def test_get_balance_sheet_returns_values_for_the_symbol() -> None:
    client = _FakeEdgarClient()
    client.company_facts = {"facts": {"us-gaap": {"Assets": {"units": {"USD": [{"val": 999, "filed": "2026-01-01", "form": "10-K", "end": "2025-12-31", "accn": "a1"}]}}}}}
    tools = _tools(client)

    result = tools["get_balance_sheet"]("AAPL")  # type: ignore

    assert result["values"]["assets"]["value"] == 999


def test_an_ifrs_filers_income_statement_and_balance_sheet_are_not_empty() -> None:
    """20-F / 40-F filers report under `ifrs-full`; an empty result reads to an agent as 'no revenue'."""
    row = {"filed": "2026-03-26", "end": "2025-12-31", "form": "20-F", "accn": "a1"}
    client = _FakeEdgarClient()
    client.company_facts = {
        "facts": {
            "ifrs-full": {
                "RevenueFromContractsWithCustomers": {"units": {"EUR": [{"val": 7051, **row}]}},
                "Assets": {"units": {"EUR": [{"val": 12411, **row}]}},
            }
        }
    }
    tools = _tools(client)

    income = tools["get_income_statement"]("ABVX")  # type: ignore
    balance = tools["get_balance_sheet"]("ABVX")  # type: ignore
    facts = tools["get_company_facts"]("ABVX")  # type: ignore

    assert income["values"]["revenue"] == {"value": 7051, "unit": "EUR", "filed": "2026-03-26", "form": "20-F", "end": "2025-12-31"}
    assert balance["values"]["assets"]["value"] == 12411
    assert facts["fact_count"] == 2


def test_get_filings_omits_primary_document_from_the_returned_rows() -> None:
    client = _FakeEdgarClient()
    client.submissions = {
        "filings": {
            "recent": {
                "form": ["10-K"],
                "accessionNumber": ["0000320193-26-000001"],
                "filingDate": ["2026-01-01"],
                "reportDate": ["2025-12-31"],
                "acceptanceDateTime": ["2026-01-01T20:00:00Z"],
                "primaryDocument": ["aapl-10k.htm"],
            }
        }
    }
    tools = _tools(client)

    result = tools["get_filings"]("AAPL", form="10-K")  # type: ignore

    [filing] = result["filings"]
    assert "primary_document" not in filing
    assert filing["accession_number"] == "0000320193-26-000001"


def _filed(*rows: tuple[str, str]) -> dict[str, list[str]]:
    """The SEC's columns for 8-Ks given as (accession number, day), accepted at noon UTC."""
    return {
        "form": ["8-K"] * len(rows),
        "accessionNumber": [accession for accession, _ in rows],
        "filingDate": [day for _, day in rows],
        "acceptanceDateTime": [f"{day}T12:00:00Z" for _, day in rows],
        "primaryDocument": ["a.htm"] * len(rows),
    }


def test_filings_the_sec_moved_to_an_older_page_are_listed_and_can_be_read() -> None:
    client = _FakeEdgarClient()  # the clock is 2026-09-14
    files = [{"name": "one.json", "filingTo": "2026-09-20"}, {"name": "two.json", "filingTo": "2026-03-01"}, {"name": "too-old.json", "filingTo": "2025-01-01"}]
    client.submissions = {"filings": {"recent": _filed(("later", "2027-01-05"), ("both", "2026-09-10")), "files": files}}
    client.pages = {"one.json": _filed(("tomorrow", "2026-09-15"), ("both", "2026-09-10"), ("summer", "2026-07-01")), "two.json": _filed(("winter", "2026-02-01"))}
    tools = _tools(client)

    def listed(limit: int) -> list[str]:
        return [filing["accession_number"] for filing in tools["get_filings"]("AAPL", limit=limit)["filings"]]  # type: ignore

    assert listed(2) == ["both", "summer"]
    assert client.pages_read == ["one.json"]  # enough found: the next page is not downloaded
    assert listed(10) == ["both", "summer", "winter"]
    assert tools["get_filing_document"]("AAPL", "winter")["text"] == "Annual report text"  # type: ignore
    assert "error" in tools["get_filing_document"]("AAPL", "tomorrow")  # type: ignore
    assert "too-old.json" not in client.pages_read


def test_get_filing_document_strips_html_and_truncates() -> None:
    client = _FakeEdgarClient()
    client.submissions = {
        "filings": {
            "recent": {
                "form": ["10-K"],
                "accessionNumber": ["acc-1"],
                "filingDate": ["2026-01-01"],
                "reportDate": ["2025-12-31"],
                "acceptanceDateTime": ["2026-01-01T20:00:00Z"],
                "primaryDocument": ["aapl-10k.htm"],
            }
        }
    }
    client.filing_text = "<p>" + "x" * 20 + "</p>"
    tools = _tools(client)

    result = tools["get_filing_document"]("AAPL", "acc-1", max_chars=5)  # type: ignore

    assert result["text"] == "xxxxx"
    assert result["truncated"] is True


def test_get_filing_document_unknown_accession_number_returns_error() -> None:
    tools = _tools(_FakeEdgarClient())

    result = tools["get_filing_document"]("AAPL", "does-not-exist")  # type: ignore

    assert "error" in result


def test_every_payload_read_passes_the_strategy_clock_and_no_freshness_of_their_own_to_the_client() -> None:
    client = _FakeEdgarClient()
    client.submissions = {
        "filings": {
            "recent": {
                "form": ["10-K"],
                "accessionNumber": ["0000320193-26-000001"],
                "filingDate": ["2026-01-02"],
                "reportDate": ["2025-12-31"],
                "acceptanceDateTime": ["2026-01-02T10:00:00.000Z"],
                "primaryDocument": ["a.htm"],
            }
        }
    }
    tools = _tools(client)
    now = et(2026, 9, 14, 10)

    tools["get_company_facts"]("AAPL")  # type: ignore
    tools["get_income_statement"]("AAPL")  # type: ignore
    tools["get_balance_sheet"]("AAPL")  # type: ignore
    tools["get_filings"]("AAPL")  # type: ignore
    tools["get_filing_document"]("AAPL", "0000320193-26-000001")  # type: ignore

    assert [endpoint for endpoint, _, _ in client.freshness_args] == ["companyfacts", "companyfacts", "companyfacts", "submissions", "submissions"]
    assert all(as_of == now and max_age_days is _DEFAULT for _, as_of, max_age_days in client.freshness_args)


def test_the_income_statement_tool_has_cash_flow_and_flags_a_stale_statement() -> None:
    client = _FakeEdgarClient()
    row = {"val": 7, "start": "2010-01-01", "end": "2010-12-31", "filed": "2011-02-01", "form": "10-K", "accn": "a1"}
    client.company_facts = {"facts": {"us-gaap": {"NetCashProvidedByUsedInOperatingActivities": {"units": {"USD": [row]}}}}}

    result = _tools(client)["get_income_statement"]("B")  # type: ignore

    assert result["values"]["operating_cash_flow"]["value"] == 7
    assert result["stale"] is True


def test_a_fresh_statement_has_no_stale_key() -> None:
    client = _FakeEdgarClient()
    client.company_facts = {"facts": {"us-gaap": {"Assets": {"units": {"USD": [{"val": 999, "filed": "2026-08-01", "form": "10-Q", "end": "2026-06-30", "accn": "a1"}]}}}}}

    assert "stale" not in _tools(client)["get_balance_sheet"]("AAPL")  # type: ignore


def test_every_tool_reads_the_company_the_strategy_names() -> None:
    client: Any = _FakeEdgarClient()
    asked: list[str] = []

    def record(cik: str, **_: object) -> dict[str, object]:
        asked.append(cik)
        return {"facts": {}, "filings": {"recent": {}}}

    client.get_company_facts_payload = client.get_submissions_payload = record
    tools = fundamentals_tools(_strategy(), client=client, cik_of={"BBBY": "0000886158"}.__getitem__)

    for tool in tools:
        tool("BBBY", "a1") if tool.__name__ == "get_filing_document" else tool("BBBY")

    assert asked == ["0000886158"] * 5


def test_an_unknown_company_is_an_error_not_todays_owner_of_the_ticker() -> None:
    client: Any = _FakeEdgarClient()

    def cik_of(symbol: str) -> str:
        raise FundamentalsError(f"no SEC company known for {symbol}")

    tools = fundamentals_tools(_strategy(), client=client, cik_of=cik_of)

    assert tools[3]("BBBY") == {"error": "no SEC company known for BBBY"}
    assert client.freshness_args == []
