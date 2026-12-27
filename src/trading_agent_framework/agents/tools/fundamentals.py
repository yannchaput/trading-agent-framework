"""Plain typed SEC fundamentals tools for a LangChain agent, gated on the strategy clock."""

from collections.abc import Callable
from datetime import timedelta
from itertools import islice
from typing import TYPE_CHECKING, Any

from trading_agent_framework.fundamentals import sec
from trading_agent_framework.fundamentals.edgar_client import SecEdgarClient, default_client, read_filings
from trading_agent_framework.utils.errors import FundamentalsError

if TYPE_CHECKING:
    from trading_agent_framework.core.strategy import Strategy

MIN_FILINGS_LIMIT = 1
MAX_FILINGS_LIMIT = 25
FILINGS_LOOKBACK = timedelta(days=365)  # the SEC's own recent list holds at least a year


def fundamentals_tools(
    strategy: Strategy,
    *,
    client: SecEdgarClient | None = None,  # noqa: UP037
    cik_of: Callable[[str], str] | None = None,
) -> list[Callable[..., dict[str, Any]]]:
    """SEC fundamentals tools bound to `strategy`, backed by one shared `SecEdgarClient`.

    `cik_of` gives the company behind a ticker, raising `FundamentalsError` when unknown. By default it is the
    one the broker knows, else the ticker's owner today, which is the wrong company when the ticker has changed hands since.
    """
    edgar = client if client is not None else default_client(strategy.project_root)

    def find_cik(symbol: str) -> str:
        return cik_of(symbol) if cik_of is not None else strategy.broker.company_id(symbol) or edgar.ticker_to_cik(symbol)

    def _statement(symbol: str, build: Callable[..., dict[str, dict[str, Any]]]) -> dict[str, Any]:
        as_of = strategy.clock.now()
        try:
            cik = find_cik(symbol)
            payload = edgar.get_company_facts_payload(cik, as_of=as_of)
        except FundamentalsError as exc:
            return {"error": str(exc)}
        values = build(payload, as_of=as_of)
        result: dict[str, Any] = {"symbol": symbol.upper(), "as_of": as_of.isoformat(), "values": values}
        if sec.is_stale_statement(values, as_of=as_of):
            result["stale"] = True
        return result

    def get_company_facts(symbol: str, max_facts: int = 40) -> dict[str, Any]:
        """Get a company's latest SEC XBRL facts (revenue, assets, EPS, ...) as of now."""
        as_of = strategy.clock.now()
        try:
            cik = find_cik(symbol)
            payload = edgar.get_company_facts_payload(cik, as_of=as_of)
        except FundamentalsError as exc:
            return {"error": str(exc)}
        compact = sec.compact_company_facts(payload, as_of=as_of, max_facts=max_facts)
        return {"symbol": symbol.upper(), "cik": cik, "as_of": as_of.isoformat(), **compact}

    def get_income_statement(symbol: str) -> dict[str, Any]:
        """Get a company's income statement and cash flow (revenue, net income, free cash flow, ...) with the prior year, as of now."""
        return _statement(symbol, sec.income_statement)

    def get_balance_sheet(symbol: str) -> dict[str, Any]:
        """Get a company's balance sheet (assets, liabilities, total debt, ...) with the prior year, as of now."""
        return _statement(symbol, sec.balance_sheet)

    def get_filings(symbol: str, form: str | None = None, limit: int = 10) -> dict[str, Any]:
        """List a company's recent SEC filings (10-K, 10-Q, 8-K, ...) as of now."""
        clamped_limit = min(max(int(limit), MIN_FILINGS_LIMIT), MAX_FILINGS_LIMIT)
        as_of = strategy.clock.now()
        try:
            cik = find_cik(symbol)
            rows = list(islice(read_filings(edgar, cik, as_of=as_of, since=as_of.date() - FILINGS_LOOKBACK, form=form), clamped_limit))
        except FundamentalsError as exc:
            return {"error": str(exc)}
        filings = [{k: v for k, v in row.items() if k not in ("primary_document", "items")} for row in rows]
        return {"symbol": symbol.upper(), "as_of": as_of.isoformat(), "filings": filings}

    def get_filing_document(symbol: str, accession_number: str, max_chars: int = 8000) -> dict[str, Any]:
        """Fetch the readable text of one SEC filing document."""
        as_of = strategy.clock.now()
        try:
            cik = find_cik(symbol)
            rows = read_filings(edgar, cik, as_of=as_of, since=as_of.date() - FILINGS_LOOKBACK)
            match = next((row for row in rows if row["accession_number"] == accession_number), None)
            if match is None:
                return {"error": f"unknown accession_number {accession_number!r}"}
            raw = edgar.get_filing_text(cik, accession_number, match["primary_document"])
        except FundamentalsError as exc:
            return {"error": str(exc)}
        text = sec.strip_html(raw)
        truncated = len(text) > max_chars
        return {
            "symbol": symbol.upper(),
            "accession_number": accession_number,
            "document_url": match["document_url"],
            "text": text[:max_chars],
            "truncated": truncated,
        }

    return [get_company_facts, get_income_statement, get_balance_sheet, get_filings, get_filing_document]
