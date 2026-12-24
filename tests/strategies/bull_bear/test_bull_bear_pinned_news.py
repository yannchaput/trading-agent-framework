from __future__ import annotations

import inspect
from typing import Any

import pytest

from trading_agent_strategies.bull_bear.pinned_news import pin_search_news


def _search_news(symbols: str = "", start: str | None = None, end: str | None = None, limit: int = 10, include_content: bool = False) -> dict[str, Any]:
    """Search recent news headlines and summaries, optionally filtered to symbols."""
    _search_news.calls.append({"symbols": symbols, "start": start, "end": end, "limit": limit, "include_content": include_content})  # type: ignore[attr-defined]
    return _search_news.result  # type: ignore[attr-defined]


@pytest.fixture(autouse=True)
def _reset() -> None:
    _search_news.calls = []  # type: ignore[attr-defined]
    _search_news.result = {"facts": {"count": 0, "articles": []}}  # type: ignore[attr-defined]


def _pinned(stock: str | None = "GGAL"):
    return pin_search_news(_search_news, stock=lambda: stock)


def _searched() -> list[str]:
    return [call["symbols"] for call in _search_news.calls]  # type: ignore[attr-defined]


@pytest.mark.parametrize("given", ["", "   ", ",", " , "])
def test_an_empty_symbol_is_pinned_to_the_stock_being_researched(given: str) -> None:
    result = _pinned()(symbols=given)

    assert _searched() == ["GGAL"]  # not the market-wide news an empty filter returns
    assert result["instructions"]["symbols_searched"] == "GGAL"


@pytest.mark.parametrize("given", ["Grupo Galicia", "Gallo", "Hesai", "iShares JPMorgan EM Bond", "ggal"])
def test_a_company_name_or_a_lower_case_ticker_is_pinned_to_the_stock_being_researched(given: str) -> None:
    result = _pinned()(symbols=given)

    assert _searched() == ["GGAL"]
    assert result["instructions"]["symbols_searched"] == "GGAL"


@pytest.mark.parametrize("given", ["GGAL", "NVDA", "NVDA,AMD", "BRK.B", "BF-B", "SPY, QQQ"])
def test_tickers_pass_through_untouched_and_without_a_marker(given: str) -> None:
    result = _pinned()(symbols=given)

    assert _searched() == [given]  # another stock's ticker (a competitor, the market) is the model's call
    assert "instructions" not in result


def test_a_name_among_tickers_is_dropped_and_the_tickers_are_kept() -> None:
    result = _pinned()(symbols="NVDA,Nvidia Corp,AMD")

    assert _searched() == ["NVDA,AMD"]
    assert result["instructions"]["symbols_searched"] == "NVDA,AMD"


def test_the_other_arguments_are_forwarded() -> None:
    _pinned()(symbols="", start="2026-01-01", end="2026-01-31", limit=5, include_content=True)

    assert _search_news.calls == [{"symbols": "GGAL", "start": "2026-01-01", "end": "2026-01-31", "limit": 5, "include_content": True}]  # type: ignore[attr-defined]


def test_without_a_stock_being_researched_the_call_is_left_as_it_is() -> None:
    result = _pinned(stock=None)(symbols="")

    assert _searched() == [""]
    assert "instructions" not in result


def test_an_error_result_gets_no_marker() -> None:
    _search_news.result = {"error": "tool budget of 5 calls spent"}  # type: ignore[attr-defined]

    result = _pinned()(symbols="")

    assert result == {"error": "tool budget of 5 calls spent"}


def test_the_wrapper_is_the_same_tool_to_the_agent() -> None:
    wrapper = _pinned()

    assert wrapper.__name__ == _search_news.__name__  # the strategy test checks the real tool keeps the name `search_news`
    assert wrapper.__doc__ == _search_news.__doc__
    assert inspect.signature(wrapper) == inspect.signature(_search_news)  # the schema the model sees is unchanged


def test_a_rewritten_search_says_so_in_instructions_and_leaves_the_facts_alone() -> None:
    original = {"instructions": {"source": "Titles only"}, "facts": {"count": 1, "articles": [{"id": "a"}]}}
    _search_news.result = original  # type: ignore[attr-defined]

    result = _pinned()(symbols="Gallo")

    assert result == {"instructions": {"symbols_searched": "GGAL", "source": "Titles only"}, "facts": {"count": 1, "articles": [{"id": "a"}]}}
    assert original == {"instructions": {"source": "Titles only"}, "facts": {"count": 1, "articles": [{"id": "a"}]}}  # the tool's own answer is not mutated


def test_a_ticker_of_the_time_is_searched_under_todays_and_answered_under_its_own() -> None:
    """The researcher of 2018 knows Square as SQ: XYZ, its ticker of today, must reach the source and never the agent."""
    _search_news.result = {"facts": {"count": 1, "articles": [{"headline": "Square grows", "symbols": ["XYZ", "AMD"]}]}}  # type: ignore[attr-defined]
    search = pin_search_news(_search_news, stock=lambda: "SQ", symbol_of={"SQ": "XYZ", "AMD": "AMD"})

    asked, pinned = search(symbols="AMD, SQ"), search(symbols="Square")

    assert _searched() == ["AMD,XYZ", "XYZ"]
    assert asked["facts"]["articles"][0]["symbols"] == pinned["facts"]["articles"][0]["symbols"] == ["SQ", "AMD"]
    assert "instructions" not in asked and pinned["instructions"]["symbols_searched"] == "SQ"
    assert _search_news.result["facts"]["articles"][0]["symbols"] == ["XYZ", "AMD"]  # type: ignore[attr-defined]  # a reused result is not changed
