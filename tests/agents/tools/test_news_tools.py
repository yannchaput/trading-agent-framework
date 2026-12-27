from __future__ import annotations

import json
import logging
from datetime import UTC, datetime, timedelta

import pytest
from langchain_core.messages import AIMessage, ToolCall
from tests.fakes import FakeBroker, FakeClock, FakeNewsClient, FakeTradingClient, et, make_alpaca_news_article

from trading_agent_framework.agents.tools.news import MAX_CONTENT_LIMIT, TITLES_ONLY_NOTE, news_tools
from trading_agent_framework.brokers.alpaca.broker import AlpacaBroker
from trading_agent_framework.core.strategy import Strategy
from trading_agent_framework.memory.tools import agent_call_context
from trading_agent_framework.utils.errors import BrokerError


def _now() -> datetime:
    return et(2026, 9, 14, 10)


def _alpaca_strategy(news: FakeNewsClient) -> Strategy:
    broker = AlpacaBroker("momentum", FakeTradingClient(), clock=FakeClock(_now()), news_client=news)
    return Strategy(broker)


def _tool(strategy: Strategy):
    [tool] = news_tools(strategy)
    return tool


class _StubProvider:
    def __init__(self) -> None:
        self.calls: list[dict[str, object]] = []

    def get_news(self, symbols=(), *, start=None, end, limit=10, include_content=False):
        self.calls.append({"symbols": list(symbols), "start": start, "end": end, "limit": limit, "include_content": include_content})
        return [{"id": 1, "headline": "Stub headline", "summary": "Stub summary"}]


class _ArticlesProvider:
    def __init__(self, articles: list[dict[str, object]]) -> None:
        self.articles = articles

    def get_news(self, symbols=(), *, start=None, end, limit=10, include_content=False):
        return self.articles


def _provider_strategy(provider: object = None, *, lookup_error: BrokerError | None = None) -> Strategy:
    class _Broker(FakeBroker):
        def news_provider(self):
            if lookup_error is not None:
                raise lookup_error
            return provider

    return Strategy(_Broker(FakeClock(_now())))


def test_search_news_returns_articles_from_the_broker() -> None:
    news = FakeNewsClient()
    news.articles = [make_alpaca_news_article(headline="Rates cut")]
    tool = _tool(_alpaca_strategy(news))

    result = tool(symbols="SPY,QQQ")

    assert result["facts"]["count"] == 1
    assert result["facts"]["articles"][0]["headline"] == "Rates cut"
    [request] = news.news_requests
    assert request.symbols == "SPY,QQQ"


def test_search_news_works_with_any_broker_that_provides_news() -> None:
    provider = _StubProvider()
    tool = _tool(_provider_strategy(provider))

    result = tool(symbols="SPY")

    assert result == {"facts": {"count": 1, "articles": [{"id": 1, "headline": "Stub headline", "summary": "Stub summary"}]}}
    assert provider.calls[0]["symbols"] == ["SPY"]
    assert provider.calls[0]["end"] == _now()


def test_search_news_defaults_end_to_the_strategy_clock() -> None:
    news = FakeNewsClient()
    tool = _tool(_alpaca_strategy(news))

    tool()

    [request] = news.news_requests
    # alpaca-py normalises start/end to naive UTC (same as test_market_data_requests.py's
    # test_bars_request_asks_for_adjusted_iex_bars_of_every_symbol)
    assert request.end == _now().astimezone(UTC).replace(tzinfo=None)


def test_search_news_clamps_end_that_is_after_the_clock() -> None:
    news = FakeNewsClient()
    tool = _tool(_alpaca_strategy(news))

    tool(end=et(2026, 9, 20).isoformat())

    [request] = news.news_requests
    assert request.end == _now().astimezone(UTC).replace(tzinfo=None)


def test_search_news_clamps_start_past_the_clamped_end_instead_of_erroring_downstream() -> None:
    news = FakeNewsClient()
    tool = _tool(_alpaca_strategy(news))

    # Both start and end are after the clock's "now" (10:00); end clamps to now (10:00),
    # but start (11:00) would then be later than that clamped end, which is an invalid
    # range -- the provider must never be sent start > end.
    tool(start=et(2026, 9, 14, 11).isoformat(), end=et(2026, 9, 14, 12).isoformat())

    [request] = news.news_requests
    assert request.start == request.end == _now().astimezone(UTC).replace(tzinfo=None)


def test_search_news_clamps_limit_to_the_content_cap_when_content_is_requested() -> None:
    provider = _StubProvider()
    tool = _tool(_provider_strategy(provider))

    tool(limit=30, include_content=True)
    tool(limit=30, include_content=False)

    assert provider.calls[0]["limit"] == MAX_CONTENT_LIMIT
    assert provider.calls[1]["limit"] == 30


def test_search_news_returns_an_error_dict_on_broker_failure() -> None:
    news = FakeNewsClient()
    news.raises = RuntimeError("boom")
    tool = _tool(_alpaca_strategy(news))

    result = tool()

    assert "error" in result


def test_search_news_without_a_news_provider_returns_an_error() -> None:
    strategy = Strategy(FakeBroker(FakeClock(_now())))

    assert _tool(strategy)() == {"error": "no news provider for this broker"}


def test_search_news_reports_a_failing_provider_lookup_as_an_error() -> None:
    strategy = _provider_strategy(lookup_error=BrokerError("no news source configured"))

    assert _tool(strategy)() == {"error": "no news source configured"}


def test_a_failed_search_is_logged_as_an_error_on_one_line(caplog: pytest.LogCaptureFixture) -> None:
    news = FakeNewsClient()
    news.raises = RuntimeError("<html>\r\n<h1>401 Authorization Required</h1>\r\n</html>")  # Alpaca's answer to a rejected key

    _tool(_alpaca_strategy(news))(symbols="NVDA")

    [record] = [r for r in caplog.records if r.levelno == logging.ERROR]
    assert "401 Authorization Required" in record.getMessage()
    assert "\n" not in record.getMessage()


def test_a_failing_provider_lookup_is_logged_as_an_error(caplog: pytest.LogCaptureFixture) -> None:
    _tool(_provider_strategy(lookup_error=BrokerError("no news source configured")))()

    [record] = [r for r in caplog.records if r.levelno == logging.ERROR]
    assert "no news source configured" in record.getMessage()


def test_search_news_returns_an_error_on_naive_datetime_end() -> None:
    news = FakeNewsClient()
    tool = _tool(_alpaca_strategy(news))

    # Naive datetime strings (no offset) should return error, not raise TypeError
    result = tool(end="2026-09-20T00:00:00")

    assert "error" in result


def test_search_news_returns_an_error_on_naive_datetime_start() -> None:
    news = FakeNewsClient()
    tool = _tool(_alpaca_strategy(news))

    # Naive datetime strings (no offset) should return error, not raise TypeError
    result = tool(start="2026-09-10T00:00:00")

    assert "error" in result


def test_search_news_takes_date_only_bounds_as_whole_days_in_the_clock_timezone() -> None:
    # The model writes `end: "2025-10-21"`: a day, not a moment. The start is its first instant, the end its last.
    provider = _StubProvider()
    tool = _tool(_provider_strategy(provider))

    result = tool(symbols="SPY", start="2026-09-01", end="2026-09-10")

    assert "error" not in result
    assert provider.calls[0]["start"] == datetime(2026, 9, 1, tzinfo=_now().tzinfo)
    assert provider.calls[0]["end"] == datetime(2026, 9, 10, 23, 59, 59, 999999, tzinfo=_now().tzinfo)


def test_search_news_clamps_a_date_only_end_that_is_today_to_the_clock() -> None:
    provider = _StubProvider()
    tool = _tool(_provider_strategy(provider))

    tool(end="2026-09-14")  # today's last instant is after the clock's 10:00: no news from the future

    assert provider.calls[0]["end"] == _now()


def test_search_news_still_refuses_a_naive_datetime_with_a_time() -> None:
    provider = _StubProvider()
    tool = _tool(_provider_strategy(provider))

    assert tool(end="2026-09-10T00:00:00") == {"error": "end date must include timezone information"}
    assert provider.calls == []


# --- per-run cache: the model re-sent the identical scan (31 times in one backtest) ----------------


def test_an_identical_search_within_one_run_reuses_the_first_result() -> None:
    provider = _StubProvider()
    tool = _tool(_provider_strategy(provider))
    with agent_call_context(run_id="run-1"):
        first = tool(symbols="SPY,QQQ", limit=30)
        again = tool(symbols="SPY,QQQ", limit=30)

    assert again == first
    assert len(provider.calls) == 1


def test_a_different_search_or_a_later_run_queries_the_provider_again() -> None:
    provider = _StubProvider()
    tool = _tool(_provider_strategy(provider))
    with agent_call_context(run_id="run-1"):
        tool(symbols="SPY,QQQ", limit=30)
        tool(symbols="SPY,QQQ", limit=3, include_content=True)
    with agent_call_context(run_id="run-2"):
        tool(symbols="SPY,QQQ", limit=30)

    assert len(provider.calls) == 3


def test_a_failed_search_is_not_cached() -> None:
    class _FlakyProvider(_StubProvider):
        def get_news(self, symbols=(), **kwargs):
            if not self.calls:
                self.calls.append({})
                raise BrokerError("news API down")
            return super().get_news(symbols, **kwargs)

    provider = _FlakyProvider()
    tool = _tool(_provider_strategy(provider))
    with agent_call_context(run_id="run-1"):
        assert "error" in tool(symbols="SPY")
        assert tool(symbols="SPY")["facts"]["count"] == 1


def test_outside_an_agent_run_every_search_queries_the_provider() -> None:
    provider = _StubProvider()
    tool = _tool(_provider_strategy(provider))
    tool(symbols="SPY")
    tool(symbols="SPY")

    assert len(provider.calls) == 2


def _marked(article_id: str) -> dict[str, object]:
    """An article as GdeltNewsProvider returns it: no summary, marked titles-only."""
    return {"id": article_id, "headline": article_id.upper(), "titles_only": True}


@pytest.mark.parametrize("include_content", [False, True])
def test_marked_articles_get_the_titles_only_instruction_on_any_call(include_content: bool) -> None:
    tool = _tool(_provider_strategy(_ArticlesProvider([_marked("a"), _marked("b")])))

    result = tool(symbols="VKTX", include_content=include_content)

    assert result["instructions"] == {"source": TITLES_ONLY_NOTE}
    assert list(result) == ["instructions", "facts"]  # the instructions come first


def test_facts_hold_count_and_articles_without_the_marker() -> None:
    provider = _ArticlesProvider([_marked("a"), _marked("b")])

    result = _tool(_provider_strategy(provider))(symbols="VKTX")

    assert result["facts"] == {"count": 2, "articles": [{"id": "a", "headline": "A"}, {"id": "b", "headline": "B"}]}
    assert provider.articles[0]["titles_only"] is True  # the provider's own dicts are not touched


def test_unmarked_articles_get_no_instruction_even_with_an_empty_summary() -> None:
    articles: list[dict[str, object]] = [{"id": "b1", "headline": "A", "summary": ""}]

    result = _tool(_provider_strategy(_ArticlesProvider(articles)))(symbols="VKTX", include_content=True)

    assert result == {"facts": {"count": 1, "articles": articles}}


def test_a_mixed_answer_gets_no_titles_only_instruction() -> None:
    articles: list[dict[str, object]] = [_marked("a"), {"id": "b2", "headline": "B", "summary": "Text."}]

    result = _tool(_provider_strategy(_ArticlesProvider(articles)))(symbols="VKTX")

    assert "instructions" not in result
    assert result["facts"]["count"] == 2


def test_an_empty_answer_has_facts_only() -> None:
    assert _tool(_provider_strategy(_ArticlesProvider([])))(symbols="VKTX") == {"facts": {"count": 0, "articles": []}}


class _CutProvider(_ArticlesProvider):
    """A source that reads at most the 31 days before `end`."""

    def searched_from(self, start: datetime, end: datetime) -> datetime:
        return max(start, end - timedelta(days=31))


def test_a_cut_window_is_told_to_the_model_even_without_articles() -> None:
    result = _tool(_provider_strategy(_CutProvider([])))(symbols="VKTX", start="2026-01-01", end="2026-08-31")

    assert result["instructions"]["period"] == "Only 2026-07-31 to 2026-08-31 was searched: this answer says nothing about earlier dates."
    assert list(result) == ["instructions", "facts"]


def test_a_cut_window_and_titles_only_are_both_told() -> None:
    result = _tool(_provider_strategy(_CutProvider([_marked("a")])))(symbols="VKTX", start="2026-01-01")

    assert set(result["instructions"]) == {"period", "source"}


def test_a_window_read_whole_gets_no_period_instruction() -> None:
    assert "instructions" not in _tool(_provider_strategy(_CutProvider([])))(symbols="VKTX", start="2026-09-01")
    assert "instructions" not in _tool(_provider_strategy(_CutProvider([])))(symbols="VKTX")


def test_errors_stay_flat() -> None:
    tool = _tool(_provider_strategy(lookup_error=BrokerError("news API down")))

    assert tool(symbols="VKTX") == {"error": "news API down"}


def test_a_repeated_identical_search_gets_its_own_label_and_the_cached_answer_is_untouched() -> None:
    from tests.fakes import FakeToolCallingChatModel

    from trading_agent_framework.agents import ToolBudget
    from trading_agent_framework.agents.config import LLMCredentials
    from trading_agent_framework.agents.manager import AgentManager

    provider = _ArticlesProvider([_marked("a")])
    tool = _tool(_provider_strategy(provider))
    search = ToolCall(name="search_news", args={"symbols": "VKTX"}, id="c1")
    turns = [AIMessage(content="", tool_calls=[search]), AIMessage(content="", tool_calls=[{**search, "id": "c2"}]), AIMessage(content="done")]
    manager = AgentManager(lambda: LLMCredentials(base_url="http://localhost:8000/v1", api_key="k", default_model="qwen3-8b"))
    handle = manager.create(name="r", system_prompt="x", model=FakeToolCallingChatModel(messages=iter(turns)), tools=[tool], budget=ToolBudget(label_calls=True))
    with agent_call_context(run_id="run-1"):
        cached = tool(symbols="VKTX")  # fills the run's memo: both calls of the agent below get this same answer

    result = handle.run("go", run_id="run-1", tool_budget=7)

    labels = [json.loads(call.result)["instructions"]["tool_call"] for call in result.tool_calls]
    assert labels == ["search_news call 1 of 7", "search_news call 2 of 7"]
    assert cached["instructions"] == {"source": TITLES_ONLY_NOTE}  # no label leaked into the cached answer
