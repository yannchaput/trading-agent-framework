"""Plain typed news tool for a LangChain agent: news search through the broker's `NewsProvider`, gated on the strategy clock."""

import logging
from collections.abc import Callable
from datetime import date, datetime, time, timedelta
from typing import TYPE_CHECKING, Any

from trading_agent_framework.brokers.news import searched_from
from trading_agent_framework.memory.tools import RunMemo, current_run_id
from trading_agent_framework.utils.errors import BrokerError
from trading_agent_framework.utils.log import ColorLogger

if TYPE_CHECKING:
    from trading_agent_framework.core.strategy import Strategy

logger = ColorLogger(logging.getLogger(__name__), "search_news")

MIN_LIMIT = 1
MAX_LIMIT = 50
MAX_CONTENT_LIMIT = 5  # full articles are large: cap how many one call may return
_DEFAULT_LOOKBACK_DAYS = 7
# What the model is told when every article comes from a titles-only source (GDELT, the backtest source before 2026-04-29).
TITLES_ONLY_NOTE = "Titles only: no article text exists for these dates, and include_content cannot add any. Do not search again for the text of these articles: use the titles."


def _parse_bound(text: str, now: datetime, *, last_instant: bool) -> datetime:
    """An ISO bound.

    A date alone (`2025-10-21`, what a model writes) is a whole day in the clock's timezone: its first
    instant for a start, its last for an end. Any other string keeps its own offset, or none (the caller refuses it).
    """
    try:
        day = date.fromisoformat(text.strip())
    except ValueError:
        return datetime.fromisoformat(text)
    return datetime.combine(day, time.max if last_instant else time.min, tzinfo=now.tzinfo)


def _failed(exc: BrokerError) -> dict[str, Any]:
    """The error answer for the model, also logged: the agent carries on without news, so a rejected key would go unnoticed."""
    logger.log_error(f"news search failed: {' '.join(str(exc).split())}")  # one line: Alpaca answers a 401 with an HTML page
    return {"error": str(exc)}


def news_tools(strategy: "Strategy") -> list[Callable[..., dict[str, Any]]]:  # noqa: UP037
    """News search tool bound to `strategy`."""
    searches = RunMemo()  # an identical search within one agent run reuses the first result

    def search_news(
        symbols: str = "",
        start: str | None = None,
        end: str | None = None,
        limit: int = 10,
        include_content: bool = False,
    ) -> dict[str, Any]:
        """Search recent news headlines and summaries, optionally filtered to symbols."""
        key = (symbols, start, end, limit, include_content)
        return searches.once(current_run_id(), key, lambda: _search(symbols, start, end, limit, include_content))

    def _search(symbols: str, start: str | None, end: str | None, limit: int, include_content: bool) -> dict[str, Any]:
        try:
            provider = strategy.broker.news_provider()
        except BrokerError as exc:
            return _failed(exc)
        if provider is None:
            return {"error": "no news provider for this broker"}
        try:
            now = strategy.clock.now()
            if end:
                end_parsed = _parse_bound(end, now, last_instant=True)
                if end_parsed.tzinfo is None:
                    return {"error": "end date must include timezone information"}
                end_dt = min(end_parsed, now)
            else:
                end_dt = now
            if start:
                start_parsed = _parse_bound(start, now, last_instant=False)
                if start_parsed.tzinfo is None:
                    return {"error": "start date must include timezone information"}
                start_dt = min(start_parsed, end_dt)
            else:
                start_dt = end_dt - timedelta(days=_DEFAULT_LOOKBACK_DAYS)
        except ValueError as exc:
            return {"error": f"invalid date format: {exc}"}
        max_limit = MAX_CONTENT_LIMIT if include_content else MAX_LIMIT
        clamped_limit = min(max(int(limit), MIN_LIMIT), max_limit)
        symbol_list = [s.strip() for s in symbols.split(",") if s.strip()]
        try:
            articles = provider.get_news(symbol_list, start=start_dt, end=end_dt, limit=clamped_limit, include_content=include_content)
        except BrokerError as exc:
            return _failed(exc)
        # Two blocks: what the model must do (instructions), then what it may use (facts, without the source's marker).
        facts = {"count": len(articles), "articles": [{key: value for key, value in article.items() if key != "titles_only"} for article in articles]}
        instructions: dict[str, str] = {}
        searched = searched_from(provider, start_dt, end_dt)
        if searched > start_dt:
            instructions["period"] = f"Only {searched:%Y-%m-%d} to {end_dt:%Y-%m-%d} was searched: this answer says nothing about earlier dates."
        if articles and all(article.get("titles_only") for article in articles):
            instructions["source"] = TITLES_ONLY_NOTE
        return {"instructions": instructions, "facts": facts} if instructions else {"facts": facts}

    return [search_news]
