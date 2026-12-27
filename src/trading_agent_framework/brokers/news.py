"""Broker-agnostic news seam: what `news_tools` needs from a broker. No `alpaca` import, no I/O."""

from __future__ import annotations

from collections.abc import Sequence
from datetime import datetime
from typing import Protocol


class NewsProvider(Protocol):
    """A source of lean news articles (`id`, `headline`, `summary`, `source`, `created_at`, `symbols`, optional `content`).

    A source with titles only (GDELT) has no `summary` and sets `titles_only: True` on every article, which
    `search_news` turns into an instruction for the model (`agents/tools/news.py`).

    `sort` orders the articles by the provider's sort key (Alpaca: the article's update time, about its creation time
    for a wire) BEFORE `limit` cuts the list: `None` is the provider's default
    (Alpaca: newest first), `"asc"` oldest first, `"desc"` newest first. A caller that needs the first articles after
    a moment in a busy window asks for `"asc"`: the default would drop exactly those once the window holds more than `limit`.
    """

    def get_news(
        self,
        symbols: Sequence[str] = (),
        *,
        start: datetime | None = None,
        end: datetime,
        limit: int = 10,
        include_content: bool = False,
        sort: str | None = None,
    ) -> list[dict[str, object]]:
        """Fetch news articles published up to `end`.

        Args:
            symbols: Tickers to filter on; all news when empty.
            start: Earliest publication time.
            end: Latest publication time; callers pass the strategy clock's now so a backtest never sees the future.
            limit: Maximum number of articles.
            include_content: Whether to include the article body.
            sort: Sort order, the provider's default when None.

        Returns:
            One dict per article.
        """
        ...


def searched_from(provider: NewsProvider, start: datetime, end: datetime) -> datetime:
    """The earliest time `provider` really searches when asked for `[start, end]`.

    A source that cuts a wide window (GDELT) says so in an optional `searched_from(start, end)`; any other reads from `start`.
    """
    cut = getattr(provider, "searched_from", None)
    return cut(start, end) if cut else start
