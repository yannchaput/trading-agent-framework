"""The researcher's `search_news`, pinned to the stock it is researching (pure apart from the call it wraps).

The shared tool reads an empty `symbols` as "no filter" (news_builtin scans the whole market that way), so a model that leaves
it out gets headlines about unrelated companies; and a model that does not recognise a ticker searches a company name
instead (GGAL as "Gallo", UI as "Universal Insurance"), which finds nothing and spends a call of its budget. In the 2026-10-30
2Y run that was 134 of 2,170 calls (about one researcher run in ten). A symbol that is not a ticker is replaced by the stock
being researched, so the call is never lost and the shared tool stays as it is.
"""

from __future__ import annotations

import re
from collections.abc import Callable, Mapping
from types import MappingProxyType
from typing import Any

_TICKER = re.compile(r"[A-Z][A-Z0-9.\-]{0,9}")  # upper case on purpose: "Hesai" and "Gallo" are names, "HSAI" and "GGAL" tickers


def pin_search_news(search_news: Callable[..., dict[str, Any]], *, stock: Callable[[], str | None], symbol_of: Mapping[str, str] = MappingProxyType({})) -> Callable[..., dict[str, Any]]:
    """`search_news` with the same name, docstring and signature, whose `symbols` keeps its tickers and drops the rest.

    A symbol list with no ticker in it (empty, a company name, a lower-case ticker) searches `stock()` instead; a name among
    tickers is dropped. Another stock's ticker (a competitor, SPY) is left alone. With no stock being researched the call
    is passed on unchanged. A rewritten call's answer gets `symbols_searched` in its `instructions` block, so the model sees what was searched.
    `symbol_of` gives the symbol of a ticker the agents know: the source is asked for the symbol, and its answer shows the ticker.
    """

    def pinned(symbols: str = "", start: str | None = None, end: str | None = None, limit: int = 10, include_content: bool = False) -> dict[str, Any]:
        current = stock()
        searched = symbols
        if current is not None:
            parts = [part.strip() for part in symbols.split(",") if part.strip()]
            tickers = [part for part in parts if _TICKER.fullmatch(part)]
            if len(tickers) != len(parts) or not tickers:
                searched = ",".join(tickers) or current
        ticker_of = {symbol: ticker for ticker, symbol in symbol_of.items() if symbol != ticker}
        asked = ",".join(symbol_of.get(ticker.strip(), ticker) for ticker in searched.split(","))
        result = search_news(asked, start, end, limit, include_content)
        if ticker_of and "error" not in result:
            articles = [{**article, "symbols": [ticker_of.get(symbol, symbol) for symbol in article.get("symbols", [])]} for article in result["facts"]["articles"]]
            result = {**result, "facts": {**result["facts"], "articles": articles}}
        if searched != symbols and "error" not in result:
            instructions = {"symbols_searched": searched, **result.get("instructions", {})}
            return {"instructions": instructions, **{key: value for key, value in result.items() if key != "instructions"}}
        return result

    pinned.__name__ = search_news.__name__
    pinned.__doc__ = search_news.__doc__
    return pinned
