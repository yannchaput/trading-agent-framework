"""Which ticker a stock traded under on a past day: the universe knows a company by its last one, which tells the future."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from datetime import date, timedelta
from typing import TYPE_CHECKING, cast

from trading_agent_framework.brokers.alpaca import market_data
from trading_agent_framework.brokers.alpaca.client import build_corporate_actions_client
from trading_agent_framework.config.env import AlpacaCredentials
from trading_agent_strategies.common.all_stocks.listings import is_stock_ticker

if TYPE_CHECKING:
    from trading_agent_framework.brokers.alpaca.market_data import AlpacaCorporateActionsClient

RENAMES_KNOWN_FROM = date(2019, 11, 1)  # Alpaca has hardly any change of ticker before


def read_renames(start: date, end: date, *, client: AlpacaCorporateActionsClient | None = None) -> dict[str, list[tuple[str, date]]]:
    """Every change of a stock's ticker in the period: new ticker -> its old tickers with the first day of the new one, latest first.

    Args:
        start: First day of the period.
        end: Last day of the period: the day the universe was built, because it has the tickers of that day.
        client: Alpaca corporate-actions client; built from `ALPACA_DATA_*` when omitted.
    """
    client = client or cast("AlpacaCorporateActionsClient", build_corporate_actions_client(AlpacaCredentials.for_data()))
    changes = market_data.parse_renames(client.get_corporate_actions(market_data.build_ended_request(start, end)))
    renames: dict[str, list[tuple[str, date]]] = {}
    for old, new, day in sorted(changes, key=lambda change: change[2], reverse=True):
        if is_stock_ticker(old) and is_stock_ticker(new):
            renames.setdefault(new, []).append((old, day))
    return renames


def ticker_on(ticker: str, day: date, last_session: date, renames: Mapping[str, Sequence[tuple[str, date]]]) -> str:
    """The ticker on `day` of the stock that had `ticker` on its `last_session`; `renames` as `read_renames` gives them."""
    until = last_session + timedelta(days=1)
    # Strictly before the change found last: a ticker can pass from one stock to another in a day (`IR`).
    while change := next(((old, changed) for old, changed in renames.get(ticker, ()) if day < changed < until), None):
        ticker, until = change
    return ticker
