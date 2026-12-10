"""Pure Alpaca account and calendar translation.

Same rules as `orders.py`: no I/O, no state, no client instances. Together
with `orders.py`, the only module allowed to import `alpaca.trading.requests`.
"""

from __future__ import annotations

from collections.abc import Iterable
from datetime import date, datetime
from decimal import Decimal
from typing import TYPE_CHECKING, Any, cast
from zoneinfo import ZoneInfo

from alpaca.trading.requests import GetCalendarRequest

from trading_agent_framework.brokers.alpaca.orders import _field, _to_decimal
from trading_agent_framework.entities.account import AccountBalances, DividendActivity
from trading_agent_framework.utils.clock import MarketSession
from trading_agent_framework.utils.errors import BrokerError

if TYPE_CHECKING:
    from alpaca.trading.models import AccountConfiguration as AlpacaAccountConfiguration


def parse_account(response: object) -> AccountBalances:
    """Map an Alpaca TradeAccount to AccountBalances; equity is the portfolio value."""
    cash = _to_decimal(_field(response, "cash"))
    equity = _to_decimal(_field(response, "equity"))
    if equity is None:
        equity = _to_decimal(_field(response, "portfolio_value"))
    buying_power = _to_decimal(_field(response, "buying_power"))
    if cash is None or equity is None or buying_power is None:
        raise BrokerError("Alpaca account response is missing cash, equity or buying_power")
    return AccountBalances(cash=cash, portfolio_value=equity, buying_power=buying_power)


def parse_dividend_activities(items: list[dict[str, Any]]) -> list[DividendActivity]:
    """Keep the dividend credits (DIV) and their non-resident withholding (DIVNRA, negative as Alpaca signs it).

    Args:
        items: Raw `/account/activities` items (the SDK's activity models need an `account_id` these lack).

    Returns:
        One `DividendActivity` per DIV or DIVNRA item, in the given order.
    """
    return [
        DividendActivity(
            activity_id=item["id"],
            symbol=item["symbol"],
            day=date.fromisoformat(str(item["date"])[:10]),
            amount=Decimal(str(item["net_amount"])),
        )
        for item in items
        if item.get("activity_type") in ("DIV", "DIVNRA")
    ]


def build_calendar_request(start: date, end: date) -> GetCalendarRequest:
    """Build an Alpaca market-calendar request.

    Args:
        start: First day of the range.
        end: Last day of the range.

    Returns:
        The request for that range.
    """
    return GetCalendarRequest(start=start, end=end)


def apply_account_restrictions(
    configuration: AlpacaAccountConfiguration,
    *,
    no_shorting: bool,
    max_margin_multiplier: str,
    fractional_trading: bool,
) -> AlpacaAccountConfiguration:
    """Set shorting/margin/fractional-trading fields on `configuration` in place and return it.

    Alpaca's `set_account_configurations` only accepts a full `AccountConfiguration`, so the
    caller must fetch the current one first and pass it through here rather than building one
    from scratch -- this leaves every other field (PDT checks, trade-confirm email, ...) untouched.
    """
    configuration.no_shorting = no_shorting
    configuration.max_margin_multiplier = max_margin_multiplier
    configuration.fractional_trading = fractional_trading
    return configuration


def parse_calendar(responses: Iterable[object], tz: ZoneInfo) -> list[MarketSession]:
    """Alpaca calendar days -> sessions sorted by open. The SDK returns naive market times."""
    sessions = [
        MarketSession(
            open=_localize(cast(datetime, _field(day, "open")), tz),
            close=_localize(cast(datetime, _field(day, "close")), tz),
        )
        for day in responses
    ]
    return sorted(sessions, key=lambda session: session.open)


def _localize(value: datetime, tz: ZoneInfo) -> datetime:
    return value.replace(tzinfo=tz) if value.tzinfo is None else value.astimezone(tz)
