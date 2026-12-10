"""Account snapshot and account-activity entities."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import date
from decimal import Decimal


@dataclass(frozen=True, slots=True)
class AccountBalances:
    """Broker account snapshot. `portfolio_value` is equity: cash + positions."""

    cash: Decimal
    portfolio_value: Decimal
    buying_power: Decimal


@dataclass(frozen=True, slots=True)
class DividendActivity:
    """One cash dividend paid into the account (an Alpaca `DIV` account activity)."""

    activity_id: str
    symbol: str
    day: date
    amount: Decimal
