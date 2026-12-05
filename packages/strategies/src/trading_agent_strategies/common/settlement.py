"""T+1 settlement on a cash account: what unsettled sale proceeds bought must not be sold (a good-faith violation)."""

from __future__ import annotations

from datetime import date, timedelta


def _banks_closed(day: date) -> bool:
    """Columbus Day and Veterans Day: the exchanges trade but nothing settles."""
    columbus = day.month == 10 and day.weekday() == 0 and 8 <= day.day <= 14
    veterans = day.month == 11 and (day.day == 11 or (day.day == 12 and day.weekday() == 0))  # a Sunday one moves to Monday
    return columbus or veterans


def weekdays_after(sale: date, session: date) -> list[date]:
    """Weekdays after the sale session, up to and including `session`."""
    days = (sale + timedelta(days=n) for n in range(1, (session - sale).days + 1))
    return [day for day in days if day.weekday() < 5]


def settled(sale: date, session: date) -> bool:
    """Whether the proceeds of a sale made on `sale` have settled on the trading day `session` (T+1)."""
    return any(not _banks_closed(day) for day in weekdays_after(sale, session))
