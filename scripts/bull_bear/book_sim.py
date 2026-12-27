"""The weekly equal-weight book simulator shared by the bull_bear and release_rank studies. Pure, no I/O."""

from collections.abc import Callable, Collection
from datetime import date

import pandas as pd

SLEEVE = "SHV"


def rebalance_days(sessions: list[date]) -> list[date]:
    """Per ISO week, the first session on a Tuesday or later."""
    weeks: dict[tuple[int, int], date] = {}
    for day in sorted(sessions):
        if day.weekday() >= 1:
            weeks.setdefault(day.isocalendar()[:2], day)
    return list(weeks.values())


def simulate(
    prices: dict[str, pd.DataFrame],
    sessions: list[date],
    picks: Callable[[date, set[str]], list[str]],
    weight: float,
    cost: float = 0.0005,
    trade_days: Collection[date] | None = None,
) -> pd.Series:
    """Equity at each session close, from 1.0.

    A rebalance day is one of `trade_days`, else the week's first session on a Tuesday or later. On a rebalance day every
    holding is valued at that open (else its last close) and reset to `weight` per pick; the rest goes to SHV when it has
    an open, else stays cash at 0%. `cost` is charged on every dollar traded. A pick with no open that day is left out.

    shortcut: a holding whose prices stop keeps its last close until the next rebalance, where it is sold at it.
    """
    opens = {symbol: frame["open"].to_dict() for symbol, frame in prices.items()}
    closes = {symbol: frame["close"].to_dict() for symbol, frame in prices.items()}
    rebalances = set(rebalance_days(sessions) if trade_days is None else trade_days)
    cash, shares, last = 1.0, {}, {}
    equity = []
    for day in sessions:
        if day in rebalances:
            held = {symbol for symbol in shares if symbol != SLEEVE}
            wanted = [s for s in picks(day, held) if day in opens.get(s, {})]
            at_open = {s: opens[s][day] if day in opens[s] else last[s] for s in {*shares, *wanted}}
            if day in opens.get(SLEEVE, {}):
                at_open[SLEEVE] = opens[SLEEVE][day]
            old = {s: n * at_open[s] for s, n in shares.items()}
            value = cash + sum(old.values())
            new = {s: weight * value for s in wanted}
            rest = value - sum(new.values())
            if SLEEVE in at_open:
                new[SLEEVE] = rest
            fees = cost * sum(abs(new.get(s, 0.0) - old.get(s, 0.0)) for s in {*new, *old})
            if SLEEVE in new:
                new[SLEEVE] -= fees
                cash = 0.0
            else:
                cash = rest - fees
            shares = {s: dollars / at_open[s] for s, dollars in new.items()}
            last.update({s: at_open[s] for s in shares})
        for symbol in shares:
            if day in closes[symbol]:
                last[symbol] = closes[symbol][day]
        equity.append(cash + sum(n * last[s] for s, n in shares.items()))
    return pd.Series(equity, index=sessions)


def max_drawdown(equity: pd.Series) -> tuple[float, date, date]:
    """(worst fall as a negative fraction, its peak date, its trough date)."""
    falls = equity / equity.cummax() - 1
    trough = falls.idxmin()
    return float(falls.min()), equity.loc[:trough].idxmax(), trough
