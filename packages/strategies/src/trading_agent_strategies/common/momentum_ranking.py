"""The weekly momentum ranking bull_bear and release_rank pick from: cross_momentum's score and filters over a universe."""

from __future__ import annotations

import math
from collections.abc import Collection, Mapping, Sequence
from typing import TYPE_CHECKING, Any

from trading_agent_strategies.common.scoring import MomentumRow, RankedRow, rank, score_stock
from trading_agent_strategies.common.sessions import stopped_trading

if TYPE_CHECKING:
    from trading_agent_framework.core.strategy import Strategy
    from trading_agent_strategies.common.daily_bars import DailyBars


def rank_universe(strategy: Strategy, bars: DailyBars, universe: Sequence[str], holdings: Collection[str], momentum: Mapping[str, Any]) -> list[RankedRow]:
    """Score every stock of `universe` that passes the filters, best first.

    `max_volatility` gates new entries only: a volatility spike after a crash must not force a holding out near its low.

    Args:
        strategy: Says whether this is a backtest, and logs.
        bars: Source of the daily bars.
        universe: The stocks to rank.
        holdings: The stocks held.
        momentum: cross_momentum's `CONFIG`: score weights, skip and filters.

    Raises:
        DataUnavailable: The bars are unusable.
    """
    held = set(holdings)
    series = bars.load(list(universe), sorted(held))
    stopped: set[str] = set()
    if strategy.is_backtesting:
        stopped = stopped_trading({symbol: daily.last_session for symbol, daily in series.items() if daily.last_session is not None}, held)
    max_volatility = momentum["max_volatility"]
    holding_momentum = {**momentum, "max_volatility": math.inf}
    rows: list[MomentumRow] = []
    for symbol in universe:
        if symbol not in series or symbol in stopped:
            continue
        daily = series[symbol]
        filters = holding_momentum if symbol in held else momentum
        row = score_stock(symbol, daily.closes, daily.volumes, filters, traded_closes=daily.traded_closes, traded_volumes=daily.traded_volumes)
        if row is None:
            continue
        if row.volatility > max_volatility:
            strategy.log_info(f"{symbol} is held at a volatility of {row.volatility:.0%}, above max_volatility ({max_volatility:.0%}): kept in the ranking")
        rows.append(row)
    return rank(rows)
