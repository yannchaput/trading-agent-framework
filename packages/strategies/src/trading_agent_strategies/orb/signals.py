"""ORB's choice: which stocks to trade, their entry and stop levels and their size."""

from __future__ import annotations

from collections.abc import Mapping
from decimal import ROUND_FLOOR, Decimal

from trading_agent_framework.entities.enums import PositionSide
from trading_agent_strategies.common.opening.bars import Candidate, Pick, cents, is_sound
from trading_agent_strategies.orb.parameters import OrbParameters


def position_size(portfolio: Decimal, entry: Decimal, distance: Decimal, params: OrbParameters) -> Decimal:
    """Whole shares: the smaller of the risk taken at the stop and the position cap.

    Args:
        portfolio: Portfolio value in dollars.
        entry: Entry price.
        distance: Dollars per share between the entry and the stop.
        params: Strategy values.

    Returns:
        The quantity, rounded down; 0 without a stop distance.
    """
    if distance <= 0:
        return Decimal(0)
    by_risk = portfolio * Decimal(str(params.risk_per_trade)) / params.positions / distance
    by_cap = portfolio * Decimal(str(params.max_position)) / entry
    return min(by_risk, by_cap).to_integral_value(rounding=ROUND_FLOOR)


def select(candidates: Mapping[str, Candidate], portfolio: Decimal, params: OrbParameters) -> list[Pick]:
    """The day's trades, highest relative volume first (ties by symbol).

    A stock that takes one of the places but cannot be traded (no direction, size 0) is not replaced.

    Args:
        candidates: Today's figures by symbol.
        portfolio: Portfolio value in dollars.
        params: Strategy values.

    Returns:
        At most `params.positions` picks.
    """
    eligible = [(symbol, c) for symbol, c in candidates.items() if is_sound(c) and c.relative_volume > params.min_relative_volume and c.atr > params.min_atr]
    eligible.sort(key=lambda item: (-item[1].relative_volume, item[0]))
    picks = (_pick(symbol, candidate, portfolio, params) for symbol, candidate in eligible[: params.positions])
    return [pick for pick in picks if pick is not None]


def _pick(symbol: str, candidate: Candidate, portfolio: Decimal, params: OrbParameters) -> Pick | None:
    """The trade of one selected stock: long above a rising opening bar, short below a falling one."""
    if candidate.close == candidate.open:
        return None
    long = candidate.close > candidate.open
    entry = cents(Decimal(str(candidate.high if long else candidate.low)))
    distance = Decimal(str(params.stop_atr)) * Decimal(str(candidate.atr))
    stop = cents(entry - distance if long else entry + distance)
    quantity = position_size(portfolio, entry, distance, params)
    if stop == entry or quantity == 0:
        return None
    return Pick(symbol, PositionSide.LONG if long else PositionSide.SHORT, entry, stop, quantity, candidate.relative_volume, candidate.atr)
