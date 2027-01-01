"""earnings_open's choice: which stocks to trade, their side, their size and their stop.

Every rule but earnings, which needs the SEC.
"""

from __future__ import annotations

from collections.abc import Mapping
from decimal import ROUND_CEILING, ROUND_FLOOR, Decimal
from math import exp, isfinite, log

from trading_agent_framework.entities.enums import OrderType, PositionSide
from trading_agent_strategies.common.opening.bars import Candidate, Pick, cents, is_sound
from trading_agent_strategies.earnings_open.parameters import EarningsOpenParameters

# ln(half spread in bps) from ln(price), ln(opening dollar volume), ln(ATR / previous close): scripts/orb/earnings_quality.py
COST_MODEL = (10.447214551589198, 0.6525400497171452, -0.4846577452198257, 0.7898486756967619)
COST_MODEL_HALF_VARIANCE = 0.32367109395605087

_CENT = Decimal("0.01")
_SIZE_STEP = Decimal("0.000001")


def half_spread_bps(c: Candidate) -> float:
    """The estimated half spread in basis points, from the opening bar's close and volume and the ATR over the previous close."""
    base, price, volume, atr = COST_MODEL
    return exp(base + price * log(c.close) + volume * log(c.volume * c.close) + atr * log(_atr_share(c)) + COST_MODEL_HALF_VARIANCE)


def _atr_share(c: Candidate) -> float:
    """The ATR as a share of the price it was measured on, the closes before today."""
    return c.atr / c.previous_close


def side_of(c: Candidate) -> PositionSide | None:
    """Long when the overnight gap and the opening bar both rise, short when both fall, else None."""
    gap = c.open / c.previous_close - 1
    if gap > 0 and c.close > c.open:
        return PositionSide.LONG
    if gap < 0 and c.close < c.open:
        return PositionSide.SHORT
    return None


def setups(candidates: Mapping[str, Candidate], params: EarningsOpenParameters, *, check_cost: bool) -> dict[str, Candidate]:
    """The stocks that pass every rule but earnings.

    Args:
        candidates: Today's figures by symbol.
        params: Strategy values.
        check_cost: False skips the spread rule.

    Returns:
        The stocks kept, highest relative volume first (ties by symbol).
    """
    kept = [(symbol, c) for symbol, c in candidates.items() if _is_setup(c, params) and (not check_cost or half_spread_bps(c) < params.max_half_spread_bps)]
    return dict(sorted(kept, key=lambda item: (-item[1].relative_volume, item[0])))


def is_blocked_short(c: Candidate, params: EarningsOpenParameters) -> bool:
    """Whether Rule 201 forbids selling this short at the bid: 10% below the close before, today or yesterday."""
    fall = min(c.low / c.previous_close - 1, c.fall_before)
    # Rounded: 90 / 100 - 1 is a hair above -0.10 in floats, and exactly 10% is blocked.
    return side_of(c) == PositionSide.SHORT and round(fall, 9) <= params.blocked_fall


def cent_above(price: Decimal) -> Decimal:
    """The limit of a blocked short: one cent above this price, rounded up to the cent."""
    return (price + _CENT).quantize(_CENT, rounding=ROUND_CEILING)


def sizes(chosen: Mapping[str, Candidate], params: EarningsOpenParameters) -> dict[str, Decimal]:
    """Each trade's share of the portfolio, all reduced in the same proportion when their sum is above the limit."""
    strong, normal, limit = (Decimal(str(value)) for value in (params.strong_size, params.normal_size, params.max_invested))
    wanted = {symbol: strong if c.relative_volume > params.strong_volume else normal for symbol, c in chosen.items()}
    total = sum(wanted.values())
    if total <= limit:
        return wanted
    # Rounded down, so that the sum never passes the limit by a last digit.
    return {symbol: (size * limit / total).quantize(_SIZE_STEP, rounding=ROUND_FLOOR) for symbol, size in wanted.items()}


def make_pick(symbol: str, c: Candidate, size: Decimal, portfolio: Decimal, limit: Decimal | None, params: EarningsOpenParameters) -> Pick | None:
    """The trade of one stock.

    Args:
        symbol: Ticker.
        c: Its figures.
        size: Its share of the portfolio.
        portfolio: Portfolio value in dollars.
        limit: Price of a limit entry; None sends a market entry, counted from the opening bar's close.
        params: Strategy values.

    Returns:
        The pick, or None without a side or when not one share fits.
    """
    side = side_of(c)
    entry = cents(Decimal(str(c.close))) if limit is None else limit
    quantity = (size * portfolio / entry).to_integral_value(rounding=ROUND_FLOOR)
    if side is None or quantity < 1:
        return None
    distance = entry * Decimal(str(params.stop_distance))
    stop = cents(entry - distance if side == PositionSide.LONG else entry + distance)
    entry_type = OrderType.MARKET if limit is None else OrderType.LIMIT
    return Pick(symbol, side, entry, stop, quantity, c.relative_volume, c.atr, entry_type)


def _is_setup(c: Candidate, params: EarningsOpenParameters) -> bool:
    """The filters on the figures, the spread aside."""
    # `is_sound` leaves out `previous_close`, which the gap needs, and a volume of 0, whose spread has no estimate.
    if not (is_sound(c) and isfinite(c.previous_close) and c.previous_close > 0 and c.volume > 0):
        return False
    daily_range = _atr_share(c) * c.open  # in dollars at today's price, which `min_atr` is held against
    return c.relative_volume > params.min_relative_volume and daily_range > params.min_atr and abs(c.open / c.previous_close - 1) < params.max_gap and side_of(c) is not None
