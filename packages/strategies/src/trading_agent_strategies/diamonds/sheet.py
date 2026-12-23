"""From the stocks wanted to an order sheet with exact share counts. Pure: local models get this arithmetic wrong."""

from __future__ import annotations

from collections.abc import Collection, Mapping
from dataclasses import dataclass
from decimal import ROUND_DOWN, Decimal
from typing import Literal

from trading_agent_strategies.diamonds.parameters import DiamondsParams

Action = Literal["buy", "sell", "trim", "leave alone"]


@dataclass(frozen=True, slots=True)
class SheetLine:
    """What to do with one stock.

    Attributes:
        symbol: Ticker.
        action: What the trader is asked to do.
        shares: Most shares it may trade.
        required_shares: Shares code sells itself if the trader does not.
        price: Last price, 0 when unknown.
        current_weight: Share of the portfolio now.
        target_weight: Share of the portfolio wanted.
    """

    symbol: str
    action: Action
    shares: Decimal
    required_shares: Decimal
    price: Decimal
    current_weight: float
    target_weight: float


def _shares(weight: float, equity: Decimal, price: Decimal) -> Decimal:
    """Shares worth `weight` of the portfolio, rounded down to what brokers accept."""
    return (Decimal(str(weight)) * equity / price).quantize(Decimal("0.000001"), rounding=ROUND_DOWN)


def build_sheet(wanted: Collection[str], positions: Mapping[str, Decimal], prices: Mapping[str, Decimal], equity: Decimal, params: DiamondsParams) -> list[SheetLine]:
    """One line per stock held or wanted, sales first. A wanted stock without a price is left out.

    A new stock gets a full slot. After that it is left alone: only a stock that grew past the largest weight is trimmed.

    Args:
        wanted: The stocks to hold; a held stock that is not one of them is sold.
        positions: Shares held.
        prices: Last prices known.
        equity: Value of the portfolio.
        params: The settings.
    """
    lines: list[SheetLine] = []
    for symbol in sorted({*wanted, *positions}):
        held, price = positions.get(symbol, Decimal(0)), prices.get(symbol, Decimal(0))
        current = float(held * price / equity)
        if symbol not in wanted:
            lines.append(SheetLine(symbol, "sell", held, held, price, current, 0.0))
        elif price <= 0:
            continue
        elif not held:
            lines.append(SheetLine(symbol, "buy", _shares(params.slot_weight, equity, price), Decimal(0), price, 0.0, params.slot_weight))
        elif current > params.max_weight + params.rebalance_band:
            above = held - _shares(params.max_weight, equity, price)
            lines.append(SheetLine(symbol, "trim", above, above, price, current, params.max_weight))
        else:
            lines.append(SheetLine(symbol, "leave alone", Decimal(0), Decimal(0), price, current, current))
    return sorted(lines, key=lambda line: ("sell", "trim", "buy", "leave alone").index(line.action))
