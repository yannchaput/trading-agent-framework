"""From target weights to an order sheet with exact share counts. Pure: local models get this arithmetic wrong."""

from __future__ import annotations

from collections.abc import Mapping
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


def build_sheet(weights: Mapping[str, float], positions: Mapping[str, Decimal], prices: Mapping[str, Decimal], equity: Decimal, params: DiamondsParams) -> list[SheetLine]:
    """One line per stock held or wanted, sales first. A wanted stock without a price is left out.

    Args:
        weights: Target weight per stock; a held stock without one is sold.
        positions: Shares held.
        prices: Last prices known.
        equity: Value of the portfolio.
        params: The settings.
    """
    lines: list[SheetLine] = []
    for symbol in sorted({*weights, *positions}):
        held, price, target = positions.get(symbol, Decimal(0)), prices.get(symbol, Decimal(0)), weights.get(symbol, 0.0)
        current = float(held * price / equity)
        if symbol not in weights:
            lines.append(SheetLine(symbol, "sell", held, held, price, current, 0.0))
            continue
        if price <= 0:
            continue

        action: Action = "leave alone"
        quantity = required = Decimal(0)
        if not held or current < target - params.rebalance_band:
            action, quantity = "buy", _shares(target, equity, price) - held
        elif current > target + params.rebalance_band:
            action, quantity = "trim", held - _shares(target, equity, price)
            if current > params.max_weight + params.rebalance_band:
                required = held - _shares(params.max_weight, equity, price)
        lines.append(SheetLine(symbol, action, quantity, required, price, current, target))
    return sorted(lines, key=lambda line: ("sell", "trim", "buy", "leave alone").index(line.action))
