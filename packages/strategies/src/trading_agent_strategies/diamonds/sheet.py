"""From the stocks wanted to an order sheet with exact share counts. Pure: local models get this arithmetic wrong."""

from __future__ import annotations

from collections.abc import Collection, Iterable, Mapping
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
        price: Last price, 0 when unknown.
        current_weight: Share of the portfolio now.
    """

    symbol: str
    action: Action
    shares: Decimal
    price: Decimal
    current_weight: float


def _shares(weight: float, equity: Decimal, price: Decimal) -> Decimal:
    """Shares worth `weight` of the portfolio, rounded down to what brokers accept."""
    return (Decimal(str(weight)) * equity / price).quantize(Decimal("0.000001"), rounding=ROUND_DOWN)


def _common_level(weights: Iterable[float], missing: float, floor: float) -> float:
    """The weight to bring the largest holdings down to, so that together they free `missing`; never below `floor`."""
    largest = sorted(weights, reverse=True)
    level = floor
    for count, following in enumerate([*largest[1:], floor], start=1):
        level = (sum(largest[:count]) - missing) / count
        if level >= following:
            break
    return max(level, floor)


def _targets(weights: Mapping[str, float], wanted: Collection[str], purchases: int, cash: float, params: DiamondsParams) -> dict[str, float]:
    """The weight each kept holding should have: its own, unless it grew too large or must pay for a purchase.

    Args:
        weights: Share of the portfolio in each holding now.
        wanted: The stocks to hold.
        purchases: Number of new stocks to pay for.
        cash: Share of the portfolio that purchases may spend before the sales of this sheet.
        params: The settings.
    """
    targets = {symbol: params.max_weight if weight > params.max_weight + params.rebalance_band else weight for symbol, weight in weights.items() if symbol in wanted}
    sales = sum(weights.values()) - sum(targets.values())
    missing = purchases * params.slot_weight - cash - sales
    if not purchases or missing <= 0:
        return targets
    level = _common_level((weight for weight in targets.values() if weight > params.slot_weight), missing, params.slot_weight)
    return {symbol: min(weight, level) for symbol, weight in targets.items()}


def build_sheet(wanted: Collection[str], positions: Mapping[str, Decimal], prices: Mapping[str, Decimal], equity: Decimal, cash: Decimal, params: DiamondsParams) -> list[SheetLine]:
    """One line per stock held or wanted, sales first. A wanted stock without a price is left out.

    A new stock gets a full slot. After that it is left alone, except in two cases: it grew past the largest weight, or it
    is one of the largest holdings and the cash does not cover the new stocks. No holding pays below a full slot.

    Args:
        wanted: The stocks to hold; a held stock that is not one of them is sold.
        positions: Shares held.
        prices: Last prices known.
        equity: Value of the portfolio.
        cash: What purchases may spend before the sales of this sheet; negative when the reserve is used up.
        params: The settings.
    """
    weights = {symbol: float(held * prices.get(symbol, Decimal(0)) / equity) for symbol, held in positions.items()}
    purchases = sum(symbol not in positions and prices.get(symbol, Decimal(0)) > 0 for symbol in wanted)
    targets = _targets(weights, wanted, purchases, float(cash / equity), params)
    lines: list[SheetLine] = []
    for symbol in sorted({*wanted, *positions}):
        held, price = positions.get(symbol, Decimal(0)), prices.get(symbol, Decimal(0))
        current = weights.get(symbol, 0.0)
        if symbol not in wanted:
            lines.append(SheetLine(symbol, "sell", held, price, current))
        elif price <= 0:
            continue
        elif not held:
            lines.append(SheetLine(symbol, "buy", _shares(params.slot_weight, equity, price), price, 0.0))
        elif targets[symbol] < current:
            above = held - _shares(targets[symbol], equity, price)
            lines.append(SheetLine(symbol, "trim", above, price, current))
        else:
            lines.append(SheetLine(symbol, "leave alone", Decimal(0), price, current))
    return sorted(lines, key=lambda line: ("sell", "trim", "buy", "leave alone").index(line.action))
