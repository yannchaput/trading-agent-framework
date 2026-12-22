"""The disagreement agent's baskets: the `submit_basket` tool that records one, and how code turns the recent ones into the weekly target.

The first backtest showed the trader agent ignoring the basket (it kept a fund in 50 of 103 sessions that left it out),
so the basket is now a checked tool call and code, not an agent, trades it.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from datetime import date
from typing import Any

from trading_agent_framework.utils.helpers import BUY_BUFFER
from trading_agent_strategies.ray_dalio.prompts import MIN_POSITIONS, UNIVERSE

TUESDAY = 1  # date.weekday()
MIN_STOCK_WEIGHT = 0.03  # the rebalance band: the Rebalancer never buys a fund into an empty position for a target this small


def basket_problem(weights: dict[str, float]) -> str | None:
    """Why `weights` (symbol -> fraction of the portfolio) is refused, or None if it is fine.

    SHV is the parking remainder, so it counts as a position but not toward the invested total.
    """
    unknown = [symbol for symbol in weights if symbol not in UNIVERSE]
    if unknown:
        return f"not in the universe: {', '.join(unknown)}"
    if not all(weight > 0 for weight in weights.values()):  # written this way so NaN is refused too
        return "every weight must be above 0 (drop a symbol you do not want)"
    if len(weights) < MIN_POSITIONS:
        return f"a basket needs at least {MIN_POSITIONS} symbols (SHV counts as one)"
    too_small = [symbol for symbol, weight in weights.items() if symbol != "SHV" and weight <= MIN_STOCK_WEIGHT]
    if too_small:
        return f"{', '.join(too_small)}: a weight of {MIN_STOCK_WEIGHT:g} or less is never bought, raise it above {MIN_STOCK_WEIGHT:g} or drop the symbol"
    limit = 1 - float(BUY_BUFFER)
    invested = sum(weight for symbol, weight in weights.items() if symbol != "SHV")
    if invested > limit + 1e-9:
        hint = " Weights are fractions of the portfolio (0.35 for 35%)." if any(weight > 1 for weight in weights.values()) else ""
        return f"the weights other than SHV add up to {invested:g}, above the {limit:g} maximum (the rest of the book is parked in SHV).{hint}"
    return None


def average_basket(baskets: Sequence[dict[str, float]]) -> dict[str, float]:
    """The weekly target: the average of `baskets` without SHV, fully invested (the weights add up to 0.98).

    A fund the average leaves too small to buy (see `MIN_STOCK_WEIGHT`) is dropped and its share goes to the others.
    """
    totals: dict[str, float] = {}
    for basket in baskets:
        for symbol, weight in basket.items():
            if symbol != "SHV":
                totals[symbol] = totals.get(symbol, 0.0) + weight
    target = _invested(totals)
    return _invested({symbol: weight for symbol, weight in target.items() if weight > MIN_STOCK_WEIGHT})


def _invested(weights: dict[str, float]) -> dict[str, float]:
    """`weights` scaled to add up to 0.98: the framework keeps 2% in cash."""
    scale = (1 - float(BUY_BUFFER)) / sum(weights.values())
    return {symbol: weight * scale for symbol, weight in weights.items()}


def trade_due(today: date, last: date | None) -> bool:
    """Whether code trades today: once a week from Tuesday, so a missed Tuesday is caught up; the first session (`last` is None) trades at once."""
    if last is None:
        return True
    return today.weekday() >= TUESDAY and today.isocalendar()[:2] != last.isocalendar()[:2]


def basket_tool(store: dict[str, float], log: Callable[[str], object]) -> Callable[..., dict[str, Any]]:
    """Build the `submit_basket` tool; an accepted basket replaces what is in `store` and is logged with its reason, a refused one leaves it alone."""

    def submit_basket(weights: dict[str, float], reason: str) -> dict[str, Any]:
        """Submit the basket to hold, as symbol -> fraction of the portfolio (0.35 means 35%), and why.

        The weights other than SHV may add up to at most 0.98, and each must be above 0.03. Code trades once a week,
        towards the average of your recent baskets. If it is refused, read the error, fix the basket and call this again.
        """
        problem = basket_problem(weights)
        if problem is not None:
            return {"error": problem}
        store.clear()
        store.update(weights)
        log(f"basket: {weights} ({reason})")
        return {"accepted": True, "basket": weights}

    vars(submit_basket)["mutates_trading"] = True  # AgentManager then runs this agent's tool calls one at a time, so two calls in one turn cannot interleave
    return submit_basket
