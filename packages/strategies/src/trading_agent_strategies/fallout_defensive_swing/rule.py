"""The fallout_defensive_swing decision: a pure function of the saved state and the tick's numbers."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field
from datetime import date
from decimal import Decimal
from enum import StrEnum, auto

from trading_agent_strategies.common.settlement import settled, weekdays_after


class Phase(StrEnum):
    """Where the strategy stands: never bought, holding the mix, or in cash after a sale."""

    FRESH = auto()
    HOLDING = auto()
    CASH = auto()


class Action(StrEnum):
    """What a tick does."""

    BUY = auto()
    RESET = auto()  # buys like BUY, but only because the money sat in cash too long
    SELL = auto()
    HOLD = auto()


@dataclass(frozen=True)
class SwingState:
    """Carried from one tick to the next.

    Attributes:
        phase: Current phase.
        basis: USD spent on the last buy, buy fees included; None before the first buy.
        sale_prices: Price each ETF was last sold at.
        last_sale_session: Market date of the last sale.
        selling: A sale was started and some of the mix is still held.
    """

    phase: Phase = Phase.FRESH
    basis: Decimal | None = None
    sale_prices: dict[str, Decimal] = field(default_factory=dict)
    last_sale_session: date | None = None
    selling: bool = False


def trading_days_since(sale: date, session: date) -> int:
    """Trading days after the sale session, up to and including `session`."""
    # shortcut: a market holiday counts as a trading day; use the market calendar if one day early ever matters
    return len(weekdays_after(sale, session))


def sell_target(basis: Decimal, take_profit: Decimal) -> Decimal:
    """Value, net of sell fees, at which the mix is sold."""
    return basis * (1 + take_profit)


def mean_price_ratio(prices: Mapping[str, Decimal], sale_prices: Mapping[str, Decimal]) -> Decimal:
    """Mean over the sold ETFs of today's price divided by the price it was sold at."""
    return sum((prices[symbol] / sold for symbol, sold in sale_prices.items()), Decimal(0)) / len(sale_prices)


def dip_reached(prices: Mapping[str, Decimal], sale_prices: Mapping[str, Decimal], buyback_dip: Decimal) -> bool:
    """Whether the mix has fallen `buyback_dip` or more under the prices it was sold at."""
    return mean_price_ratio(prices, sale_prices) <= 1 - buyback_dip


def decide(
    state: SwingState,
    *,
    value: Decimal,
    sell_fees: Decimal,
    prices: Mapping[str, Decimal],
    session: date,
    take_profit: Decimal,
    buyback_dip: Decimal,
    cash_reset_days: int | None,
) -> Action:
    """Choose this tick's action.

    Args:
        state: State left by the previous tick.
        value: Market value of the held mix, in USD.
        sell_fees: Estimated fees of selling all of it now.
        prices: Last price of each ETF.
        session: Today's market date.
        take_profit: Gain over the basis, net of sell fees, that triggers a sale (0.01 = 1%).
        buyback_dip: Mean fall below the sale prices that triggers the buy-back.
        cash_reset_days: Trading days in cash after which the mix is bought back whatever the price; None never does.

    Returns:
        BUY, RESET, SELL or HOLD.
    """
    if state.phase is Phase.FRESH:
        return Action.BUY
    if state.phase is Phase.HOLDING:
        # Cash account: a sale's proceeds settle the next day, and what they bought must not be sold before then.
        if state.last_sale_session is not None and not settled(state.last_sale_session, session):
            return Action.HOLD
        assert state.basis is not None  # every path into HOLDING sets it
        reached = value - sell_fees >= sell_target(state.basis, take_profit)
        return Action.SELL if state.selling or reached else Action.HOLD
    # the state file does not require the date in CASH: without one there is nothing to count from, so only the dip buys
    expired = cash_reset_days is not None and state.last_sale_session is not None and trading_days_since(state.last_sale_session, session) >= cash_reset_days
    if dip_reached(prices, state.sale_prices, buyback_dip):
        return Action.BUY
    return Action.RESET if expired else Action.HOLD
