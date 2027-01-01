"""Every value of the earnings_open strategy, in one frozen dataclass."""

from __future__ import annotations

from dataclasses import dataclass

from trading_agent_strategies.common.opening.parameters import OpeningParameters


@dataclass(frozen=True, slots=True)
class EarningsOpenParameters(OpeningParameters):
    """The rules (spec section 2) and the limits of running them."""

    # --- filters ---
    min_relative_volume: float = 5.0  # must be above
    max_half_spread_bps: float = 15.0  # estimated; must be below
    max_gap: float = 0.50  # overnight, either way; must be below

    # --- size, shares of the portfolio ---
    strong_volume: float = 10.0  # relative volume above it: the strong size
    strong_size: float = 0.20
    normal_size: float = 0.10
    max_invested: float = 0.98  # longs and shorts added

    # --- stop and orders ---
    stop_distance: float = 0.15  # from the entry level
    blocked_fall: float = -0.10  # Rule 201: at or below it, no short sale at the bid
    max_bid_distance: float = 0.20  # a bid further from the opening bar is not used
    sec_timeout_seconds: float = 5.0
