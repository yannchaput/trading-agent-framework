"""Every value of the ORB strategy, in one frozen dataclass."""

from __future__ import annotations

from dataclasses import dataclass

from trading_agent_strategies.common.opening.parameters import OpeningParameters


@dataclass(frozen=True, slots=True)
class OrbParameters(OpeningParameters):
    """The article's rules (spec section 4) and the limits of running them."""

    # --- selection, stop and size ---
    positions: int = 20
    stop_atr: float = 0.10  # stop distance from the entry level, in ATRs
    risk_per_trade: float = 0.01  # of the portfolio, divided by `positions`
    max_position: float = 0.049  # of the portfolio
