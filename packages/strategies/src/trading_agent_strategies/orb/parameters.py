"""Every value of the ORB strategy, in one frozen dataclass."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import time


@dataclass(frozen=True, slots=True)
class OrbParameters:
    """The article's rules (spec section 4) and the limits of running them."""

    # --- universe and filters ---
    min_price: float = 5.0  # dollars; a stock must trade above it
    universe_size: int = 1000  # stocks of the monthly list, by dollar volume
    atr_period: int = 14  # daily bars
    volume_days: int = 14  # previous opening bars averaged into the relative volume
    min_opening_bars: int = 10  # fewer past opening bars than this: no relative volume
    min_relative_volume: float = 1.0  # must be above
    min_atr: float = 0.50  # dollars; must be above

    # --- selection, stop and size ---
    positions: int = 20
    stop_atr: float = 0.10  # stop distance from the entry level, in ATRs
    risk_per_trade: float = 0.01  # of the portfolio, divided by `positions`
    max_position: float = 0.049  # of the portfolio

    # --- the day ---
    entry_deadline: time = time(9, 40)  # market time; no entry is sent from then on
    exit_minutes_before_close: int = 5  # paper and live: time to retry a refused close; a backtest always closes one minute before

    # --- data and order handling ---
    max_missing_sip: float = 0.10  # share of the list without an opening bar above which the day is not traded
    max_missing_iex: float = 0.40
    cancel_wait_seconds: float = 10.0
    close_retry_seconds: float = 5.0

    def __post_init__(self) -> None:
        """Refuse an exit that would come after the last order of the session."""
        if self.exit_minutes_before_close < 1:
            raise ValueError(f"exit_minutes_before_close must be 1 or more, got {self.exit_minutes_before_close}: nothing is held overnight")
