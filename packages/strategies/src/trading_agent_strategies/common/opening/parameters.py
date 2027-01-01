"""The values every opening strategy needs, in one frozen dataclass."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import time


@dataclass(frozen=True, slots=True)
class OpeningParameters:
    """The filters of the opening, the day and the limits of running them."""

    # --- universe and filters ---
    min_price: float = 5.0  # dollars; a stock must trade above it
    universe_size: int = 1000  # stocks of the monthly list, by dollar volume
    atr_period: int = 14  # daily bars
    volume_days: int = 14  # previous opening bars averaged into the relative volume
    min_opening_bars: int = 10  # fewer past opening bars than this: no relative volume
    min_relative_volume: float = 1.0  # must be above
    min_atr: float = 0.50  # dollars; must be above

    # --- the day ---
    entry_deadline: time = time(9, 40)  # market time; from then on no entry is sent, and a market or limit entry without a fill is cancelled
    exit_minutes_before_close: int = 5  # a refused close needs time to be tried again

    # --- data and order handling ---
    max_missing_sip: float = 0.10  # share of the list without an opening bar above which the day is not traded
    max_missing_iex: float = 0.40
    cancel_wait_seconds: float = 10.0
    close_retry_seconds: float = 5.0

    def __post_init__(self) -> None:
        """Refuse an exit that would come after the last order of the session."""
        if self.exit_minutes_before_close < 1:
            raise ValueError(f"exit_minutes_before_close must be 1 or more, got {self.exit_minutes_before_close}: nothing is held overnight")
