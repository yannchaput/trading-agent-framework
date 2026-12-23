"""Settings of the diamonds strategy. Every number in a prompt comes from here."""

from __future__ import annotations

from dataclasses import dataclass

from trading_agent_framework.utils.errors import ConfigurationError


@dataclass(frozen=True, slots=True)
class DiamondsParams:
    """The rules code enforces.

    Attributes:
        max_positions: Most stocks held at once.
        max_weight: Largest share of the portfolio in one stock.
        rebalance_band: A holding is trimmed only once it is this far above `max_weight`.
        invested: Largest share of the portfolio in stocks; the rest stays in cash.
        min_fall: Least fall from the one-year high to be a candidate.
        milestone_sessions: A milestone is due within this many sessions.
        extension_sessions: Most sessions a milestone can be moved by, once.
        grace_sessions: Sessions after a milestone's date, or after the results when they come later, before code sells a holding without a verdict.
        results_wait_sessions: Most sessions after a milestone's date to wait for results that are not published yet.
        cooldown_sessions: Sessions before a sold stock can be bought again.
        filing_sessions: Past sessions whose new filings are shown.
        insider_days: Calendar days of insider trades shown.
        page_size: Rows per page of the stock search.
        max_list_age_days: Age from which the paper/live stock list is too old to buy from.
    """

    max_positions: int = 10
    max_weight: float = 0.20
    rebalance_band: float = 0.02
    invested: float = 0.98
    min_fall: float = 0.40
    milestone_sessions: int = 60
    extension_sessions: int = 20
    grace_sessions: int = 3
    results_wait_sessions: int = 20
    cooldown_sessions: int = 20
    filing_sessions: int = 5
    insider_days: int = 90
    page_size: int = 25
    max_list_age_days: int = 35

    @property
    def slot_weight(self) -> float:
        """Share of the portfolio a new stock gets."""
        return self.invested / self.max_positions

    def __post_init__(self) -> None:
        """Refuse values the rules cannot work with."""
        for name in ("max_positions", "milestone_sessions", "filing_sessions", "insider_days", "page_size", "max_list_age_days"):
            if getattr(self, name) < 1:
                raise ConfigurationError(f"{name} must be at least 1, got {getattr(self, name)}")
        for name in ("rebalance_band", "extension_sessions", "grace_sessions", "results_wait_sessions", "cooldown_sessions"):
            if getattr(self, name) < 0:
                raise ConfigurationError(f"{name} must not be negative, got {getattr(self, name)}")
        for name in ("max_weight", "invested"):
            if not 0 < getattr(self, name) <= 1:
                raise ConfigurationError(f"{name} must be above 0 and at most 1, got {getattr(self, name)}")
        if not 0 < self.min_fall < 1:
            raise ConfigurationError(f"min_fall must be between 0 and 1, got {self.min_fall}")
        if self.max_positions * self.max_weight < self.invested:
            raise ConfigurationError(f"max_positions {self.max_positions} at max_weight {self.max_weight:.0%} cannot invest {self.invested:.0%}")
