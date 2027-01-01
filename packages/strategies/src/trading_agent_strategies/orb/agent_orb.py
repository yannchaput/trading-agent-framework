"""OrbStrategy: the opening range breakout on stocks in play, long and short, in code only (no LLM).

At 09:35 it ranks the month's 1,000 stocks on the volume of their opening bar against its usual volume, and sends a stop
entry for the first 20. Everything else is `OpeningStrategy`'s.
"""

from __future__ import annotations

from collections.abc import Mapping
from datetime import date
from typing import Any, cast

from trading_agent_framework.brokers.base import Broker
from trading_agent_framework.config.env import TradingMode
from trading_agent_strategies.common.opening.bars import Candidate, Pick
from trading_agent_strategies.common.opening.strategy import OpeningStrategy
from trading_agent_strategies.orb.parameters import OrbParameters
from trading_agent_strategies.orb.signals import select


class OrbStrategy(OpeningStrategy):
    """The article's rules."""

    def __init__(self, broker: Broker, *, mode: TradingMode = TradingMode.PAPER, settings: OrbParameters | None = None, **kwargs: Any) -> None:
        """Create the strategy.

        Args:
            broker: Broker the strategy trades through; it must allow shorts.
            mode: Trading mode.
            settings: Strategy values; the article's when omitted.
            **kwargs: Passed on to `Strategy`.
        """
        super().__init__(broker, mode=mode, settings=settings or OrbParameters(), **kwargs)

    def choose(self, candidates: Mapping[str, Candidate], previous_day: date) -> list[Pick]:
        """The trades of these candidates, logged."""
        picks = select(candidates, self.get_portfolio_value(), cast(OrbParameters, self.settings))
        for pick in picks:
            self.log_info(f"pick {pick.symbol}: {pick.side} {pick.quantity} at {pick.entry}, stop {pick.stop}, relative volume {pick.relative_volume:.2f}, ATR {pick.atr:.2f}")
        return picks
