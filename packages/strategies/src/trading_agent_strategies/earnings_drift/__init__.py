"""earnings_drift: post-earnings announcement drift with an agent that trades (spec 2026-10-05)."""

from trading_agent_framework.utils import get_version
from trading_agent_strategies.earnings_drift.agent_earnings_drift import EarningsDriftStrategy

__version__ = get_version("trading-agent-strategies")

__all__ = ["EarningsDriftStrategy"]
