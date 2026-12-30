"""ORB: the opening range breakout on stocks in play, long and short, code only."""

from trading_agent_framework.utils import get_version
from trading_agent_strategies.orb.agent_orb import OrbStrategy

__version__ = get_version("trading-agent-strategies")

__all__ = ["OrbStrategy"]
