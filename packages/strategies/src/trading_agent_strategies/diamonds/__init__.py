"""diamonds: Lumibot's "Diamonds in the Rough", an LLM team buying fallen US stocks that are turning around."""

from trading_agent_framework.utils import get_version
from trading_agent_strategies.diamonds.agent_diamonds import DiamondsStrategy

__version__ = get_version("trading-agent-strategies")

__all__ = ["DiamondsStrategy"]
