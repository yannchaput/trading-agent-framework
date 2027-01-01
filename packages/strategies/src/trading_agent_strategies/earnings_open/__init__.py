"""earnings_open: trades the opening move of stocks that just reported earnings."""

from trading_agent_framework.utils import get_version
from trading_agent_strategies.earnings_open.agent_earnings_open import EarningsOpenStrategy

__version__ = get_version("trading-agent-strategies")

__all__ = ["EarningsOpenStrategy"]
