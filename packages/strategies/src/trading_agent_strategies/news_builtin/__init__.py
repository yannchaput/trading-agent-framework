"""news_builtin: a strategy where an LLM agent reads market news and rebalances."""

from trading_agent_framework.utils import get_version

from .agent_news_binary import NewsBinaryStrategy

__version__ = get_version("trading-agent-strategies")

__all__ = [
    "NewsBinaryStrategy",
]
