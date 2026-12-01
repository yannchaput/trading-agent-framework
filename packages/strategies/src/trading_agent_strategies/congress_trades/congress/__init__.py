"""House Clerk disclosures: the Clerk client and the source that turns filings into holdings."""

from trading_agent_framework.utils.package_helper import get_version
from trading_agent_strategies.congress_trades.congress.clerk_client import ClerkClient
from trading_agent_strategies.congress_trades.congress.source import CongressSource

__all__ = ["ClerkClient", "CongressSource"]


def __dir__():
    return list(globals().keys()) + __all__


__version__ = get_version("trading-agent-strategies")
