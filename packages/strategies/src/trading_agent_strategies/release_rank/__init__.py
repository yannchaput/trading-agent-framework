"""The release_rank strategy: five agents rate the latest earnings release of the strongest momentum stocks."""

from trading_agent_framework.utils.package_helper import get_version
from trading_agent_strategies.release_rank.agent_release_rank import ReleaseRankStrategy

__all__ = ["ReleaseRankStrategy"]


def __dir__():
    return list(globals().keys()) + __all__


__version__ = get_version("trading-agent-strategies")
