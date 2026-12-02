"""sector_pods: five sector-pod agents, a risk manager and a portfolio manager over a sector-ETF universe."""

from trading_agent_framework.utils.package_helper import get_version
from trading_agent_strategies.sector_pods.agent_sector_pods import SectorPodsStrategy

__all__ = ["SectorPodsStrategy"]


def __dir__():
    return list(globals().keys()) + __all__


__version__ = get_version("trading-agent-strategies")
