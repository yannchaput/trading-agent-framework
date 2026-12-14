"""fallout_defensive_swing_leveraged: index sleeves levered between 0.5x and 2x by volatility."""

from trading_agent_framework.utils.package_helper import get_version
from trading_agent_strategies.fallout_defensive_swing_leveraged.agent_fallout_defensive_swing_leveraged import FalloutDefensiveSwingLeveragedStrategy

__all__ = ["FalloutDefensiveSwingLeveragedStrategy"]


def __dir__():
    return list(globals().keys()) + __all__


__version__ = get_version("trading-agent-strategies")
