"""fallout_defensive_swing_leveraged: index sleeves switched between 1x, 2x and 3x ETFs by trend strength."""

from trading_agent_framework.utils.package_helper import get_version
from trading_agent_strategies.fallout_defensive_swing_leveraged.agent_fallout_defensive_swing_leveraged import FalloutDefensiveSwingLeveragedStrategy

__all__ = ["FalloutDefensiveSwingLeveragedStrategy"]


def __dir__():
    return list(globals().keys()) + __all__


__version__ = get_version("trading-agent-strategies")
