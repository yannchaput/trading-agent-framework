from __future__ import annotations

from dataclasses import replace
from typing import Any

import pytest

from trading_agent_framework.utils.errors import ConfigurationError
from trading_agent_strategies.diamonds.parameters import DiamondsParams


@pytest.mark.parametrize(
    "wrong",
    [
        {"max_positions": 0},
        {"max_weight": 0.0},
        {"max_weight": 1.2},
        {"invested": 1.1},
        {"min_fall": 1.0},
        {"milestone_sessions": 0},
        {"rebalance_band": -0.01},
        {"cooldown_sessions": -1},
        {"results_wait_sessions": -1},
    ],
)
def test_a_value_out_of_range_is_refused(wrong: dict[str, Any]) -> None:
    with pytest.raises(ConfigurationError, match=next(iter(wrong))):
        replace(DiamondsParams(), **wrong)


def test_positions_too_few_to_invest_the_money_are_refused() -> None:
    with pytest.raises(ConfigurationError, match="max_positions"):
        DiamondsParams(max_positions=4, max_weight=0.2)
