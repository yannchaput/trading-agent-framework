from __future__ import annotations

import logging
from decimal import Decimal
from pathlib import Path

import pytest
from tests.fakes import FakeBroker, FakeClock, et

from trading_agent_framework.core import Strategy
from trading_agent_framework.strategies.bull_bear import BullBearStrategy
from trading_agent_framework.strategies.common.order_logging import OrderLoggingStrategy, _size
from trading_agent_framework.strategies.ray_dalio import RayDalioStrategy
from trading_agent_framework.strategies.sector_pods import SectorPodsStrategy


def _strategy(tmp_path: Path) -> OrderLoggingStrategy:
    return OrderLoggingStrategy(FakeBroker(FakeClock(et(2026, 1, 5, 10, 0))), project_root=tmp_path)


def _order_lines(caplog: pytest.LogCaptureFixture) -> list[str]:
    return [record.getMessage() for record in caplog.records if "order" in record.getMessage()]


def test_a_new_order_is_logged(tmp_path: Path, caplog: pytest.LogCaptureFixture) -> None:
    strategy = _strategy(tmp_path)
    order = strategy.create_order("XLK", Decimal("7.842749"), "sell")

    with caplog.at_level(logging.INFO):
        strategy.on_new_order(order)

    (line,) = _order_lines(caplog)
    assert "new order: sell 7.842749 XLK" in line and order.identifier in line


def test_a_partial_fill_is_logged_with_its_size_price_and_the_orders_size(tmp_path: Path, caplog: pytest.LogCaptureFixture) -> None:
    strategy = _strategy(tmp_path)
    order = strategy.create_order("XLV", 10, "buy")

    with caplog.at_level(logging.INFO):
        strategy.on_partially_filled_order(None, order, Decimal("77.5"), Decimal(4), 1)

    (line,) = _order_lines(caplog)
    assert "order partially filled: buy 4 of 10 XLV @ $77.50" in line and order.identifier in line


def test_a_full_fill_is_logged_with_its_size_price_and_the_orders_size(tmp_path: Path, caplog: pytest.LogCaptureFixture) -> None:
    strategy = _strategy(tmp_path)
    order = strategy.create_order("XLK", Decimal("7.842749"), "sell")

    with caplog.at_level(logging.INFO):
        strategy.on_filled_order(None, order, Decimal("96.84"), Decimal("7.842749"), 1)

    (line,) = _order_lines(caplog)
    assert "order filled: sell 7.842749 of 7.842749 XLK @ $96.84" in line and order.identifier in line


def test_a_notional_order_has_no_share_count_to_log() -> None:
    assert _size(None) == "?"
    assert _size(Decimal("10.500")) == "10.5"


@pytest.mark.parametrize("strategy_class", [BullBearStrategy, SectorPodsStrategy, RayDalioStrategy])
def test_the_strategy_keeps_the_shared_order_hooks(strategy_class: type[Strategy]) -> None:
    for hook in ("on_new_order", "on_partially_filled_order", "on_filled_order"):
        assert getattr(strategy_class, hook) is getattr(OrderLoggingStrategy, hook), hook
