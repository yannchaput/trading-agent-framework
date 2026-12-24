from __future__ import annotations

from collections.abc import Callable, Sequence
from decimal import Decimal
from typing import Any

import pytest
from tests.fakes import FakeBroker, FakeClock, et

from trading_agent_framework.config.env import TradingMode
from trading_agent_framework.core.strategy import Strategy
from trading_agent_framework.entities.account import AccountBalances
from trading_agent_framework.entities.asset import Asset
from trading_agent_framework.entities.enums import OrderSide, OrderType, PositionSide
from trading_agent_framework.entities.order import Order
from trading_agent_framework.entities.position import Position
from trading_agent_framework.utils.errors import BrokerError, BrokerUncertainError
from trading_agent_strategies.diamonds.desk import OrderDesk
from trading_agent_strategies.diamonds.sheet import SheetLine


class _Broker(FakeBroker):
    """Closes a position with a real order, and can fail the next sends."""

    def __init__(self) -> None:
        super().__init__(FakeClock(et(2026, 9, 14, 11)), strategy_name="diamonds")
        self.account = AccountBalances(cash=Decimal(10_000), portfolio_value=Decimal(10_000), buying_power=Decimal(10_000))
        self.last_prices = {"BUY": Decimal(10), "SELL": Decimal(10), "TRIM": Decimal(10)}
        self.positions = [Position(strategy_name="diamonds", asset=Asset(symbol), quantity=Decimal(100), side=PositionSide.LONG) for symbol in ("SELL", "TRIM")]
        self.failures: list[BrokerError] = []
        self.waits: list[tuple[int, float | None]] = []

    def _submit_order(self, order: Order) -> Order:
        if self.failures:
            raise self.failures.pop(0)
        return super()._submit_order(order)

    def close_position(self, asset: Asset, fraction: Decimal = Decimal(1)) -> Order | None:
        return self.submit_order(Order(strategy_name="diamonds", asset=asset, side=OrderSide.SELL, quantity=Decimal(100)))


def _line(symbol: str, action: Any, shares: int) -> SheetLine:
    return SheetLine(symbol, action, Decimal(shares), Decimal(10), 0.1)


class _Strategy(Strategy):
    """Records the waits for fills instead of waiting."""

    waits: list[tuple[int, float | None]]

    def wait_for_orders_execution(self, orders: Sequence[Order], timeout: float | None = None) -> bool:
        self.waits.append((len(orders), timeout))
        return True


def _desk(*lines: SheetLine, mode: TradingMode = TradingMode.PAPER) -> tuple[OrderDesk, dict[str, Callable[..., dict[str, Any]]], _Broker]:
    broker = _Broker()
    strategy = _Strategy(broker, mode=mode)
    strategy.waits = broker.waits
    desk = OrderDesk(strategy)
    desk.set_sheet(lines)
    return desk, {tool.__name__: tool for tool in desk.tools()}, broker


def _sent(broker: _Broker) -> list[tuple[str, str, Decimal | None]]:
    return [(order.asset.symbol, order.side.value, order.quantity) for order in broker.submitted]


def test_an_order_on_the_sheet_is_a_market_order() -> None:
    _, tools, broker = _desk(_line("BUY", "buy", 50))

    answer = tools["submit_order"]("buy", 50, "buy")

    assert (answer["symbol"], answer["side"], answer["quantity"]) == ("BUY", "buy", 50)
    assert [order.order_type for order in broker.submitted] == [OrderType.MARKET]


@pytest.mark.parametrize(
    ("order", "message"),
    [
        (("OTHER", 1, "buy"), "not on the order sheet"),
        (("BUY", 1, "sell"), "buy"),
        (("TRIM", 41, "sell"), "at most 40"),
        (("BUY", 0, "buy"), "above 0"),
        (("KEEP", 1, "sell"), "leave alone"),
    ],
)
def test_an_order_off_the_sheet_is_refused(order: tuple[str, float, str], message: str) -> None:
    _, tools, broker = _desk(_line("BUY", "buy", 50), _line("TRIM", "trim", 40), _line("KEEP", "leave alone", 0))

    assert message in tools["submit_order"](*order)["error"]
    assert broker.submitted == []


def test_the_limit_counts_every_order_of_the_run() -> None:
    _, tools, broker = _desk(_line("TRIM", "trim", 40))

    tools["submit_order"]("TRIM", 30, "sell")

    assert "at most 10" in tools["submit_order"]("TRIM", 30, "sell")["error"]
    assert _sent(broker) == [("TRIM", "sell", 30)]


@pytest.mark.parametrize("asked", [1, 50, 51])
def test_a_purchase_has_the_size_of_the_sheet_and_is_sent_once(asked: int) -> None:
    _, tools, broker = _desk(_line("BUY", "buy", 50))

    assert tools["submit_order"]("BUY", asked, "buy")["quantity"] == 50
    assert "already sent" in tools["submit_order"]("BUY", asked, "buy")["error"]
    assert _sent(broker) == [("BUY", "buy", 50)]


@pytest.mark.parametrize(
    ("cash", "sent"),
    [
        pytest.param(1_300, [("BUY", "buy", 98)], id="enough"),
        pytest.param(1_000, [("BUY", "buy", 80)], id="the framework's 2% reserve is not touched"),
        pytest.param(690, [("BUY", "buy", 49)], id="half a position"),
        pytest.param(680, [], id="less would take a place for good"),
        pytest.param(100, [], id="none"),
    ],
)
def test_a_purchase_is_cut_to_the_cash_or_not_made(cash: int, sent: list[tuple[str, str, int]]) -> None:
    desk, tools, broker = _desk(_line("BUY", "buy", 98))
    broker.account = AccountBalances(cash=Decimal(cash), portfolio_value=Decimal(10_000), buying_power=Decimal(cash))

    answer = tools["submit_order"]("BUY", 98, "buy")

    assert _sent(broker) == sent
    assert set(desk.sent) == {symbol for symbol, _, _ in sent}
    if not sent:
        assert "cash" in answer["error"]


def test_a_purchase_is_refused_when_the_account_cannot_be_read(monkeypatch: pytest.MonkeyPatch) -> None:
    _, tools, broker = _desk(_line("BUY", "buy", 98))

    def down() -> AccountBalances:
        raise BrokerError("the broker is down")

    monkeypatch.setattr(broker, "get_account", down)

    assert tools["submit_order"]("BUY", 98, "buy") == {"error": "the broker is down"}
    assert broker.submitted == []


def test_a_second_purchase_gets_what_the_first_one_left() -> None:
    _, tools, broker = _desk(_line("BUY", "buy", 98), _line("SELL", "buy", 98))
    broker.account = AccountBalances(cash=Decimal(1_900), portfolio_value=Decimal(10_000), buying_power=Decimal(1_900))

    tools["submit_order"]("BUY", 98, "buy")
    tools["submit_order"]("SELL", 98, "buy")

    assert _sent(broker) == [("BUY", "buy", 98), ("SELL", "buy", 72)]


def test_purchases_come_after_the_sales_that_must_happen_and_wait_for_them() -> None:
    _, tools, broker = _desk(_line("SELL", "sell", 100), _line("BUY", "buy", 50))

    assert "SELL" in tools["submit_order"]("BUY", 50, "buy")["error"]
    tools["close_position"]("SELL")
    assert "error" not in tools["submit_order"]("BUY", 50, "buy")
    assert broker.waits == [(1, 30)]


def test_purchases_also_wait_for_the_sales_of_the_sheet_before() -> None:
    desk, tools, broker = _desk(_line("SELL", "sell", 100))
    desk.place_required()
    desk.set_sheet([_line("BUY", "buy", 50)])

    tools["submit_order"]("BUY", 50, "buy")

    assert broker.waits == [(1, 30)]


def test_a_backtest_never_waits_since_orders_fill_at_the_next_open() -> None:
    _, tools, broker = _desk(_line("SELL", "sell", 100), _line("BUY", "buy", 50), mode=TradingMode.BACKTESTING)

    tools["close_position"]("SELL")
    tools["submit_order"]("BUY", 50, "buy")

    assert broker.waits == []


def test_only_a_stock_to_sell_can_be_closed() -> None:
    _, tools, broker = _desk(_line("TRIM", "trim", 40))

    assert "trim" in tools["close_position"]("TRIM")["error"]
    assert broker.submitted == []


def test_code_places_the_required_sales_the_trader_left_out_and_no_purchase() -> None:
    desk, tools, broker = _desk(_line("SELL", "sell", 100), _line("TRIM", "trim", 40), _line("BUY", "buy", 50))
    tools["submit_order"]("TRIM", 10, "sell")

    desk.place_required()
    desk.place_required()

    assert _sent(broker) == [("TRIM", "sell", 10), ("SELL", "sell", 100), ("TRIM", "sell", 30)]
    assert set(desk.sent) == {"SELL", "TRIM"}


def test_a_refused_sale_is_tried_again_but_an_unknown_outcome_never_is() -> None:
    desk, tools, broker = _desk(_line("SELL", "sell", 100), _line("TRIM", "trim", 40))
    broker.failures = [BrokerError("halted"), BrokerUncertainError("timeout")]

    assert "halted" in tools["submit_order"]("SELL", 100, "sell")["error"]
    assert "do not send it again" in tools["submit_order"]("TRIM", 40, "sell")["error"]
    desk.place_required()

    assert _sent(broker) == [("SELL", "sell", 100)]
    assert set(desk.sent) == {"SELL", "TRIM"}


def test_order_tools_are_marked_as_trading() -> None:
    _, tools, _ = _desk()

    assert [vars(tools[name]).get("mutates_trading") for name in ("submit_order", "close_position", "get_orders")] == [True, True, None]


def test_a_sale_leaves_out_the_shares_of_a_trim_still_open() -> None:
    desk, _, broker = _desk(_line("SELL", "sell", 87))  # 100 are held, 13 of them already on sale

    desk.place_required()

    assert _sent(broker) == [("SELL", "sell", 87)]
