"""`BacktestBroker` with `allow_short`: what a short does to cash, positions, buying power and refusals."""

from __future__ import annotations

from datetime import UTC, datetime, timedelta
from decimal import Decimal

import pytest
from tests.backtesting.fakes import FakeBacktestDataSource, make_close_indexed_frame

from trading_agent_framework.backtesting.broker import BacktestBroker
from trading_agent_framework.backtesting.clock import BacktestClock
from trading_agent_framework.brokers.fees import TradingFeeFactory
from trading_agent_framework.config.env import BrokerKind
from trading_agent_framework.entities.asset import Asset
from trading_agent_framework.entities.enums import OrderIntent, OrderSide, OrderStatus, OrderType, PositionSide
from trading_agent_framework.entities.order import Order
from trading_agent_framework.entities.position import Position
from trading_agent_framework.utils.errors import OrderValidationError

AAPL = Asset("AAPL")
MSFT = Asset("MSFT")
START = datetime(2026, 1, 5, 15, tzinfo=UTC)
MINUTE = timedelta(minutes=1)
BUY, SELL = OrderSide.BUY, OrderSide.SELL
OPEN, CLOSE = OrderIntent.OPEN, OrderIntent.CLOSE


def _broker(
    closes: list[float],
    *,
    msft: list[float] | None = None,
    allow_short: bool = True,
    slippage: str = "0",
    fees: TradingFeeFactory | None = None,
) -> BacktestBroker:
    """A broker standing at the first of these one-minute bars (each opens at its close); an order fills on the next bar."""
    source = FakeBacktestDataSource()
    source.set_bars(AAPL, make_close_indexed_frame(closes, start=START, freq="1min"))
    if msft is not None:
        source.set_bars(MSFT, make_close_indexed_frame(msft, start=START, freq="1min"))
    return BacktestBroker(
        "orb",
        data_source=source,
        clock=BacktestClock(start=START, sessions=[]),
        sessions=[],
        budget=Decimal(10000),
        timestep="minute",
        fees=fees,
        slippage=Decimal(slippage),
        allow_short=allow_short,
    )


def _next_bar(broker: BacktestBroker, bars: int = 1) -> None:
    """Advance the clock over `bars` bars in one step."""
    clock = broker.clock
    assert isinstance(clock, BacktestClock)
    previous = clock.now()
    clock._now = previous + bars * MINUTE  # test-only direct time jump; production code goes through clock.wait()
    broker.on_advance(previous, clock.now())


def _order(side: OrderSide, quantity: str | int, intent: OrderIntent | None, *, stop: int | None = None, asset: Asset = AAPL) -> Order:
    order_type = OrderType.MARKET if stop is None else OrderType.STOP
    stop_price = None if stop is None else Decimal(stop)
    return Order(strategy_name="orb", asset=asset, side=side, quantity=Decimal(quantity), order_type=order_type, stop_price=stop_price, intent=intent)


def _trade(broker: BacktestBroker, side: OrderSide, quantity: int, intent: OrderIntent) -> Order:
    """Send a market order and move to the next bar, where it fills."""
    order = broker.submit_order(_order(side, quantity, intent))
    _next_bar(broker)
    assert order.status is OrderStatus.FILL
    return order


def _position(broker: BacktestBroker) -> Position:
    (position,) = broker.pull_positions()
    return position


# --- cash and positions ----------------------------------------------------------------


def test_short_then_cover_lower_makes_money() -> None:
    broker = _broker([100, 100, 90])

    _trade(broker, SELL, 10, OPEN)
    _trade(broker, BUY, 10, CLOSE)

    assert broker.get_account().cash == 10100
    assert broker.pull_positions() == []


def test_short_then_cover_higher_loses_money() -> None:
    broker = _broker([100, 100, 110])

    _trade(broker, SELL, 10, OPEN)
    _trade(broker, BUY, 10, CLOSE)

    assert broker.get_account().cash == 9900
    assert broker.pull_positions() == []


def test_open_short_is_a_positive_quantity_with_side_short() -> None:
    broker = _broker([100, 100, 110])

    _trade(broker, SELL, 10, OPEN)
    _next_bar(broker)

    position = _position(broker)
    assert (position.quantity, position.side, position.avg_fill_price) == (10, PositionSide.SHORT, 100)
    assert broker.get_account().portfolio_value == 9900
    assert broker.ledger.equity[-1].portfolio_value == 9900


def test_adding_to_a_short_averages_the_entry_and_a_cover_keeps_it() -> None:
    broker = _broker([100, 100, 110, 120])

    _trade(broker, SELL, 10, OPEN)
    _trade(broker, SELL, 10, OPEN)
    assert (_position(broker).quantity, _position(broker).avg_fill_price) == (20, 105)

    _trade(broker, BUY, 5, CLOSE)
    position = _position(broker)
    assert (position.quantity, position.side, position.avg_fill_price) == (15, PositionSide.SHORT, 105)


def test_slippage_and_sell_fee_hit_the_opening_sale() -> None:
    broker = _broker([100, 100], slippage="0.0005", fees=TradingFeeFactory(BrokerKind.ALPACA))

    _trade(broker, SELL, 10, OPEN)

    fill = broker.ledger.fills[-1]
    assert fill.price == Decimal("99.95")
    # The SEC and FINRA fees are charged on sales only.
    assert fill.trade_cost > 0
    assert broker.get_account().cash == 10000 + Decimal("999.5") - fill.trade_cost


# --- buying power ----------------------------------------------------------------------


def test_short_proceeds_are_not_buying_power() -> None:
    broker = _broker([100, 100])

    _trade(broker, SELL, 10, OPEN)

    account = broker.get_account()
    assert (account.cash, account.buying_power) == (11000, 9000)


def test_pending_short_entry_reserves_its_stop_price() -> None:
    broker = _broker([100, 100])

    broker.submit_order(_order(SELL, 50, OPEN, stop=90))

    account = broker.get_account()
    assert (account.cash, account.buying_power) == (10000, 10000 - 4500)


@pytest.mark.parametrize(("entry", "protection", "stop"), [(BUY, SELL, 90), (SELL, BUY, 110)])
def test_pending_protective_stop_reserves_nothing(entry: OrderSide, protection: OrderSide, stop: int) -> None:
    broker = _broker([100, 100])
    _trade(broker, entry, 10, OPEN)
    assert broker.get_account().buying_power == 9000

    broker.submit_order(_order(protection, 10, CLOSE, stop=stop))

    assert broker.get_account().buying_power == 9000


def test_pending_protective_trailing_stop_reserves_nothing() -> None:
    broker = _broker([100, 100])
    _trade(broker, BUY, 10, OPEN)

    broker.submit_order(Order(strategy_name="orb", asset=AAPL, side=SELL, quantity=Decimal(10), order_type=OrderType.TRAIL, trail_price=Decimal(5), intent=CLOSE))

    assert broker.get_account().buying_power == 9000


@pytest.mark.parametrize(("entry", "close"), [(BUY, SELL), (SELL, BUY)])
def test_pending_market_close_gives_its_value_back(entry: OrderSide, close: OrderSide) -> None:
    broker = _broker([100, 100])
    _trade(broker, entry, 10, OPEN)

    broker.submit_order(_order(close, 10, CLOSE))

    assert broker.get_account().buying_power == 10000


# --- refusals --------------------------------------------------------------------------


def test_cover_is_never_refused_for_money() -> None:
    broker = _broker([100, 100, 210, 210])
    _trade(broker, SELL, 90, OPEN)
    _next_bar(broker)
    assert broker.get_account().buying_power < 0

    _trade(broker, BUY, 90, CLOSE)

    assert broker.get_account().cash == 100
    assert broker.pull_positions() == []


def test_short_above_the_free_money_is_refused_at_submission_and_at_fill() -> None:
    broker = _broker([100, 110, 110])

    with pytest.raises(OrderValidationError, match="insufficient buying power"):
        broker.submit_order(_order(SELL, 101, OPEN))

    order = broker.submit_order(_order(SELL, 99, OPEN))  # 9900 at submission, 10890 at the fill
    _next_bar(broker)

    assert order.status is OrderStatus.ERROR
    assert "insufficient" in (order.error_message or "")
    assert broker.get_account().cash == 10000
    assert broker.pull_positions() == []


def test_a_short_that_rose_since_submission_refuses_the_next_entry_at_its_fill() -> None:
    broker = _broker([100, 100, 120, 120], msft=[40, 40, 40, 50])
    _trade(broker, SELL, 50, OPEN)
    entry = broker.submit_order(_order(BUY, 80, OPEN, stop=45, asset=MSFT))  # 3600, for 5000 of free money
    _next_bar(broker)  # AAPL at 120: 15000 of cash less twice 6000 leaves 3000
    _next_bar(broker)

    assert entry.status is OrderStatus.ERROR
    assert broker.get_account().cash == 15000


def test_the_fill_check_values_the_shorts_before_the_fill_bar() -> None:
    # AAPL jumps to 120 in the very bar that fills MSFT: its close is not known yet, so it cannot refuse the entry.
    broker = _broker([100, 100, 120], msft=[40, 40, 50])
    _trade(broker, SELL, 50, OPEN)
    entry = broker.submit_order(_order(BUY, 80, OPEN, stop=45, asset=MSFT))
    _next_bar(broker)

    assert entry.status is OrderStatus.FILL


@pytest.mark.parametrize(
    ("aapl", "stop", "shorted", "msft", "bought", "expected"),
    [
        pytest.param([100, 200], None, 40, 60, 100, OrderStatus.ERROR, id="gap up: 2000 free, 6000 needed"),
        pytest.param([100, 50], None, 50, 50, 90, OrderStatus.FILL, id="gap down: 7500 free, 4500 needed"),
        pytest.param([100, 99], 98, 50, 50, 100, OrderStatus.FILL, id="stop entry at 98: 5100 free, 5000 needed"),
    ],
)
def test_a_short_filled_in_the_same_bar_is_valued_at_its_fill_price(aapl: list[float], stop: int | None, shorted: int, msft: float, bought: int, expected: OrderStatus) -> None:
    broker = _broker(aapl, msft=[msft, msft])
    short = broker.submit_order(_order(SELL, shorted, OPEN, stop=stop))
    entry = broker.submit_order(_order(BUY, bought, OPEN, asset=MSFT))

    _next_bar(broker)

    assert short.status is OrderStatus.FILL
    assert entry.status is expected
    assert broker.get_account().buying_power >= 0


def test_a_short_filled_in_a_later_bar_of_the_same_advance_is_valued_at_its_fill_price() -> None:
    # Orders are settled one after the other: the short's fill at 90 in the second bar is booked before MSFT's in the first.
    broker = _broker([100, 100, 90], msft=[50, 50, 50])
    broker.submit_order(_order(SELL, 50, OPEN, stop=90))
    entry = broker.submit_order(_order(BUY, 100, OPEN, asset=MSFT))

    _next_bar(broker, bars=2)

    assert entry.status is OrderStatus.FILL
    assert broker.get_account().buying_power == 500


@pytest.mark.parametrize(("entry", "close"), [(BUY, SELL), (SELL, BUY)])
def test_late_close_on_a_flat_position_is_refused_both_sides(entry: OrderSide, close: OrderSide) -> None:
    broker = _broker([100, 100, 100])
    with pytest.raises(OrderValidationError, match="nothing to close"):
        broker.submit_order(_order(close, 10, CLOSE))

    _trade(broker, entry, 10, OPEN)
    late = broker.submit_order(_order(close, 10, CLOSE))
    broker._positions.clear()  # closed between submission and fill
    cash = broker.get_account().cash
    _next_bar(broker)

    assert late.status is OrderStatus.ERROR
    assert broker.get_account().cash == cash
    assert broker.pull_positions() == []
    assert len(broker.ledger.fills) == 1


def test_a_close_counts_the_closing_orders_already_open() -> None:
    broker = _broker([100, 100])
    _trade(broker, SELL, 10, OPEN)
    broker.submit_order(_order(BUY, 6, CLOSE, stop=110))

    with pytest.raises(OrderValidationError, match="only 4 are left to close"):
        broker.submit_order(_order(BUY, 5, CLOSE))

    assert broker.submit_order(_order(BUY, 4, CLOSE)).status is OrderStatus.NEW


def test_without_allow_short_an_opening_sell_is_refused() -> None:
    broker = _broker([100, 100], allow_short=False)

    with pytest.raises(OrderValidationError, match="short selling is off"):
        broker.submit_order(_order(SELL, 10, OPEN))


def test_a_sell_without_intent_never_opens_a_short() -> None:
    broker = _broker([100, 100])

    with pytest.raises(OrderValidationError, match="nothing to close"):
        broker.submit_order(_order(SELL, 10, None))


# --- close helpers ---------------------------------------------------------------------


def test_close_position_and_close_all_cover_a_short() -> None:
    broker = _broker([100, 100, 100, 100])
    _trade(broker, SELL, 10, OPEN)

    half = broker.close_position(AAPL, Decimal("0.5"))
    assert half is not None
    assert (half.side, half.quantity, half.intent) == (BUY, 5, CLOSE)
    _next_bar(broker)

    (rest,) = broker.close_all_positions()
    assert (rest.side, rest.quantity, rest.intent) == (BUY, 5, CLOSE)
    _next_bar(broker)
    assert broker.pull_positions() == []
