from __future__ import annotations

import threading
from datetime import UTC, datetime, timedelta
from decimal import Decimal

import pytest
from tests.backtesting.fakes import FakeBacktestDataSource, make_close_indexed_frame

from trading_agent_framework.backtesting.broker import BacktestBroker, _PendingOrder
from trading_agent_framework.backtesting.clock import BacktestClock
from trading_agent_framework.brokers.fees import TradingFeeFactory
from trading_agent_framework.config.env import BrokerKind
from trading_agent_framework.entities.asset import Asset
from trading_agent_framework.entities.enums import OrderSide, OrderStatus, OrderType, PositionSide
from trading_agent_framework.entities.order import Order
from trading_agent_framework.utils.errors import OrderValidationError

AAPL = Asset("AAPL")
DAY1 = datetime(2026, 1, 5, 16, tzinfo=UTC)
DAY2 = DAY1 + timedelta(days=1)
DAY3 = DAY2 + timedelta(days=1)

IBKR_FEES = TradingFeeFactory(BrokerKind.IBKR)
ALPACA_FEES = TradingFeeFactory(BrokerKind.ALPACA)


def _broker_with_two_bars(budget: Decimal = Decimal(10000)) -> BacktestBroker:
    source = FakeBacktestDataSource()
    df = make_close_indexed_frame([150.0, 151.0], start=DAY1, freq="1D")
    source.set_bars(AAPL, df)
    clock = BacktestClock(start=DAY1, sessions=[])
    broker = BacktestBroker("momentum", data_source=source, clock=clock, sessions=[], budget=budget)
    clock.on_advance = broker.on_advance
    return broker, clock, source


def test_market_order_fills_on_the_next_bar_not_the_submission_bar() -> None:
    broker, clock, _ = _broker_with_two_bars()
    order = broker.submit_order(Order(strategy_name="momentum", asset=AAPL, side=OrderSide.BUY, quantity=Decimal(10)))

    # Advancing time without a new bar closing yet: still pending (no bar past DAY1 exists yet
    # at exactly DAY1's cutoff -- the fake's only bar closed *at* DAY1, same as last_evaluated).
    broker.on_advance(clock.now(), clock.now())
    assert order.status is OrderStatus.NEW

    # Simulate the clock reaching DAY2, where the second bar has closed.
    clock._now = DAY2  # test-only direct time jump; production code goes through clock.wait()
    broker.on_advance(DAY1, DAY2)

    assert order.status is OrderStatus.FILL
    assert order.avg_fill_price == Decimal("151.0")  # bar 2's open == its close in this fixture
    assert order.identifier not in broker._pending


def test_order_submitted_mid_bar_formation_skips_that_bar_and_fills_on_the_one_after() -> None:
    # Submission happens strictly BEFORE any bar has closed (clock starts before DAY1, the
    # first bar's close) -- the mid-bar-formation case the boundary-aligned fixture above
    # can't exercise. The bar that closes at DAY1 is the one "in progress" at submission and
    # must be skipped; the fill must happen on the bar that closes at DAY2, not DAY1.
    source = FakeBacktestDataSource()
    df = make_close_indexed_frame([150.0, 151.0], start=DAY1, freq="1D")
    source.set_bars(AAPL, df)
    before_day1 = DAY1 - timedelta(hours=1)
    clock = BacktestClock(start=before_day1, sessions=[])
    broker = BacktestBroker("momentum", data_source=source, clock=clock, sessions=[], budget=Decimal(10000))
    clock.on_advance = broker.on_advance

    order = broker.submit_order(Order(strategy_name="momentum", asset=AAPL, side=OrderSide.BUY, quantity=Decimal(10)))
    assert broker._pending[order.identifier].needs_skip is True

    # DAY1's bar closes: this is the submitting (in-progress) bar -- must be skipped, not filled.
    clock._now = DAY1
    broker.on_advance(before_day1, DAY1)
    assert order.status is OrderStatus.NEW
    assert order.identifier in broker._pending
    assert broker._pending[order.identifier].needs_skip is False

    # DAY2's bar closes: the first bar genuinely eligible to fill this order.
    clock._now = DAY2
    broker.on_advance(DAY1, DAY2)
    assert order.status is OrderStatus.FILL
    assert order.avg_fill_price == Decimal("151.0")
    assert order.identifier not in broker._pending


def test_fill_updates_cash_and_creates_a_long_position() -> None:
    broker, clock, _ = _broker_with_two_bars(budget=Decimal(10000))
    broker.submit_order(Order(strategy_name="momentum", asset=AAPL, side=OrderSide.BUY, quantity=Decimal(10)))
    clock._now = DAY2
    broker.on_advance(DAY1, DAY2)

    assert broker._cash == Decimal(10000) - Decimal(10) * Decimal("151.0")
    position = broker.pull_positions()[0]
    assert position.asset == AAPL
    assert position.quantity == Decimal(10)
    assert position.side is PositionSide.LONG


def test_fill_records_a_fill_in_the_ledger() -> None:
    broker, clock, _ = _broker_with_two_bars()
    order = broker.submit_order(Order(strategy_name="momentum", asset=AAPL, side=OrderSide.BUY, quantity=Decimal(10)))
    clock._now = DAY2
    broker.on_advance(DAY1, DAY2)

    assert len(broker.ledger.fills) == 1
    record = broker.ledger.fills[0]
    assert record.identifier == order.identifier
    assert record.symbol == "AAPL"
    assert record.filled_quantity == Decimal(10)
    assert record.price == Decimal("151.0")


def test_fees_and_slippage_reduce_cash_beyond_the_raw_notional() -> None:
    source = FakeBacktestDataSource()
    df = make_close_indexed_frame([100.0, 100.0], start=DAY1, freq="1D")
    source.set_bars(AAPL, df)
    clock = BacktestClock(start=DAY1, sessions=[])
    broker = BacktestBroker(
        "momentum",
        data_source=source,
        clock=clock,
        sessions=[],
        budget=Decimal(10000),
        fees=IBKR_FEES,
        slippage=Decimal("0.01"),
    )
    clock.on_advance = broker.on_advance
    broker.submit_order(Order(strategy_name="momentum", asset=AAPL, side=OrderSide.BUY, quantity=Decimal(10)))
    clock._now = DAY2
    broker.on_advance(DAY1, DAY2)

    # execution_price = 100 * 1.01 = 101; IBKR buy of 10 shares = max(1, 0.05) + CAT 0.00003 -> 1.01
    expected_cash = Decimal(10000) - (Decimal(10) * Decimal("101.00") + Decimal("1.01"))
    assert broker._cash == expected_cash
    assert broker.ledger.fills[0].trade_cost == Decimal("1.01")


def test_unfilled_limit_order_stays_pending_and_is_retried_next_bar() -> None:
    source = FakeBacktestDataSource()
    df = make_close_indexed_frame([150.0, 151.0, 200.0], start=DAY1, freq="1D")
    source.set_bars(AAPL, df)
    clock = BacktestClock(start=DAY1, sessions=[])
    broker = BacktestBroker("momentum", data_source=source, clock=clock, sessions=[], budget=Decimal(10000))
    clock.on_advance = broker.on_advance
    order = broker.submit_order(
        Order(
            strategy_name="momentum",
            asset=AAPL,
            side=OrderSide.BUY,
            order_type=OrderType.LIMIT,
            quantity=Decimal(10),
            limit_price=Decimal(90),  # never touched by this fixture's bars
        )
    )

    clock._now = DAY2
    broker.on_advance(DAY1, DAY2)
    assert order.status is OrderStatus.NEW
    assert order.identifier in broker._pending

    clock._now = DAY3
    broker.on_advance(DAY2, DAY3)
    assert order.status is OrderStatus.NEW  # still never touched -- stays pending, doesn't error


def test_on_advance_samples_equity_after_processing_fills() -> None:
    broker, clock, _ = _broker_with_two_bars(budget=Decimal(10000))
    broker.submit_order(Order(strategy_name="momentum", asset=AAPL, side=OrderSide.BUY, quantity=Decimal(10)))
    clock._now = DAY2
    broker.on_advance(DAY1, DAY2)

    assert len(broker.ledger.equity) == 1
    sample = broker.ledger.equity[0]
    assert sample.time == DAY2
    assert sample.positions_value == Decimal(10) * Decimal("151.0")
    assert sample.cash == broker._cash
    assert sample.portfolio_value == broker._cash + sample.positions_value


def test_selling_closes_the_position_when_quantity_returns_to_zero() -> None:
    source = FakeBacktestDataSource()
    df = make_close_indexed_frame([150.0, 151.0, 152.0], start=DAY1, freq="1D")
    source.set_bars(AAPL, df)
    clock = BacktestClock(start=DAY1, sessions=[])
    broker = BacktestBroker("momentum", data_source=source, clock=clock, sessions=[], budget=Decimal(10000))
    clock.on_advance = broker.on_advance

    broker.submit_order(Order(strategy_name="momentum", asset=AAPL, side=OrderSide.BUY, quantity=Decimal(10)))
    clock._now = DAY2
    broker.on_advance(DAY1, DAY2)
    assert len(broker.pull_positions()) == 1

    broker.submit_order(Order(strategy_name="momentum", asset=AAPL, side=OrderSide.SELL, quantity=Decimal(10)))
    clock._now = DAY3
    broker.on_advance(DAY2, DAY3)

    assert broker.pull_positions() == []


def test_adding_to_an_existing_long_position_increases_quantity() -> None:
    source = FakeBacktestDataSource()
    df = make_close_indexed_frame([150.0, 151.0, 152.0], start=DAY1, freq="1D")
    source.set_bars(AAPL, df)
    clock = BacktestClock(start=DAY1, sessions=[])
    broker = BacktestBroker("momentum", data_source=source, clock=clock, sessions=[], budget=Decimal(100000))
    clock.on_advance = broker.on_advance

    broker.submit_order(Order(strategy_name="momentum", asset=AAPL, side=OrderSide.BUY, quantity=Decimal(10)))
    clock._now = DAY2
    broker.on_advance(DAY1, DAY2)

    broker.submit_order(Order(strategy_name="momentum", asset=AAPL, side=OrderSide.BUY, quantity=Decimal(5)))
    clock._now = DAY3
    broker.on_advance(DAY2, DAY3)

    position = broker.pull_positions()[0]
    assert position.quantity == Decimal(15)
    assert position.side is PositionSide.LONG


def test_reducing_a_long_position_keeps_it_long_with_smaller_quantity() -> None:
    source = FakeBacktestDataSource()
    df = make_close_indexed_frame([150.0, 151.0, 152.0], start=DAY1, freq="1D")
    source.set_bars(AAPL, df)
    clock = BacktestClock(start=DAY1, sessions=[])
    broker = BacktestBroker("momentum", data_source=source, clock=clock, sessions=[], budget=Decimal(100000))
    clock.on_advance = broker.on_advance

    broker.submit_order(Order(strategy_name="momentum", asset=AAPL, side=OrderSide.BUY, quantity=Decimal(10)))
    clock._now = DAY2
    broker.on_advance(DAY1, DAY2)

    broker.submit_order(Order(strategy_name="momentum", asset=AAPL, side=OrderSide.SELL, quantity=Decimal(4)))
    clock._now = DAY3
    broker.on_advance(DAY2, DAY3)

    position = broker.pull_positions()[0]
    assert position.quantity == Decimal(6)
    assert position.side is PositionSide.LONG


# --- long-only cash account: unaffordable buys and unheld sells are rejected at fill time ------


def _account(closes: list[float], *, budget: Decimal, fees: TradingFeeFactory | None = None) -> tuple[BacktestBroker, BacktestClock]:
    source = FakeBacktestDataSource()
    source.set_bars(AAPL, make_close_indexed_frame(closes, start=DAY1, freq="1D"))
    clock = BacktestClock(start=DAY1, sessions=[])
    broker = BacktestBroker("momentum", data_source=source, clock=clock, sessions=[], budget=budget, fees=fees)
    clock.on_advance = broker.on_advance
    return broker, clock


def _order(side: OrderSide, quantity: int) -> Order:
    return Order(strategy_name="momentum", asset=AAPL, side=side, quantity=Decimal(quantity))


def _advance(broker: BacktestBroker, clock: BacktestClock, previous: datetime, now: datetime) -> None:
    clock._now = now  # test-only direct time jump; production code goes through clock.wait()
    broker.on_advance(previous, now)


def test_a_buy_the_cash_cannot_cover_is_rejected_and_changes_nothing() -> None:
    # The price GAPS between submission and fill: 10 shares estimate at 150 (1500, inside the
    # 1600 budget, so `_projected_rejection_reason` lets it through) but fill at 200 (2000).
    # This is what the fill-time check is for now that submission catches the rest -- it is the
    # authority, and the submission-time projection only rejects what is already certain.
    broker, clock = _account([150.0, 200.0], budget=Decimal(1600))
    order = broker.submit_order(_order(OrderSide.BUY, 10))

    _advance(broker, clock, DAY1, DAY2)

    assert order.status is OrderStatus.ERROR
    assert "insufficient cash" in (order.error_message or "")
    assert broker._cash == Decimal(1600)
    assert broker.pull_positions() == []
    assert broker.ledger.fills == []
    assert order.identifier not in broker._pending


def test_a_buy_costing_exactly_the_available_cash_fills_and_one_cent_more_is_rejected() -> None:
    exact, exact_clock = _account([150.0, 151.0], budget=Decimal("1510"))
    exact_order = exact.submit_order(_order(OrderSide.BUY, 10))
    _advance(exact, exact_clock, DAY1, DAY2)

    short, short_clock = _account([150.0, 151.0], budget=Decimal("1509.99"))
    short_order = short.submit_order(_order(OrderSide.BUY, 10))
    _advance(short, short_clock, DAY1, DAY2)

    assert exact_order.status is OrderStatus.FILL
    assert exact._cash == Decimal(0)
    assert short_order.status is OrderStatus.ERROR
    assert short._cash == Decimal("1509.99")


def test_fees_count_toward_the_cash_a_buy_needs() -> None:
    # 10 shares at 100 = 1000 notional + IBKR's 1.01 buy fee = 1001.01 needed. At flat prices the
    # submission-time estimate equals the fill price, so a budget that covers only the notional
    # is turned away at submission.
    covered, covered_clock = _account([100.0, 100.0], budget=Decimal("1001.01"), fees=IBKR_FEES)
    covered_order = covered.submit_order(_order(OrderSide.BUY, 10))
    _advance(covered, covered_clock, DAY1, DAY2)

    notional_only, _ = _account([100.0, 100.0], budget=Decimal(1001), fees=IBKR_FEES)

    assert covered_order.status is OrderStatus.FILL
    assert covered._cash == Decimal(0)
    with pytest.raises(OrderValidationError, match=r"needs about 1001\.01 \(fees included\)"):
        notional_only.submit_order(_order(OrderSide.BUY, 10))
    assert notional_only._cash == Decimal(1001)


def test_a_sell_credits_the_notional_minus_its_own_larger_fee() -> None:
    # Alpaca: a buy pays only CAT (0.00003 -> 0.01); a sell adds SEC + TAF
    # (0.0206 + 0.00195 + 0.00003 = 0.02258 -> 0.03).
    broker, clock = _account([100.0, 100.0, 100.0], budget=Decimal(10000), fees=ALPACA_FEES)
    broker.submit_order(_order(OrderSide.BUY, 10))
    _advance(broker, clock, DAY1, DAY2)
    broker.submit_order(_order(OrderSide.SELL, 10))
    _advance(broker, clock, DAY2, DAY3)

    assert [fill.trade_cost for fill in broker.ledger.fills] == [Decimal("0.01"), Decimal("0.03")]
    assert broker._cash == Decimal(10000) - Decimal("0.01") - Decimal("0.03")


@pytest.mark.parametrize("leftover,accepted", [(Decimal("2.04"), True), (Decimal("2.03"), False)])
def test_a_buy_funded_by_a_sell_is_charged_both_fees(leftover: Decimal, accepted: bool) -> None:
    # Hold 10 shares (bought for 1000 + 1.01 IBKR fee) with `leftover` cash, then sell them and
    # buy 10 again in the same iteration. The pending sell credits 1000 - its 1.03 fee
    # (1 + SEC 0.0206 + TAF 0.00195 + CAT 0.00003 -> 1.03), and the buy needs 1001.01, so it fits
    # only when leftover >= 2.04. Without netting the sell fee, 2.03 would wrongly fit too.
    broker, clock = _account([100.0, 100.0, 100.0], budget=Decimal("1001.01") + leftover, fees=IBKR_FEES)
    broker.submit_order(_order(OrderSide.BUY, 10))
    _advance(broker, clock, DAY1, DAY2)
    assert broker._cash == leftover

    broker.submit_order(_order(OrderSide.SELL, 10))
    if accepted:
        broker.submit_order(_order(OrderSide.BUY, 10))
        _advance(broker, clock, DAY2, DAY3)
        assert broker._cash == Decimal(0)  # 2.04 + (1000 - 1.03) - (1000 + 1.01)
    else:
        with pytest.raises(OrderValidationError, match=r"needs about 1001\.01 \(fees included\)"):
            broker.submit_order(_order(OrderSide.BUY, 10))


def test_a_buy_funded_by_a_sell_filling_on_the_same_bar_fills() -> None:
    # The cross_momentum pattern: sells and buys are submitted together and the buys are sized
    # against estimated sell proceeds. Orders fill in submission order, so the sell frees the cash.
    broker, clock = _account([100.0, 100.0, 100.0], budget=Decimal(1000))
    broker.submit_order(_order(OrderSide.BUY, 10))
    _advance(broker, clock, DAY1, DAY2)
    assert broker._cash == Decimal(0)

    sell = broker.submit_order(_order(OrderSide.SELL, 10))
    buy = broker.submit_order(_order(OrderSide.BUY, 10))
    _advance(broker, clock, DAY2, DAY3)

    assert sell.status is OrderStatus.FILL
    assert buy.status is OrderStatus.FILL
    assert broker._cash == Decimal(0)


def test_the_fill_time_guard_still_refuses_an_oversized_sell_that_bypassed_submission() -> None:
    # Oversized sells are turned away at submission now (see `test_broker_projection.py`), which
    # leaves this guard unreachable through the public API -- so reach it directly. It stays as
    # defense in depth: the projection works off ESTIMATED prices and deliberately lets through
    # what it cannot price, and this is what catches those at the moment cash actually moves.
    broker, clock = _account([150.0, 151.0, 152.0], budget=Decimal(100000))
    broker.submit_order(_order(OrderSide.BUY, 10))
    _advance(broker, clock, DAY1, DAY2)
    cash_after_buy = broker._cash

    oversized = _order(OrderSide.SELL, 15)
    broker.tracker.track_unprocessed(oversized)
    broker._pending[oversized.identifier] = _PendingOrder(order=oversized, asset=AAPL, last_evaluated=DAY2)
    _advance(broker, clock, DAY2, DAY3)

    assert oversized.status is OrderStatus.ERROR
    assert "insufficient position" in (oversized.error_message or "")
    [position] = broker.pull_positions()
    assert position.quantity == Decimal(10)
    assert position.side is PositionSide.LONG
    assert broker._cash == cash_after_buy


# --- one clock advance spanning many bars (minute bars, sleeptime of hours) ---------

MINUTE0 = datetime(2026, 1, 5, 14, 30, tzinfo=UTC)
SHV = Asset("SHV")


def _minute_broker(frames: dict[Asset, list[float]], *, start: datetime = MINUTE0, budget: Decimal = Decimal(10000)) -> tuple[BacktestBroker, BacktestClock]:
    source = FakeBacktestDataSource()
    for asset, closes in frames.items():
        source.set_bars(asset, make_close_indexed_frame(closes, start=MINUTE0, freq="1min"))
    clock = BacktestClock(start=start, sessions=[])
    broker = BacktestBroker("momentum", data_source=source, clock=clock, sessions=[], budget=budget, timestep="minute")
    clock.on_advance = broker.on_advance
    return broker, clock


def test_a_market_order_fills_at_the_bar_after_submission_even_when_the_clock_jumps_many_bars() -> None:
    # A 3-hour sleeptime advances the clock once over ~180 minute bars; next-bar-open (spec §2) means the
    # bar right after submission, not the last bar before the next tick (which filled at hours-old prices).
    broker, clock = _minute_broker({AAPL: [100.0, 101.0, 102.0, 103.0, 104.0]})
    order = broker.submit_order(Order(strategy_name="momentum", asset=AAPL, side=OrderSide.BUY, quantity=Decimal(1)))

    clock.wait((4 * 60), _never())

    assert order.status is OrderStatus.FILL
    assert order.avg_fill_price == Decimal("101.0")
    assert broker.ledger.fills[-1].time == MINUTE0 + timedelta(minutes=1)


def test_an_order_submitted_mid_bar_skips_only_the_forming_bar_within_one_jump() -> None:
    # No bar closes exactly at the submission instant, so the next one to close is still forming: it is
    # skipped, and the order fills on the bar after it -- within the same advance, not a whole advance later.
    broker, clock = _minute_broker({AAPL: [100.0, 101.0, 102.0, 103.0]}, start=MINUTE0 + timedelta(seconds=30))
    order = broker.submit_order(Order(strategy_name="momentum", asset=AAPL, side=OrderSide.BUY, quantity=Decimal(1)))

    clock.wait(3 * 60, _never())

    assert order.status is OrderStatus.FILL
    assert order.avg_fill_price == Decimal("102.0")


def test_a_sell_and_a_buy_submitted_together_both_fill_in_one_jump_when_only_the_sell_skips_a_bar() -> None:
    # news_binary, 2025-01-06 15:30: SPY had a bar closing exactly at submission, SHV did not (sparse IEX).
    # The SHV sell used up the whole advance on its skip while the SPY buy filled unfunded and was rejected.
    broker, clock = _minute_broker({AAPL: [100.0] * 6}, budget=Decimal(0))
    broker._apply_to_position(SHV, OrderSide.BUY, Decimal(10), Decimal(100))
    shv = make_close_indexed_frame([100.0] * 7, start=MINUTE0 - timedelta(minutes=1), freq="1min")
    broker._data_source.set_bars(SHV, shv[shv.index != MINUTE0])  # SHV prints nothing at the submission minute

    sell = broker.submit_order(Order(strategy_name="momentum", asset=SHV, side=OrderSide.SELL, quantity=Decimal(10)))
    buy = broker.submit_order(Order(strategy_name="momentum", asset=AAPL, side=OrderSide.BUY, quantity=Decimal(10)))
    assert broker._pending[sell.identifier].needs_skip is True
    assert broker._pending[buy.identifier].needs_skip is False

    clock.wait(5 * 60, _never())

    assert sell.status is OrderStatus.FILL
    assert buy.status is OrderStatus.FILL


def test_a_limit_order_fills_on_an_intermediate_bar_that_touches_it_within_one_jump() -> None:
    # Only the latest bar used to be checked, so a limit touched mid-jump and recovered by the next tick never filled.
    broker, clock = _minute_broker({AAPL: [100.0, 100.0, 90.0, 100.0, 100.0]})
    order = broker.submit_order(
        Order(
            strategy_name="momentum",
            asset=AAPL,
            side=OrderSide.BUY,
            order_type=OrderType.LIMIT,
            quantity=Decimal(1),
            limit_price=Decimal(92),
        )
    )

    clock.wait(4 * 60, _never())

    assert order.status is OrderStatus.FILL
    assert broker.ledger.fills[-1].time == MINUTE0 + timedelta(minutes=2)


def _never() -> threading.Event:
    return threading.Event()


# --- the position's average cost ---------------------------------------------------------------------------------


def _broker_with_closes(*closes: float) -> tuple[BacktestBroker, BacktestClock]:
    source = FakeBacktestDataSource()
    source.set_bars(AAPL, make_close_indexed_frame(list(closes), start=DAY1, freq="1D"))
    clock = BacktestClock(start=DAY1, sessions=[])
    broker = BacktestBroker("momentum", data_source=source, clock=clock, sessions=[], budget=Decimal(100000))
    clock.on_advance = broker.on_advance
    return broker, clock


def _trade_then_next_day(broker: BacktestBroker, clock: BacktestClock, side: OrderSide, quantity: int) -> None:
    """Submit at the current time and advance one day: the order fills at the next bar's close."""
    broker.submit_order(Order(strategy_name="momentum", asset=AAPL, side=side, quantity=Decimal(quantity)))
    before = clock._now
    clock._now = before + timedelta(days=1)  # test-only direct time jump; production code goes through clock.wait()
    broker.on_advance(before, clock._now)


def test_a_second_buy_averages_into_the_positions_cost() -> None:
    broker, clock = _broker_with_closes(100.0, 100.0, 120.0)
    _trade_then_next_day(broker, clock, OrderSide.BUY, 10)  # fills at 100
    _trade_then_next_day(broker, clock, OrderSide.BUY, 30)  # fills at 120

    position = broker.pull_positions()[0]
    assert position.quantity == Decimal(40)
    assert position.avg_fill_price == Decimal("115")  # (10 * 100 + 30 * 120) / 40


def test_a_partial_sell_leaves_the_positions_cost_unchanged() -> None:
    broker, clock = _broker_with_closes(100.0, 100.0, 120.0, 150.0)
    _trade_then_next_day(broker, clock, OrderSide.BUY, 10)  # fills at 100
    _trade_then_next_day(broker, clock, OrderSide.BUY, 10)  # fills at 120 -> average 110
    _trade_then_next_day(broker, clock, OrderSide.SELL, 5)  # fills at 150

    position = broker.pull_positions()[0]
    assert position.quantity == Decimal(15)
    assert position.avg_fill_price == Decimal("110")


def test_buying_again_after_a_full_sell_starts_a_new_cost() -> None:
    broker, clock = _broker_with_closes(100.0, 100.0, 150.0, 90.0)
    _trade_then_next_day(broker, clock, OrderSide.BUY, 10)  # fills at 100
    _trade_then_next_day(broker, clock, OrderSide.SELL, 10)  # fills at 150: the position is gone
    assert broker.pull_positions() == []
    _trade_then_next_day(broker, clock, OrderSide.BUY, 10)  # fills at 90

    assert broker.pull_positions()[0].avg_fill_price == Decimal("90")
