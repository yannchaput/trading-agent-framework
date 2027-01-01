"""ORB's order desk: the life of a trade in a backtest, then what a real broker can do wrong."""

from __future__ import annotations

import dataclasses
import json
import logging
import random
from collections.abc import Callable
from datetime import date, datetime, timedelta
from decimal import Decimal as D
from pathlib import Path

import pytest
from tests.fakes import FakeBroker, FakeClock, FrameDataSource, et, make_session, minute_ohlc

from trading_agent_framework.backtesting.broker import BacktestBroker
from trading_agent_framework.backtesting.clock import BacktestClock
from trading_agent_framework.brokers.base import Broker
from trading_agent_framework.brokers.janus.broker import JanusBroker
from trading_agent_framework.brokers.janus.ledger import JanusLedger
from trading_agent_framework.config.env import TradingMode
from trading_agent_framework.core import Strategy
from trading_agent_framework.entities.asset import Asset
from trading_agent_framework.entities.enums import OrderEvent, OrderIntent, OrderSide, OrderStatus, OrderType, PositionSide
from trading_agent_framework.entities.order import Order
from trading_agent_framework.entities.position import Position
from trading_agent_framework.utils.clock import MarketClock
from trading_agent_framework.utils.errors import BacktestError, BrokerError, BrokerRefusedError, JanusRefusedError, OrderValidationError
from trading_agent_strategies.common.opening.bars import Pick
from trading_agent_strategies.common.opening.desk import Desk
from trading_agent_strategies.common.opening.trades import OpeningTrade
from trading_agent_strategies.orb.parameters import OrbParameters

DAY = date(2026, 9, 1)
CLOSE = et(2026, 9, 1, 16, 0)
LONG, SHORT = PositionSide.LONG, PositionSide.SHORT
BUY, SELL = OrderSide.BUY, OrderSide.SELL

Row = tuple[float, float, float, float, float]
FLAT: Row = (100.0, 100.2, 99.8, 100.0, 1000.0)
UP: Row = (100.0, 101.5, 100.0, 101.2, 1000.0)  # fills a long entry at 101
HIGH: Row = (101.2, 101.4, 100.9, 101.2, 1000.0)
DOWN: Row = (100.0, 100.0, 98.5, 98.8, 1000.0)  # fills a short entry at 99
LOW: Row = (98.8, 99.1, 98.6, 98.8, 1000.0)

LONG_PICK = Pick("AAA", LONG, D("101"), D("100.5"), D(4), 3.0, 5.0)
SHORT_PICK = Pick("BBB", SHORT, D("99"), D("99.5"), D(4), 2.0, 5.0)


class HookStrategy(Strategy):
    """Forwards the order hooks to the desk, as the ORB strategy does."""

    desk: Desk

    def on_filled_order(self, position: Position | None, order: Order, price: D, quantity: D, multiplier: int) -> None:
        self.desk.on_filled(order, price, quantity)

    def on_canceled_order(self, order: Order) -> None:
        self.desk.on_canceled(order)


class Rig:
    """A desk on a broker, with the executor delivering the order events while the strategy waits."""

    def __init__(self, broker: Broker, mode: TradingMode, folder: Path) -> None:
        self.strategy = HookStrategy(broker, mode=mode, project_root=folder)
        broker.tracker.listeners.append(self.strategy.executor._events)
        self.log = folder / "trades.jsonl"
        self.desk = self.strategy.desk = Desk(self.strategy, OrbParameters(), lambda: self.log)

    def rows(self) -> list[dict[str, str]]:
        return [json.loads(line) for line in self.log.read_text().splitlines()] if self.log.exists() else []

    def trade(self, symbol: str) -> OpeningTrade:
        return self.desk.trades[symbol]


class BacktestRig(Rig):
    """Minute bars from 09:35 on, one step a minute. `start` is the simulated time when the desk enters."""

    def __init__(self, folder: Path, frames: dict[str, list[Row]], *, start: datetime | None = None) -> None:
        start = start or et(2026, 9, 1, 9, 35)
        session = make_session(DAY)
        source = FrameDataSource({(symbol, "minute"): minute_ohlc(start, rows) for symbol, rows in frames.items()}, [session])
        clock = BacktestClock(start, [session])
        self.broker = BacktestBroker("orb", data_source=source, clock=clock, sessions=[session], budget=D(10000), timestep="minute", allow_short=True)
        clock.on_advance = self.broker.on_advance
        super().__init__(self.broker, TradingMode.BACKTESTING, folder)

    def minutes(self, count: int = 1) -> None:
        for _ in range(count):
            self.strategy.sleep(60)


class LiveBroker(FakeBroker):
    """A venue whose events the test sends: it can refuse orders, lose events and leave cancels unconfirmed.

    Asked about an order it answers what the tracker knows, unless `remote_orders` says otherwise (a lost event).
    """

    def __init__(self, clock: MarketClock) -> None:
        super().__init__(clock, "orb")
        self.allow_short = True
        self.last_prices = {"AAA": D(100), "BBB": D(100)}
        self.refuse: Callable[[Order], Exception | None] = lambda order: None
        self.lose_answer: Callable[[Order], BaseException | None] = lambda order: None  # accepted, but the desk gets this error
        self.confirms_cancels = True
        self.fills_markets = True
        self.unborrowable: set[str] = set()
        self.pending_cancels: list[Order] = []  # still able to fill, though they already read as cancelled

    def is_shortable(self, symbol: str) -> bool:
        return symbol not in self.unborrowable

    def _submit_order(self, order: Order) -> Order:
        order.client_order_id = f"orb:{order.identifier}"
        if (error := self.refuse(order)) is not None:
            if not isinstance(error, OrderValidationError):  # that one is raised before the order leaves
                order.set_error(error)  # as `AlpacaBroker` does
            raise error
        if any(pending.asset == order.asset for pending in self.pending_cancels):
            order.set_error("an order is still open in this stock")
            raise BrokerError("an order is still open in this stock")
        super()._submit_order(order)
        if (error := self.lose_answer(order)) is not None:
            self.tracker.untrack(order)
            accepted = dataclasses.replace(order, identifier=f"venue-{order.identifier}", status=OrderStatus.NEW)
            self.remote_orders[accepted.identifier] = accepted
            if isinstance(error, Exception):
                order.set_error(error)
            raise error
        if order.order_type is OrderType.MARKET and self.fills_markets:
            self.fill(order, D(100))
        return order

    def cancel_order(self, order: Order) -> None:
        super().cancel_order(order)
        if self.confirms_cancels:
            self._tell_canceled(order)
        elif order.identifier not in self.remote_orders:  # cancelling it again changes nothing
            self.pending_cancels.append(order)
            self.remote_orders[order.identifier] = dataclasses.replace(order, status=OrderStatus.CANCELED)

    def pull_order(self, identifier: str) -> Order | None:
        return self.remote_orders.get(identifier) or self.tracker.get_tracked_order(identifier)

    def reject_cancel(self, order: Order) -> None:
        """The cancel is refused after all: the order works again, and may be cancelled again."""
        self.pending_cancels.remove(order)
        del self.remote_orders[order.identifier]

    def confirm_cancel(self, order: Order) -> None:
        self.pending_cancels.remove(order)
        self._tell_canceled(order)

    def _tell_canceled(self, order: Order) -> None:
        """The event of a cancel; like Alpaca's it carries every share filled so far."""
        remote = self.remote_orders.get(order.identifier, order)
        order.avg_fill_price = remote.avg_fill_price
        self.tracker.process_trade_event(order, OrderEvent.CANCELED, total_filled=remote.filled_quantity)

    def partial_at_venue(self, order: Order, quantity: D, price: D, status: OrderStatus = OrderStatus.PARTIAL_FILL) -> None:
        """Fill a part at the venue only: no event reaches the tracker."""
        self.move(order, quantity)
        self.remote_orders[order.identifier] = dataclasses.replace(order, status=status, filled_quantity=quantity, avg_fill_price=price)

    def fill(self, order: Order, price: D, quantity: D | None = None, *, moves_position: bool = True) -> None:
        """Fill `quantity` more shares (default: the rest), and move the position unless the venue lags."""
        assert order.quantity is not None
        rest = order.quantity - order.filled_quantity
        quantity = quantity or rest
        order.avg_fill_price = price
        if quantity == rest and order in self.pending_cancels:
            self.pending_cancels.remove(order)
        total = order.filled_quantity + quantity
        if (remote := self.remote_orders.get(order.identifier)) is not None:
            total = remote.filled_quantity + quantity
            remote.filled_quantity, remote.avg_fill_price = total, price
        if moves_position:
            self.move(order, quantity)
        self.tracker.process_trade_event(order, OrderEvent.FILLED if quantity == rest else OrderEvent.PARTIALLY_FILLED, price=price, filled_quantity=quantity, total_filled=total)

    def move(self, order: Order, quantity: D) -> None:
        """Change the position by a fill; crossing zero is what the desk must never cause."""
        old = next((p for p in self.positions if p.asset == order.asset), None)
        held = D(0) if old is None else (old.quantity if old.side is LONG else -old.quantity)
        new = held + (quantity if order.side is BUY else -quantity)
        assert held * new >= 0, "the desk reversed a position"
        self.positions = [p for p in self.positions if p.asset != order.asset]
        if new:
            self.positions.append(Position(strategy_name="orb", asset=order.asset, quantity=abs(new), side=LONG if new > 0 else SHORT, avg_fill_price=D(100)))

    def lose_fill(self, order: Order, price: D) -> None:
        """Fill the order at the venue only: no event reaches the tracker."""
        assert order.quantity is not None
        self.move(order, order.quantity)
        self.remote_orders[order.identifier] = Order(
            strategy_name="orb",
            asset=order.asset,
            side=order.side,
            order_type=order.order_type,
            quantity=order.quantity,
            identifier=order.identifier,
            status=OrderStatus.FILL,
            filled_quantity=order.quantity,
            avg_fill_price=price,
        )


class LiveRig(Rig):
    def __init__(self, folder: Path, *, now: datetime | None = None) -> None:
        self.clock = FakeClock(now or et(2026, 9, 1, 9, 35), [make_session(DAY), make_session(DAY + timedelta(days=1))])
        self.broker = LiveBroker(self.clock)
        super().__init__(self.broker, TradingMode.PAPER, folder)

    def deliver(self) -> None:
        """Run the hooks of the events that reached the tracker."""
        self.strategy.executor._dispatch_events()

    def order(self, identifier: str | None) -> Order:
        assert identifier is not None
        order = self.broker.get_tracked_order(identifier)
        assert order is not None
        return order

    def open(self, pick: Pick) -> OpeningTrade:
        """Enter one stock, fill it at its level and let the desk protect it."""
        self.desk.enter([pick])
        self.broker.fill(self.order(self.trade(pick.symbol).entry_order_id), pick.entry)
        self.deliver()
        return self.trade(pick.symbol)

    def markets(self) -> list[Order]:
        return [order for order in self.broker.submitted if order.order_type is OrderType.MARKET]

    def stops(self) -> list[Order]:
        return [order for order in self.broker.submitted if order.order_type is OrderType.STOP and order.intent is OrderIntent.CLOSE]


def behind_janus(rig: LiveRig, folder: Path) -> JanusLedger:
    """Put a real Janus between the desk of `rig` and its venue; the caller closes the ledger."""
    config = folder / "janus.json"
    config.write_text(json.dumps({"strategies": [{"name": "orb", "budget": 9000, "allow_short": True}]}))
    ledger = JanusLedger(folder / "ledger.db")
    venue = rig.broker
    Rig.__init__(rig, JanusBroker(venue, ledger, config, lambda after: []), TradingMode.PAPER, folder)
    rig.broker = venue
    return ledger


def _errors(caplog: pytest.LogCaptureFixture) -> list[str]:
    return [record.getMessage() for record in caplog.records if record.levelno == logging.ERROR]


# --- a day in a backtest ---------------------------------------------------------------


def test_long_and_short_entries_are_stop_orders_with_intent_open(tmp_path: Path) -> None:
    rig = BacktestRig(tmp_path, {"AAA": [FLAT] * 3, "BBB": [FLAT] * 3})
    rig.desk.enter([LONG_PICK, SHORT_PICK])
    orders = rig.broker.tracker.get_active_orders()
    assert [(o.asset.symbol, o.side, o.order_type, o.stop_price, o.quantity, o.intent) for o in orders] == [
        ("AAA", BUY, OrderType.STOP, D("101"), D(4), OrderIntent.OPEN),
        ("BBB", SELL, OrderType.STOP, D("99"), D(4), OrderIntent.OPEN),
    ]
    assert rig.trade("AAA").day == DAY


def test_fill_places_the_protective_stop_on_the_other_side_with_intent_close(tmp_path: Path) -> None:
    rig = BacktestRig(tmp_path, {"AAA": [FLAT, UP, HIGH], "BBB": [FLAT, DOWN, LOW]})
    rig.desk.enter([LONG_PICK, SHORT_PICK])
    rig.minutes()
    orders = rig.broker.tracker.get_active_orders()
    assert [(o.asset.symbol, o.side, o.order_type, o.stop_price, o.quantity, o.intent) for o in orders] == [
        ("AAA", SELL, OrderType.STOP, D("100.5"), D(4), OrderIntent.CLOSE),
        ("BBB", BUY, OrderType.STOP, D("99.5"), D(4), OrderIntent.CLOSE),
    ]
    assert (rig.trade("AAA").held, rig.trade("AAA").entry_price) == (D(4), D("101"))


def test_a_stop_crossed_inside_the_entry_bar_only_fills_on_a_later_bar(tmp_path: Path) -> None:
    # The entry bar also trades at 100, below the stop: that price may be older than the entry, so it must not count.
    rig = BacktestRig(tmp_path, {"AAA": [FLAT, UP, HIGH, (100.4, 100.4, 100.0, 100.1, 1000.0)]})
    rig.desk.enter([LONG_PICK])
    rig.minutes(2)
    assert rig.trade("AAA").held == D(4)
    rig.minutes()
    assert rig.desk.trades == {}
    assert rig.rows()[0]["exit_price"] == "100.4"  # the bar opened below the stop


def test_flatten_cancels_entries_and_stops_then_closes_both_sides(tmp_path: Path) -> None:
    start = et(2026, 9, 1, 15, 58)
    rig = BacktestRig(tmp_path, {"AAA": [FLAT, UP, HIGH], "BBB": [FLAT, DOWN, LOW], "CCC": [FLAT] * 3}, start=start)
    rig.desk.enter([LONG_PICK, SHORT_PICK, Pick("CCC", LONG, D("105"), D("104"), D(4), 1.5, 10.0)])
    rig.minutes()
    rig.desk.flatten(CLOSE)
    assert rig.strategy.get_datetime() == et(2026, 9, 1, 15, 59)  # one pass, no waiting
    assert [(o.asset.symbol, o.side, o.order_type, o.intent) for o in rig.broker.tracker.get_active_orders()] == [
        ("AAA", SELL, OrderType.MARKET, OrderIntent.CLOSE),
        ("BBB", BUY, OrderType.MARKET, OrderIntent.CLOSE),
    ]
    rig.minutes()
    assert rig.broker.pull_positions() == [] and rig.desk.trades == {}
    assert [row["exit_reason"] for row in rig.rows()] == ["close", "close"]


def test_closed_trade_is_logged_with_side_and_pnl(tmp_path: Path) -> None:
    rig = BacktestRig(tmp_path, {"AAA": [FLAT, UP, (101.2, 101.2, 100.0, 100.2, 1000.0)], "BBB": [FLAT, DOWN, (98.8, 99.8, 98.8, 99.7, 1000.0)]})
    rig.desk.enter([LONG_PICK, SHORT_PICK])
    rig.minutes(2)
    common = {"day": "2026-09-01", "quantity": "4", "exit_reason": "stop"}
    assert rig.rows() == [
        {**common, "symbol": "AAA", "side": "long", "entry_level": "101", "entry_price": "101", "exit_price": "100.5", "stop_price": "100.5", "pnl": "-2.0"},
        {**common, "symbol": "BBB", "side": "short", "entry_level": "99", "entry_price": "99", "exit_price": "99.5", "stop_price": "99.5", "pnl": "-2.0"},
    ]
    assert rig.broker.get_account().cash == D(9996)


# --- refusals --------------------------------------------------------------------------


@pytest.mark.parametrize("error", [BrokerError("down"), OrderValidationError("bad"), JanusRefusedError("another slice"), BacktestError("no data")])
def test_refused_entry_is_logged_and_not_retried(tmp_path: Path, caplog: pytest.LogCaptureFixture, error: Exception) -> None:
    rig = LiveRig(tmp_path)
    rig.broker.refuse = lambda order: error if order.asset.symbol == "AAA" else None
    rig.desk.enter([LONG_PICK, SHORT_PICK])
    assert list(rig.desk.trades) == ["BBB"]
    assert any("AAA" in record.getMessage() and str(error) in record.getMessage() for record in caplog.records)
    rig.broker.refuse = lambda order: None
    rig.desk.reconcile()
    assert [order.asset.symbol for order in rig.broker.submitted] == ["BBB"]


def test_a_stop_ends_the_entries_in_a_backtest_too(tmp_path: Path) -> None:
    rig = BacktestRig(tmp_path, {"AAA": [FLAT] * 3, "BBB": [FLAT] * 3})
    rig.strategy.stop()
    rig.desk.enter([LONG_PICK, SHORT_PICK])
    assert rig.broker.tracker.get_active_orders() == []


def test_stock_that_cannot_be_borrowed_is_skipped_and_not_replaced(tmp_path: Path) -> None:
    rig = LiveRig(tmp_path)
    rig.broker.unborrowable = {"AAA", "BBB"}  # matters for the short only
    rig.desk.enter([SHORT_PICK, LONG_PICK])
    assert [order.asset.symbol for order in rig.broker.submitted] == ["AAA"]


def test_a_stock_already_in_the_book_is_not_entered_again(tmp_path: Path) -> None:
    rig = LiveRig(tmp_path)
    trade = rig.open(LONG_PICK)
    rig.desk.enter([LONG_PICK])
    assert rig.trade("AAA") is trade and len(rig.broker.submitted) == 2


@pytest.mark.parametrize("pick", [LONG_PICK, SHORT_PICK])
def test_refused_protective_stop_closes_at_market(tmp_path: Path, pick: Pick) -> None:
    rig = LiveRig(tmp_path)
    rig.broker.refuse = lambda order: BrokerRefusedError("price passed") if order.order_type is OrderType.STOP and order.intent is OrderIntent.CLOSE else None
    rig.desk.enter([pick])
    rig.broker.fill(rig.order(rig.trade(pick.symbol).entry_order_id), pick.entry)
    rig.deliver()
    assert [(order.quantity, order.intent) for order in rig.markets()] == [(D(4), OrderIntent.CLOSE)]
    assert rig.broker.positions == [] and rig.desk.trades == {}
    assert rig.rows()[0]["exit_reason"] == "stop_refused"


def test_stop_rejected_after_it_was_accepted_closes_at_market(tmp_path: Path) -> None:
    rig = LiveRig(tmp_path)
    trade = rig.open(LONG_PICK)
    rig.broker.tracker.process_trade_event(rig.order(trade.stop_order_id), OrderEvent.ERROR)
    rig.desk.reconcile()
    rig.deliver()
    assert len(rig.stops()) == 1 and rig.broker.positions == []


def test_stop_refused_before_the_position_shows_is_retried_by_reconcile(tmp_path: Path) -> None:
    rig = LiveRig(tmp_path)
    rig.desk.enter([LONG_PICK])
    entry = rig.order(rig.trade("AAA").entry_order_id)
    rig.broker.fill(entry, D(101), moves_position=False)
    rig.deliver()  # the stop is refused: nothing to close yet
    trade = rig.trade("AAA")
    assert (trade.held, trade.stop_order_id, trade.exit_order_id) == (D(4), None, None)
    rig.desk.reconcile()
    assert len(rig.broker.submitted) == 1
    rig.broker.move(entry, D(4))
    rig.desk.reconcile()
    assert trade.stop_order_id == rig.stops()[0].identifier and rig.markets() == []


@pytest.mark.parametrize("pick", [LONG_PICK, SHORT_PICK])
@pytest.mark.parametrize("shown", [D(0), D(3)])
def test_shares_that_show_just_after_the_stop_was_checked_get_the_stop(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, pick: Pick, shown: D) -> None:
    """The check of the stop reads 0 or 3 of the 4 shares, the next read all of them."""
    rig = LiveRig(tmp_path)
    rig.desk.enter([pick])
    entry = rig.order(rig.trade(pick.symbol).entry_order_id)
    rig.broker.fill(entry, pick.entry, moves_position=False)
    if shown:
        rig.broker.move(entry, shown)
    check = rig.strategy._check_short_rules

    def check_then_show(order: Order) -> None:
        try:
            check(order)
        except OrderValidationError:
            rig.broker.move(entry, D(4) - shown)
            raise

    monkeypatch.setattr(rig.strategy, "_check_short_rules", check_then_show)
    rig.deliver()
    assert [stop.quantity for stop in rig.stops()] == [D(4)] and rig.markets() == []
    assert rig.trade(pick.symbol).exit_reason is None


def test_a_stop_that_our_own_check_refuses_twice_closes_at_market(tmp_path: Path) -> None:
    rig = LiveRig(tmp_path)
    refused: list[Order] = []

    def refuse(order: Order) -> Exception | None:
        if order.order_type is not OrderType.STOP or order.intent is not OrderIntent.CLOSE:
            return None
        refused.append(order)
        return OrderValidationError("bad price")

    rig.broker.refuse = refuse
    rig.desk.enter([LONG_PICK])
    rig.broker.fill(rig.order(rig.trade("AAA").entry_order_id), D(101))
    rig.deliver()
    assert len(refused) == 2 and len(rig.markets()) == 1 and rig.broker.positions == []


def test_refused_close_is_retried_by_reconcile(tmp_path: Path) -> None:
    rig = LiveRig(tmp_path)
    rig.broker.refuse = lambda order: BrokerRefusedError("down") if order.intent is OrderIntent.CLOSE else None
    trade = rig.open(LONG_PICK)
    assert (trade.held, trade.exit_order_id) == (D(4), None)
    rig.broker.refuse = lambda order: None
    rig.desk.reconcile()
    rig.deliver()
    assert len(rig.markets()) == 1 and rig.stops() == [] and rig.desk.trades == {}


# --- cancels ---------------------------------------------------------------------------


def _at_exit(tmp_path: Path) -> LiveRig:
    """AAA held behind its stop at 15:59, with cancels nobody confirms."""
    rig = LiveRig(tmp_path, now=et(2026, 9, 1, 15, 59))
    rig.open(LONG_PICK)
    rig.broker.confirms_cancels = False
    return rig


def test_stop_filled_during_its_cancel_sends_no_reverse_order(tmp_path: Path) -> None:
    rig = _at_exit(tmp_path)
    stop = rig.stops()[0]
    rig.clock.on_wait = lambda: None if stop.is_filled() else rig.broker.fill(stop, D("100.5"))
    rig.desk.flatten(CLOSE)
    assert rig.markets() == [] and rig.broker.positions == []
    assert [row["exit_reason"] for row in rig.rows()] == ["stop"]


def test_stop_partly_filled_during_its_cancel_closes_the_rest(tmp_path: Path) -> None:
    rig = _at_exit(tmp_path)
    stop = rig.stops()[0]
    rig.broker.fill(stop, D(99), D(1))
    rig.broker.confirms_cancels = True
    rig.desk.flatten(CLOSE)
    assert [order.quantity for order in rig.markets()] == [D(3)]
    row = rig.rows()[0]
    assert (row["quantity"], row["exit_price"], row["pnl"]) == ("4", "99.75", "-5")


def test_unconfirmed_cancel_is_retried_until_the_deadline_without_a_second_close(tmp_path: Path, caplog: pytest.LogCaptureFixture) -> None:
    rig = _at_exit(tmp_path)
    tries: list[Order] = []
    rig.broker.refuse = lambda order: tries.append(order)  # the venue itself refuses while the stop is not confirmed
    rig.desk.flatten(CLOSE)
    assert len(tries) > 5 and rig.broker.canceled == rig.stops()
    assert rig.markets() == []
    assert et(2026, 9, 1, 15, 59, 40) <= rig.clock.now() <= CLOSE
    assert "AAA" in rig.desk.trades and any("AAA" in error for error in _errors(caplog))


def test_the_exit_takes_a_cancelled_order_at_its_word_and_reads_it_once(tmp_path: Path) -> None:
    # Alpaca shows `pending_cancel`, which reads as cancelled: should the stop still live, the close is refused.
    # Before the exit the desk waits 20 seconds instead: see `test_an_order_cancelled_a_second_time_gets_20_new_seconds`.
    rig = _at_exit(tmp_path)
    asked: list[Order] = []
    stop = rig.stops()[0]

    def refresh(order: Order, answer: Order | None = None) -> None:
        asked.append(order)
        rig.broker.confirm_cancel(order)

    rig.broker.refresh_order = refresh
    rig.desk.flatten(CLOSE)
    assert stop.is_canceled() and asked == [stop]
    assert len(rig.markets()) == 1 and rig.broker.positions == [] and rig.desk.trades == {}


def test_one_failing_stock_does_not_stop_the_others(tmp_path: Path) -> None:
    rig = LiveRig(tmp_path, now=et(2026, 9, 1, 15, 59))
    rig.open(LONG_PICK)
    rig.open(SHORT_PICK)
    rig.broker.refuse = lambda order: BrokerError("halted") if order.asset.symbol == "AAA" else None
    rig.desk.flatten(CLOSE)
    assert [position.asset.symbol for position in rig.broker.positions] == ["AAA"]
    assert list(rig.desk.trades) == ["AAA"]


def test_refused_close_is_retried_by_flatten(tmp_path: Path) -> None:
    rig = LiveRig(tmp_path, now=et(2026, 9, 1, 15, 59))
    rig.open(SHORT_PICK)
    answers = [BrokerError("held for orders"), None]
    rig.broker.refuse = lambda order: answers.pop(0)
    rig.desk.flatten(CLOSE)
    assert answers == [] and rig.broker.positions == [] and rig.desk.trades == {}


def test_a_working_close_is_neither_cancelled_nor_sent_twice(tmp_path: Path) -> None:
    rig = _at_exit(tmp_path)
    rig.broker.confirms_cancels = True
    rig.broker.fills_markets = False  # a halted stock
    rig.desk.flatten(CLOSE)
    assert len(rig.markets()) == 1 and [order.order_type for order in rig.broker.canceled] == [OrderType.STOP]


def test_an_entry_filled_during_its_cancel_is_closed(tmp_path: Path) -> None:
    rig = LiveRig(tmp_path, now=et(2026, 9, 1, 15, 59))
    rig.desk.enter([LONG_PICK])
    entry = rig.broker.submitted[0]
    rig.broker.confirms_cancels = False
    rig.clock.on_wait = lambda: None if entry.is_filled() else rig.broker.fill(entry, D(101))
    rig.desk.flatten(CLOSE)
    assert rig.stops() == [] and len(rig.markets()) == 1
    assert rig.broker.positions == [] and rig.desk.trades == {}


def test_close_is_never_larger_than_what_the_desk_counts(tmp_path: Path) -> None:
    # The stop sold 1 of 4 shares, but the position read still shows 4: a close of 4 would open a short.
    rig = _at_exit(tmp_path)
    rig.broker.confirms_cancels = True
    rig.broker.fills_markets = False
    rig.broker.fill(rig.stops()[0], D(99), D(1), moves_position=False)
    rig.desk.flatten(CLOSE)
    assert [order.quantity for order in rig.markets()] == [D(3)]


def _entry_never_confirmed(tmp_path: Path) -> tuple[LiveRig, Order]:
    """An unfilled entry whose cancel stays `pending_cancel` through the whole exit."""
    rig = LiveRig(tmp_path, now=et(2026, 9, 1, 15, 59))
    rig.desk.enter([LONG_PICK])
    rig.broker.confirms_cancels = False
    return rig, rig.broker.submitted[0]


def test_entry_whose_cancel_is_never_confirmed_is_kept_and_reported(tmp_path: Path, caplog: pytest.LogCaptureFixture) -> None:
    rig, entry = _entry_never_confirmed(tmp_path)
    rig.desk.flatten(CLOSE)
    assert "AAA" in rig.desk.trades
    assert any("AAA" in error and "entry" in error for error in _errors(caplog))
    rig.broker.fill(entry, D(101))  # it could still fill
    rig.deliver()
    rig.deliver()
    assert len(rig.markets()) == 1 and rig.broker.positions == [] and rig.desk.trades == {}


def test_unconfirmed_entry_without_a_fill_is_dropped_the_next_day(tmp_path: Path) -> None:
    rig, entry = _entry_never_confirmed(tmp_path)
    rig.desk.flatten(CLOSE)
    rig.broker.pending_cancels.clear()  # a DAY order has ended by now, whatever its events said
    rig.clock.advance((et(2026, 9, 2, 9, 30) - rig.clock.now()).total_seconds())
    rig.desk.close_leftovers()
    assert rig.desk.trades == {} and rig.markets() == [] and rig.rows() == []


@pytest.mark.parametrize("order_shows_it", [True, False])
def test_position_from_an_unconfirmed_entry_is_closed_by_flatten(tmp_path: Path, order_shows_it: bool) -> None:
    rig, entry = _entry_never_confirmed(tmp_path)

    def fill_without_event() -> None:
        if rig.clock.now() >= et(2026, 9, 1, 15, 59, 25) and rig.broker.pending_cancels:  # once
            rig.broker.pending_cancels.clear()
            if order_shows_it:
                rig.broker.partial_at_venue(entry, D(2), D(101), OrderStatus.CANCELED)
            else:
                rig.broker.move(entry, D(2))

    rig.clock.on_wait = fill_without_event
    rig.desk.flatten(CLOSE)
    assert [order.quantity for order in rig.markets()] == [D(2)] and rig.broker.positions == []
    assert "AAA" in rig.desk.trades  # its entry may still fill: kept until the event or the next day
    rig.broker.tracker.process_trade_event(entry, OrderEvent.CANCELED)
    rig.deliver()
    assert rig.desk.trades == {} and len(rig.rows()) == 1


# --- the check of every minute ---------------------------------------------------------


def test_partly_filled_entry_is_cancelled_then_protected_for_what_filled(tmp_path: Path) -> None:
    rig = LiveRig(tmp_path)
    rig.desk.enter([LONG_PICK])
    entry = rig.broker.submitted[0]
    rig.broker.fill(entry, D(101), D(3))
    rig.deliver()
    assert rig.stops() == []  # Alpaca refuses a stop while the entry rests
    rig.desk.reconcile()
    assert rig.broker.canceled == [entry]
    assert [stop.quantity for stop in rig.stops()] == [D(3)] and rig.trade("AAA").held == D(3)


def test_unfilled_entry_is_left_working_and_dropped_once_cancelled(tmp_path: Path) -> None:
    rig = LiveRig(tmp_path)
    rig.desk.enter([LONG_PICK])
    rig.desk.reconcile()
    assert rig.broker.canceled == [] and "AAA" in rig.desk.trades
    rig.broker.tracker.process_trade_event(rig.broker.submitted[0], OrderEvent.CANCELED)
    rig.deliver()
    assert rig.desk.trades == {} and rig.rows() == []


def test_cancelled_entry_with_a_lost_partial_fill_is_still_protected(tmp_path: Path) -> None:
    rig = LiveRig(tmp_path)
    rig.desk.enter([LONG_PICK])
    entry = rig.broker.submitted[0]
    rig.broker.lose_fill(entry, D(101))
    remote = rig.broker.remote_orders[entry.identifier]
    remote.status = OrderStatus.CANCELED
    rig.broker.tracker.process_trade_event(entry, OrderEvent.CANCELED, total_filled=D(4))
    rig.deliver()
    assert [stop.quantity for stop in rig.stops()] == [D(4)]


def test_reconcile_puts_back_a_missing_stop_and_books_a_missed_fill(tmp_path: Path) -> None:
    rig = LiveRig(tmp_path)
    trade = rig.open(LONG_PICK)
    rig.desk.enter([SHORT_PICK])
    rig.broker.lose_fill(rig.order(rig.trade("BBB").entry_order_id), D(99))
    rig.broker.tracker.process_trade_event(rig.stops()[0], OrderEvent.CANCELED)  # cancelled outside the strategy
    rig.deliver()
    rig.desk.reconcile()
    assert [(stop.asset.symbol, stop.side) for stop in rig.stops()] == [("AAA", SELL), ("AAA", SELL), ("BBB", BUY)]
    assert trade.stop_order_id == rig.stops()[1].identifier
    rig.broker.lose_fill(rig.stops()[1], D("100.4"))
    rig.desk.reconcile()
    assert list(rig.desk.trades) == ["BBB"] and rig.rows()[0]["exit_price"] == "100.4"
    rig.desk.reconcile()  # nothing is missing: nothing is sent
    assert len(rig.stops()) == 3


def test_fill_reported_before_the_answer_to_the_order_is_still_booked(tmp_path: Path) -> None:
    # Alpaca's stream can be faster than its answer to the submit, which then puts an older status back on the order.
    rig = LiveRig(tmp_path)
    rig.desk.enter([LONG_PICK])
    entry = rig.broker.submitted[0]
    rig.broker.fill(entry, D(101))
    rig.broker.remote_orders[entry.identifier] = dataclasses.replace(entry)
    entry.status = OrderStatus.NEW
    rig.deliver()
    assert [stop.quantity for stop in rig.stops()] == [D(4)]


def test_unconfirmed_partial_entry_is_protected_then_its_last_shares_too(tmp_path: Path) -> None:
    rig = LiveRig(tmp_path)
    rig.desk.enter([LONG_PICK])
    entry = rig.broker.submitted[0]
    rig.broker.confirms_cancels = False
    rig.broker.fill(entry, D(101), D(2))
    rig.desk.reconcile()  # the cancel is sent, nobody confirms it
    assert rig.stops() == []
    rig.broker.pending_cancels.clear()  # it has ended, its event is lost
    rig.broker.confirms_cancels = True
    rig.clock.advance(60)
    rig.desk.reconcile()
    assert [stop.quantity for stop in rig.stops()] == [D(2)]
    rig.broker.fill(entry, D(101), D(1))  # one more share had been traded before the end
    rig.broker.tracker.process_trade_event(entry, OrderEvent.CANCELED)
    rig.deliver()
    rig.desk.reconcile()
    assert [stop.quantity for stop in rig.stops() if stop.is_active()] == [D(3)] and rig.trade("AAA").held == D(3)


def _fill_right_after_settle(rig: LiveRig, order: Order, price: D, *, moves_position: bool) -> None:
    """The stream thread fills `order` just after `_settle` read it for the first time."""
    settle, done = rig.desk._settle, []

    def settle_then_fill(trade: OpeningTrade) -> None:
        settle(trade)
        if not done:
            done.append(True)
            rig.broker.fill(order, price, moves_position=moves_position)

    rig.desk._settle = settle_then_fill


def test_entry_filled_during_a_check_is_protected(tmp_path: Path) -> None:
    rig = LiveRig(tmp_path)
    rig.desk.enter([LONG_PICK])
    _fill_right_after_settle(rig, rig.broker.submitted[0], D(101), moves_position=True)
    rig.desk.reconcile()
    rig.deliver()
    assert rig.markets() == [] and [stop.quantity for stop in rig.stops()] == [D(4)]


def test_stop_filled_during_a_check_is_not_sent_again(tmp_path: Path) -> None:
    rig = LiveRig(tmp_path)
    rig.open(LONG_PICK)
    stop = rig.stops()[0]
    _fill_right_after_settle(rig, stop, D("100.5"), moves_position=False)  # the position read lags
    rig.desk.reconcile()
    assert rig.stops() == [stop]
    rig.broker.move(stop, D(4))
    rig.deliver()
    assert rig.desk.trades == {} and len(rig.rows()) == 1


def test_stop_cancelled_after_a_lost_partial_fill_is_replaced_for_the_rest(tmp_path: Path) -> None:
    rig = LiveRig(tmp_path)
    trade = rig.open(LONG_PICK)
    stop = rig.stops()[0]
    rig.broker.partial_at_venue(stop, D(1), D("100.5"), OrderStatus.CANCELED)
    rig.broker.tracker.process_trade_event(stop, OrderEvent.CANCELED, total_filled=D(1))
    rig.deliver()
    rig.desk.reconcile()
    assert [order.quantity for order in rig.stops()] == [D(4), D(3)] and (trade.held, trade.exited) == (D(3), D(1))


def test_partial_fill_reported_twice_does_not_complete_the_entry(tmp_path: Path) -> None:
    rig = LiveRig(tmp_path)
    rig.desk.enter([LONG_PICK])
    entry = rig.broker.submitted[0]
    rig.broker.partial_at_venue(entry, D(2), D(101))
    for _ in range(2):
        rig.broker.tracker.process_trade_event(entry, OrderEvent.PARTIALLY_FILLED, price=D(101), filled_quantity=D(2), total_filled=D(2))
    rig.deliver()
    rig.desk.reconcile()
    assert rig.broker.canceled == [entry]
    assert [stop.quantity for stop in rig.stops()] == [D(2)]


def test_shares_missing_at_the_broker_for_a_minute_leave_the_others_protected(tmp_path: Path, caplog: pytest.LogCaptureFixture) -> None:
    rig = LiveRig(tmp_path)
    rig.desk.enter([LONG_PICK])
    entry = rig.broker.submitted[0]
    rig.broker.fill(entry, D(101), moves_position=False)
    rig.broker.move(entry, D(3))
    rig.deliver()
    rig.desk.reconcile()
    assert rig.stops() == [] and _errors(caplog) == []  # the read may only lag
    rig.clock.advance(60)
    rig.desk.reconcile()
    assert [stop.quantity for stop in rig.stops()] == [D(3)] and rig.markets() == []
    assert any("AAA" in error for error in _errors(caplog))


def _entry_works_again(tmp_path: Path) -> tuple[LiveRig, Order]:
    """An entry of 10: 2 filled and protected, then its cancel is rejected and 3 more fill."""
    rig = LiveRig(tmp_path)
    rig.desk.enter([dataclasses.replace(LONG_PICK, quantity=D(10))])
    entry = rig.broker.submitted[0]
    rig.broker.confirms_cancels = False
    rig.broker.fill(entry, D(101), D(2))
    rig.desk.reconcile()
    pending, rig.broker.pending_cancels = rig.broker.pending_cancels, []  # the stop is accepted meanwhile
    rig.clock.advance(60)
    rig.desk.reconcile()
    assert [stop.quantity for stop in rig.stops()] == [D(2)]
    rig.broker.pending_cancels = pending
    rig.broker.reject_cancel(entry)
    rig.broker.confirms_cancels = True
    rig.broker.fill(entry, D(101), D(3))
    return rig, entry


@pytest.mark.parametrize("seen_by_reconcile", [True, False])
def test_entry_that_works_again_after_its_cancel_is_cancelled_again_and_all_its_shares_covered(tmp_path: Path, seen_by_reconcile: bool) -> None:
    rig, entry = _entry_works_again(tmp_path)
    if seen_by_reconcile:
        rig.clock.advance(60)
        rig.desk.reconcile()
        assert entry.is_canceled() and [stop.quantity for stop in rig.stops() if stop.is_active()] == [D(5)]
    rig.clock.advance((et(2026, 9, 1, 15, 59) - rig.clock.now()).total_seconds())
    rig.desk.flatten(CLOSE)
    assert entry.is_canceled() and rig.broker.positions == [] and rig.desk.trades == {}


def test_a_refused_entry_cancel_does_not_keep_the_stop_alive(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture) -> None:
    rig, entry = _entry_works_again(tmp_path)
    cancel = rig.broker.cancel_order

    def refuse_entry(order: Order) -> None:
        if order is entry:
            raise BrokerError("not cancelable")
        cancel(order)

    monkeypatch.setattr(rig.broker, "cancel_order", refuse_entry)
    rig.clock.advance((et(2026, 9, 1, 15, 59) - rig.clock.now()).total_seconds())
    rig.desk.flatten(CLOSE)
    assert rig.stops()[0].is_canceled() and rig.broker.positions == []
    assert "AAA" in rig.desk.trades and "never confirmed" in _errors(caplog)[-1]


@pytest.mark.parametrize("pick", [LONG_PICK, SHORT_PICK])
def test_entry_whose_fill_event_is_lost_is_protected_and_closed_behind_janus(tmp_path: Path, pick: Pick) -> None:
    # Janus counts the shares of its slice from what the tracker knows of each order.
    rig = LiveRig(tmp_path)
    config = tmp_path / "janus.json"
    config.write_text(json.dumps({"strategies": [{"name": "orb", "budget": 5000, "allow_short": True}]}))
    ledger = JanusLedger(tmp_path / "ledger.db")
    janus = JanusBroker(rig.broker, ledger, config, lambda after: [])
    Rig.__init__(rig, janus, TradingMode.PAPER, tmp_path)
    rig.desk.enter([pick])
    rig.broker.lose_fill(rig.broker.submitted[0], pick.entry)
    rig.desk.reconcile()
    assert [stop.quantity for stop in rig.stops() if stop.is_active()] == [D(4)]
    rig.clock.advance((et(2026, 9, 1, 15, 59) - rig.clock.now()).total_seconds())
    rig.desk.flatten(CLOSE)
    assert rig.broker.positions == [] and rig.desk.trades == {}
    _next_open(rig)
    rig.desk.close_leftovers()
    assert rig.broker.positions == [] and janus.pull_positions() == []
    ledger.close()


def test_the_tracker_learns_of_an_entry_whose_fill_event_is_lost(tmp_path: Path) -> None:
    rig = LiveRig(tmp_path)
    rig.desk.enter([LONG_PICK])
    entry = rig.broker.submitted[0]
    rig.broker.lose_fill(entry, D(101))
    rig.desk.reconcile()
    assert entry.is_filled() and entry not in rig.broker.tracker.get_active_orders()


def test_the_tracker_learns_of_a_lost_fill_at_the_next_check_when_the_broker_fails(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    rig = LiveRig(tmp_path)
    rig.desk.enter([LONG_PICK])
    entry = rig.broker.submitted[0]
    rig.broker.lose_fill(entry, D(101))

    def fail(order: Order, answer: Order | None = None) -> None:
        raise BrokerError("unavailable")

    with monkeypatch.context() as patch:
        patch.setattr(rig.broker, "refresh_order", fail)
        rig.desk.reconcile()
    rig.desk.reconcile()
    assert entry.is_filled() and [stop.quantity for stop in rig.stops()] == [D(4)]


def test_the_tracker_learns_of_an_unconfirmed_entry_once_its_day_is_over(tmp_path: Path) -> None:
    rig, entry = _entry_never_confirmed(tmp_path)
    rig.desk.flatten(CLOSE)
    assert entry in rig.broker.tracker.get_active_orders()  # its cancel may still be rejected
    rig.clock.advance((et(2026, 9, 2, 9, 30) - rig.clock.now()).total_seconds())
    rig.desk.close_leftovers()
    assert entry.is_canceled() and entry not in rig.broker.tracker.get_active_orders()


def _stop_read_as_cancelled(tmp_path: Path) -> tuple[LiveRig, Order]:
    """AAA: 4 shares; `flatten` believed the unconfirmed cancel of the stop, but every close was refused as it still works."""
    rig = _at_exit(tmp_path)
    stop = rig.stops()[0]
    rig.broker.confirms_cancels = False
    rig.desk.flatten(CLOSE)
    assert rig.markets() == [] and rig.trade("AAA").stop_order_id is None
    return rig, stop


def test_shares_a_stop_sold_after_it_read_as_cancelled_are_not_closed_again(tmp_path: Path) -> None:
    rig, stop = _stop_read_as_cancelled(tmp_path)
    rig.broker.remote_orders[stop.identifier].filled_quantity = D(3)  # no event, and the position read still shows 4
    rig.broker.pending_cancels.clear()
    rig.broker.fills_markets = False
    rig.desk.reconcile()
    assert [order.quantity for order in rig.markets()] == [D(1)]


def test_a_stop_that_works_again_is_cancelled_again_before_the_close(tmp_path: Path) -> None:
    rig, stop = _stop_read_as_cancelled(tmp_path)
    rig.broker.pending_cancels.clear()
    rig.broker.remote_orders[stop.identifier].status = OrderStatus.NEW
    rig.broker.confirms_cancels = True
    cancels = len(rig.broker.canceled)
    rig.desk.reconcile()
    assert len(rig.broker.canceled) == cancels + 1
    assert [order.quantity for order in rig.markets()] == [D(4)] and rig.broker.positions == []


def _one_share_shown_late(tmp_path: Path) -> LiveRig:
    """AAA: 4 shares filled, but the broker showed 3 for so long that the stop covers 3; now it shows 4."""
    rig = LiveRig(tmp_path)
    rig.desk.enter([LONG_PICK])
    entry = rig.broker.submitted[0]
    rig.broker.fill(entry, D(101), moves_position=False)
    rig.broker.move(entry, D(3))
    rig.deliver()
    rig.clock.advance(30)
    rig.desk.reconcile()
    assert [stop.quantity for stop in rig.stops()] == [D(3)]
    rig.broker.move(entry, D(1))
    return rig


def test_shares_shown_late_are_protected_once_they_show(tmp_path: Path) -> None:
    rig = _one_share_shown_late(tmp_path)
    rig.desk.reconcile()
    assert [stop.quantity for stop in rig.stops() if stop.is_active()] == [D(4)]


def test_shares_shown_late_are_closed_by_flatten(tmp_path: Path) -> None:
    rig = _one_share_shown_late(tmp_path)
    rig.clock.advance((et(2026, 9, 1, 15, 59) - rig.clock.now()).total_seconds())
    rig.desk.flatten(CLOSE)
    assert rig.broker.positions == [] and [row["quantity"] for row in rig.rows()] == ["4"]


def test_only_the_shares_of_the_trade_are_closed_after_its_stop(tmp_path: Path) -> None:
    # Five more shares of the stock belong to someone else on the account.
    rig = _one_share_shown_late(tmp_path)
    rig.broker.positions[0].quantity += 5
    rig.broker.fill(rig.stops()[0], D("100.5"))
    rig.deliver()
    assert [order.quantity for order in rig.markets()] == [D(1)]
    assert rig.broker.positions[0].quantity == D(5) and rig.desk.trades == {}


def test_shares_that_never_show_do_not_keep_the_trade_open(tmp_path: Path, caplog: pytest.LogCaptureFixture) -> None:
    rig = _one_share_shown_late(tmp_path)
    rig.broker.positions[0].quantity = D(3)
    rig.broker.fill(rig.stops()[0], D("100.5"))
    rig.deliver()
    assert "AAA" in rig.desk.trades  # the read may only lag
    rig.clock.advance(60)
    rig.desk.reconcile()
    assert rig.desk.trades == {} and rig.markets() == [] and [row["quantity"] for row in rig.rows()] == ["3"]
    assert any("AAA" in error for error in _errors(caplog))


# --- the next day ----------------------------------------------------------------------


def _next_open(rig: LiveRig) -> None:
    """The halted close expires, and the next session opens."""
    for order in rig.broker.tracker.get_active_orders():
        rig.broker.tracker.process_trade_event(order, OrderEvent.CANCELED)
    rig.deliver()
    rig.clock.advance((et(2026, 9, 2, 9, 30) - rig.clock.now()).total_seconds())


def test_live_position_left_by_a_halt_is_closed_at_the_next_open(tmp_path: Path, caplog: pytest.LogCaptureFixture) -> None:
    rig = _at_exit(tmp_path)
    rig.broker.confirms_cancels = True
    rig.broker.fills_markets = False
    rig.desk.flatten(CLOSE)
    assert any("AAA" in error for error in _errors(caplog))  # logged at the close
    _next_open(rig)
    assert len(rig.markets()) == 1  # nothing is sent after the close
    rig.broker.fills_markets = True
    rig.desk.close_leftovers()
    rig.deliver()
    assert len(rig.markets()) == 2 and rig.broker.positions == [] and rig.desk.trades == {}


def test_leftover_stop_whose_expiry_was_lost_is_replaced_by_a_close(tmp_path: Path) -> None:
    # An outage from before the exit to the next open: the desk still believes in yesterday's stop.
    rig = LiveRig(tmp_path)
    rig.open(LONG_PICK)
    stop = rig.stops()[0]
    rig.broker.remote_orders[stop.identifier] = dataclasses.replace(stop, status=OrderStatus.EXPIRED)
    rig.broker.confirms_cancels = False  # an order that has ended cannot be cancelled
    rig.clock.advance(24 * 3600)
    rig.desk.close_leftovers()
    rig.deliver()
    assert len(rig.markets()) == 1 and rig.broker.positions == [] and rig.desk.trades == {}


def test_leftover_whose_position_is_gone_is_dropped(tmp_path: Path) -> None:
    rig = _at_exit(tmp_path)
    rig.broker.confirms_cancels = True
    rig.broker.fills_markets = False
    rig.desk.flatten(CLOSE)
    _next_open(rig)
    rig.broker.positions = []
    rig.desk.close_leftovers()
    assert rig.desk.trades == {} and len(rig.markets()) == 1


def test_close_leftovers_leaves_the_trades_of_today_and_unknown_positions(tmp_path: Path) -> None:
    rig = LiveRig(tmp_path)
    trade = rig.open(LONG_PICK)
    rig.broker.positions.append(Position(strategy_name="orb", asset=Asset("ZZZ"), quantity=D(5), side=LONG))
    rig.desk.close_leftovers()
    assert rig.trade("AAA") is trade and trade.stop_order_id is not None
    assert rig.broker.canceled == [] and rig.markets() == []


def test_leftover_finished_while_another_is_cancelled_is_not_booked_twice(tmp_path: Path) -> None:
    rig = LiveRig(tmp_path)
    for symbol in ("AAA", "BBB", "CCC"):
        rig.broker.last_prices[symbol] = D(100)
        rig.open(dataclasses.replace(LONG_PICK, symbol=symbol))
    late = rig.stops()[1]
    confirms = rig.broker.cancel_order

    def cancel(order: Order) -> None:
        confirms(order)
        if not late.is_filled():
            rig.broker.fill(late, D("100.5"))

    rig.broker.cancel_order = cancel
    rig.clock.advance(24 * 3600)
    rig.desk.close_leftovers()
    rig.deliver()
    assert rig.desk.trades == {} and rig.broker.positions == []
    assert sorted(row["symbol"] for row in rig.rows()) == ["AAA", "BBB", "CCC"]


# --- random days -----------------------------------------------------------------------


class RandomVenue(LiveBroker):
    """A venue with bad luck: partial fills, lost or doubled events, cancels that come late, never or are rejected, position reads that come late.

    `traded` and `ended` are the truth. As on Alpaca, a close is refused while another order is open in the stock or above
    the position, but one sent on a flat account is accepted and would open a position the other way.
    """

    def __init__(self, clock: MarketClock, luck: random.Random) -> None:
        super().__init__(clock)
        self.luck = luck
        self.traded: dict[str, D] = {}
        self.ended: set[str] = set()
        self.cancel_ends: dict[str, datetime] = {}
        self.shown: list[Position] = []  # what a position read answers until `late_until`
        self.late_until = clock.now()
        self.loses_answers = False  # to the orders it accepts and to the reads, now and then
        self.position_read_failed = False

    def _fails(self) -> bool:
        return self.loses_answers and self.luck.random() < 0.05

    def pull_orders(self, limit: int = 100) -> list[Order]:
        if self._fails():
            raise BrokerError("unavailable")
        return [order for submitted in self.submitted if (order := self.pull_order(submitted.identifier)) is not None]

    def pull_positions(self) -> list[Position]:
        if self._fails():
            self.position_read_failed = True
            raise BrokerError("unavailable")
        return list(self.shown if self.clock.now() < self.late_until else self.positions)

    def working(self) -> list[Order]:
        return [order for order in self.submitted if order.identifier not in self.ended]

    def pull_order(self, identifier: str) -> Order | None:
        order = next(order for order in self.submitted if order.identifier == identifier)
        traded = self.traded.get(identifier, D(0))
        status = OrderStatus.PARTIAL_FILL if traded else OrderStatus.NEW
        if identifier in self.ended or identifier in self.cancel_ends:
            status = OrderStatus.FILL if traded == order.quantity else OrderStatus.CANCELED
        return dataclasses.replace(order, status=status, filled_quantity=traded, avg_fill_price=D(100), transactions=[])

    def _submit_order(self, order: Order) -> Order:
        if order.intent is OrderIntent.CLOSE:
            held = sum((position.quantity for position in self.positions), D(0))
            assert order.quantity is not None
            if self.working() or 0 < held < order.quantity or (order.order_type is OrderType.STOP and self.luck.random() < 0.1):
                order.set_error("refused")  # as `AlpacaBroker` does
                raise BrokerRefusedError("refused")
        super()._submit_order(order)
        if self._fails():
            self.tracker.untrack(order)
            order.set_error("timed out")
            raise BrokerError("timed out")
        return order

    def cancel_order(self, order: Order) -> None:
        if order.identifier in self.ended or order.identifier in self.cancel_ends:
            raise BrokerError("not cancelable")
        self.cancel_ends[order.identifier] = self.clock.now() + timedelta(seconds=self.luck.choice([0, 3, 15, 40, 200, 100_000]))

    def send(self, order: Order, event: OrderEvent, quantity: D | None = None) -> None:
        """Report an event once, or never, or twice for a partial fill."""
        times = self.luck.choice([0, 1, 1, 1, 1, 2 if event is OrderEvent.PARTIALLY_FILLED else 1])
        for _ in range(times if self.get_tracked_order(order.identifier) is not None else 0):
            order.avg_fill_price = D(100)
            self.tracker.process_trade_event(order, event, price=D(100), filled_quantity=quantity, total_filled=self.traded.get(order.identifier, D(0)))

    def live(self) -> None:
        """Let a little time act on every working order."""
        for order in self.working():
            identifier = order.identifier
            assert order.quantity is not None
            if self.luck.random() < (0.7 if order.order_type is OrderType.MARKET else 0.12):
                quantity = D(self.luck.randint(1, int(order.quantity - self.traded.get(identifier, D(0)))))
                self.shown = self.positions
                self.late_until = self.clock.now() + timedelta(seconds=self.luck.choice([0, 0, 5, 30, 90]))
                self.move(order, quantity)
                self.traded[identifier] = self.traded.get(identifier, D(0)) + quantity
                complete = self.traded[identifier] == order.quantity
                if complete:
                    self.ended.add(identifier)
                self.send(order, OrderEvent.FILLED if complete else OrderEvent.PARTIALLY_FILLED, quantity)
            if identifier not in self.ended and self.clock.now() >= self.cancel_ends.get(identifier, datetime.max.replace(tzinfo=CLOSE.tzinfo)):
                del self.cancel_ends[identifier]
                if self.luck.random() < 0.8:  # else the cancel is rejected and the order works again
                    self.ended.add(identifier)
                    self.send(order, OrderEvent.CANCELED)


@pytest.mark.parametrize("janus", [False, True])
@pytest.mark.parametrize("loses_answers", [False, True])
@pytest.mark.parametrize("first_seed", range(0, 400, 100))
def test_random_days_never_break_the_rules(tmp_path: Path, first_seed: int, loses_answers: bool, janus: bool) -> None:
    logging.disable(logging.CRITICAL)
    try:
        for seed in range(first_seed, first_seed + 100):
            folder = tmp_path / str(seed)
            folder.mkdir()
            _random_day(folder, seed, janus=janus, loses_answers=loses_answers)
    finally:
        logging.disable(logging.NOTSET)


def _random_day(folder: Path, seed: int, *, janus: bool, loses_answers: bool) -> None:
    """One trade from 09:35 to the next morning. `move` fails on a reversed position, the rest is checked here."""
    luck = random.Random(seed)
    rig = LiveRig(folder)
    venue = rig.broker = RandomVenue(rig.clock, luck)
    ledger = behind_janus(rig, folder) if janus else None
    if ledger is None:
        Rig.__init__(rig, venue, TradingMode.PAPER, folder)
    venue.loses_answers = loses_answers
    venue.fills_markets = False
    rig.clock.on_wait = venue.live
    pick = dataclasses.replace(luck.choice([LONG_PICK, SHORT_PICK]), quantity=D(6))
    side = pick.side
    rig.desk.enter([pick])

    def check() -> None:
        closes = [order for order in venue.working() if order.intent is OrderIntent.CLOSE]
        assert len(closes) <= 1, f"seed {seed}: two closes"
        assert all(position.side is side for position in venue.positions), f"seed {seed}: a reversed position"
        # An entry without an answer has no trade yet, but the desk still looks for it.
        assert not venue.positions or rig.desk.trades or rig.desk._unanswered, f"seed {seed}: a position the desk forgot"

    bare = idle_minutes = 0
    for _ in range(12):
        venue.live()
        rig.deliver()
        rig.clock.advance(60)
        venue.position_read_failed = False
        rig.desk.reconcile()
        check()
        # While a cancel is pending the venue refuses every close: the desk can only wait.
        idle = venue.positions and all(order.intent is OrderIntent.OPEN and order.identifier not in venue.cancel_ends for order in venue.working())
        idle_minutes = idle_minutes + 1 if idle else 0
        assert idle_minutes <= 6, f"seed {seed}: {idle_minutes} minutes without a stop or a close"
        if not idle:
            bare = 0
        elif not venue.position_read_failed:  # without the positions the desk can send nothing: such a minute does not count
            bare += 1
        assert bare < 4, f"seed {seed}: no stop and no close"
    rig.clock.advance((et(2026, 9, 1, 15, 59) - rig.clock.now()).total_seconds())
    rig.desk.flatten(CLOSE)
    check()
    venue.ended.update(order.identifier for order in venue.submitted)  # DAY orders
    rig.clock.advance((et(2026, 9, 2, 9, 30) - rig.clock.now()).total_seconds())
    rig.desk.close_leftovers()
    for _ in range(15):
        venue.live()
        rig.deliver()
        rig.clock.advance(60)
        rig.desk.reconcile()
        check()
    assert not venue.positions and not rig.desk.trades, f"seed {seed}: never closed"
    if ledger is not None:
        assert rig.strategy.get_positions() == [], f"seed {seed}: the slice still counts shares"
        ledger.close()
