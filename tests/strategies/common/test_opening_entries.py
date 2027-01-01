"""The entries of the order desk that are not stops: market and limit orders, which end at the deadline."""

from __future__ import annotations

from collections.abc import Callable, Iterator, Mapping
from dataclasses import replace
from datetime import date
from decimal import Decimal as D
from pathlib import Path

import pytest
from tests.fakes import et
from tests.strategies.orb.test_orb_desk import BUY, CLOSE, FLAT, LONG_PICK, SELL, SHORT_PICK, BacktestRig, LiveRig, _errors, behind_janus
from tests.strategies.orb.test_orb_strategy import A_MINUTES, DAY, Rig, _trades

from trading_agent_framework.entities.enums import OrderIntent, OrderStatus, OrderType
from trading_agent_framework.entities.order import Order
from trading_agent_framework.utils.errors import BrokerError
from trading_agent_strategies.common.json_state import atomic_write_json
from trading_agent_strategies.common.opening.bars import Candidate, Pick
from trading_agent_strategies.common.opening.state import OpeningState, encode_state, load_state
from trading_agent_strategies.common.opening.strategy import OpeningStrategy

MARKET_PICK = replace(LONG_PICK, entry_type=OrderType.MARKET)
LIMIT_PICK = replace(SHORT_PICK, entry=D("100.50"), stop=D("101"), quantity=D(100), entry_type=OrderType.LIMIT)
CANCELED = OrderStatus.CANCELED


@pytest.fixture(params=["direct", "janus"])
def rig(request: pytest.FixtureRequest, tmp_path: Path) -> Iterator[LiveRig]:
    rig = LiveRig(tmp_path)
    rig.broker.account = replace(rig.broker.account, cash=D(25000), buying_power=D(50000))
    ledger = behind_janus(rig, tmp_path) if request.param == "janus" else None
    yield rig
    if ledger is not None:
        ledger.close()


@pytest.fixture
def small(rig: LiveRig) -> Pick:
    """The limit entry, small enough for the slice of Janus."""
    return replace(LIMIT_PICK, quantity=D(50))


def _check_at(rig: LiveRig, minute: int) -> None:
    """The check of this minute after 09:00, as the strategy makes it."""
    rig.clock.advance((et(2026, 9, 1, 9, minute) - rig.clock.now()).total_seconds())
    rig.desk.reconcile()
    if minute >= 40:
        rig.desk.cancel_late_entries()
    rig.deliver()


def _entry(rig: LiveRig) -> Order:
    return next(order for order in rig.broker.submitted if order.intent is OrderIntent.OPEN)


def _lose_answer(rig: LiveRig) -> None:
    rig.broker.lose_answer = lambda order: BrokerError("timed out") if order.intent is OrderIntent.OPEN else None


def _fill_at_venue(rig: LiveRig, quantity: D) -> None:
    """Fill the entry whose answer was lost, or a part of it: no event."""
    [remote] = rig.broker.remote_orders.values()
    remote.status = OrderStatus.FILL if quantity == remote.quantity else OrderStatus.PARTIAL_FILL
    remote.filled_quantity, remote.avg_fill_price = quantity, D(100)
    rig.broker.move(_entry(rig), quantity)


def _hide_orders(rig: LiveRig) -> Callable[[], None]:
    """The broker's list of orders is empty until the function returned is called."""
    pull_orders = rig.broker.pull_orders
    rig.broker.pull_orders = lambda limit=100: []

    def show() -> None:
        rig.broker.pull_orders = pull_orders

    return show


# --- market entries ----------------------------------------------------------------------


def test_a_market_pick_sends_a_market_entry_and_its_stop_after_the_fill(rig: LiveRig) -> None:
    rig.desk.enter([MARKET_PICK])
    entry, stop = rig.broker.submitted
    assert (entry.order_type, entry.side, entry.quantity, entry.stop_price, entry.limit_price, entry.intent) == (OrderType.MARKET, BUY, D(4), None, None, OrderIntent.OPEN)
    assert (stop.order_type, stop.side, stop.quantity, stop.stop_price, stop.intent) == (OrderType.STOP, SELL, D(4), D("100.5"), OrderIntent.CLOSE)
    trade = rig.trade("AAA")
    assert (trade.entry_level, trade.entry_price) == (D(101), D(100))


@pytest.mark.parametrize("shows_at", [36, 41])
def test_a_lost_market_entry_that_was_accepted_gets_its_stop(rig: LiveRig, shows_at: int) -> None:
    _lose_answer(rig)
    show = _hide_orders(rig)
    rig.desk.enter([MARKET_PICK])
    for minute in range(36, shows_at):
        _check_at(rig, minute)
    _fill_at_venue(rig, D(4))
    show()
    _check_at(rig, shows_at)
    assert [(stop.side, stop.quantity, stop.stop_price) for stop in rig.stops()] == [(SELL, D(4), D("100.5"))]
    assert rig.trade("AAA").entry_price == D(100)


def test_a_market_entry_without_a_fill_is_cancelled_at_the_deadline(rig: LiveRig) -> None:
    rig.broker.fills_markets = False
    rig.desk.enter([MARKET_PICK])
    _check_at(rig, 39)
    assert rig.broker.canceled == []
    _check_at(rig, 40)
    assert _entry(rig).status is CANCELED and rig.desk.trades == {}


def test_a_lost_market_entry_that_shows_after_the_deadline_without_a_fill_is_cancelled(rig: LiveRig) -> None:
    _lose_answer(rig)
    show = _hide_orders(rig)
    rig.desk.enter([MARKET_PICK])
    for minute in range(36, 41):
        _check_at(rig, minute)
    show()
    _check_at(rig, 41)
    assert rig.broker.canceled == [_entry(rig)] and rig.stops() == []


@pytest.mark.parametrize("stopped", [False, True])
def test_an_exit_closes_the_positions_before_it_looks_for_a_lost_entry_for_a_bounded_time(rig: LiveRig, stopped: bool) -> None:
    rig.desk.enter([replace(MARKET_PICK, symbol="BBB")])
    _lose_answer(rig)
    _hide_orders(rig)
    rig.desk.enter([MARKET_PICK])
    _check_at(rig, 37)
    closed_at = []
    rig.clock.on_wait = lambda: closed_at.append(rig.clock.now()) if not rig.broker.positions else None
    if stopped:
        rig.strategy.stop()
    rig.desk.flatten(CLOSE)
    assert rig.broker.positions == [] and rig.desk.trades == {}
    assert closed_at[0] == et(2026, 9, 1, 9, 37)
    assert rig.clock.now() == et(2026, 9, 1, 9, 45)


def test_an_entry_interrupted_before_its_answer_is_looked_for_as_long_as_a_lost_one(rig: LiveRig) -> None:
    """Accepted and filled, then a Ctrl-C: the broker's list shows it 30 seconds later."""
    rig.broker.lose_answer = lambda order: KeyboardInterrupt() if order.intent is OrderIntent.OPEN else None
    show = _hide_orders(rig)
    with pytest.raises(KeyboardInterrupt):
        rig.desk.enter([MARKET_PICK])
    _fill_at_venue(rig, D(4))
    rig.clock.on_wait = lambda: show() if rig.clock.now() >= et(2026, 9, 1, 9, 35, 30) else None
    rig.desk.flatten(CLOSE, interrupted=True)
    assert [(close.side, close.quantity) for close in rig.markets()[1:]] == [(SELL, D(4))]
    assert rig.broker.positions == [] and rig.desk.trades == {}


# --- limit entries -------------------------------------------------------------------------


def test_a_limit_pick_sends_a_limit_entry(rig: LiveRig, small: Pick) -> None:
    rig.desk.enter([small])
    entry = _entry(rig)
    assert (entry.order_type, entry.side, entry.quantity, entry.limit_price, entry.stop_price) == (OrderType.LIMIT, SELL, D(50), D("100.50"), None)


def test_a_limit_entry_without_a_fill_is_cancelled_at_the_deadline(rig: LiveRig, small: Pick) -> None:
    rig.desk.enter([small])
    _check_at(rig, 39)
    assert rig.broker.canceled == [] and list(rig.desk.trades) == ["BBB"]
    _check_at(rig, 40)
    assert _entry(rig).status is CANCELED and rig.desk.trades == {}
    _check_at(rig, 41)
    assert len(rig.broker.canceled) == 1 and len(rig.broker.submitted) == 1


def test_a_stop_entry_still_works_after_the_deadline(rig: LiveRig) -> None:
    rig.desk.enter([LONG_PICK])
    _check_at(rig, 40)
    assert rig.broker.canceled == [] and list(rig.desk.trades) == ["AAA"]


@pytest.mark.parametrize("minute", [37, 40])
def test_a_partly_filled_limit_keeps_its_shares_with_a_stop(rig: LiveRig, small: Pick, minute: int) -> None:
    rig.desk.enter([small])
    rig.broker.fill(_entry(rig), D("100.50"), D(20))
    rig.deliver()
    assert rig.stops() == []
    _check_at(rig, minute)
    assert _entry(rig).status is CANCELED and len(rig.broker.canceled) == 1
    assert [(stop.side, stop.quantity, stop.stop_price) for stop in rig.stops()] == [(BUY, D(20), D(101))]


@pytest.mark.parametrize("filled", [D(20), D(50)])
def test_a_fill_during_the_late_cancel_is_protected(rig: LiveRig, small: Pick, filled: D) -> None:
    rig.broker.confirms_cancels = False
    rig.desk.enter([small])
    entry = _entry(rig)

    def fill_then_end() -> None:
        if entry not in rig.broker.pending_cancels:
            return
        rig.broker.fill(entry, D("100.50"), filled)
        if filled < D(50):
            rig.broker.confirm_cancel(entry)

    rig.clock.on_wait = fill_then_end
    _check_at(rig, 40)
    _check_at(rig, 41)
    assert [(stop.side, stop.quantity) for stop in rig.stops()] == [(BUY, filled)]
    assert rig.broker.canceled == [entry]
    assert [order for order in rig.broker.submitted if order.intent is OrderIntent.OPEN] == [entry]


def test_a_partial_fill_cancelled_by_the_check_is_not_cancelled_twice_at_the_deadline(rig: LiveRig, small: Pick) -> None:
    rig.broker.confirms_cancels = False
    rig.desk.enter([small])
    rig.broker.fill(_entry(rig), D("100.50"), D(20))
    _check_at(rig, 40)
    assert len(rig.broker.canceled) == 1


def test_a_late_cancel_without_its_event_is_not_sent_again_while_the_broker_shows_it_cancelled(rig: LiveRig, small: Pick) -> None:
    rig.broker.confirms_cancels = False
    rig.desk.enter([small])
    for minute in (40, 41, 42):
        _check_at(rig, minute)
    assert len(rig.broker.canceled) == 1


def test_a_late_cancel_under_way_is_asked_for_again_only_after_a_minute(rig: LiveRig, small: Pick) -> None:
    rig.broker.confirms_cancels = False
    rig.desk.enter([small])
    _check_at(rig, 40)
    rig.broker.remote_orders[_entry(rig).identifier].status = OrderStatus.CANCELLING  # as Tastytrade shows it
    rig.clock.advance(30)
    rig.desk.reconcile()
    rig.desk.cancel_late_entries()
    assert len(rig.broker.canceled) == 1
    rig.clock.advance(30)
    rig.desk.reconcile()
    rig.desk.cancel_late_entries()
    assert len(rig.broker.canceled) == 2


def test_a_limit_whose_late_cancel_was_rejected_is_cancelled_again(rig: LiveRig, small: Pick) -> None:
    rig.broker.confirms_cancels = False
    rig.desk.enter([small])
    _check_at(rig, 40)
    rig.broker.reject_cancel(_entry(rig))
    rig.broker.confirms_cancels = True
    _check_at(rig, 41)
    assert _entry(rig).status is CANCELED and rig.desk.trades == {}


def test_a_refused_late_cancel_does_not_keep_the_other_limits_alive(rig: LiveRig, small: Pick) -> None:
    cancel = rig.broker.cancel_order

    def refuse_bbb(order: Order) -> None:
        if order.asset.symbol == "BBB":
            raise BrokerError("busy")
        cancel(order)

    rig.broker.cancel_order = refuse_bbb
    rig.desk.enter([replace(small, quantity=D(20)), replace(small, symbol="AAA", quantity=D(20))])
    _check_at(rig, 40)
    assert list(rig.desk.trades) == ["BBB"]
    rig.broker.cancel_order = cancel
    _check_at(rig, 41)
    assert rig.desk.trades == {}


@pytest.mark.parametrize("filled", [D(0), D(20)])
@pytest.mark.parametrize("shows_at", [40, 41, 44])
def test_a_lost_limit_entry_that_shows_after_the_deadline_is_cancelled(rig: LiveRig, small: Pick, shows_at: int, filled: D) -> None:
    _lose_answer(rig)
    show = _hide_orders(rig)
    rig.desk.enter([small])
    for minute in range(36, shows_at):
        _check_at(rig, minute)
    if filled:
        _fill_at_venue(rig, filled)
    cancel = rig.broker.cancel_order

    def cancel_at_venue(order: Order) -> None:
        cancel(order)
        rig.broker.remote_orders[order.identifier].status = CANCELED

    rig.broker.cancel_order = cancel_at_venue
    show()
    _check_at(rig, shows_at)
    _check_at(rig, shows_at + 1)
    assert rig.broker.canceled == [_entry(rig)]
    assert [(stop.side, stop.quantity, stop.stop_price) for stop in rig.stops()] == ([(BUY, D(20), D(101))] if filled else [])


@pytest.mark.parametrize("entry_type", [OrderType.MARKET, OrderType.LIMIT])
def test_an_entry_not_found_in_10_minutes_is_forgotten_with_an_error(rig: LiveRig, small: Pick, caplog: pytest.LogCaptureFixture, entry_type: OrderType) -> None:
    rig.broker.refuse = lambda order: BrokerError("connection lost")
    rig.desk.enter([replace(small, entry_type=entry_type)])
    caplog.clear()
    _check_at(rig, 44)
    assert len(rig.desk._unanswered) == 1 and _errors(caplog) == []
    _check_at(rig, 45)
    assert len(rig.desk._unanswered) == 0
    [error] = _errors(caplog)
    assert "BBB" in error and "check the account" in error


def test_a_stop_entry_that_never_arrived_is_forgotten_without_a_word(rig: LiveRig, caplog: pytest.LogCaptureFixture) -> None:
    rig.broker.refuse = lambda order: BrokerError("connection lost")
    rig.desk.enter([LONG_PICK])
    caplog.clear()
    _check_at(rig, 36)
    assert len(rig.desk._unanswered) == 0 and _errors(caplog) == []


def _restart(rig: LiveRig, folder: Path) -> LiveRig:
    """Another process with what the file holds, on the same venue."""
    state = OpeningState()
    rig.desk.write_to(state)
    path = folder / "state.json"
    assert atomic_write_json(path, encode_state(state), log=rig.strategy._log)
    after = LiveRig(folder, now=rig.clock.now())
    after.broker.positions, after.broker.remote_orders = rig.broker.positions, rig.broker.remote_orders
    for order in rig.broker.tracker.get_active_orders():
        after.broker.tracker.track_unprocessed(replace(order, intent=None, transactions=[], status=OrderStatus.NEW))
    after.desk.restore(load_state(path, "orb"))
    return after


@pytest.mark.parametrize("answered", [True, False])
def test_a_restart_finds_a_working_limit_and_cancels_it_at_the_deadline(tmp_path: Path, answered: bool) -> None:
    rig = LiveRig(tmp_path)
    if not answered:
        _lose_answer(rig)
    rig.desk.enter([replace(LIMIT_PICK, quantity=D(50))])
    after = _restart(rig, tmp_path)
    if not answered:
        [sent] = after.desk._unanswered.orders
        assert (sent.order.limit_price, sent.pick) == (D("100.50"), replace(LIMIT_PICK, quantity=D(50)))
    _check_at(after, 39)
    assert after.broker.canceled == [] and after.trade("BBB").entry_type is OrderType.LIMIT
    _check_at(after, 43)
    assert [order.asset.symbol for order in after.broker.canceled] == ["BBB"]


# --- a backtest ------------------------------------------------------------------------------


def test_market_and_limit_entries_fill_and_get_their_stop_in_a_backtest(tmp_path: Path) -> None:
    rises = (100.0, 100.8, 100.0, 100.6, 1000.0)
    rig = BacktestRig(tmp_path, {"AAA": [FLAT] * 3, "BBB": [FLAT, rises, rises]})
    rig.desk.enter([MARKET_PICK, replace(LIMIT_PICK, quantity=D(4))])
    rig.minutes()
    assert [(o.asset.symbol, o.side, o.order_type, o.quantity) for o in rig.broker.tracker.get_active_orders()] == [("AAA", SELL, OrderType.STOP, D(4)), ("BBB", BUY, OrderType.STOP, D(4))]
    assert rig.trade("BBB").entry_price == D("100.50")
    rig.desk.cancel_late_entries()  # both stops stay
    assert len(rig.broker.tracker.get_active_orders()) == 2
    rig.desk.flatten(CLOSE)


class OneLimit(OpeningStrategy):
    """Buys 3 AAA at 99 or below, whatever the candidates, and notes how long it sleeps."""

    entry_type = OrderType.LIMIT

    def initialize(self) -> None:
        super().initialize()
        self.slept: list[float] = []

    def sleep(self, seconds: float) -> None:
        self.slept.append(seconds)
        super().sleep(seconds)

    def choose(self, candidates: Mapping[str, Candidate], previous_day: date) -> list[Pick]:
        return [Pick("AAA", LONG_PICK.side, D(99), D(97), D(3), 3.0, 2.0, self.entry_type)]


class OneStop(OneLimit):
    """The same with a stop entry."""

    entry_type = OrderType.STOP


@pytest.mark.parametrize(("reached_at", "trades"), [("09:40", [("AAA", "buy", "03-15 09:40", 3), ("AAA", "sell", "03-15 15:56", 3)]), ("09:41", []), ("09:45", [])])
def test_a_backtest_cancels_the_limit_at_0940(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, reached_at: str, trades: list[tuple[str, str, str, int]]) -> None:
    rig = Rig(tmp_path, monkeypatch)
    rig.trade_a_and_b(DAY)
    rig.market.minutes[("AAA", DAY)] = {**A_MINUTES, reached_at: (100.0, 100.5, 98.0, 100.0, 500.0)}
    result = rig.run(strategy=OneLimit)
    assert [trade[:4] for trade in _trades(result)] == trades


def test_a_backtest_day_without_a_limit_does_not_sleep(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    rig = Rig(tmp_path, monkeypatch)
    rig.trade_a_and_b(DAY)
    rig.run(strategy=OneStop)
    assert isinstance(rig.strategy, OneStop) and rig.strategy.slept == []
