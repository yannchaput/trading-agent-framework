"""ORB on Tastytrade: whole days through the real `TastytradeBroker`, on an in-memory venue that follows Tastytrade's documented rules."""

from __future__ import annotations

import copy
import json
import logging
from collections.abc import Callable, Iterator
from datetime import datetime, timedelta
from decimal import Decimal as D
from pathlib import Path
from typing import Any

import pytest
from tests.fakes import FakeStockHistoricalDataClient, FakeTastytradeSession, make_alpaca_trade, make_tt_fill, make_tt_order, make_tt_position
from tests.strategies.orb.test_orb_live import Killed, LiveDay, ScriptedClock, _logged, end_processes
from tests.strategies.orb.test_orb_strategy import DAY, _at

from trading_agent_framework.brokers.alpaca.data import AlpacaMarketData
from trading_agent_framework.brokers.tastytrade.broker import TastytradeBroker
from trading_agent_framework.brokers.tastytrade.client import TastytradeHTTPError
from trading_agent_framework.utils.errors import BrokerError, BrokerUncertainError
from trading_agent_strategies.orb import OrbStrategy

ACCOUNT = "5WT00001"
ROOT = f"/accounts/{ACCOUNT}"
ORDERS = f"{ROOT}/orders"
PRICES = {"AAA": 100.0, "BBB": 50.0, "SPY": 600.0}
ARRIVING, WORKING, CANCELLING = "Routed", "Live", "Cancel Requested"
OPEN_STATUSES = (ARRIVING, WORKING, CANCELLING)

ACTIONS = {"AAA": ("Buy to Open", "Sell to Close"), "BBB": ("Sell to Open", "Buy to Close")}

Body = dict[str, Any]


class TastytradeVenue(FakeTastytradeSession):
    """The account at Tastytrade: REST answers and stream messages. It outlives the processes of the strategy.

    What the tests change: how long things take (seconds), what becomes of a POST, and which messages are lost.
    """

    def __init__(self) -> None:
        super().__init__()
        self.orders: dict[int, Body] = {}
        self.positions: dict[str, D] = {}  # signed shares
        self._shown: dict[str, D] = {}  # as the positions endpoint gives them
        self.sent: list[tuple[datetime, Body]] = []  # every order that reached Tastytrade, or was lost on its way
        self.reversed: list[str] = []  # orders that Tastytrade made opening ones, and positions taken across zero
        self.not_borrowable: set[str] = set()
        self.arrival, self.cancelling, self.listing, self.settling = 0.2, 0.2, 0.0, 0.0  # until an order works, is cancelled, is listed; until a fill shows in the positions
        self.rest_shows: float | None = 1.0  # when the fills an order was `Filled` without show; None: never
        self.fate: Callable[[Body], str | None] = lambda body: None  # "accepted" or "lost": the POST times out; "refused": a 422
        self.fails: Callable[[str, str], bool] = lambda method, path: False  # a GET that fails, or a DELETE without an answer
        self.message_delay: Callable[[Body], float | None] = lambda order: 0.0  # None: the message is lost
        self.took: Callable[[], float] = lambda: 0.0  # how long a request takes
        self.stream: Callable[[Body], object] | None = None  # the process that listens
        self.pending: list[tuple[datetime, int, Callable[[], None]]] = []
        self._listed_at: dict[int, datetime] = {}
        self._count = 0

    # --- time ---

    def connect(self, clock: ScriptedClock) -> None:
        """A new process: what it did not hear is lost, what was to happen still does."""
        self.clock, self.stream = clock, None
        self.run_due()
        for moment, _, _ in self.pending:
            clock.at(moment, self.run_due)

    def later(self, seconds: float, action: Callable[[], None]) -> None:
        self._count += 1
        moment = self.clock.now() + timedelta(seconds=seconds)
        self.pending.append((moment, self._count, action))
        self.clock.at(moment, self.run_due)

    def run_due(self) -> None:
        while due := [item for item in self.pending if item[0] <= self.clock.now()]:
            first = min(due, key=lambda item: item[:2])
            self.pending.remove(first)
            first[2]()

    # --- the market's side ---

    def tell(self, order: Body) -> None:
        """The stream message of an order as it is now."""
        message = copy.deepcopy(order)
        delay = self.message_delay(message)
        if delay == 0:
            self._deliver(message)
        elif delay is not None:
            self.later(delay, lambda: self._deliver(message))

    def _deliver(self, message: Body) -> None:
        if self.stream is not None:
            self.stream(message)

    def find(self, symbol: str, kind: str, effect: str = "") -> Body:
        """The last order of this type that Tastytrade has for the stock; `effect` is Open or Close."""
        return [order for order in self.orders.values() if (leg := order["legs"][0])["symbol"] == symbol and order["order-type"] == kind and leg["action"].endswith(effect)][-1]

    def fill(self, order: Body, quantity: D | None = None, *, shows: D | None = None) -> None:
        """Fill `quantity` shares (default: the rest); an order that is complete is `Filled` at once, even when only `shows` of them are in its legs yet."""
        if order["status"] not in (WORKING, CANCELLING):
            return
        leg = order["legs"][0]
        rest = D(leg["remaining-quantity"])
        quantity = min(quantity or rest, rest)
        symbol, action = leg["symbol"], leg["action"]
        old = self.positions.get(symbol, D(0))
        new = old + (quantity if action.startswith("Buy") else -quantity)
        if old * new < 0 or (action.endswith("Close") and abs(new) > abs(old)):
            self.reversed.append(f"{action} {quantity} {symbol} with {old}")
        self.positions[symbol] = new
        self.later(self.settling, lambda: self._shown.update({symbol: new}))
        leg["remaining-quantity"] = str(rest - quantity)
        if rest == quantity:
            order["status"] = "Filled"
        price = str(order.get("stop-trigger") or PRICES[symbol])
        shown = quantity if shows is None else shows
        self._show_fill(order, shown, price)
        if shown < quantity and self.rest_shows is not None:
            self.later(self.rest_shows, lambda: self._show_fill(order, quantity - shown, price))

    def _show_fill(self, order: Body, quantity: D, price: str) -> None:
        self._count += 1
        order["legs"][0]["fills"].append(make_tt_fill(f"f{self._count}", str(quantity), price))
        self.tell(order)

    def _arrive(self, order: Body) -> None:
        if order["status"] != ARRIVING:
            return
        leg = order["legs"][0]
        if leg["action"].endswith("Close") and self._free(leg, order) < D(leg["quantity"]):
            order["status"], order["reject-reason"] = "Rejected", "closing_with_no_position_error"
            self.tell(order)
            return
        order["status"] = WORKING
        self.tell(order)
        if order["order-type"] == "Market":
            self.fill(order)

    def _confirm_cancel(self, order: Body) -> None:
        if order["status"] == CANCELLING:
            order["status"] = "Cancelled"
            self.tell(order)

    def _free(self, leg: Body, but: Body | None = None) -> D:
        """Shares a closing order on this leg's side may close: those held that no working order closes."""
        held = self.positions.get(leg["symbol"], D(0)) * (-1 if leg["action"].startswith("Buy") else 1)
        closing = [other["legs"][0] for other in self.orders.values() if other is not but and other["status"] in OPEN_STATUSES]
        return held - sum((D(one["remaining-quantity"]) for one in closing if (one["symbol"], one["action"]) == (leg["symbol"], leg["action"])), D(0))

    # --- REST ---

    def _answer(self, method: str, path: str, json: Any = None, params: Any = None) -> Any:
        self.calls.append((method, path, json, params))
        self.clock.advance(self.took())
        self.run_due()
        if method == "GET" and self.fails(method, path):
            raise BrokerError(f"Tastytrade GET {path} failed")
        if method == "POST":
            return self._post(json) if path == ORDERS else {}
        if method == "DELETE":
            return self._delete(int(path.rsplit("/", 1)[1]), lost=self.fails(method, path))
        return copy.deepcopy(self._get(path))

    def _get(self, path: str) -> Body:
        if path.startswith("/instruments/equities/"):
            symbol = path.rsplit("/", 1)[1]
            return {"symbol": symbol, "active": True, "lendability": "Locate Required" if symbol in self.not_borrowable else "Easy To Borrow"}
        listed = [order for number, order in reversed(self.orders.items()) if self._listed_at[number] <= self.clock.now()]
        if path == ORDERS:
            return {"items": listed}
        if path == f"{ORDERS}/live":
            return {"items": [order for order in listed if order["status"] in OPEN_STATUSES]}
        if path.startswith(f"{ORDERS}/") and (order := self.orders.get(int(path.rsplit("/", 1)[1]))) is not None:
            return order
        if path == f"{ROOT}/positions":
            return {"items": [make_tt_position(symbol=symbol, quantity=str(abs(held)), direction="Long" if held > 0 else "Short") for symbol, held in self._shown.items() if held]}
        if path == f"{ROOT}/balances":
            return {"cash-balance": "25000", "net-liquidating-value": "25000", "equity-buying-power": "50000"}
        if path == f"{ROOT}/trading-status":
            return {}
        raise TastytradeHTTPError(404, f"Tastytrade GET {path}: 404 not_found")

    def _post(self, body: Body) -> Body:
        self.sent.append((self.clock.now(), body))
        fate = self.fate(body)
        if fate == "refused":
            raise TastytradeHTTPError(422, "422 stop_price_already_passed")
        if fate != "lost":
            placed = self._place(body)
            if fate is None:
                return {"order": copy.deepcopy(placed)}
        self.clock.advance(10)
        self.run_due()
        raise BrokerUncertainError("Tastytrade POST timed out")

    def _place(self, body: Body) -> Body:
        leg = body["legs"][0]
        symbol, action = leg["symbol"], leg["action"]
        held = self.positions.get(symbol, D(0))
        if action.endswith("Close"):
            if held * (-1 if action.startswith("Buy") else 1) <= 0:
                if body.get("advanced-instructions", {}).get("strict-position-effect-validation"):
                    raise TastytradeHTTPError(422, "422 closing_with_no_position_error")
                self.reversed.append(f"{action} {symbol} was made an opening order")
            elif self._free(leg) < D(leg["quantity"]):
                raise TastytradeHTTPError(422, "422 cannot_close_against_more_than_existing_position")
        elif held * (1 if action.startswith("Buy") else -1) < 0:
            self.reversed.append(f"{action} {symbol} against {held}")
        number = 1001 + len(self.orders)
        extra = {key: body[key] for key in ("order-type", "stop-trigger", "price", "price-effect") if key in body}
        order = make_tt_order(order_id=number, status=ARRIVING, action=action, symbol=symbol, quantity=leg["quantity"], external=body["external-identifier"], **extra)
        self.orders[number] = order
        self._listed_at[number] = self.clock.now() + timedelta(seconds=self.listing)
        self.later(self.arrival, lambda: self._arrive(order))
        return order

    def _delete(self, number: int, *, lost: bool) -> Body:
        order = self.orders[number]
        if order["status"] != WORKING:
            raise TastytradeHTTPError(422, f"422 cannot_update_order: the order is {order['status']}")
        order["status"] = CANCELLING
        self.tell(order)
        self.later(self.cancelling, lambda: self._confirm_cancel(order))
        if lost:
            raise BrokerUncertainError("Tastytrade DELETE timed out")
        return copy.deepcopy(order)


class TastytradeDay(LiveDay):
    """`LiveDay` with Tastytrade as the broker: AAA is picked long at 101 and BBB short at 49, those of them that are listed."""

    def __init__(self, folder: Path, monkeypatch: pytest.MonkeyPatch, *symbols: str) -> None:
        super().__init__(folder, monkeypatch)
        self.set_list(*symbols)
        self.breakouts(DAY)
        self.account = TastytradeVenue()
        self.symbol = symbols[0]
        self.opens, self.closes = ACTIONS[self.symbol]

    def start(self, at: datetime) -> OrbStrategy:
        """A new process at this time; the account keeps its positions and orders."""
        self.new_clock(at)
        self.account.connect(self.clock)
        prices = FakeStockHistoricalDataClient()
        prices.trades = {symbol: make_alpaca_trade(symbol, price) for symbol, price in PRICES.items()}
        data = AlpacaMarketData(prices, self.trading)
        broker = TastytradeBroker("orb", self.account, account_number=ACCOUNT, streamer_url="wss://none", market_data=data, clock=self.clock, is_paper=False, sleep=self.clock.advance)
        broker.allow_short = True
        broker.start_stream = lambda: setattr(self.account, "stream", broker._events.apply)
        return self.launch(broker)

    def fills_at(self, moment: str, symbol: str | None = None, effect: str = "Open", shows: D | None = None) -> None:
        """The stock's stop order of this effect fills then."""
        self.clock.at(_at(DAY, moment), lambda: self.account.fill(self.account.find(symbol or self.symbol, "Stop", effect), shows=shows))

    def requests(self) -> list[tuple[str, str, str]]:
        """Every order sent: when, its type and its action."""
        return [(f"{moment:%H:%M}", body["order-type"], body["legs"][0]["action"]) for moment, body in self.account.sent]

    def booked(self) -> list[tuple[str, D, str]]:
        """The desk's log of closed trades: symbol, shares and reason."""
        rows = [json.loads(line) for path in self.folder.rglob("trades.jsonl") for line in path.read_text().splitlines()]
        return [(row["symbol"], D(row["quantity"]), row["exit_reason"]) for row in rows]

    def shares(self, symbol: str | None = None) -> D:
        """The shares of the stock's entry."""
        return next(D(body["legs"][0]["quantity"]) for _, body in self.account.sent if body["legs"][0]["symbol"] == (symbol or self.symbol))

    def ends_flat(self) -> None:
        """Nothing is held or at work, nothing was reversed, and the desk knows it."""
        assert self.account.reversed == []
        assert not any(self.account.positions.values())
        assert not [order for order in self.account.orders.values() if order["status"] in OPEN_STATUSES]
        assert self.strategy.desk.trades == {} and len(self.strategy.desk._unanswered) == 0


@pytest.fixture(autouse=True)
def _around_each_test(caplog: pytest.LogCaptureFixture) -> Iterator[None]:
    caplog.set_level(logging.INFO)
    yield
    end_processes()


@pytest.fixture(params=["AAA", "BBB"], ids=["long", "short"])
def one(request: pytest.FixtureRequest, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> TastytradeDay:
    """A day with one trade, long or short, about to start."""
    day = TastytradeDay(tmp_path, monkeypatch, request.param)
    day.start(_at(DAY, "08:00"))
    return day


@pytest.fixture
def both(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> TastytradeDay:
    """A day with a long and a short, about to start."""
    day = TastytradeDay(tmp_path, monkeypatch, "AAA", "BBB")
    day.start(_at(DAY, "08:00"))
    return day


# --- a day without trouble -------------------------------------------------------------


def test_a_whole_day(one: TastytradeDay, caplog: pytest.LogCaptureFixture) -> None:
    one.fills_at("09:50")
    one.strategy.executor.run()
    assert one.requests() == [("09:35", "Stop", one.opens), ("09:50", "Stop", one.closes), ("15:55", "Market", one.closes)]
    assert ["advanced-instructions" in body for _, body in one.account.sent] == [False, True, True]
    assert one.booked() == [(one.symbol, one.shares(), "close")]
    assert _logged(caplog) == []
    one.ends_flat()


def test_only_a_short_needs_a_stock_that_can_be_borrowed(both: TastytradeDay) -> None:
    both.account.not_borrowable = {"AAA", "BBB"}
    both.strategy.executor.run()
    assert both.requests() == [("09:35", "Stop", "Buy to Open")]


# --- the cancel of the stop at the exit --------------------------------------------------


def test_no_close_leaves_before_the_exchange_confirms_the_cancel_of_the_stop(one: TastytradeDay) -> None:
    one.fills_at("09:50")
    one.account.cancelling = 10
    one.strategy.executor.run()
    [close] = [moment for moment, body in one.account.sent if body["order-type"] == "Market"]
    confirmed = _at(DAY, "15:55") + timedelta(seconds=10)
    assert confirmed <= close <= confirmed + timedelta(seconds=5)
    one.ends_flat()


@pytest.mark.parametrize("told", [True, False], ids=["told by the stream", "message lost"])
@pytest.mark.parametrize("filled", [True, False], ids=["the stop", "the entry"])
def test_a_slow_cancel_is_asked_for_once(one: TastytradeDay, filled: bool, told: bool, caplog: pytest.LogCaptureFixture) -> None:
    if filled:
        one.fills_at("09:50")
    if not told:
        one.account.message_delay = lambda order: None if order["status"] == CANCELLING else 0.0
    one.account.cancelling = 10
    one.strategy.executor.run()
    assert len([path for method, path, _, _ in one.account.calls if method == "DELETE"]) == 1
    assert not [record.getMessage() for record in caplog.records if record.levelno >= logging.ERROR]
    one.ends_flat()


def test_a_cancel_that_never_ends_is_asked_for_again_every_minute(one: TastytradeDay, monkeypatch: pytest.MonkeyPatch) -> None:
    one.fills_at("09:50")
    one.account.cancelling = 10**6
    asked: list[datetime] = []
    delete = one.account._delete

    def noted(number: int, *, lost: bool) -> Body:
        asked.append(one.clock.now())
        return delete(number, lost=lost)

    monkeypatch.setattr(one.account, "_delete", noted)
    one.strategy.executor.run()
    gaps = [later - earlier for earlier, later in zip(asked, asked[1:], strict=False)]
    assert len(asked) >= 4
    assert all(timedelta(seconds=60) <= gap <= timedelta(seconds=70) for gap in gaps)
    assert [kind for _, kind, _ in one.requests()] == ["Stop", "Stop"]  # no close beside a stop that may work


def test_a_cancel_that_was_rejected_is_asked_for_again(one: TastytradeDay) -> None:
    """The stop is `Live` again two seconds after its cancel, although the last message said `Cancel Requested`."""
    one.fills_at("09:50")
    one.account.cancelling = 10

    def rejected() -> None:
        one.account.find(one.symbol, "Stop", "Close")["status"] = WORKING

    one.clock.at(_at(DAY, "15:55") + timedelta(seconds=2), rejected)
    one.strategy.executor.run()
    assert len([path for method, path, _, _ in one.account.calls if method == "DELETE"]) == 2
    one.ends_flat()


def test_a_stop_that_fills_while_it_is_cancelled_ends_the_trade(one: TastytradeDay) -> None:
    one.fills_at("09:50")
    one.account.cancelling = 10
    one.clock.at(_at(DAY, "15:55") + timedelta(seconds=1), lambda: one.account.fill(one.account.find(one.symbol, "Stop", "Close")))
    one.strategy.executor.run()
    assert [kind for _, kind, _ in one.requests()] == ["Stop", "Stop"]
    assert one.booked() == [(one.symbol, one.shares(), "stop")]
    one.ends_flat()


# --- a POST without an answer -------------------------------------------------------------


def _once(day: TastytradeDay, which: str, fate: str) -> None:
    """The first POST of the entry, the stop or the close times out."""
    kind, effect = {"entry": ("Stop", "Open"), "stop": ("Stop", "Close"), "close": ("Market", "Close")}[which]
    left = [fate]
    day.account.fate = lambda body: left.pop() if left and body["order-type"] == kind and body["legs"][0]["action"].endswith(effect) else None


@pytest.mark.parametrize("told_by", ["the stream", "the listing"])
@pytest.mark.parametrize("which", ["entry", "stop", "close"])
def test_an_order_accepted_without_an_answer_is_not_sent_twice(one: TastytradeDay, which: str, told_by: str) -> None:
    _once(one, which, "accepted")
    if told_by == "the stream":
        one.account.listing, one.account.message_delay = 100, lambda order: 15
    else:
        one.account.listing, one.account.message_delay = 15, lambda order: None
    one.fills_at("09:50")
    one.strategy.executor.run()
    assert [(kind, action) for _, kind, action in one.requests()] == [("Stop", one.opens), ("Stop", one.closes), ("Market", one.closes)]
    assert one.booked() == [(one.symbol, one.shares(), "close")]
    assert all(order.filled_quantity <= one.shares() for order in one.strategy.get_orders())
    one.ends_flat()


def test_an_entry_that_never_arrived_is_not_sent_again(one: TastytradeDay) -> None:
    _once(one, "entry", "lost")
    one.strategy.executor.run()
    assert len(one.requests()) == 1
    one.ends_flat()


@pytest.mark.parametrize(("which", "kind"), [("stop", "Stop"), ("close", "Market")])
def test_an_order_that_never_arrived_is_sent_again_once_the_broker_has_ruled_it_out(one: TastytradeDay, which: str, kind: str) -> None:
    _once(one, which, "lost")
    one.fills_at("09:50")
    one.strategy.executor.run()
    first, second = [moment for moment, body in one.account.sent if body["order-type"] == kind and body["legs"][0]["action"] == one.closes]
    assert timedelta(seconds=60) <= second - first <= timedelta(minutes=3)
    assert one.booked() == [(one.symbol, one.shares(), "close")]
    one.ends_flat()


def test_after_a_refused_stop_the_position_is_closed_at_once(one: TastytradeDay) -> None:
    _once(one, "stop", "refused")
    one.fills_at("09:50")
    one.strategy.executor.run()
    [stop_at] = [moment for moment, body in one.account.sent if body["order-type"] == "Stop" and body["legs"][0]["action"] == one.closes]
    [close_at] = [moment for moment, body in one.account.sent if body["order-type"] == "Market"]
    assert close_at - stop_at <= timedelta(seconds=5)
    assert one.booked() == [(one.symbol, one.shares(), "stop_refused")]
    one.ends_flat()


def test_an_order_without_an_answer_is_not_called_refused(one: TastytradeDay, caplog: pytest.LogCaptureFixture) -> None:
    """A stop that may be working must not make the desk close the trade."""
    _once(one, "stop", "accepted")
    one.account.listing, one.account.message_delay = 15, lambda order: None
    one.fills_at("09:50")
    one.strategy.executor.run()
    assert not [message for message in _logged(caplog) if "refused" in message]


@pytest.mark.parametrize(("moment", "kind"), [("09:50", "Stop"), ("15:55", "Market")])
def test_an_order_stopped_by_a_failed_read_before_it_left_is_sent_again_at_once(one: TastytradeDay, moment: str, kind: str) -> None:
    """The first read of the positions is the hook's or the exit's own, the second one checks the stop or the close."""
    reads: list[str] = []

    def fails(method: str, path: str) -> bool:
        if one.clock.now() >= _at(DAY, moment) and path.endswith("/positions"):
            reads.append(path)
        return len(reads) == 2 and path.endswith("/positions")

    one.account.fails = fails
    one.fills_at("09:50")
    one.strategy.executor.run()
    [sent_at] = [at for at, body in one.account.sent if body["order-type"] == kind and body["legs"][0]["action"] == one.closes]
    assert sent_at - _at(DAY, moment) <= timedelta(seconds=10)
    assert one.booked() == [(one.symbol, one.shares(), "close")]
    one.ends_flat()


@pytest.mark.parametrize("delay", [0.25, 0.3])
def test_a_position_that_shows_just_after_the_stop_was_checked_is_protected(one: TastytradeDay, delay: float) -> None:
    one.account.took, one.account.settling = lambda: 0.1, delay
    one.fills_at("09:50")
    one.strategy.executor.run()
    assert one.requests()[1:] == [("09:50", "Stop", one.closes), ("15:55", "Market", one.closes)]
    one.ends_flat()


# --- late fills ----------------------------------------------------------------------------


def test_an_entry_that_reads_filled_before_all_its_fills_is_protected_whole(one: TastytradeDay) -> None:
    one.fills_at("09:50", shows=D(5))
    one.strategy.executor.run()
    stops = [D(order["legs"][0]["quantity"]) for order in one.account.orders.values() if order["order-type"] == "Stop" and order["legs"][0]["action"] == one.closes]
    assert sum(stops) == one.shares() > 5
    one.ends_flat()


def test_an_entry_whose_fills_never_all_show_is_protected_whole(one: TastytradeDay) -> None:
    one.account.rest_shows = None
    one.fills_at("09:50", shows=D(5))
    one.strategy.executor.run()
    [stop] = [body for _, body in one.account.sent if body["order-type"] == "Stop" and body["legs"][0]["action"] == one.closes]
    assert D(stop["legs"][0]["quantity"]) == one.shares()
    assert one.booked() == [(one.symbol, one.shares(), "close")]
    one.ends_flat()


def _late_fill(day: TastytradeDay, moment: str) -> None:
    """Just before, seven shares are bought or sold; the entry reads as cancelled with six of them, the last one shows a second later."""
    just_before = _at(DAY, moment) - timedelta(seconds=0.5)
    day.clock.at(just_before, lambda: day.account.fill(day.account.find(day.symbol, "Stop", "Open"), D(7), shows=D(6)))


def test_a_fill_that_shows_after_the_cancel_of_the_entry_is_closed_too(one: TastytradeDay) -> None:
    _late_fill(one, "09:50")
    one.strategy.executor.run()
    assert one.booked() == [(one.symbol, D(7), "close")]
    one.ends_flat()


def test_a_fill_that_shows_after_the_trade_was_closed_is_an_error(one: TastytradeDay, caplog: pytest.LogCaptureFixture) -> None:
    """Nobody closes this share: the person must know of it."""
    _late_fill(one, "15:55")
    one.strategy.executor.run()
    assert one.booked() == [(one.symbol, D(6), "close")]
    [error] = [record.getMessage() for record in caplog.records if record.levelno == logging.ERROR]
    assert one.symbol in error and "check the position" in error


# --- a restart ------------------------------------------------------------------------------


def test_a_restart_follows_a_protected_short_and_a_working_entry(both: TastytradeDay) -> None:
    both.fills_at("09:50", "BBB")
    both.clock.at(_at(DAY, "10:30"), both.kill)
    with pytest.raises(Killed):
        both.strategy.executor.run()
    both.start(_at(DAY, "11:00"))
    both.fills_at("11:30", "AAA")
    both.strategy.executor.run()
    assert both.requests() == [
        ("09:35", "Stop", "Buy to Open"),
        ("09:35", "Stop", "Sell to Open"),
        ("09:50", "Stop", "Buy to Close"),
        ("11:30", "Stop", "Sell to Close"),
        ("15:55", "Market", "Sell to Close"),
        ("15:55", "Market", "Buy to Close"),
    ]
    assert sorted(both.booked()) == [("AAA", both.shares("AAA"), "close"), ("BBB", both.shares("BBB"), "close")]
    both.ends_flat()


@pytest.mark.parametrize("killed_after", ["entry", "stop"])
def test_an_order_the_list_does_not_show_yet_after_a_restart_has_not_ended(one: TastytradeDay, killed_after: str) -> None:
    """Without its Tastytrade id, a new process finds an order only in the list, where a new one can come late."""
    one.account.listing = 12
    sent_at = _at(DAY, "09:35") + timedelta(seconds=15) if killed_after == "entry" else _at(DAY, "09:50")
    one.fills_at("09:50")
    one.clock.at(sent_at + timedelta(seconds=4), one.kill)
    with pytest.raises(Killed):
        one.strategy.executor.run()
    one.start(sent_at + timedelta(seconds=6))
    one.fills_at("09:50")
    one.strategy.executor.run()
    assert [(kind, action) for _, kind, action in one.requests()] == [("Stop", one.opens), ("Stop", one.closes), ("Market", one.closes)]
    assert one.booked() == [(one.symbol, one.shares(), "close")]
    one.ends_flat()


def test_a_lost_order_of_an_earlier_process_is_followed_until_the_broker_has_ruled_it_out(one: TastytradeDay) -> None:
    """The list shows it 25 seconds after it was sent, when the desk alone would have forgotten it."""
    _once(one, "entry", "accepted")
    one.account.listing, one.account.message_delay = 25, lambda order: None
    sent_at = _at(DAY, "09:35") + timedelta(seconds=15)
    one.clock.at(sent_at + timedelta(seconds=11), one.kill)
    with pytest.raises(Killed):
        one.strategy.executor.run()
    one.start(sent_at + timedelta(seconds=22))
    one.fills_at("09:50")
    one.strategy.executor.run()
    assert one.booked() == [(one.symbol, one.shares(), "close")]
    one.ends_flat()
