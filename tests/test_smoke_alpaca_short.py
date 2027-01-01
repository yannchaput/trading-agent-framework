"""The cleanup of the short-selling smoke script, against fakes: the script itself is never run."""

from __future__ import annotations

import asyncio
import os
import signal
from datetime import UTC, datetime, timedelta
from decimal import Decimal as D
from types import SimpleNamespace

import pytest
from alpaca.trading.enums import OrderSide, OrderStatus, OrderType, PositionSide
from alpaca.trading.models import Order, Position
from alpaca.trading.requests import ClosePositionRequest, OrderRequest
from scripts.tests import smoke_alpaca_short as smoke
from tests.fakes import (
    FakeClock,
    FakeStockHistoricalDataClient,
    FakeTradingClient,
    et,
    make_alpaca_account,
    make_alpaca_account_configuration,
    make_alpaca_order,
    make_alpaca_position,
    make_alpaca_trade,
    make_api_error,
    make_session,
)

from trading_agent_framework.brokers.alpaca.broker import AlpacaBroker
from trading_agent_framework.brokers.alpaca.data import AlpacaMarketData
from trading_agent_framework.config.env import AlpacaCredentials
from trading_agent_framework.utils.errors import BrokerError


class _Account(FakeTradingClient):
    """A paper account left with an order and maybe a short on F, neither known to the script."""

    def __init__(self, *, order_status: str | None = "new", short: bool = True, close_fills: bool = True) -> None:
        super().__init__()
        self.orders_response = [] if order_status is None else [make_alpaca_order(symbol="F", status=order_status)]
        self.positions_response = [make_alpaca_position(symbol="F", qty="-1", side=PositionSide.SHORT)] if short else []
        self.close_position_response = make_alpaca_order(symbol="F")
        self.account_configuration_response = make_alpaca_account_configuration(no_shorting=False)
        self.close_fills = close_fills
        self.pending_reads = 3  # reads of a `pending_cancel` order before Alpaca reports it canceled
        self.closed_while: list[OrderStatus] = []

    def _end(self) -> None:
        self.orders_response = [o.model_copy(update={"status": OrderStatus.CANCELED}) for o in self.orders_response]

    def get_orders(self, filter: object = None) -> list[Order]:
        if any(o.status is OrderStatus.PENDING_CANCEL for o in self.orders_response):
            self.pending_reads -= 1
            if self.pending_reads < 0:
                self._end()
        return super().get_orders(filter)

    def cancel_order_by_id(self, order_id: str) -> None:
        if any(o.status is OrderStatus.PENDING_CANCEL for o in self.orders_response):
            raise make_api_error(422)
        super().cancel_order_by_id(order_id)
        self._end()

    def close_position(self, symbol_or_asset_id: str, close_options: ClosePositionRequest) -> Order:
        self.closed_while = [o.status for o in self.orders_response]
        response = super().close_position(symbol_or_asset_id, close_options)
        if self.close_fills:
            self.positions_response = []
        return response

    def get_all_positions(self) -> list[Position]:
        return self.positions_response


@pytest.fixture(autouse=True)
def _no_waiting(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(smoke, "WAIT_TIMEOUT_SECONDS", 0.05)
    monkeypatch.setattr(smoke, "POLL_INTERVAL_SECONDS", 0.0)


def _broker(client: FakeTradingClient) -> AlpacaBroker:
    """A broker that may short, with F's last trade at $10."""
    prices = FakeStockHistoricalDataClient()
    prices.trades = {"F": make_alpaca_trade("F", 10.0)}
    broker = AlpacaBroker("smoke-test", client, market_data=AlpacaMarketData(prices, client))
    broker.allow_short = True
    return broker


def _clean_up(client: _Account) -> bool:
    return smoke._clean_up(AlpacaBroker("smoke-test", client))


def test_cleanup_cancels_what_it_finds_then_closes_the_position() -> None:
    client = _Account()

    assert _clean_up(client) is True
    assert len(client.canceled) == 1
    assert client.closed_while == [OrderStatus.CANCELED]
    assert client.positions_response == []


def test_cleanup_waits_out_a_pending_cancel_before_closing() -> None:
    client = _Account(order_status="pending_cancel")

    assert _clean_up(client) is True
    assert client.closed_while == [OrderStatus.CANCELED]


def test_cleanup_fails_when_the_position_stays() -> None:
    assert _clean_up(_Account(close_fills=False)) is False


def test_cleanup_still_closes_when_the_orders_cannot_be_read() -> None:
    client = _Account()
    client.raises["get_orders"] = make_api_error(500)

    assert _clean_up(client) is False
    assert client.positions_response == []


def test_cleanup_confirms_the_position_when_the_close_is_refused() -> None:
    client = _Account()
    client.raises["close_position"] = make_api_error(403)

    assert _clean_up(client) is False


def _run_main(monkeypatch: pytest.MonkeyPatch, client: FakeTradingClient, *, at: tuple[int, int] = (10, 0)) -> int:
    creds = AlpacaCredentials(api_key="k", api_secret="s")

    def from_credentials(cls: type, name: str, **kwargs: object) -> AlpacaBroker:
        broker = _broker(client)
        broker.configure_account(no_shorting=False)
        return broker

    monkeypatch.setattr(smoke, "_load_credentials", lambda: creds)
    monkeypatch.setattr(smoke, "build_trading_client", lambda c: client)
    monkeypatch.setattr(smoke, "AlpacaMarketClock", lambda c: FakeClock(et(2026, 9, 1, *at), [make_session(et(2026, 9, 1).date())]))
    monkeypatch.setattr(AlpacaCredentials, "for_data", classmethod(lambda cls: creds))
    monkeypatch.setattr(AlpacaBroker, "from_credentials", classmethod(from_credentials))
    return smoke.main()


@pytest.mark.parametrize(("order_status", "short"), [("new", False), ("pending_cancel", False), (None, True)])
def test_shorting_is_switched_off_again_when_the_start_check_stops_the_run(monkeypatch: pytest.MonkeyPatch, order_status: str | None, short: bool) -> None:
    client = _Account(order_status=order_status, short=short)

    with pytest.raises(smoke.SmokeTestFailure, match="already holds"):
        _run_main(monkeypatch, client)

    assert client.set_account_configuration_calls[-1].no_shorting is True
    assert client.canceled == [] and client.close_position_calls == []  # what was there before the run is left alone


@pytest.mark.parametrize("close_fills", [True, False])
def test_shorting_is_switched_off_again_after_a_failed_trade(monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str], close_fills: bool) -> None:
    client = _Account(order_status=None, short=False, close_fills=close_fills)
    client.account_response = make_alpaca_account(shorting_enabled=True)
    client.assets["F"] = {"shortable": True, "borrow_status": "easy_to_borrow"}

    def submit_order(order_data: object) -> Order:
        client.positions_response = [make_alpaca_position(symbol="F", qty="-1", side=PositionSide.SHORT)]  # accepted, then timed out
        raise make_api_error(504)

    monkeypatch.setattr(client, "submit_order", submit_order)

    with pytest.raises(BrokerError):
        _run_main(monkeypatch, client)

    assert client.set_account_configuration_calls[-1].no_shorting is True
    assert len(client.close_position_calls) == 1
    assert ("F is still open on the paper account" in capsys.readouterr().out) is not close_fills


class _Venue(FakeTradingClient):
    """A paper account that fills market orders at once and takes `reads_to_cancel` reads to end a cancel."""

    def __init__(self, *, refuses: bool, reads_to_cancel: int) -> None:
        super().__init__()
        self.refuses, self.reads_to_cancel, self.first_reads = refuses, reads_to_cancel, reads_to_cancel
        self.account_response = make_alpaca_account(shorting_enabled=True)
        self.assets["F"] = {"shortable": True, "borrow_status": "easy_to_borrow"}
        self.account_configuration_response = make_alpaca_account_configuration(no_shorting=False)
        self.now = datetime(2026, 9, 1, 14, 0, tzinfo=UTC)
        self.orders: dict[str, Order] = {}
        self.held = D(0)
        self.activities = []
        self.error: BaseException = make_api_error(403)

    def submit_order(self, order_data: OrderRequest) -> Order:
        self.now += timedelta(seconds=1)
        self.submitted.append(order_data)
        pending = [order for order in self.orders.values() if order.status is OrderStatus.PENDING_CANCEL]
        if pending and self.refuses:
            raise self.error
        market = order_data.type is OrderType.MARKET
        assert order_data.side is not None and order_data.qty is not None
        order = make_alpaca_order(
            symbol="F",
            type=order_data.type,
            side=order_data.side,
            status="filled" if market else "new",
            submitted_at=self.now,
            limit_price=getattr(order_data, "limit_price", None),
            filled_avg_price="10" if market else None,
            filled_qty=str(order_data.qty) if market else "0",
        )
        self.orders[str(order.id)] = order
        if market:
            self.held += D(str(order_data.qty)) * (1 if order_data.side is OrderSide.BUY else -1)
            self.activities.insert(0, {"order_id": str(order.id), "side": "sell_short"})
            self.reads_to_cancel = self.first_reads  # of the next stop
        return order

    def cancel_order_by_id(self, order_id: str) -> None:
        self._set(order_id, status=OrderStatus.PENDING_CANCEL)
        if self.reads_to_cancel == 0:
            self._set(order_id, status=OrderStatus.CANCELED, canceled_at=self.now)

    def _set(self, order_id: str, **update: object) -> None:
        self.orders[order_id] = self.orders[order_id].model_copy(update=update)

    def get_order_by_id(self, order_id: str) -> Order:
        if self.orders[order_id].status is OrderStatus.PENDING_CANCEL:
            self.reads_to_cancel -= 1
            if self.reads_to_cancel <= 0:
                self.now += timedelta(seconds=1)
                self._set(order_id, status=OrderStatus.CANCELED, canceled_at=self.now)
        return self.orders[order_id]

    def get_orders(self, filter: object = None) -> list[Order]:
        return list(self.orders.values())

    def get_all_positions(self) -> list[Position]:
        return [make_alpaca_position(symbol="F", qty=f"{self.held:.0f}", side=PositionSide.SHORT if self.held < 0 else PositionSide.LONG)] if self.held else []

    def close_position(self, symbol_or_asset_id: str, close_options: ClosePositionRequest) -> Order:
        self.held = D(0)
        return make_alpaca_order(symbol="F")


@pytest.mark.parametrize(
    ("refuses", "reads", "verdict", "attempts"),
    [(True, 3, "PASS", 1), (False, 3, "FAIL", 1), (True, 0, "NOT SEEN", 3)],
)
def test_the_answers_about_a_close_sent_during_a_cancel(capsys: pytest.CaptureFixture[str], refuses: bool, reads: int, verdict: str, attempts: int) -> None:
    client = _Venue(refuses=refuses, reads_to_cancel=reads)
    broker = _broker(client)

    assert smoke._trade(broker, client) == ["PASS", verdict, verdict]

    out = capsys.readouterr().out
    assert f"\n{verdict}: the cover of a short sent while its stop is being cancelled is refused" in out
    assert f"\n{verdict}: the sale of a long sent while its stop is being cancelled is refused" in out
    assert {order.side for order in client.submitted if order.type is OrderType.STOP} == {OrderSide.BUY, OrderSide.SELL}
    assert f"Attempt {attempts} of 3" in out and f"Attempt {attempts + 1} of 3" not in out
    assert client.held == 0 and all(order.status in (OrderStatus.FILLED, OrderStatus.CANCELED) for order in client.orders.values())


@pytest.mark.parametrize(("error", "raised"), [(TimeoutError("no answer"), BrokerError), (KeyboardInterrupt(), KeyboardInterrupt)])
def test_a_cover_without_an_answer_proves_nothing_and_leaves_nothing_behind(error: BaseException, raised: type[BaseException]) -> None:
    client = _Venue(refuses=True, reads_to_cancel=3)
    broker = _broker(client)
    client.error = error

    with pytest.raises(raised):
        smoke._trade(broker, client)

    assert client.held == 0


def test_every_fill_message_of_the_stream_is_noted_and_still_handled(monkeypatch: pytest.MonkeyPatch) -> None:
    broker = AlpacaBroker("smoke-test", FakeTradingClient())
    monkeypatch.setattr(broker, "start_stream", lambda: None)
    messages = smoke._watch_fills(broker)
    handle = broker._ensure_alpaca_stream().handle_trade_update
    for event, quantity, total in (("new", None, "0"), ("partial_fill", 4, "4"), ("fill", 6, "10")):
        order = make_alpaca_order(id="6d1e2f9c-0000-4000-8000-000000000001", symbol="F", filled_qty=total)
        asyncio.run(handle(SimpleNamespace(event=event, qty=quantity, price=10, order=order)))
    assert [(message.quantity, message.filled_qty) for message in messages] == [(D(4), D(4)), (D(6), D(10))]


def _message(order: str, quantity: int, filled_qty: int | None) -> smoke.FillMessage:
    return smoke.FillMessage(order, D(quantity), None if filled_qty is None else D(filled_qty))


@pytest.mark.parametrize(
    ("messages", "verdict"),
    [
        ([], "NOT SEEN"),
        ([_message("a", 10, 10), _message("b", 10, 10)], "NOT SEEN"),
        ([_message("a", 4, 4), _message("b", 10, 10), _message("a", 6, 10)], "PASS"),
        ([_message("a", 4, 4), _message("a", 6, 6)], "FAIL"),
        ([_message("a", 10, None)], "FAIL"),
    ],
)
def test_the_answer_about_the_total_of_a_fill_message(messages: list[smoke.FillMessage], verdict: str) -> None:
    assert smoke._total_verdict(messages) == verdict


def _stream(monkeypatch: pytest.MonkeyPatch, *messages: smoke.FillMessage) -> None:
    monkeypatch.setattr(smoke, "_watch_fills", lambda broker: list(messages))


IN_PARTS = (_message("a", 4, 4), _message("a", 6, 10))


@pytest.mark.parametrize(
    ("refuses", "reads", "messages", "code"),
    [(True, 3, IN_PARTS, 0), (True, 0, IN_PARTS, 3), (True, 3, (), 3), (False, 3, IN_PARTS, 1), (True, 3, (_message("a", 10, 4),), 1)],
    ids=["both seen", "no cancel seen", "no partial fill seen", "a close is accepted", "not the total"],
)
def test_an_answer_not_seen_has_its_own_exit_code(monkeypatch: pytest.MonkeyPatch, refuses: bool, reads: int, messages: tuple[smoke.FillMessage, ...], code: int) -> None:
    _stream(monkeypatch, *messages)
    assert _run_main(monkeypatch, _Venue(refuses=refuses, reads_to_cancel=reads)) == code


@pytest.mark.parametrize(("minute", "starts"), [(49, True), (51, False)])
def test_it_does_not_start_in_the_last_ten_minutes(monkeypatch: pytest.MonkeyPatch, minute: int, starts: bool) -> None:
    _stream(monkeypatch, *IN_PARTS)
    client = _Venue(refuses=True, reads_to_cancel=3)
    if starts:
        assert _run_main(monkeypatch, client, at=(15, minute)) == 0
        return
    with pytest.raises(smoke.SmokeTestFailure, match="last 10 minutes"):
        _run_main(monkeypatch, client, at=(15, minute))
    assert client.submitted == [] and client.set_account_configuration_calls == []


@pytest.mark.parametrize("how", ["ctrl-c", "sigterm"])
def test_a_second_interrupt_during_the_cleanup_still_says_what_is_open(monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str], how: str) -> None:
    """The first one comes while the order is sent, the second while the cleanup cancels: the short and its stop stay."""
    _stream(monkeypatch)
    client = _Venue(refuses=True, reads_to_cancel=3)

    cancel = client.cancel_order_by_id

    def interrupt(order_id: str) -> None:
        if client.orders[order_id].type is not OrderType.STOP:
            return cancel(order_id)
        if how == "ctrl-c":
            raise KeyboardInterrupt
        os.kill(os.getpid(), signal.SIGTERM)

    before = signal.getsignal(signal.SIGTERM)
    monkeypatch.setattr(client, "cancel_order_by_id", interrupt)
    with pytest.raises(KeyboardInterrupt):
        _run_main(monkeypatch, client)
    assert signal.getsignal(signal.SIGTERM) is before

    out = capsys.readouterr().out
    assert "F is still open on the paper account" in out
    assert "position: 10 shares short" in out and "order: buy stop of 10" in out
    assert client.set_account_configuration_calls[-1].no_shorting is True


def test_what_is_open_is_not_known_when_alpaca_does_not_answer(monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]) -> None:
    client = _Account(close_fills=False)
    client.raises["get_orders"] = make_api_error(500)
    smoke._print_what_is_open(AlpacaBroker("smoke-test", client))
    out = capsys.readouterr().out
    assert "F is still open on the paper account" in out and "cannot be read" in out


# --- the short sale entered with a limit order ------------------------------------------------


def _limits(client: _Venue) -> list[Order]:
    return [order for order in client.orders.values() if order.type is OrderType.LIMIT]


def test_a_short_by_limit_rests_far_above_the_price_and_is_cancelled_first(capsys: pytest.CaptureFixture[str]) -> None:
    client = _Venue(refuses=True, reads_to_cancel=3)

    assert smoke._trade(_broker(client), client)[0] == "PASS"

    sent = client.submitted[0]
    assert (sent.type, sent.side, D(str(sent.qty)), D(str(getattr(sent, "limit_price", None)))) == (OrderType.LIMIT, OrderSide.SELL, D(10), D("12"))
    assert [order.status for order in _limits(client)] == [OrderStatus.CANCELED]
    assert "PASS: a short sale by limit far above the price" in capsys.readouterr().out


def test_a_limit_price_that_alpaca_shows_differently_fails(monkeypatch: pytest.MonkeyPatch) -> None:
    _stream(monkeypatch, *IN_PARTS)
    client = _Venue(refuses=True, reads_to_cancel=3)
    read = client.get_order_by_id

    def other_price(order_id: str) -> Order:
        order = read(order_id)
        return order.model_copy(update={"limit_price": "11"}) if order.type is OrderType.LIMIT else order

    monkeypatch.setattr(client, "get_order_by_id", other_price)

    assert _run_main(monkeypatch, client) == 1
    assert [order.status for order in _limits(client)] == [OrderStatus.CANCELED] and client.held == 0


def _stops(client: _Venue) -> list[Order]:
    return [order for order in client.orders.values() if order.type is OrderType.STOP]


def _refusing(monkeypatch: pytest.MonkeyPatch, client: _Venue, how: str) -> None:
    """Alpaca says no to the limit order, at once or after it has taken it."""
    send = client.submit_order

    def refused(order_data: OrderRequest) -> Order:
        if order_data.type is not OrderType.LIMIT:
            return send(order_data)
        if how == "at once":
            raise make_api_error(422)
        order = send(order_data)
        client._set(str(order.id), status=OrderStatus.REJECTED)
        return client.orders[str(order.id)]

    monkeypatch.setattr(client, "submit_order", refused)


@pytest.mark.parametrize(("how", "says"), [("at once", "Alpaca refused it"), ("after it took it", "rejected")])
def test_a_refused_short_by_limit_fails_and_leaves_orbs_answers(monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str], how: str, says: str) -> None:
    _stream(monkeypatch, *IN_PARTS)
    client = _Venue(refuses=True, reads_to_cancel=3)
    _refusing(monkeypatch, client, how)

    assert _run_main(monkeypatch, client) == 1

    out = capsys.readouterr().out
    assert says in out and "FAIL: a short sale by limit" in out
    assert "PASS: the cover of a short" in out and "PASS: the sale of a long" in out
    assert "earnings_open must not run on paper" in out and "ORB is not concerned" in out and "ORB must not run" not in out
    assert len(_stops(client)) == 2 and client.held == 0


@pytest.mark.parametrize(("refuses", "reads", "also"), [(False, 3, "ORB must not run"), (True, 0, "A NOT SEEN is not a proof")])
def test_a_failed_limit_check_does_not_hide_orbs_own_answers(monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str], refuses: bool, reads: int, also: str) -> None:
    _stream(monkeypatch, *IN_PARTS)
    client = _Venue(refuses=refuses, reads_to_cancel=reads)
    _refusing(monkeypatch, client, "at once")

    assert _run_main(monkeypatch, client) == 1
    assert also in capsys.readouterr().out


def test_a_short_by_limit_without_an_answer_stops_the_run(monkeypatch: pytest.MonkeyPatch) -> None:
    client = _Venue(refuses=True, reads_to_cancel=0)
    send = client.submit_order

    def no_answer(order_data: OrderRequest) -> Order:
        send(order_data)
        raise TimeoutError("no answer")

    monkeypatch.setattr(client, "submit_order", no_answer)

    with pytest.raises(BrokerError):
        smoke._trade(_broker(client), client)
    assert len(client.submitted) == 1 and [order.status for order in _limits(client)] == [OrderStatus.CANCELED]


def test_an_unconfirmed_cancel_of_the_short_by_limit_stops_the_run(capsys: pytest.CaptureFixture[str]) -> None:
    client = _Venue(refuses=True, reads_to_cancel=10**9)

    with pytest.raises(smoke.SmokeTestFailure, match="to be canceled"):
        smoke._trade(_broker(client), client)
    assert len(client.submitted) == 1
    assert "F is still open on the paper account" in capsys.readouterr().out


@pytest.mark.parametrize(("filled", "held"), [("3", -3), ("3", 0), ("0", -3)], ids=["partial fill", "fill not in the positions yet", "position only"])
def test_any_fill_or_position_after_the_cancel_stops_the_run(monkeypatch: pytest.MonkeyPatch, filled: str, held: int) -> None:
    client = _Venue(refuses=True, reads_to_cancel=0)
    cancel = client.cancel_order_by_id

    def with_a_fill(order_id: str) -> None:
        cancel(order_id)
        client._set(order_id, filled_qty=filled)
        client.held = D(held)

    monkeypatch.setattr(client, "cancel_order_by_id", with_a_fill)

    with pytest.raises(smoke.SmokeTestFailure, match="short sale by limit"):
        smoke._trade(_broker(client), client)
    assert len(client.submitted) == 1 and client.held == 0


def test_a_short_by_limit_that_fills_is_closed(monkeypatch: pytest.MonkeyPatch) -> None:
    client = _Venue(refuses=True, reads_to_cancel=3)
    send = client.submit_order

    def filled(order_data: OrderRequest) -> Order:
        order = send(order_data)
        if order_data.type is OrderType.LIMIT:
            client._set(str(order.id), status=OrderStatus.FILLED)
            client.held = D(-10)
        return client.orders[str(order.id)]

    monkeypatch.setattr(client, "submit_order", filled)

    with pytest.raises(smoke.SmokeTestFailure, match="filled instead of new"):
        smoke._trade(_broker(client), client)
    assert client.held == 0


def test_an_interrupt_while_the_short_by_limit_works_cancels_it(monkeypatch: pytest.MonkeyPatch) -> None:
    client = _Venue(refuses=True, reads_to_cancel=0)
    read = client.get_order_by_id
    interrupts = [KeyboardInterrupt()]

    def interrupted(order_id: str) -> Order:
        if interrupts:
            raise interrupts.pop()
        return read(order_id)

    monkeypatch.setattr(client, "get_order_by_id", interrupted)

    with pytest.raises(KeyboardInterrupt):
        smoke._trade(_broker(client), client)
    assert [order.status for order in _limits(client)] == [OrderStatus.CANCELED] and client.held == 0
