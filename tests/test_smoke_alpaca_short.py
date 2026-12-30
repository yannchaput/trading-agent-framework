"""The cleanup of the short-selling smoke script, against fakes: the script itself is never run."""

from __future__ import annotations

import pytest
from alpaca.trading.enums import OrderStatus, PositionSide
from alpaca.trading.models import AccountConfiguration, Order, Position
from alpaca.trading.requests import ClosePositionRequest
from scripts.tests import smoke_alpaca_short as smoke
from tests.fakes import (
    FakeClock,
    FakeTradingClient,
    et,
    make_alpaca_account,
    make_alpaca_account_configuration,
    make_alpaca_order,
    make_alpaca_position,
    make_api_error,
    make_session,
)

from trading_agent_framework.brokers.alpaca.broker import AlpacaBroker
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


def _run_main(monkeypatch: pytest.MonkeyPatch, client: _Account) -> list[AccountConfiguration]:
    creds = AlpacaCredentials(api_key="k", api_secret="s")

    def from_credentials(cls: type, name: str, **kwargs: object) -> AlpacaBroker:
        broker = AlpacaBroker(name, client)
        broker.allow_short = True
        broker.configure_account(no_shorting=False)
        return broker

    monkeypatch.setattr(smoke, "_load_credentials", lambda: creds)
    monkeypatch.setattr(smoke, "build_trading_client", lambda c: client)
    monkeypatch.setattr(smoke, "AlpacaMarketClock", lambda c: FakeClock(et(2026, 9, 1, 10), [make_session(et(2026, 9, 1).date())]))
    monkeypatch.setattr(AlpacaCredentials, "for_data", classmethod(lambda cls: creds))
    monkeypatch.setattr(AlpacaBroker, "from_credentials", classmethod(from_credentials))
    smoke.main()
    return client.set_account_configuration_calls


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
