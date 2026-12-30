from __future__ import annotations

from datetime import date
from decimal import Decimal
from typing import cast

import pytest
from alpaca.trading.enums import QueryOrderStatus
from alpaca.trading.requests import GetOrdersRequest
from tests.fakes import (
    FakeTradingClient,
    make_alpaca_account,
    make_alpaca_account_configuration,
    make_alpaca_order,
    make_api_error,
    make_close_position_response,
    make_failed_close_details,
)

from trading_agent_framework.brokers.alpaca import broker as broker_module
from trading_agent_framework.brokers.alpaca.broker import AlpacaBroker
from trading_agent_framework.brokers.alpaca.clock import AlpacaMarketClock
from trading_agent_framework.config.env import AlpacaCredentials
from trading_agent_framework.entities.account import AccountBalances
from trading_agent_framework.entities.asset import Asset
from trading_agent_framework.entities.enums import OrderSide, OrderStatus, OrderType
from trading_agent_framework.entities.order import Order
from trading_agent_framework.utils.errors import BrokerError, OrderValidationError

_OLD_ID = "11111111-1111-1111-1111-111111111111"
_NEW_ID = "22222222-2222-2222-2222-222222222222"


def _broker(client: FakeTradingClient) -> AlpacaBroker:
    return AlpacaBroker("momentum", client)


def _tracked_limit_order(broker: AlpacaBroker) -> Order:
    order = Order(
        strategy_name="momentum",
        asset=Asset("AAPL"),
        side=OrderSide.BUY,
        order_type=OrderType.LIMIT,
        quantity=Decimal(1),
        limit_price=Decimal("100"),
        identifier=_OLD_ID,
    )
    broker.tracker.track_unprocessed(order)
    return order


def test_default_clock_is_an_alpaca_market_clock() -> None:
    assert isinstance(_broker(FakeTradingClient()).clock, AlpacaMarketClock)


def test_from_credentials_records_the_account_kind(monkeypatch: pytest.MonkeyPatch) -> None:
    from trading_agent_framework.brokers.alpaca import data as data_module

    client = FakeTradingClient()
    client.account_configuration_response = make_alpaca_account_configuration()
    monkeypatch.setattr(broker_module, "build_trading_client", lambda creds: client)
    monkeypatch.setattr(data_module, "build_trading_client", lambda creds: FakeTradingClient())
    monkeypatch.setattr(data_module, "build_stock_data_client", lambda creds: object())
    creds = AlpacaCredentials(api_key="k", api_secret="s", is_paper=False)
    broker = AlpacaBroker.from_credentials("momentum", trading=creds, data=creds, with_stream=False)
    assert broker.is_paper is False


def test_from_credentials_configures_account_restrictions(monkeypatch: pytest.MonkeyPatch) -> None:
    from trading_agent_framework.brokers.alpaca import data as data_module

    client = FakeTradingClient()
    client.account_configuration_response = make_alpaca_account_configuration(no_shorting=False, max_margin_multiplier="4", fractional_trading=False)
    monkeypatch.setattr(broker_module, "build_trading_client", lambda creds: client)
    monkeypatch.setattr(data_module, "build_trading_client", lambda creds: FakeTradingClient())
    monkeypatch.setattr(data_module, "build_stock_data_client", lambda creds: object())
    creds = AlpacaCredentials(api_key="k", api_secret="s", is_paper=False)

    AlpacaBroker.from_credentials("momentum", trading=creds, data=creds, with_stream=False)

    [pushed] = client.set_account_configuration_calls
    assert pushed.no_shorting is True
    assert pushed.max_margin_multiplier == "1"
    assert pushed.fractional_trading is True


def test_get_account_parses_balances() -> None:
    client = FakeTradingClient()
    client.account_response = make_alpaca_account()
    assert _broker(client).get_account() == AccountBalances(
        cash=Decimal("10000.50"),
        portfolio_value=Decimal("25000.25"),
        buying_power=Decimal("20000"),
    )


def test_get_account_wraps_client_errors() -> None:
    client = FakeTradingClient()
    client.raises["get_account"] = make_api_error(500)
    with pytest.raises(BrokerError, match="account"):
        _broker(client).get_account()


def test_configure_account_applies_restrictions_and_pushes_them_back() -> None:
    client = FakeTradingClient()
    client.account_configuration_response = make_alpaca_account_configuration(no_shorting=False, max_margin_multiplier="4", fractional_trading=False)

    _broker(client).configure_account()

    [pushed] = client.set_account_configuration_calls
    assert pushed.no_shorting is True
    assert pushed.max_margin_multiplier == "1"
    assert pushed.fractional_trading is True


def test_configure_account_accepts_explicit_overrides() -> None:
    client = FakeTradingClient()
    client.account_configuration_response = make_alpaca_account_configuration()

    _broker(client).configure_account(no_shorting=False, max_margin_multiplier="2", fractional_trading=False)

    [pushed] = client.set_account_configuration_calls
    assert pushed.no_shorting is False
    assert pushed.max_margin_multiplier == "2"
    assert pushed.fractional_trading is False


def test_configure_account_wraps_client_errors() -> None:
    client = FakeTradingClient()
    client.raises["get_account_configurations"] = make_api_error(500)
    with pytest.raises(BrokerError, match="configure"):
        _broker(client).configure_account()


def test_modify_order_replaces_and_tracks_the_new_order() -> None:
    client = FakeTradingClient()
    client.replace_response = make_alpaca_order(id=_NEW_ID, type="limit", limit_price="101.00", client_order_id="momentum:x")
    broker = _broker(client)
    old = _tracked_limit_order(broker)

    new = broker.modify_order(old, limit_price=Decimal("101"))

    [(order_id, request)] = client.replace_calls
    assert order_id == _OLD_ID
    assert request.limit_price == 101.0
    assert new.identifier == _NEW_ID
    assert old.status == OrderStatus.CANCELED
    assert broker.tracker.get_tracked_order(_NEW_ID) is new


def test_modify_order_without_prices_is_a_validation_error() -> None:
    broker = _broker(FakeTradingClient())
    with pytest.raises(OrderValidationError):
        broker.modify_order(_tracked_limit_order(broker))


def test_modify_order_wraps_client_errors() -> None:
    client = FakeTradingClient()
    client.raises["replace_order_by_id"] = make_api_error(422)
    broker = _broker(client)
    with pytest.raises(BrokerError, match=_OLD_ID):
        broker.modify_order(_tracked_limit_order(broker), limit_price=Decimal("101"))


def test_close_position_sends_a_percentage_and_tracks_the_order() -> None:
    client = FakeTradingClient()
    client.close_position_response = make_alpaca_order(id=_NEW_ID, side="sell")
    broker = _broker(client)

    order = broker.close_position(Asset("AAPL"), Decimal("0.5"))

    [(symbol, request)] = client.close_position_calls
    assert symbol == "AAPL"
    assert request.percentage == "50.000000000"
    assert order is not None
    assert broker.tracker.get_tracked_order(_NEW_ID) is order


def test_close_position_translates_our_dash_share_class_symbol_to_alpacas_dot_form() -> None:
    client = FakeTradingClient()
    client.close_position_response = make_alpaca_order(id=_NEW_ID, symbol="BRK.B", side="sell")
    broker = _broker(client)

    broker.close_position(Asset("BRK-B"), Decimal("0.5"))

    [(symbol, _request)] = client.close_position_calls
    assert symbol == "BRK.B"


def test_close_position_returns_none_without_a_position() -> None:
    client = FakeTradingClient()
    client.raises["close_position"] = make_api_error(404)
    assert _broker(client).close_position(Asset("AAPL")) is None


def test_close_position_wraps_other_errors() -> None:
    client = FakeTradingClient()
    client.raises["close_position"] = make_api_error(403)
    with pytest.raises(BrokerError, match="AAPL"):
        _broker(client).close_position(Asset("AAPL"))


def test_close_all_positions_tracks_placed_orders_and_skips_failures() -> None:
    client = FakeTradingClient()
    client.close_all_response = [
        make_close_position_response(make_alpaca_order(id=_NEW_ID, side="sell"), "AAPL"),
        make_close_position_response(make_failed_close_details("TSLA"), "TSLA"),
    ]
    broker = _broker(client)

    closed = broker.close_all_positions(cancel_orders=False)

    assert client.close_all_calls == [False]
    assert [o.identifier for o in closed] == [_NEW_ID]
    assert broker.tracker.get_tracked_order(_NEW_ID) is closed[0]


def test_close_all_positions_wraps_client_errors() -> None:
    client = FakeTradingClient()
    client.raises["close_all_positions"] = make_api_error(500)
    with pytest.raises(BrokerError):
        _broker(client).close_all_positions()


def test_sync_open_orders_adopts_only_this_strategys_untracked_orders() -> None:
    client = FakeTradingClient()
    mine = make_alpaca_order(id=_NEW_ID, client_order_id="momentum:abc")
    already_tracked = make_alpaca_order(id=_OLD_ID, client_order_id="momentum:def")
    other = make_alpaca_order(client_order_id="other:ghi")
    manual = make_alpaca_order(client_order_id="manual-order")
    client.orders_response = [mine, already_tracked, other, manual]
    broker = _broker(client)
    _tracked_limit_order(broker)  # identifier _OLD_ID

    adopted = broker.sync_open_orders()

    request = cast(GetOrdersRequest, client.last_orders_request)
    assert request.status == QueryOrderStatus.OPEN
    assert [o.identifier for o in adopted] == [_NEW_ID]
    assert broker.tracker.get_tracked_order(_NEW_ID) is adopted[0]
    assert len(broker.tracker.get_all_tracked_orders()) == 2


def test_sync_open_orders_wraps_client_errors() -> None:
    client = FakeTradingClient()
    client.raises["get_orders"] = make_api_error(500)
    with pytest.raises(BrokerError, match="open orders"):
        _broker(client).sync_open_orders()


def _dividend(index: int) -> dict[str, str]:
    return {"id": f"d{index:03}", "activity_type": "DIV", "symbol": "SPY", "date": "2026-03-03", "net_amount": "1.5"}


def test_pull_dividends_pages_and_passes_after() -> None:
    client = FakeTradingClient()
    client.activities = [_dividend(i) for i in range(101)]

    dividends = _broker(client).pull_dividends(date(2026, 3, 1))

    assert [d.activity_id for d in dividends] == [f"d{i:03}" for i in range(101)]
    assert dividends[0].amount == Decimal("1.5")
    base = {"activity_types": "DIV,DIVNRA", "direction": "asc", "page_size": 100, "after": "2026-03-01"}
    assert client.get_calls == [
        ("/account/activities", base),
        ("/account/activities", {**base, "page_token": "d099"}),
    ]


def test_pull_dividends_without_after_asks_for_all() -> None:
    client = FakeTradingClient()

    assert _broker(client).pull_dividends(None) == []
    assert "after" not in client.get_calls[0][1]


def test_pull_dividends_wraps_errors() -> None:
    client = FakeTradingClient()
    client.raises["get"] = make_api_error(500)
    with pytest.raises(BrokerError, match="dividend"):
        _broker(client).pull_dividends(None)


def test_from_credentials_with_allow_short_switches_shorting_on(monkeypatch: pytest.MonkeyPatch) -> None:
    from trading_agent_framework.brokers.alpaca import data as data_module

    client = FakeTradingClient()
    client.account_configuration_response = make_alpaca_account_configuration(max_margin_multiplier="4")
    monkeypatch.setattr(broker_module, "build_trading_client", lambda creds: client)
    monkeypatch.setattr(data_module, "build_trading_client", lambda creds: FakeTradingClient())
    monkeypatch.setattr(data_module, "build_stock_data_client", lambda creds: object())
    creds = AlpacaCredentials(api_key="k", api_secret="s")

    broker = AlpacaBroker.from_credentials("orb", trading=creds, data=creds, with_stream=False, allow_short=True)

    [pushed] = client.set_account_configuration_calls
    assert pushed.no_shorting is False
    assert pushed.max_margin_multiplier == "1"
    assert broker.allow_short is True


def _short_broker(client: FakeTradingClient) -> AlpacaBroker:
    broker = _broker(client)
    broker.allow_short = True
    return broker


@pytest.mark.parametrize(
    ("answer", "expected"),
    [
        ({"shortable": True, "borrow_status": "easy_to_borrow"}, True),
        ({"shortable": True, "borrow_status": "hard_to_borrow"}, False),
        ({"shortable": False, "borrow_status": "easy_to_borrow"}, False),
        ({"shortable": True}, False),
        ({"borrow_status": "easy_to_borrow"}, False),
        ([], False),
    ],
)
def test_is_shortable_reads_the_raw_asset(answer: object, expected: bool) -> None:
    client = FakeTradingClient()
    client.assets["AAPL"] = answer

    assert _short_broker(client).is_shortable("AAPL") is expected
    assert [path for path, _ in client.get_calls] == ["/assets/AAPL"]


def test_is_shortable_asks_with_alpacas_share_class_symbol() -> None:
    client = FakeTradingClient()
    client.assets["BRK.B"] = {"shortable": True, "borrow_status": "easy_to_borrow"}

    assert _short_broker(client).is_shortable("BRK-B") is True


def test_is_shortable_is_false_for_an_unknown_asset() -> None:
    assert _short_broker(FakeTradingClient()).is_shortable("NOPE") is False


@pytest.mark.parametrize("status", [401, 403, 500, None])
def test_is_shortable_surfaces_other_failures(status: int | None) -> None:
    client = FakeTradingClient()
    client.raises["get"] = make_api_error(status)

    with pytest.raises(BrokerError, match="AAPL"):
        _short_broker(client).is_shortable("AAPL")


def test_is_shortable_makes_no_call_when_shorting_is_off() -> None:
    client = FakeTradingClient()

    assert _broker(client).is_shortable("AAPL") is False
    assert client.get_calls == []


def test_shorting_problem_is_none_when_the_account_may_short() -> None:
    client = FakeTradingClient()
    client.account_response = make_alpaca_account(shorting_enabled=True)

    assert _short_broker(client).shorting_problem() is None


def test_shorting_problem_names_the_equity_and_the_minimum() -> None:
    client = FakeTradingClient()
    client.account_response = make_alpaca_account(shorting_enabled=False, equity="1500")

    problem = _short_broker(client).shorting_problem()

    assert problem is not None
    assert "1500" in problem and "$2,000" in problem


def test_shorting_problem_names_the_switch_when_shorting_is_off() -> None:
    problem = _broker(FakeTradingClient()).shorting_problem()

    assert problem is not None and "BROKER_ALLOW_SHORT=true" in problem


def test_shorting_problem_wraps_client_errors() -> None:
    client = FakeTradingClient()
    client.raises["get_account"] = make_api_error(500)

    with pytest.raises(BrokerError, match="account"):
        _short_broker(client).shorting_problem()
