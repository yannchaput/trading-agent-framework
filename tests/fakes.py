"""Shared hand-written test doubles for broker-layer tests.

Hand-written over `MagicMock` throughout: several tests assert on *which
request object was built* (e.g. the exact `GetOrdersRequest` passed to
`get_orders`), and a fake makes each such test a couple of lines instead of
several lines of mock configuration.
"""

from __future__ import annotations

import dataclasses
import json
import sqlite3
import threading
from collections.abc import Callable, Iterable, Sequence
from contextlib import closing
from datetime import UTC, date, datetime, time, timedelta
from decimal import Decimal
from pathlib import Path
from types import SimpleNamespace
from typing import Any, ClassVar
from uuid import uuid4
from zoneinfo import ZoneInfo

import alpaca.data.models as alpaca_data_models
import alpaca.data.models.news as _alpaca_news_models  # noqa: F401  -- registers alpaca_data_models.news
import alpaca.trading.enums as alpaca_enums
import alpaca.trading.models as alpaca_models
import ib_async
import pandas as pd
from alpaca.common.exceptions import APIError
from alpaca.data.models.corporate_actions import CorporateActionsSet
from alpaca.data.requests import (
    CorporateActionsRequest,
    NewsRequest,
    StockBarsRequest,
    StockLatestQuoteRequest,
    StockLatestTradeRequest,
)
from alpaca.trading.requests import (
    ClosePositionRequest,
    GetCalendarRequest,
    OrderRequest,
    ReplaceOrderRequest,
)
from eventkit import Event as IbEvent
from ib_async import AccountValue, Execution, Fill, PortfolioItem, Stock, Trade, TradeLogEntry
from ib_async import CommissionReport as IbCommissionReport
from ib_async import Order as IbOrder
from ib_async import OrderStatus as IbOrderStatus
from langchain_core.language_models.fake_chat_models import GenericFakeChatModel

from trading_agent_framework.backtesting.data.base import BacktestDataSource
from trading_agent_framework.brokers.base import Broker
from trading_agent_framework.core.regime_data import RegimeSeries
from trading_agent_framework.entities.account import AccountBalances
from trading_agent_framework.entities.asset import Asset
from trading_agent_framework.entities.bars import Bars
from trading_agent_framework.entities.enums import OrderStatus
from trading_agent_framework.entities.order import Order
from trading_agent_framework.entities.position import Position
from trading_agent_framework.entities.quote import Quote
from trading_agent_framework.memory.store import DB_FILE_NAME, MemoryStore
from trading_agent_framework.utils.clock import MarketClock, MarketSession
from trading_agent_framework.utils.errors import BrokerError

_NOW = datetime(2024, 1, 1, tzinfo=UTC)


def name_of_tool(tool: Any) -> str:
    """The name an agent knows a tool by: a `BaseTool`'s `name`, a plain function's `__name__`."""
    return getattr(tool, "name", None) or tool.__name__


def make_alpaca_order(**overrides: object) -> alpaca_models.Order:
    """Build a real `alpaca.trading.models.Order` with sensible defaults for
    every required field, merged with `**overrides`.
    """
    defaults: dict[str, object] = {
        "id": uuid4(),
        "client_order_id": "cid-1",
        "created_at": _NOW,
        "updated_at": _NOW,
        "submitted_at": _NOW,
        "symbol": "AAPL",
        "asset_class": alpaca_enums.AssetClass.US_EQUITY,
        "qty": "10",
        "notional": None,
        "filled_qty": "0",
        "filled_avg_price": None,
        "type": alpaca_enums.OrderType.MARKET,
        "side": alpaca_enums.OrderSide.BUY,
        "time_in_force": alpaca_enums.TimeInForce.DAY,
        "limit_price": None,
        "stop_price": None,
        "status": alpaca_enums.OrderStatus.NEW,
        "extended_hours": False,
    }
    defaults.update(overrides)
    return alpaca_models.Order(**defaults)


def make_alpaca_position(**overrides: object) -> alpaca_models.Position:
    """Build a real `alpaca.trading.models.Position` with sensible defaults for
    every required field, merged with `**overrides`.
    """
    defaults: dict[str, object] = {
        "asset_id": uuid4(),
        "symbol": "AAPL",
        "exchange": alpaca_enums.AssetExchange.NASDAQ,
        "asset_class": alpaca_enums.AssetClass.US_EQUITY,
        "avg_entry_price": "100.00",
        "qty": "10",
        "side": alpaca_enums.PositionSide.LONG,
        "market_value": "1010.00",
        "cost_basis": "1000.00",
        "unrealized_pl": "10.00",
        "current_price": "101.00",
    }
    defaults.update(overrides)
    return alpaca_models.Position(**defaults)  # ty: ignore[invalid-argument-type]


def make_alpaca_account(**overrides: object) -> alpaca_models.TradeAccount:
    """Build a real `alpaca.trading.models.TradeAccount` (string money fields, as Alpaca sends)."""
    defaults: dict[str, object] = {
        "id": uuid4(),
        "account_number": "PA0000000",
        "status": alpaca_enums.AccountStatus.ACTIVE,
        "cash": "10000.50",
        "equity": "25000.25",
        "portfolio_value": "25000.25",
        "buying_power": "20000",
    }
    defaults.update(overrides)
    return alpaca_models.TradeAccount(**defaults)  # ty: ignore[invalid-argument-type]


def make_alpaca_account_configuration(**overrides: object) -> alpaca_models.AccountConfiguration:
    """Build a real `alpaca.trading.models.AccountConfiguration` with all required fields set."""
    defaults: dict[str, object] = {
        "dtbp_check": alpaca_enums.DTBPCheck.ENTRY,
        "fractional_trading": False,
        "max_margin_multiplier": "4",
        "no_shorting": False,
        "pdt_check": alpaca_enums.PDTCheck.ENTRY,
        "suspend_trade": False,
        "trade_confirm_email": alpaca_enums.TradeConfirmationEmail.ALL,
        "ptp_no_exception_entry": False,
    }
    defaults.update(overrides)
    return alpaca_models.AccountConfiguration(**defaults)  # ty: ignore[invalid-argument-type]


def make_alpaca_calendar(day: str, open_at: str = "09:30", close_at: str = "16:00") -> alpaca_models.Calendar:
    """Build a real `Calendar` the way the SDK does from the API payload (naive times)."""
    return alpaca_models.Calendar(date=day, open=open_at, close=close_at)


def make_failed_close_details(symbol: str = "AAPL") -> alpaca_models.FailedClosePositionDetails:
    return alpaca_models.FailedClosePositionDetails(code=40310000, message="insufficient qty available for order", symbol=symbol)


def make_close_position_response(body: alpaca_models.Order | alpaca_models.FailedClosePositionDetails, symbol: str = "AAPL") -> alpaca_models.ClosePositionResponse:
    is_order = isinstance(body, alpaca_models.Order)
    return alpaca_models.ClosePositionResponse(
        order_id=body.id if isinstance(body, alpaca_models.Order) else None,
        status=200 if is_order else 403,
        symbol=symbol,
        body=body,
    )


def make_api_error(status_code: int | None) -> APIError:
    """Build a real `alpaca.common.exceptions.APIError` reporting `status_code`.

    `APIError.status_code` reads `self._http_error.response.status_code`; when
    `status_code` is None here, `http_error` is left None entirely so the
    property's own `is not None` guard kicks in, matching a connection-level
    failure with no underlying HTTP response.
    """
    http_error = None
    if status_code is not None:
        http_error = SimpleNamespace(response=SimpleNamespace(status_code=status_code))
    return APIError("simulated error", http_error=http_error)


def bar_payload(timestamp: str, close: float, volume: float = 1000.0) -> dict[str, object]:
    """One bar as Alpaca's API sends it; `BarSet` is built from these raw payloads."""
    return {
        "t": timestamp,
        "o": close - 0.5,
        "h": close + 1.0,
        "l": close - 1.0,
        "c": close,
        "v": volume,
        "n": 10,
        "vw": close,
    }


def make_alpaca_barset(bars: dict[str, list[dict[str, object]]]) -> alpaca_data_models.BarSet:
    return alpaca_data_models.BarSet(bars)


def make_alpaca_trade(symbol: str = "AAPL", price: float = 100.15, timestamp: str = "2026-09-10T13:30:00Z") -> alpaca_data_models.Trade:
    payload = {"t": timestamp, "x": "V", "p": price, "s": 50, "i": 1, "c": ["@"], "z": "C"}
    return alpaca_data_models.Trade(symbol, payload)


def make_alpaca_quote(
    symbol: str = "AAPL",
    bid: float = 100.1,
    ask: float = 100.2,
    bid_size: float = 3.0,
    ask_size: float = 4.0,
    timestamp: str = "2026-09-10T13:30:00Z",
) -> alpaca_data_models.Quote:
    payload = {
        "t": timestamp,
        "bp": bid,
        "bs": bid_size,
        "bx": "V",
        "ap": ask,
        "as": ask_size,
        "ax": "V",
        "c": ["R"],
        "z": "C",
    }
    return alpaca_data_models.Quote(symbol, payload)


class FakeTradingClient:
    """A hand-written stand-in for `alpaca.trading.client.TradingClient`.

    Records every `submit_order` call and returns canned responses for the
    other methods `AlpacaBroker` calls. Not a general-purpose alpaca client
    fake -- only what `AlpacaBroker`'s tests need.

    Response fields are typed as the real alpaca models (never `None` at the
    point a test's code path actually reaches them) so this class structurally
    satisfies `orders.AlpacaTradingClient` -- every test sets the relevant
    `*_response` field before triggering the call that returns it; the asserts
    below turn a forgotten setup into a clear failure instead of a `None`
    silently flowing downstream.
    """

    def __init__(self) -> None:
        self.submitted: list[OrderRequest] = []
        self.raise_on_submit: BaseException | type[BaseException] | None = None
        self.submit_response: alpaca_models.Order | None = None
        self.on_submit_order: Callable[[], None] | None = None

        self.canceled: list[str] = []

        self.orders_response: list[alpaca_models.Order] = []
        self.last_orders_request: object = None

        self.order_by_id_response: alpaca_models.Order | None = None
        self.get_order_by_id_raises: BaseException | type[BaseException] | None = None
        self.get_order_by_id_calls: list[str] = []

        self.positions_response: list[alpaca_models.Position] = []

        self.raises: dict[str, BaseException] = {}

        self.account_response: alpaca_models.TradeAccount | None = None

        self.calendar_response: list[alpaca_models.Calendar] = []
        self.calendar_requests: list[GetCalendarRequest] = []

        self.replace_calls: list[tuple[str, ReplaceOrderRequest]] = []
        self.replace_response: alpaca_models.Order | None = None

        self.close_position_calls: list[tuple[str, ClosePositionRequest]] = []
        self.close_position_response: alpaca_models.Order | None = None

        self.close_all_calls: list[bool] = []
        self.close_all_response: list[alpaca_models.ClosePositionResponse] = []

        self.account_configuration_response: alpaca_models.AccountConfiguration | None = None
        self.set_account_configuration_calls: list[alpaca_models.AccountConfiguration] = []

        self.activities: list[dict[str, Any]] = []
        self.get_calls: list[tuple[str, dict[str, Any]]] = []
        self.assets: dict[str, Any] = {}  # raw `/assets/{symbol}` answers; an absent symbol is a 404

    def submit_order(self, order_data: OrderRequest) -> alpaca_models.Order:
        self.submitted.append(order_data)
        if self.on_submit_order is not None:
            # Simulates the trade stream racing ahead of this call's response --
            # asserts on tracker state as of the moment the broker call is in flight.
            self.on_submit_order()
        if self.raise_on_submit is not None:
            raise self.raise_on_submit
        assert self.submit_response is not None, "test must set client.submit_response"
        return self.submit_response

    def cancel_order_by_id(self, order_id: str) -> None:
        self._maybe_raise("cancel_order_by_id")
        self.canceled.append(order_id)

    def get_orders(self, filter: object = None) -> list[alpaca_models.Order]:
        self._maybe_raise("get_orders")
        self.last_orders_request = filter
        return self.orders_response

    def get_order_by_id(self, order_id: str) -> alpaca_models.Order:
        self.get_order_by_id_calls.append(order_id)
        if self.get_order_by_id_raises is not None:
            raise self.get_order_by_id_raises
        assert self.order_by_id_response is not None, "test must set client.order_by_id_response"
        return self.order_by_id_response

    def get_all_positions(self) -> list[alpaca_models.Position]:
        self._maybe_raise("get_all_positions")
        return self.positions_response

    def _maybe_raise(self, method: str) -> None:
        error = self.raises.get(method)
        if error is not None:
            raise error

    def get_account(self) -> alpaca_models.TradeAccount:
        self._maybe_raise("get_account")
        assert self.account_response is not None, "test must set client.account_response"
        return self.account_response

    def get_calendar(self, filters: GetCalendarRequest) -> list[alpaca_models.Calendar]:
        self.calendar_requests.append(filters)
        self._maybe_raise("get_calendar")
        # Filter by the request's own start/end, like the real Alpaca API does: a test
        # that sets `calendar_response` to more days than the request actually asked
        # for used to get all of them back regardless, which masked a real
        # `AlpacaBacktestData.sessions()` bug (its calendar cache never grew to cover a
        # widened query range -- see `tests/backtesting/data/test_alpaca.py`'s warmup
        # test). `build_calendar_request` always sets both bounds, so every real caller
        # already provides them.
        return [day for day in self.calendar_response if filters.start <= day.date <= filters.end]

    def replace_order_by_id(self, order_id: str, order_data: ReplaceOrderRequest) -> alpaca_models.Order:
        self.replace_calls.append((order_id, order_data))
        self._maybe_raise("replace_order_by_id")
        assert self.replace_response is not None, "test must set client.replace_response"
        return self.replace_response

    def close_position(self, symbol_or_asset_id: str, close_options: ClosePositionRequest) -> alpaca_models.Order:
        self.close_position_calls.append((symbol_or_asset_id, close_options))
        self._maybe_raise("close_position")
        assert self.close_position_response is not None, "test must set close_position_response"
        return self.close_position_response

    def close_all_positions(self, cancel_orders: bool) -> list[alpaca_models.ClosePositionResponse]:
        self.close_all_calls.append(cancel_orders)
        self._maybe_raise("close_all_positions")
        return self.close_all_response

    def get_account_configurations(self) -> alpaca_models.AccountConfiguration:
        self._maybe_raise("get_account_configurations")
        assert self.account_configuration_response is not None, "test must set client.account_configuration_response"
        return self.account_configuration_response

    def set_account_configurations(self, account_configurations: alpaca_models.AccountConfiguration) -> alpaca_models.AccountConfiguration:
        self.set_account_configuration_calls.append(account_configurations)
        self._maybe_raise("set_account_configurations")
        return account_configurations

    def get(self, path: str, data: dict[str, Any] | str | None = None, **kwargs: Any) -> Any:
        """Serve `activities` one page at a time, resuming after `page_token`'s id like Alpaca."""
        params = dict(data) if isinstance(data, dict) else {}
        self.get_calls.append((path, params))
        self._maybe_raise("get")
        if path.startswith("/assets/"):
            symbol = path.removeprefix("/assets/")
            if symbol not in self.assets:
                raise make_api_error(404)
            return self.assets[symbol]
        start = 0
        if "page_token" in params:
            start = next(i for i, item in enumerate(self.activities) if item["id"] == params["page_token"]) + 1
        return self.activities[start : start + int(params["page_size"])]


def _requested_symbols(
    request: StockBarsRequest | StockLatestTradeRequest | StockLatestQuoteRequest,
) -> list[str]:
    symbols = request.symbol_or_symbols
    return [symbols] if isinstance(symbols, str) else list(symbols)


class FakeStockHistoricalDataClient:
    """A hand-written stand-in for `alpaca.data.historical.StockHistoricalDataClient`.

    Answers from `bars` (raw payloads, see `bar_payload`), `trades` and `quotes`, all keyed by
    symbol and filtered to the requested symbols. Like Alpaca, a symbol without data is simply
    absent from the response.
    """

    def __init__(self) -> None:
        self.bars: dict[str, list[dict[str, object]]] = {}
        self.trades: dict[str, alpaca_data_models.Trade] = {}
        self.quotes: dict[str, alpaca_data_models.Quote] = {}
        self.bars_requests: list[StockBarsRequest] = []
        self.trade_requests: list[StockLatestTradeRequest] = []
        self.quote_requests: list[StockLatestQuoteRequest] = []
        self.raises: dict[str, BaseException] = {}

    def _maybe_raise(self, method: str) -> None:
        error = self.raises.get(method)
        if error is not None:
            raise error

    def get_stock_bars(self, request_params: StockBarsRequest) -> alpaca_data_models.BarSet:
        self.bars_requests.append(request_params)
        self._maybe_raise("get_stock_bars")
        wanted = _requested_symbols(request_params)
        return alpaca_data_models.BarSet({s: self.bars[s] for s in wanted if s in self.bars})

    def get_stock_latest_trade(self, request_params: StockLatestTradeRequest) -> dict[str, alpaca_data_models.Trade]:
        self.trade_requests.append(request_params)
        self._maybe_raise("get_stock_latest_trade")
        wanted = _requested_symbols(request_params)
        return {s: self.trades[s] for s in wanted if s in self.trades}

    def get_stock_latest_quote(self, request_params: StockLatestQuoteRequest) -> dict[str, alpaca_data_models.Quote]:
        self.quote_requests.append(request_params)
        self._maybe_raise("get_stock_latest_quote")
        wanted = _requested_symbols(request_params)
        return {s: self.quotes[s] for s in wanted if s in self.quotes}


def make_alpaca_news_article(**overrides: object) -> dict[str, object]:
    payload: dict[str, object] = {
        "id": 123,
        "headline": "Fed cuts rates",
        "source": "benzinga",
        "url": "https://example.com/a",
        "summary": "Rates fall.",
        "created_at": "2026-09-10T13:30:00Z",
        "updated_at": "2026-09-10T13:30:00Z",
        "symbols": ["SPY"],
        "author": "Jane Doe",
        "content": "",
    }
    return payload | overrides


class FakeCorporateActionsClient:
    """A stand-in for alpaca-py's `CorporateActionsClient`: answers real `CorporateActionsSet`s, filtered like Alpaca by date and symbol."""

    def __init__(self) -> None:
        self.rows: list[tuple[str, dict[str, object]]] = []
        self.requests: list[CorporateActionsRequest] = []
        self.error: Exception | None = None

    def _add(self, kind: str, day: date, **fields: object) -> None:
        self.rows.append((kind, {"id": str(uuid4()), "process_date": day.isoformat(), **fields}))

    def add_merger(self, symbol: str, day: date, *, acquirer_symbol: str | None = None) -> None:
        self._add("cash_mergers", day, acquirer_symbol=acquirer_symbol, acquiree_symbol=symbol, acquiree_cusip="1", rate=1.0, effective_date=day.isoformat())

    def add_worthless(self, symbol: str, day: date) -> None:
        self._add("worthless_removals", day, symbol=symbol, cusip="1")

    def add_rename(self, old: str, new: str, day: date) -> None:
        self._add("name_changes", day, old_symbol=old, old_cusip="1", new_symbol=new, new_cusip="2")

    def get_corporate_actions(self, request_params: CorporateActionsRequest) -> CorporateActionsSet:
        self.requests.append(request_params)
        if self.error is not None:
            raise self.error
        assert request_params.start is not None and request_params.end is not None
        found: dict[str, list[dict[str, object]]] = {}
        for kind, row in self.rows:
            symbols = {row.get(field) for field in ("symbol", "acquirer_symbol", "acquiree_symbol", "old_symbol", "new_symbol")}
            if request_params.start.isoformat() <= str(row["process_date"]) <= request_params.end.isoformat() and (not request_params.symbols or symbols & set(request_params.symbols)):
                found.setdefault(kind, []).append(row)
        return CorporateActionsSet(found)


class FakeNewsClient:
    """A hand-written stand-in for `alpaca.data.historical.news.NewsClient`."""

    def __init__(self) -> None:
        self.articles: list[dict[str, object]] = []
        self.news_requests: list[NewsRequest] = []
        self.raises: BaseException | None = None

    def get_news(self, request_params: NewsRequest) -> alpaca_data_models.news.NewsSet:
        self.news_requests.append(request_params)
        if self.raises is not None:
            raise self.raises
        return alpaca_data_models.news.NewsSet({"news": self.articles, "next_page_token": None})


ET = ZoneInfo("America/New_York")


class FakeRegimeSource:
    """A `RegimeSource` over a fixed series: no network; records every `closes_before` call."""

    def __init__(self, series: RegimeSeries | None = None, error: Exception | None = None) -> None:
        self.series = series if series is not None else RegimeSeries((), (), (), ())
        self.error = error
        self.calls: list[tuple[date, int]] = []

    def closes_before(self, session: date, length: int) -> RegimeSeries:
        self.calls.append((session, length))
        if self.error is not None:
            raise self.error
        return self.series.before(session, length)


def et(year: int, month: int, day: int, hour: int = 0, minute: int = 0, second: int = 0) -> datetime:
    """A tz-aware datetime in market (Eastern) time."""
    return datetime(year, month, day, hour, minute, second, tzinfo=ET)


def make_session(day: date, open_at: time = time(9, 30), close_at: time = time(16, 0)) -> MarketSession:
    return MarketSession(
        open=datetime.combine(day, open_at, tzinfo=ET),
        close=datetime.combine(day, close_at, tzinfo=ET),
    )


def weekday_sessions(first_day: date, count: int) -> list[MarketSession]:
    """`count` regular 09:30-16:00 sessions on consecutive weekdays from
    `first_day`.
    """
    sessions: list[MarketSession] = []
    day = first_day
    while len(sessions) < count:
        if day.weekday() < 5:
            sessions.append(make_session(day))
        day += timedelta(days=1)
    return sessions


def make_bars_frame(closes: Sequence[float], *, start: datetime | None = None, freq: str = "1D") -> pd.DataFrame:
    """An OHLCV frame shaped like `Bars.df`: high = close + 1, low = close - 1."""
    index = pd.date_range(
        start if start is not None else et(2026, 1, 5),
        periods=len(closes),
        freq=freq,
        name="timestamp",
    )
    close = [float(c) for c in closes]
    return pd.DataFrame(
        {
            "open": close,
            "high": [c + 1 for c in close],
            "low": [c - 1 for c in close],
            "close": close,
            "volume": [1000.0] * len(close),
        },
        index=index,
    )


class FakeClock(MarketClock):
    """Manual `MarketClock`: `wait` advances fake time instantly unless `wake`
    is set.

    `on_wait` runs at the start of every `wait` call -- tests use it to inject
    order events or call `stop()` from "outside" the executor loop.
    `next_session_errors` are raised (in order) by `next_session` before any
    session is returned.
    """

    def __init__(self, now: datetime, sessions: Iterable[MarketSession] = ()) -> None:
        self._now = now
        self.sessions = list(sessions)
        self.waits: list[float] = []
        self.on_wait: Callable[[], None] | None = None
        self.next_session_errors: list[BaseException] = []

    def now(self) -> datetime:
        return self._now

    def advance(self, seconds: float) -> None:
        self._now += timedelta(seconds=seconds)

    def wait(self, seconds: float, wake: threading.Event) -> None:
        self.waits.append(seconds)
        if self.on_wait is not None:
            self.on_wait()
        if not wake.is_set():
            self.advance(seconds)

    def next_session(self) -> MarketSession | None:
        if self.next_session_errors:
            raise self.next_session_errors.pop(0)
        return next((s for s in self.sessions if s.close > self._now), None)


class FakeBroker(Broker):
    """In-memory `Broker` for strategy/executor tests: records every call, no I/O.

    Submitted and synced orders go through the real `OrderTracker`, so tests can
    drive fills with `broker.tracker.process_trade_event(...)`.
    """

    name: ClassVar[str] = "fake"

    def __init__(self, clock: MarketClock, strategy_name: str = "momentum", *, is_paper: bool = True) -> None:
        super().__init__(strategy_name, clock=clock, is_paper=is_paper)
        self.account = AccountBalances(cash=Decimal("10000"), portfolio_value=Decimal("25000"), buying_power=Decimal("20000"))
        self.positions: list[Position] = []
        self.remote_orders: dict[str, Order] = {}
        self.orders_to_sync: list[Order] = []
        self.submitted: list[Order] = []
        self.canceled: list[Order] = []
        self.modified: list[tuple[Order, Decimal | None, Decimal | None]] = []
        self.closed: list[tuple[Asset, Decimal]] = []
        self.close_all_calls: list[bool] = []
        self.calls: list[str] = []
        self.last_prices: dict[str, Decimal] = {}
        self.quotes: dict[str, Quote] = {}
        self.bar_frames: dict[str, pd.DataFrame] = {}
        self.timestep_frames: dict[tuple[str, str], pd.DataFrame] = {}
        self.news: Any = None
        self.bars_calls: list[tuple[tuple[str, ...], int, str, bool]] = []
        self.market_data_error: BrokerError | None = None

    def _conform_order(self, order: Order) -> Order:
        return order

    def _submit_order(self, order: Order) -> Order:
        self.submitted.append(order)
        self.tracker.track_unprocessed(order)
        return order

    def cancel_order(self, order: Order) -> None:
        self.canceled.append(order)

    def pull_order(self, identifier: str) -> Order | None:
        return self.remote_orders.get(identifier)

    def pull_orders(self, limit: int = 100) -> list[Order]:
        return list(self.remote_orders.values())[:limit]

    def pull_positions(self) -> list[Position]:
        self.calls.append("pull_positions")
        return list(self.positions)

    def get_account(self) -> AccountBalances:
        return self.account

    def modify_order(
        self,
        order: Order,
        *,
        limit_price: Decimal | None = None,
        stop_price: Decimal | None = None,
    ) -> Order:
        self.modified.append((order, limit_price, stop_price))
        replacement = dataclasses.replace(
            order,
            identifier=uuid4().hex,
            limit_price=limit_price if limit_price is not None else order.limit_price,
            stop_price=stop_price if stop_price is not None else order.stop_price,
            status=OrderStatus.UNPROCESSED,
            transactions=[],
            filled_quantity=Decimal(0),
        )
        self.tracker.mark_replaced(order, replacement)
        return replacement

    def close_position(self, asset: Asset, fraction: Decimal = Decimal(1)) -> Order | None:
        self.closed.append((asset, fraction))
        return None

    def close_all_positions(self, cancel_orders: bool = True) -> list[Order]:
        self.close_all_calls.append(cancel_orders)
        return []

    def sync_open_orders(self) -> list[Order]:
        self.calls.append("sync_open_orders")
        for order in self.orders_to_sync:
            self.tracker.track_unprocessed(order)
        return list(self.orders_to_sync)

    def _check_market_data(self) -> None:
        if self.market_data_error is not None:
            raise self.market_data_error

    def get_last_price(self, asset: Asset) -> Decimal | None:
        self._check_market_data()
        return self.last_prices.get(asset.symbol)

    def get_last_prices(self, assets: Sequence[Asset]) -> dict[Asset, Decimal | None]:
        self._check_market_data()
        return {asset: self.last_prices.get(asset.symbol) for asset in assets}

    def get_quote(self, asset: Asset) -> Quote | None:
        self._check_market_data()
        return self.quotes.get(asset.symbol)

    def get_bars(
        self,
        assets: Sequence[Asset],
        length: int,
        timestep: str = "day",
        *,
        include_after_hours: bool = True,
    ) -> dict[Asset, Bars]:
        self._check_market_data()
        requested = list(assets)
        symbols = tuple(asset.symbol for asset in requested)
        self.bars_calls.append((symbols, length, timestep, include_after_hours))
        frames = {asset: self.timestep_frames.get((asset.symbol, timestep), self.bar_frames.get(asset.symbol)) for asset in requested}
        return {asset: Bars(asset=asset, timestep=timestep, df=frame.iloc[-length:]) for asset, frame in frames.items() if frame is not None}

    def news_provider(self) -> Any:
        return self.news

    def start_stream(self) -> None:
        self.calls.append("start_stream")

    def stop_stream(self, timeout: float = 5.0) -> None:
        self.calls.append("stop_stream")


class TickingBroker(FakeBroker):
    """A `FakeBroker` whose last price of a symbol in `ticks` moves to its new value right after its first read.

    It models a live quote ticking between a caller's sizing read and the budget check in `Strategy.submit_order`.
    """

    def __init__(self, clock: MarketClock, strategy_name: str = "momentum", *, ticks: dict[str, Decimal]) -> None:
        super().__init__(clock, strategy_name)
        self.ticks = dict(ticks)

    def get_last_price(self, asset: Asset) -> Decimal | None:
        price = super().get_last_price(asset)
        if asset.symbol in self.ticks:
            self.last_prices[asset.symbol] = self.ticks.pop(asset.symbol)
        return price


# --- agent memory ---------------------------------------------------------------

MEMORY_START = et(2026, 9, 14, 10, 0)
MEMORY_WALL_TIME = datetime(2026, 9, 14, 14, 0, 5, tzinfo=UTC)


def make_memory_store(directory: Path, clock: FakeClock | None = None, *, fresh: bool = False) -> MemoryStore:
    """A `MemoryStore` at `directory/memory.sqlite`, on fake time (`MEMORY_START` by default)."""
    clock = clock if clock is not None else FakeClock(MEMORY_START)
    return MemoryStore(
        directory / DB_FILE_NAME,
        strategy_name="momentum",
        now=clock.now,
        wall_clock=lambda: MEMORY_WALL_TIME,
        fresh=fresh,
    )


def memory_rows(store: MemoryStore, sql: str, params: Sequence[object] = ()) -> list[dict[str, Any]]:
    """Raw rows from the store's database, read on the test's own connection."""
    with closing(sqlite3.connect(store.db_path)) as conn:
        conn.row_factory = sqlite3.Row
        return [dict(row) for row in conn.execute(sql, params)]


def db_rows(db_path: Path, sql: str) -> list[tuple[Any, ...]]:
    """Rows of one query on a SQLite file, on a connection that is closed afterwards."""
    with closing(sqlite3.connect(db_path)) as conn:
        return conn.execute(sql).fetchall()


def responses_reply(
    text: str = "",
    *,
    reasoning: str = "",
    tool_calls: Sequence[tuple[str, dict[str, Any]]] = (),
    status: str = "completed",
    incomplete_reason: str | None = None,
    reasoning_tokens: int = 0,
) -> Any:
    """The `AIMessage` langchain builds from a real `/v1/responses` body: reasoning, text and tool-call blocks in `content`."""
    from langchain_openai.chat_models.base import _construct_lc_result_from_responses_api
    from openai.types.responses import Response

    output: list[dict[str, Any]] = []
    if reasoning:
        output.append({"type": "reasoning", "id": "rs_1", "summary": [], "content": [{"type": "reasoning_text", "text": reasoning}]})
    if text:
        output.append({"type": "message", "id": "msg_1", "role": "assistant", "status": "completed", "content": [{"type": "output_text", "text": text, "annotations": []}]})
    for index, (name, arguments) in enumerate(tool_calls):
        output.append({"type": "function_call", "id": f"fc_{index}", "call_id": f"call_{index}", "name": name, "arguments": json.dumps(arguments), "status": "completed"})
    body = {
        "id": "resp_1",
        "object": "response",
        "created_at": 0,
        "model": "m",
        "status": status,
        "incomplete_details": {"reason": incomplete_reason} if incomplete_reason else None,
        "parallel_tool_calls": True,
        "tool_choice": "auto",
        "tools": [],
        "output": output,
        "usage": {
            "input_tokens": 10,
            "output_tokens": 20,
            "total_tokens": 30,
            "input_tokens_details": {"cached_tokens": 0, "cache_write_tokens": 0},
            "output_tokens_details": {"reasoning_tokens": reasoning_tokens},
        },
    }
    return _construct_lc_result_from_responses_api(Response.model_validate(body), output_version=None).generations[0].message


class FakeToolCallingChatModel(GenericFakeChatModel):
    """`GenericFakeChatModel` with `bind_tools` stubbed out.

    The base class doesn't implement tool binding (it raises `NotImplementedError`), but
    `create_agent` always calls `model.bind_tools(...)` when the agent has tools. This fake
    scripts its responses directly via `messages`, so it doesn't need real tool-schema binding --
    returning `self` unchanged is enough.
    """

    def bind_tools(self, tools: object, **kwargs: object) -> FakeToolCallingChatModel:
        return self


class RecordingToolCallingChatModel(GenericFakeChatModel):
    """`GenericFakeChatModel` that records the options of every call it answers, in order, in `calls`.

    `create_agent` binds a request's `tool_choice` and `model_settings` (`max_tokens`, `extra_body`, ...) to the
    model; this fake keeps them bound (`bind`, unlike `FakeToolCallingChatModel`), so they reach `_generate`.
    """

    calls: list[dict[str, Any]] = []  # pydantic copies the default: each instance has its own list

    def bind_tools(self, tools: object, **kwargs: Any) -> Any:
        return self.bind(**kwargs)

    def _generate(self, messages: Any, stop: Any = None, run_manager: Any = None, **kwargs: Any) -> Any:
        self.calls.append(kwargs)
        return super()._generate(messages, stop=stop, run_manager=run_manager, **kwargs)


# --- IBKR (ib_async) objects ------------------------------------------------------

_IB_TIME = datetime(2026, 9, 22, 14, 0, tzinfo=UTC)


def make_ib_trade(
    *,
    symbol: str = "AAPL",
    action: str = "BUY",
    quantity: float = 10.0,
    order_type: str = "MKT",
    tif: str = "DAY",
    lmt_price: float = ib_async.util.UNSET_DOUBLE,
    aux_price: float = ib_async.util.UNSET_DOUBLE,
    order_ref: str = "s:abc",
    status: str = "Submitted",
    filled: float = 0.0,
    avg_fill_price: float = 0.0,
    order_id: int = 1,
    perm_id: int = 1001,
    client_id: int = 1,
    log_message: str = "",
    log_error_code: int = 0,
) -> Trade:
    order = IbOrder(
        orderId=order_id,
        clientId=client_id,
        permId=perm_id,
        action=action,
        totalQuantity=quantity,
        orderType=order_type,
        lmtPrice=lmt_price,
        auxPrice=aux_price,
        tif=tif,
        orderRef=order_ref,
    )
    order_status = IbOrderStatus(
        orderId=order_id,
        status=status,
        filled=filled,
        remaining=quantity - filled,
        avgFillPrice=avg_fill_price,
        permId=perm_id,
        clientId=client_id,
    )
    log = [TradeLogEntry(time=_IB_TIME, status=status, message=log_message, errorCode=log_error_code)]
    return Trade(contract=Stock(symbol, "SMART", "USD"), order=order, orderStatus=order_status, fills=[], log=log)


def make_ib_fill(
    *,
    order_ref: str = "s:abc",
    exec_id: str = "e1",
    shares: float = 10.0,
    price: float = 100.0,
    cum_qty: float = 10.0,
    avg_price: float = 100.0,
    symbol: str = "AAPL",
) -> Fill:
    execution = Execution(
        execId=exec_id,
        time=_IB_TIME,
        shares=shares,
        price=price,
        cumQty=cum_qty,
        avgPrice=avg_price,
        orderRef=order_ref,
        side="BOT",
    )
    return Fill(contract=Stock(symbol, "SMART", "USD"), execution=execution, commissionReport=IbCommissionReport(), time=_IB_TIME)


def make_ib_portfolio_item(
    *,
    symbol: str = "AAPL",
    position: float = 10.0,
    market_price: float = 101.0,
    market_value: float = 1010.0,
    average_cost: float = 100.0,
    unrealized_pnl: float = 10.0,
    account: str = "DU123",
) -> PortfolioItem:
    return PortfolioItem(
        contract=Stock(symbol, "SMART", "USD"),
        position=position,
        marketPrice=market_price,
        marketValue=market_value,
        averageCost=average_cost,
        unrealizedPNL=unrealized_pnl,
        realizedPNL=0.0,
        account=account,
    )


def make_ib_summary(
    *,
    account: str = "DU123",
    cash: str = "10000",
    net_liquidation: str = "25000",
    buying_power: str = "10000",
    currency: str = "USD",
) -> list[AccountValue]:
    def value(tag: str, amount: str) -> AccountValue:
        return AccountValue(account=account, tag=tag, value=amount, currency=currency, modelCode="")

    return [
        value("TotalCashValue", cash),
        value("NetLiquidation", net_liquidation),
        value("BuyingPower", buying_power),
        AccountValue(account=account, tag="AccountType", value="INDIVIDUAL", currency="", modelCode=""),
    ]


class FakeIB:
    """Stand-in for `ib_async.IB`: the methods `IbkrConnection`/`IbkrBroker` call, real `eventkit`
    events, and real `ib_async` objects in and out. Tests configure and drive it directly.
    """

    def __init__(self, *, accounts: Sequence[str] = ("DU123",)) -> None:
        self.orderStatusEvent = IbEvent("orderStatusEvent")
        self.execDetailsEvent = IbEvent("execDetailsEvent")
        self.errorEvent = IbEvent("errorEvent")
        self.disconnectedEvent = IbEvent("disconnectedEvent")
        self.connected = False
        self.connect_calls: list[tuple[str, int, int]] = []
        self.connect_errors: list[Exception] = []  # one popped per connect attempt
        self.client_id = 0
        self.accounts = list(accounts)
        self.summary: list[AccountValue] = make_ib_summary(account=self.accounts[0] if self.accounts else "DU123")
        self.portfolio_items: list[PortfolioItem] = []
        self.all_trades: list[Trade] = []
        self.foreign_open_trades: list[Trade] = []
        self.executions: list[Fill] = []
        self.placed: list[tuple[Stock, IbOrder]] = []
        self.canceled: list[IbOrder] = []
        self.global_cancels = 0
        self.unknown_symbols: set[str] = set()
        self.place_status = "Submitted"
        self.place_log_message = ""
        self.place_log_error_code = 0
        self._next_order_id = 1

    async def connectAsync(self, host: str, port: int, clientId: int, timeout: float | None = None, **_: object) -> None:
        self.connect_calls.append((host, port, clientId))
        if self.connect_errors:
            raise self.connect_errors.pop(0)
        self.connected = True
        self.client_id = clientId

    def isConnected(self) -> bool:
        return self.connected

    def disconnect(self) -> None:
        self.connected = False
        self.disconnectedEvent.emit()

    def managedAccounts(self) -> list[str]:
        return list(self.accounts)

    async def accountSummaryAsync(self, account: str = "") -> list[AccountValue]:
        return list(self.summary)

    async def qualifyContractsAsync(self, *contracts: Stock) -> list[Stock | None]:
        return [None if c.symbol in self.unknown_symbols else Stock(c.symbol, c.exchange, c.currency, conId=100 + len(c.symbol)) for c in contracts]

    def placeOrder(self, contract: Stock, order: IbOrder) -> Trade:
        self.placed.append((contract, order))
        existing = next((t for t in self.all_trades if order.orderId and t.order.orderId == order.orderId), None)
        if existing is not None:  # a modification: IBKR edits the order in place
            existing.order = order
            return existing
        order.orderId = self._next_order_id
        order.permId = 1000 + self._next_order_id
        order.clientId = self.client_id
        self._next_order_id += 1
        trade = make_ib_trade(
            symbol=contract.symbol,
            action=order.action,
            quantity=order.totalQuantity,
            order_type=order.orderType,
            order_ref=order.orderRef,
            status=self.place_status,
            order_id=order.orderId,
            perm_id=order.permId,
            client_id=self.client_id,
            log_message=self.place_log_message,
            log_error_code=self.place_log_error_code,
        )
        trade.order = order
        self.all_trades.append(trade)
        return trade

    def cancelOrder(self, order: IbOrder) -> None:
        self.canceled.append(order)

    def reqGlobalCancel(self) -> None:
        self.global_cancels += 1

    def openTrades(self) -> list[Trade]:
        return [t for t in self.all_trades if not t.isDone()]

    def trades(self) -> list[Trade]:
        return list(self.all_trades)

    async def reqAllOpenOrdersAsync(self) -> list[Trade]:
        return self.openTrades() + list(self.foreign_open_trades)

    async def reqExecutionsAsync(self, execFilter: object = None) -> list[Fill]:
        return list(self.executions)

    def portfolio(self, account: str = "") -> list[PortfolioItem]:
        return list(self.portfolio_items)


# --- backtest data ------------------------------------------------------------------


def minute_ohlc(first: datetime, rows: Sequence[tuple[float, float, float, float, float]]) -> pd.DataFrame:
    """Consecutive one-minute `(open, high, low, close, volume)` rows from `first` (tz-aware), shaped like `Bars.df`."""
    index = pd.date_range(first, periods=len(rows), freq="1min", name="timestamp")
    return pd.DataFrame(list(rows), columns=["open", "high", "low", "close", "volume"], index=index, dtype=float)


class FrameDataSource(BacktestDataSource):
    """In-memory `BacktestDataSource`: frames indexed by bar CLOSE time, keyed by `(symbol, timestep)`."""

    name: ClassVar[str] = "frames"

    def __init__(self, frames: dict[tuple[str, str], pd.DataFrame], sessions: Sequence[MarketSession] = ()) -> None:
        self.frames = frames
        self._sessions = list(sessions)
        self.load_calls: list[tuple[tuple[str, ...], datetime, datetime, str]] = []

    def load(self, assets: Sequence[Asset], start: datetime, end: datetime, timestep: str) -> None:
        self.load_calls.append((tuple(asset.symbol for asset in assets), start, end, timestep))

    def bars(self, asset: Asset, cutoff: datetime, length: int, timestep: str) -> Bars | None:
        frame = self.frames.get((asset.symbol, timestep))
        if frame is None:
            return None
        visible = frame[frame.index <= cutoff]
        if visible.empty:
            return None
        return Bars(asset=asset, timestep=timestep, df=visible.tail(length))

    def sessions(self, start: datetime, end: datetime) -> list[MarketSession]:
        return [s for s in self._sessions if start.date() <= s.open.date() <= end.date()]


class FakeNewsProvider:
    """A `NewsProvider` over canned lean articles per symbol, filtered to `[start, end]` like the real one."""

    def __init__(self, articles: dict[str, list[dict[str, object]]] | None = None) -> None:
        self.articles = articles or {}
        self.calls: list[tuple[tuple[str, ...], datetime | None, datetime, int, bool]] = []
        self.sorts: list[str | None] = []  # the `sort` of each call, parallel to `calls` (kept apart so the 5-tuple unpacks stay valid)

    def get_news(
        self,
        symbols: Sequence[str] = (),
        *,
        start: datetime | None = None,
        end: datetime,
        limit: int = 10,
        include_content: bool = False,
        sort: str | None = None,
    ) -> list[dict[str, object]]:
        """`sort` None keeps insertion order; "asc"/"desc" order the in-window articles by `created_at` (Alpaca's own key is the update time) before `limit`."""
        if sort not in (None, "asc", "desc"):
            raise ValueError(f"sort must be 'asc', 'desc' or None, got {sort!r}")
        self.calls.append((tuple(symbols), start, end, limit, include_content))
        self.sorts.append(sort)
        rows = [a for symbol in symbols for a in self.articles.get(symbol, [])]
        in_window = [a for a in rows if (start is None or datetime.fromisoformat(str(a["created_at"])) >= start) and datetime.fromisoformat(str(a["created_at"])) <= end]
        if sort is not None:
            in_window = sorted(in_window, key=lambda a: datetime.fromisoformat(str(a["created_at"])), reverse=sort == "desc")
        return in_window[:limit]


# --- Tastytrade JSON (dasherized, as the REST API and the account streamer send it) --------


def make_tt_fill(fill_id: str = "f1", quantity: str = "10", price: str = "150.0") -> dict[str, Any]:
    return {"fill-id": fill_id, "quantity": quantity, "fill-price": price, "filled-at": "2026-10-15T14:00:00.000+00:00", "destination-venue": "TEST"}


def make_tt_order(
    *,
    order_id: int = 1001,
    status: str = "Live",
    action: str = "Buy to Open",
    symbol: str = "AAPL",
    quantity: str | None = "10",
    fills: Sequence[dict[str, Any]] = (),
    external: str | None = "s:abc",
    **overrides: Any,
) -> dict[str, Any]:
    """A Tastytrade order snapshot; `overrides` use the API's dasherized keys (pass them with `**{"order-type": ...}`)."""
    leg: dict[str, Any] = {"instrument-type": "Equity", "symbol": symbol, "action": action, "fills": list(fills)}
    order: dict[str, Any] = {
        "id": order_id,
        "account-number": "5WT00001",
        "time-in-force": "Day",
        "order-type": "Limit",
        "price": "150.0",
        "price-effect": "Debit" if action.startswith("Buy") else "Credit",
        "status": status,
        "underlying-symbol": symbol,
        "underlying-instrument-type": "Equity",
        "cancellable": True,
        "editable": True,
        "edited": False,
        "source": "trading-agent-framework",
        "legs": [leg],
    }
    if quantity is not None:
        leg["quantity"] = leg["remaining-quantity"] = quantity
        order["size"] = quantity
    if external is not None:
        order["external-identifier"] = external
    order.update(overrides)
    return order


def make_tt_position(*, symbol: str = "AAPL", quantity: str = "10", direction: str = "Long", average_open_price: str = "150.0", instrument_type: str = "Equity") -> dict[str, Any]:
    return {
        "account-number": "5WT00001",
        "symbol": symbol,
        "instrument-type": instrument_type,
        "underlying-symbol": symbol,
        "quantity": quantity,
        "quantity-direction": direction,
        "average-open-price": average_open_price,
        "close-price": "151.0",
        "multiplier": 1,
    }


class FakeTastytradeSession:
    """Hand-written stand-in for `TastytradeSession`: canned answers per (method, path), every call recorded.

    An answer is a dict (returned), a callable `(json, params) -> dict` (called), or an exception (raised).
    `get_all` reads the answer's `items`. A missing route is a 404 `TastytradeHTTPError`, like the real API.
    """

    def __init__(self) -> None:
        self.responses: dict[tuple[str, str], Any] = {}
        self.calls: list[tuple[str, str, Any, Any]] = []
        self.closed = False

    def _answer(self, method: str, path: str, json: Any = None, params: Any = None) -> Any:
        from trading_agent_framework.brokers.tastytrade.client import TastytradeHTTPError

        self.calls.append((method, path, json, params))
        if (method, path) not in self.responses:
            raise TastytradeHTTPError(404, f"Tastytrade {method} {path}: 404 not_found: no route")
        answer = self.responses[(method, path)]
        if callable(answer):
            answer = answer(json, params)
        if isinstance(answer, BaseException):
            raise answer
        return answer

    def posted(self, path: str) -> list[Any]:
        return [json for method, p, json, _ in self.calls if method == "POST" and p == path]

    def access_token(self, *, force: bool = False) -> str:
        return "token"

    def get(self, path: str, *, params: Any = None) -> dict[str, Any]:
        return self._answer("GET", path, None, params)

    def post(self, path: str, *, json: Any = None) -> dict[str, Any]:
        return self._answer("POST", path, json)

    def put(self, path: str, *, json: Any = None) -> dict[str, Any]:
        return self._answer("PUT", path, json)

    def delete(self, path: str) -> dict[str, Any]:
        return self._answer("DELETE", path) or {}

    def get_all(self, path: str, *, params: Any = None, max_items: int | None = None) -> list[dict[str, Any]]:
        items = list(self._answer("GET", path, None, params).get("items") or [])
        return items[:max_items] if max_items is not None else items

    def close(self) -> None:
        self.closed = True
