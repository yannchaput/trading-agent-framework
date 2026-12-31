"""`TastytradeBroker`: Tastytrade (REST API + account streamer) for trading, account and positions; Alpaca for market data, the calendar and news.

Wiring only: translation lives in the pure `orders`/`account` modules, HTTP in `TastytradeSession`,
the websocket in `TastytradeAccountStream`, and event handling in `TastytradeOrderEvents`.
"""

from __future__ import annotations

import logging
import threading
import time
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from datetime import date, datetime, timedelta
from decimal import ROUND_FLOOR, Decimal
from typing import TYPE_CHECKING, Any, ClassVar, NoReturn
from urllib.parse import quote

from trading_agent_framework.brokers.alpaca.clock import AlpacaMarketClock
from trading_agent_framework.brokers.alpaca.data import AlpacaMarketData
from trading_agent_framework.brokers.alpaca.news import lazy_news_provider
from trading_agent_framework.brokers.base import Broker
from trading_agent_framework.brokers.news import NewsProvider
from trading_agent_framework.brokers.shorting import is_opening
from trading_agent_framework.brokers.tastytrade import account, orders
from trading_agent_framework.brokers.tastytrade.client import TastytradeHTTPError, TastytradeSession
from trading_agent_framework.brokers.tastytrade.events import TastytradeOrderEvents
from trading_agent_framework.brokers.tastytrade.stream import StreamSocket, TastytradeAccountStream
from trading_agent_framework.brokers.tracker import OrderTracker
from trading_agent_framework.entities.account import AccountBalances
from trading_agent_framework.entities.asset import Asset
from trading_agent_framework.entities.bars import Bars
from trading_agent_framework.entities.enums import ENDED_ORDER_STATUSES, OrderEvent, OrderIntent, OrderSide, OrderStatus, OrderType, PositionSide
from trading_agent_framework.entities.order import Order
from trading_agent_framework.entities.position import Position
from trading_agent_framework.entities.quote import Quote
from trading_agent_framework.utils.clock import MarketClock
from trading_agent_framework.utils.errors import BrokerError, BrokerRefusedError, BrokerUncertainError, OrderValidationError

if TYPE_CHECKING:
    from trading_agent_framework.config.env import AlpacaCredentials, TastytradeSettings

logger = logging.getLogger(__name__)

_Prices = tuple[Decimal | None, Decimal | None, Decimal | None]  # limit, stop, stop-limit
_MODIFIABLE = frozenset({OrderType.LIMIT, OrderType.STOP, OrderType.STOP_LIMIT})
# A cancel or replace refused (422) while the order is still arriving is resent this often, this far apart.
_ARRIVING_ATTEMPTS = 8
_ARRIVING_WAIT = 0.25  # seconds


_MIN_SHORT_EQUITY = Decimal(2000)  # dollars: the least a margin account needs to sell short
_BLOCKING_STATUSES = ("is-closed", "is-frozen", "is-closing-only", "is-risk-reducing-only")  # `trading-status` flags

_CONFIRMED_MISSES = 2  # counted conclusive lookups that must miss an unknown write before it is ruled out
# A miss counts only this long after the write was recorded and after the previous counted miss: Tastytrade's
# listings lag a fresh order, so lookups made back to back prove nothing.
UNKNOWN_WRITE_GRACE = timedelta(seconds=30)
_MISSING_FILLS_GRACE = timedelta(seconds=20)  # then a `Filled` order counts as filled whole, although some fills never showed
_SEARCH_LIMIT = 1000  # newest orders searched for one whose Tastytrade id is not known


@dataclass(slots=True)
class _Unknown:
    """A submit or replace whose outcome is unknown. It is decided later by `_resolve_unknown_writes`, never in the failing call.

    For a modify, `tt_id` is the superseded original and `previous` the prices to restore.
    """

    order: Order
    kind: str  # "submit" | "modify"
    recorded_at: datetime
    tt_id: str | None = None
    previous: _Prices | None = None
    misses: int = 0
    last_miss_at: datetime | None = None


class TastytradeBroker(Broker):
    """Broker implementation for a Tastytrade account (REST orders plus an account streamer)."""

    name: ClassVar[str] = "tastytrade"

    def __init__(
        self,
        strategy_name: str,
        session: TastytradeSession,
        *,
        account_number: str,
        streamer_url: str,
        market_data: AlpacaMarketData,
        tracker: OrderTracker | None = None,
        clock: MarketClock | None = None,
        is_paper: bool = True,
        news_provider_factory: Callable[[], NewsProvider] | None = None,
        stream_connect: Callable[[str], StreamSocket] | None = None,
        sleep: Callable[[float], None] = time.sleep,
    ) -> None:
        """Build the broker around an authenticated session, the account and an Alpaca market-data source.

        Args:
            strategy_name: Name that prefixes every client order id.
            session: Authenticated Tastytrade REST session.
            account_number: Account the broker trades.
            streamer_url: URL of the account streamer websocket.
            market_data: Alpaca-backed market data used for prices, quotes and bars.
            tracker: Order tracker; a fresh one is created when omitted.
            clock: Market clock; defaults to the market-data calendar clock.
            is_paper: Whether the account is a sandbox account.
            news_provider_factory: Builds the news provider on first use.
            stream_connect: Opens the streamer websocket (injected in tests); the real websocket client when omitted.
            sleep: Waits between resends of an order that is still arriving (injected in tests).
        """
        super().__init__(
            strategy_name,
            tracker,
            clock=clock if clock is not None else AlpacaMarketClock(market_data.calendar_client),
            is_paper=is_paper,
        )
        self._session = session
        self._account_number = account_number
        self._market_data = market_data
        self._news_provider: NewsProvider | None = None
        self._news_provider_factory = news_provider_factory
        self._events = TastytradeOrderEvents(self.tracker, strategy_name)
        self._eligible: dict[str, bool] = {}
        self._sleep = sleep
        # Writes whose outcome is unknown: only _resolve_unknown_writes decides them (serialized by this lock).
        self._resolve_lock = threading.RLock()
        self._unknown: dict[str, _Unknown] = {}
        self._fills_missing_since: dict[str, datetime] = {}  # by order identifier: when it first read `Filled` without all its fills
        connect: dict[str, Any] = {"connect": stream_connect} if stream_connect is not None else {}
        self._stream = TastytradeAccountStream(streamer_url, account_number, session.access_token, self._events.apply, self.reconcile, **connect)

    @classmethod
    def from_settings(
        cls,
        strategy_name: str,
        settings: TastytradeSettings,
        *,
        data: AlpacaCredentials,
        news: Callable[[], AlpacaCredentials] | None = None,
        session: TastytradeSession | None = None,
        market_data: AlpacaMarketData | None = None,
        allow_short: bool = False,
    ) -> TastytradeBroker:
        """Open the session and check the account; any failure closes the session before raising."""
        market_data = market_data if market_data is not None else AlpacaMarketData.from_credentials(data)
        session = session if session is not None else TastytradeSession(settings)
        try:
            broker = cls(
                strategy_name,
                session,
                account_number=settings.account_number,
                streamer_url=settings.streamer_url,
                market_data=market_data,
                is_paper=settings.is_paper,
                news_provider_factory=lazy_news_provider(news) if news is not None else None,
            )
            broker.allow_short = allow_short
            broker.configure_account()
        except BaseException:
            session.close()
            raise
        return broker

    # --- account ---------------------------------------------------------------------

    @property
    def account_number(self) -> str:
        """Account number the broker trades."""
        return self._account_number

    def _path(self, suffix: str) -> str:
        """Build an account-scoped REST path from `suffix`."""
        return f"/accounts/{self._account_number}{suffix}"

    def configure_account(self) -> None:
        """Tastytrade cannot switch margin off via the API: check the account instead."""
        items = self._session.get("/customers/me/accounts").get("items") or []
        for warning in account.check_account(items, self._account_number, is_paper=self.is_paper, allow_short=self.allow_short):
            logger.warning(warning)
        logger.info("Tastytrade account %s checked (sandbox=%s)", self._account_number, self.is_paper)

    def get_account(self) -> AccountBalances:
        """Fetch the account balances."""
        return account.parse_balances(self._session.get(self._path("/balances")))

    # --- short selling ---------------------------------------------------------------

    def is_shortable(self, symbol: str) -> bool:
        """Whether `symbol` may be sold short now: shorting is on and Tastytrade lists it as easy to borrow.

        Raises:
            BrokerError: the lookup failed, other than on an unknown symbol.
        """
        if not self.allow_short:
            return False
        try:
            data = self._session.get(self._equity_path(symbol))
        except TastytradeHTTPError as exc:
            if exc.status_code == 404:
                return False
            raise
        self._note_fractional(symbol, data)  # spares the submit the same request; the lendability is never kept: it changes
        return data.get("lendability") == "Easy To Borrow" and data.get("active") is True and data.get("is-closing-only") is not True

    def shorting_problem(self) -> str | None:
        """Why this account cannot short, as a sentence; None when it can. No real order is sent.

        Raises:
            BrokerError: a check could not be made.
        """
        if not self.allow_short:
            return super().shorting_problem()
        status = self._session.get(self._path("/trading-status"))
        for flag in _BLOCKING_STATUSES:
            if status.get(flag):
                return f"Tastytrade restricts this account ({flag}): it cannot sell short."
        equity = self.get_account().portfolio_value
        if equity < _MIN_SHORT_EQUITY:
            return f"The Tastytrade account has ${equity} of equity: short selling needs at least ${_MIN_SHORT_EQUITY:,}."
        return self._dry_run_problem()

    def dry_run(self, order: Order) -> dict[str, Any]:
        """Tastytrade's answer when it is asked to check `order` without placing it; a refusal raises `TastytradeHTTPError`."""
        return self._session.post(self._path("/orders/dry-run"), json=orders.build_order_json(order))

    def _dry_run_problem(self) -> str | None:
        """Tastytrade's reason to refuse a short of one SPY share, asked with a dry run; None when it accepts."""
        spy = Asset("SPY")
        price = self.get_last_price(spy)
        if price is None:
            raise BrokerError("cannot check short selling at Tastytrade: SPY has no last price")
        order = Order(self.strategy_name, spy, OrderSide.SELL, OrderType.STOP, quantity=Decimal(1), stop_price=price / 2, intent=OrderIntent.OPEN)
        try:
            answer = self.dry_run(order)
        except BrokerUncertainError as exc:  # a dry run places nothing, so its outcome is never uncertain
            raise BrokerError(f"the dry run of a short sale failed: {exc}") from exc
        except TastytradeHTTPError as exc:
            if exc.status_code >= 500:  # the token request failed
                raise
            return f"Tastytrade refuses short sales on this account: {exc}"
        for warning in answer.get("warnings") or []:
            logger.warning("Tastytrade dry run of a short sale: %s", warning)
        return None

    # --- orders ----------------------------------------------------------------------

    @staticmethod
    def _equity_path(symbol: str) -> str:
        """The REST path of a US stock."""
        return f"/instruments/equities/{quote(orders.to_tastytrade_symbol(symbol), safe='')}"

    def _fractional_eligible(self, asset: Asset) -> bool:
        """Whether `asset` can be traded in fractional shares (cached per symbol)."""
        symbol = asset.symbol
        if symbol not in self._eligible:
            try:
                data = self._session.get(self._equity_path(symbol))
            except TastytradeHTTPError as exc:
                if exc.status_code == 404:
                    raise OrderValidationError(f"Tastytrade does not know the US stock {symbol}") from exc
                raise
            self._note_fractional(symbol, data)
        return self._eligible[symbol]

    def _note_fractional(self, symbol: str, equity: Mapping[str, Any]) -> None:
        """Remember whether the stock can be traded in fractional shares, from its `/instruments/equities` answer."""
        # PROVISIONAL field name: the sandbox's AAPL payload has no such key (and refuses fractional AAPL orders),
        # so a missing flag means "not eligible" and fractional quantities are floored to whole shares.
        self._eligible[symbol] = bool(equity.get("is-fractional-quantity-eligible"))

    def _conform_order(self, order: Order) -> Order:
        """Conform `order` to Tastytrade's rules, resolving notional orders to whole shares when the asset is not fractional."""
        eligible = self._fractional_eligible(order.asset)
        last_price = self._market_data.get_last_price(order.asset) if order.notional is not None and not eligible else None
        return orders.conform_order(order, fractional_eligible=eligible, last_price=last_price)

    def _external_identifier(self, order: Order) -> str:
        """Always `{strategy}:{identifier-or-client-id}`: `sync_open_orders` adopts by that prefix after a restart."""
        if not order.client_order_id:
            return orders.external_identifier_for(self.strategy_name, order.identifier)
        if order.client_order_id.startswith(f"{self.strategy_name}:"):
            return order.client_order_id
        return orders.external_identifier_for(self.strategy_name, order.client_order_id)

    @staticmethod
    def _with_id(data: object) -> Mapping[str, Any] | None:
        """`data` when it is an order snapshot carrying an id, else None."""
        return data if isinstance(data, Mapping) and data.get("id") is not None else None

    def _apply(self, data: Mapping[str, Any]) -> bool:
        """`TastytradeOrderEvents.apply`, with a malformed snapshot logged instead of raised."""
        try:
            return self._events.apply(data)
        except BrokerError:
            logger.exception("Applying the Tastytrade order snapshot %s failed", data.get("id"))
            return False

    def _submit_order(self, order: Order) -> Order:
        """Submit `order` to Tastytrade with a deterministic external identifier so an unconfirmed write can be reconciled later."""
        order.client_order_id = self._external_identifier(order)
        if self.allow_short and order.intent is None:  # what the shared rules assume, so that every close is strict
            order.intent = OrderIntent.OPEN if is_opening(order) else OrderIntent.CLOSE
        body = orders.build_order_json(order)
        external = order.client_order_id
        self.tracker.track_unprocessed(order)  # before posting: the stream can report the order before the call returns
        placed: Mapping[str, Any] | None = None
        unknown: str | None = None  # why the outcome is unknown; None once Tastytrade's answer is known
        try:
            response = self._session.post(self._path("/orders"), json=body)
        except TastytradeHTTPError as exc:  # a definite rejection (4xx): the order does not exist
            self._fail(order, str(exc), cause=exc, error=BrokerRefusedError)
        except BrokerUncertainError as exc:  # timeout, transport failure, 5xx, unreadable 2xx
            unknown = str(exc)
        except Exception as exc:
            self._fail(order, str(exc), cause=exc)
        else:
            placed = self._with_id(response.get("order"))
            if placed is None:  # a 2xx that names no order: it may well have been accepted
                unknown = "Tastytrade answered without an order id"
        if placed is None:
            placed = self._confirm_submission(order, external, unknown or "")
        self._events.register(order, str(placed["id"]))
        order.update_raw(dict(placed))
        with self._events.locked():  # the stream owns the status from the first event on
            if order.status is OrderStatus.UNPROCESSED:
                order.status = OrderStatus.SUBMITTED  # from here on, TastytradeOrderEvents owns its status
        self._apply(placed)  # a sandbox $2 limit is already Filled here
        return order

    def _fail(self, order: Order, message: str, *, cause: BaseException | None = None, error: type[BrokerError] = BrokerError) -> NoReturn:
        """Mark `order` as errored, untrack it and raise `error` (the order is updated before raising)."""
        order.set_error(message)  # BEFORE raising -- lumibot's contract
        self.tracker.untrack(order)
        raise error(f"Tastytrade order {order.identifier} failed: {message}") from cause

    def _find_order(self, matches: Callable[[Mapping[str, Any]], bool], since: date | None = None) -> tuple[dict[str, Any] | None, bool]:
        """`(order, conclusive)`: the first live, then `since`'s (default today's) order matching `matches`.

        `conclusive` is False when a lookup failed: a None order then means "unknown", not "absent".
        """
        today = (since if since is not None else self.clock.now().date()).isoformat()
        conclusive = True
        for path, params in ((self._path("/orders/live"), None), (self._path("/orders"), {"start-date": today, "sort": "Desc"})):
            try:
                items = self._session.get_all(path, params=params)
            except BrokerError:
                logger.exception("Looking up Tastytrade orders at %s failed", path)
                conclusive = False
                continue
            found = next((item for item in items if matches(item)), None)
            if found is not None:
                return found, True
        return None, conclusive

    def _stream_confirmed(self, order: Order) -> Mapping[str, Any] | None:
        """A snapshot (at least `{"id": ...}`) of an order the account stream has already registered, else None."""
        tt_id = self._events.tt_id_of(order)
        if tt_id is None:
            return None
        try:
            snapshot = self._with_id(self._session.get(self._path(f"/orders/{tt_id}")))
        except BrokerError:
            logger.exception("Re-reading Tastytrade order %s failed", tt_id)
            snapshot = None
        logger.warning("Order %s: the outcome was unknown, but the account stream already reported it (id %s)", order.identifier, tt_id)
        return snapshot if snapshot is not None else {"id": tt_id}

    def _confirm_submission(self, order: Order, external: str, why: str) -> Mapping[str, Any]:
        """A snapshot (with an id) of an order whose POST outcome is unknown, or `BrokerUncertainError`.

        Found by the stream or by an `external-identifier` lookup: the normal success path. Anything else
        (a miss included: the listings lag a fresh order) keeps the order tracked and records it as unknown;
        `_resolve_unknown_writes` rules it out later. Nothing is ever resent.
        """
        confirmed = self._stream_confirmed(order)
        if confirmed is not None:
            return confirmed
        found, _ = self._find_order(lambda item: item.get("external-identifier") == external)
        placed = self._with_id(found)
        if placed is not None:
            logger.warning("Order %s: the submission outcome was unknown, but Tastytrade has it (id %s)", order.identifier, placed.get("id"))
            return placed
        with self._resolve_lock, self._events.locked():
            recorded = self._events.tt_id_of(order) is None  # else the stream adopted it during the lookup
            if recorded:
                if order.status is OrderStatus.UNPROCESSED:
                    order.status = OrderStatus.SUBMITTED
                self._unknown[order.identifier] = _Unknown(order, "submit", self.clock.now())
        if not recorded:
            confirmed = self._stream_confirmed(order)
            if confirmed is not None:
                return confirmed
        message = f"submission of order {order.identifier} has an unknown outcome ({why}); it stays tracked, was not resent, and will be resolved later -- check the account"
        logger.warning(message)
        raise BrokerUncertainError(message)

    def _tt_id(self, order: Order) -> str:
        """The Tastytrade order id behind `order`; raise `BrokerError` when the stream has not reported one."""
        tt_id = self._events.tt_id_of(order)
        if tt_id is None:
            raise BrokerError(f"no Tastytrade order id for {order.identifier}")
        return tt_id

    def _require_resolved(self, order: Order, action: str) -> None:
        """Try to resolve unknown writes; refuse `action` (no PUT/DELETE) while `order` still has one."""
        self._resolve_unknown_writes()
        with self._resolve_lock:
            entry = self._unknown.get(order.identifier)
        if entry is not None:
            raise BrokerUncertainError(f"cannot {action} order {order.identifier}: an earlier {entry.kind} has an unresolved outcome at Tastytrade -- check the account")

    def _write_once_arrived[T](self, tt_id: str, write: Callable[[], T]) -> T:
        """`write` (a PUT or DELETE of order `tt_id`), resent while a 422 comes from the order still arriving.

        Only a clean 422 is resent: nothing happened (the order stays as it was). An unknown outcome
        (`BrokerUncertainError`) never is, and neither is a 422 on an order that is no longer arriving.
        """
        for attempt in range(1, _ARRIVING_ATTEMPTS + 1):
            try:
                return write()
            except TastytradeHTTPError as exc:
                if exc.status_code != 422 or attempt == _ARRIVING_ATTEMPTS or not self._still_arriving(tt_id):
                    raise
            self._sleep(_ARRIVING_WAIT)
        raise AssertionError("unreachable")

    def _still_arriving(self, tt_id: str) -> bool:
        """Whether Tastytrade still reports the order as in transit (not yet routed)."""
        try:
            return orders.is_still_arriving(self._session.get(self._path(f"/orders/{tt_id}")))
        except BrokerError:
            logger.exception("Re-reading Tastytrade order %s after a refused write failed", tt_id)
            return False

    def cancel_order(self, order: Order) -> None:
        """Cancel `order` once its Tastytrade id is known: from the events, or for an order they do not follow from its snapshot."""
        self._require_resolved(order, "cancel")
        if self.get_tracked_order(order.identifier) is None and self._with_id(order.raw) is not None:
            tt_id = str(order.raw["id"])
        else:
            tt_id = self._tt_id(order)
        self._write_once_arrived(tt_id, lambda: self._session.delete(self._path(f"/orders/{tt_id}")))

    def modify_order(
        self,
        order: Order,
        *,
        limit_price: Decimal | None = None,
        stop_price: Decimal | None = None,
    ) -> Order:
        """Tastytrade replaces the order (new id, same `external-identifier`); the same `Order` comes back."""
        if order.notional is not None or order.order_type not in _MODIFIABLE:
            raise OrderValidationError(f"only limit, stop and stop-limit orders can be modified (order {order.identifier} is {order.order_type.value})")
        self._require_resolved(order, "modify")
        tt_id = self._tt_id(order)
        previous = (order.limit_price, order.stop_price, order.stop_limit_price)
        if limit_price is not None:
            if order.order_type is OrderType.STOP_LIMIT:
                order.stop_limit_price = limit_price
            else:
                order.limit_price = limit_price
        if stop_price is not None:
            order.stop_price = stop_price
        body = orders.build_replace_json(order)
        self._events.begin_replace(order)  # the original's Cancelled may arrive before the PUT returns
        unknown: str | None = None
        replacement: Mapping[str, Any] | None = None
        try:
            response = self._write_once_arrived(tt_id, lambda: self._session.put(self._path(f"/orders/{tt_id}"), json=body))
        except BrokerUncertainError as exc:
            unknown = str(exc)
        except Exception:
            self._restore(order, tt_id, previous)
            raise
        else:
            replacement = self._with_id(response.get("order")) or self._with_id(response)  # the order itself, or wrapped
            if replacement is None:
                unknown = "Tastytrade answered without an order id"
        if replacement is None:
            replacement = self._confirm_replacement(order, tt_id, previous, unknown or "")
        self._events.finish_replace(order, str(replacement["id"]))
        self._apply(replacement)
        self.tracker.process_trade_event(order, OrderEvent.MODIFIED)
        return order

    def _confirm_replacement(self, order: Order, tt_id: str, previous: _Prices, why: str) -> Mapping[str, Any]:
        """The replacement of `tt_id` after a PUT with an unknown outcome, or `BrokerUncertainError`.

        Adopted by the stream or found by lookup: success. Anything else (a miss included) leaves the original
        superseded, so its Cancelled cannot cancel the logical order, and records the replace as unknown.
        """
        current = self._events.tt_id_of(order)
        if current is not None and current != tt_id:
            return self._known_replacement(order, current)
        external = order.client_order_id
        found, _ = self._find_order(lambda item: str(item.get("replaces-order-id")) == tt_id and item.get("external-identifier") == external)
        replacement = self._with_id(found)
        if replacement is not None:
            return replacement
        with self._resolve_lock, self._events.locked():
            current = self._events.tt_id_of(order)  # else the stream adopted it during the lookup
            recorded = current is None or current == tt_id
            if recorded:
                self._unknown[order.identifier] = _Unknown(order, "modify", self.clock.now(), tt_id, previous)
        if not recorded:
            return self._known_replacement(order, str(current))
        message = f"modify of Tastytrade order {tt_id} has an unknown outcome ({why}); the order stays tracked and will be resolved later -- check the account"
        logger.warning(message)
        raise BrokerUncertainError(message)

    def _known_replacement(self, order: Order, current: str) -> Mapping[str, Any]:
        """Fetch the live replacement of `current` after an ambiguous modify, or the original snapshot when none exists."""
        try:
            snapshot = self._with_id(self._session.get(self._path(f"/orders/{current}")))
        except BrokerError:
            logger.exception("Re-reading Tastytrade order %s failed", current)
            snapshot = None
        return snapshot if snapshot is not None else {"id": current}

    def _unsupersede(self, order: Order, tt_id: str, previous: _Prices) -> bool:
        """Atomically undo a replace that did not happen: the original is current again, the prices are restored.

        False (and nothing done) when the stream has meanwhile adopted a replacement.
        """
        with self._events.locked():
            if self._events.tt_id_of(order) != tt_id:
                return False
            self._events.abort_replace(tt_id)
            order.limit_price, order.stop_price, order.stop_limit_price = previous
            return True

    def _restore(self, order: Order, tt_id: str, previous: _Prices) -> None:
        """A replace that did not happen: restore the prices and the original id, then re-read the original.

        While it was superseded its statuses were dropped, so it may have been cancelled or filled meanwhile.
        The REST re-read is outside the events lock.
        """
        if not self._unsupersede(order, tt_id, previous):
            return
        try:
            self._apply(self._session.get(self._path(f"/orders/{tt_id}")))
        except BrokerError:
            logger.exception("Re-reading Tastytrade order %s after a failed replace failed", tt_id)

    def _newest_orders(self, count: int = _SEARCH_LIMIT) -> list[dict[str, Any]]:
        """The snapshots of the account's newest `count` orders, the newest first."""
        return self._session.get_all(self._path("/orders"), params={"sort": "Desc"}, max_items=count)

    def pull_order(self, identifier: str) -> Order | None:
        """Fetch one order by identifier: directly when its Tastytrade id is known, else from the recent order history."""
        self._resolve_unknown_writes()
        found = self._read_known_order(identifier)
        if found is None:
            external = orders.external_identifier_for(self.strategy_name, identifier)
            found = next((item for item in self._newest_orders() if item.get("external-identifier") == external or str(item.get("id")) == identifier), None)
        if found is None or not orders.is_parsable_order(found):
            return None
        order = orders.parse_order(found, self.strategy_name)
        if found.get("status") == "Filled" and order.is_active():  # some of its fills do not show
            now = self.clock.now()
            if now - self._fills_missing_since.setdefault(identifier, now) >= _MISSING_FILLS_GRACE:
                order.status, order.filled_quantity = OrderStatus.FILL, order.quantity or order.filled_quantity
        return order

    def _read_known_order(self, identifier: str) -> dict[str, Any] | None:
        """The snapshot of an order whose Tastytrade id is known; None without an id, or when Tastytrade does not find it."""
        tt_id = self._events.tt_id_for(identifier)
        if tt_id is None:
            return None
        try:
            return self._session.get(self._path(f"/orders/{tt_id}"))
        except TastytradeHTTPError as exc:
            if exc.status_code == 404:
                return None
            raise

    def refresh_order(self, order: Order, answer: Order | None = None) -> None:
        """`Broker.refresh_order`; the fills it takes over are marked as counted, so that their late message adds nothing."""
        real = answer or self.pull_order(order.identifier)
        if real is None or real.status not in ENDED_ORDER_STATUSES:
            return
        with self._events.locked():
            if not order.is_active():  # the stream told its end since `answer` was read
                return
            super().refresh_order(order, real)
            self._events.register(order, str(real.raw["id"]), snapshot=real.raw)

    def find_lost_orders(self, orders: Sequence[Order]) -> list[Order]:
        """`Broker.find_lost_orders`, beside the resolver of the unknown writes, which stays the only judge of an absent order.

        Nothing else may ask during an exit, so each call lets the resolver look too. An order that is found goes through
        the order events, as if the stream had reported it: each of its fills counts once, whoever tells it first.
        """
        sent = {order.client_order_id: order for order in orders if order.client_order_id is not None}
        self._resolve_unknown_writes()
        if any(self._events.tt_id_of(order) is None for order in sent.values()):
            for item in self._newest_orders():
                order = sent.get(str(item.get("external-identifier")))
                if order is not None and self._with_id(item) is not None:
                    self._adopt_lost(order, item)
        with self._resolve_lock, self._events.locked():
            for order in sent.values():
                if self._events.tt_id_of(order) is not None or order.identifier in self._unknown:
                    continue  # found, or already with the resolver
                tracked = self.get_tracked_order(order.identifier)
                interrupted = tracked is order  # a Ctrl-C ended its submit
                restored = tracked is None and order.status is OrderStatus.SUBMITTED  # its process is dead
                if not interrupted and not restored:
                    continue  # it never left
                order.status = OrderStatus.SUBMITTED
                if restored:
                    self.tracker.track_unprocessed(order)
                self._unknown[order.identifier] = _Unknown(order, "submit", self.clock.now())
        found = [order for order in sent.values() if self._events.tt_id_of(order) is not None]
        for order in found:
            tracked = self.get_tracked_order(order.identifier)
            if tracked is not None and tracked is not order:  # adopted at the start of this process
                order.status, order.filled_quantity, order.avg_fill_price = tracked.status, tracked.filled_quantity, tracked.avg_fill_price
        return found

    def _adopt_lost(self, order: Order, snapshot: Mapping[str, Any]) -> None:
        """Follow an order whose submit had no answer, from the snapshot that shows it; the stream may have adopted it already."""
        with self._resolve_lock, self._events.locked():
            self._unknown.pop(order.identifier, None)
            if self._events.tt_id_of(order) is None:
                self._events.register(order, str(snapshot["id"]))
                if self.get_tracked_order(order.identifier) is None:  # of an earlier process, or ruled out too early
                    order.status, order.error_message = OrderStatus.SUBMITTED, None
                    self.tracker.track_unprocessed(order)
                order.update_raw(dict(snapshot))
            self._apply(snapshot)

    def pull_orders(self, limit: int = 100) -> list[Order]:
        """The newest `limit` orders of the account (equity orders this framework models)."""
        self._resolve_unknown_writes()
        parsed: list[Order] = []
        for item in self._newest_orders(limit):
            if not orders.is_parsable_order(item):
                continue
            try:
                parsed.append(orders.parse_order(item, self.strategy_name))
            except BrokerError:
                logger.exception("Skipping the malformed Tastytrade order %s", item.get("id"))
        return parsed

    def pull_positions(self) -> list[Position]:
        """Fetch the open positions belonging to this strategy's account."""
        items = self._session.get(self._path("/positions")).get("items") or []
        parsed = (orders.parse_position(item, self.strategy_name) for item in items)
        return [p for p in parsed if p is not None]

    def close_position(self, asset: Asset, fraction: Decimal = Decimal(1)) -> Order | None:
        """Close `fraction` of the position in `asset`; `None` when flat."""
        position = next((p for p in self.pull_positions() if p.asset == asset), None)
        return self._close(position, fraction) if position is not None else None

    def _close(self, position: Position, fraction: Decimal) -> Order | None:
        """Close `fraction` of `position`; a short is refused with shorts off, because the account is then a cash account."""
        asset = position.asset
        if position.side is PositionSide.SHORT and not self.allow_short:
            raise BrokerError(f"cannot close the short position in {asset.symbol}: shorts cannot exist on a cash account, check the account")
        quantity = position.quantity * fraction
        if not self._fractional_eligible(asset) and quantity.to_integral_value(rounding=ROUND_FLOOR) < 1:
            logger.warning("close_position(%s, %s): below one whole share, nothing sent", asset.symbol, fraction)
            return None
        side = OrderSide.SELL if position.side is PositionSide.LONG else OrderSide.BUY
        intent = OrderIntent.CLOSE if self.allow_short else None
        return self.submit_order(Order(self.strategy_name, asset, side, OrderType.MARKET, quantity=quantity, intent=intent))

    def close_all_positions(self, cancel_orders: bool = True) -> list[Order]:
        """Cancel open orders (by default), then close every position; return the closing orders."""
        if cancel_orders:
            for item in self._session.get_all(self._path("/orders/live")):
                if item.get("cancellable"):
                    try:
                        self._session.delete(self._path(f"/orders/{item['id']}"))
                    except BrokerError:
                        logger.exception("Cancelling Tastytrade order %s failed", item.get("id"))
        closed: list[Order] = []
        failed: list[str] = []
        for position in self.pull_positions():
            try:
                order = self._close(position, Decimal(1))
            except BrokerError as exc:
                logger.exception("Closing the Tastytrade position in %s failed", position.asset.symbol)
                failed.append(f"{position.asset.symbol} ({exc})")
                continue
            if order is not None:
                closed.append(order)
        if failed:
            raise BrokerError(f"closing {len(failed)} Tastytrade position(s) failed after closing {len(closed)}: {'; '.join(failed)}")
        return closed

    def sync_open_orders(self) -> list[Order]:
        """Adopt this strategy's live Tastytrade orders into the tracker after a restart."""
        adopted: list[Order] = []
        being_replaced: list[tuple[str, dict[str, Any]]] = []  # originals whose replacement is the live order
        for item in self._session.get_all(self._path("/orders/live")):
            identifier = orders.identifier_from_external(item.get("external-identifier"), self.strategy_name)
            if identifier is None or item.get("status") in orders.TERMINAL_STATUSES or not orders.is_parsable_order(item):
                continue
            if item.get("replacing-order-id") is not None:
                being_replaced.append((identifier, item))
                continue
            external = str(item["external-identifier"])
            if (
                self.tracker.get_tracked_order(identifier) is not None
                or self.tracker.get_tracked_order_by_client_order_id(external) is not None  # a preset client_order_id
                or self._events.knows(str(item["id"]))
            ):
                continue
            try:
                order = orders.parse_order(item, self.strategy_name)
            except BrokerError:
                logger.exception("Not adopting the malformed Tastytrade order %s", item.get("id"))
                continue
            self.tracker.track_unprocessed(order)
            self._events.register(order, str(item["id"]), snapshot=item)  # its existing fills must not count twice
            adopted.append(order)
        for identifier, item in being_replaced:  # same external-identifier as its replacement: its Cancelled must be ignored
            order = self.tracker.get_tracked_order(identifier)
            tt_id = str(item["id"])
            if order is not None and not self._events.knows(tt_id) and self._events.tt_id_of(order) != tt_id:
                self._events.register_superseded(order, tt_id, snapshot=item)
        return adopted

    def reconcile(self) -> None:
        """After a stream reconnect: adopt open orders, then re-read every active order we track.

        Each snapshot goes through `TastytradeOrderEvents`, which decides what changed; polled and tracked
        statuses are never compared here (`Expired` maps to `OrderStatus.EXPIRED` but ends the order as CANCELED).
        """
        try:
            self.sync_open_orders()
        except BrokerError:
            logger.exception("Adopting Tastytrade open orders after a reconnect failed")
        self._resolve_unknown_writes()
        for order in self.tracker.get_active_orders():
            tt_id = self._events.tt_id_of(order)
            if tt_id is None:
                continue
            try:
                self._apply(self._session.get(self._path(f"/orders/{tt_id}")))
            except BrokerError:
                logger.exception("Re-reading Tastytrade order %s failed", tt_id)

    def settle_unknown_orders(self) -> None:
        """The executor's per-tick hook: look up the submits and replaces whose outcome is unknown (no request without any)."""
        self._resolve_unknown_writes()

    def _resolve_unknown_writes(self) -> None:
        """Decide the submits and replaces whose outcome was unknown (cheap when there are none; nothing is resent).

        Found: adopted. A conclusive miss is counted; only the second consecutive one fails the submit or restores
        the replace. A failed lookup changes nothing. The stream adopting an order always wins.
        """
        with self._resolve_lock:
            for entry in list(self._unknown.values()):
                try:
                    if entry.kind == "submit":
                        self._resolve_submit(entry)
                    else:
                        self._resolve_modify(entry)
                except BrokerError:
                    logger.exception("Resolving the unknown %s of order %s failed", entry.kind, entry.order.identifier)

    def _counted_miss(self, entry: _Unknown) -> bool:
        """Record a conclusive miss if it is spaced enough; True once the entry has missed `_CONFIRMED_MISSES` times."""
        now = self.clock.now()
        if now - entry.recorded_at < UNKNOWN_WRITE_GRACE:
            return False
        if entry.last_miss_at is not None and now - entry.last_miss_at < UNKNOWN_WRITE_GRACE:
            return False
        entry.last_miss_at = now
        entry.misses += 1
        return entry.misses >= _CONFIRMED_MISSES

    def _resolve_submit(self, entry: _Unknown) -> None:
        """Settle a submit whose outcome was unknown by checking whether the order reached Tastytrade."""
        order = entry.order
        if self._events.tt_id_of(order) is not None or not order.is_active():  # the stream adopted it, or it ended
            self._unknown.pop(order.identifier, None)
            return
        external = order.client_order_id
        found, conclusive = self._find_order(lambda item: item.get("external-identifier") == external, entry.recorded_at.date())
        snapshot = self._with_id(found)
        if snapshot is not None:
            self._adopt_lost(order, snapshot)
            return
        if not conclusive or not self._counted_miss(entry):
            return
        message = "submission outcome unknown; Tastytrade did not show it in two spaced lookups, so it was not resent -- check the account before resubmitting"
        with self._events.locked():  # re-check and decide atomically: the stream adopting the order wins
            self._unknown.pop(order.identifier, None)
            if self._events.tt_id_of(order) is not None:
                return
            order.set_error(message)
            self.tracker.process_trade_event(order, OrderEvent.ERROR)
            self.tracker.untrack(order)
        logger.error("Tastytrade order %s failed: %s", order.identifier, message)

    def _resolve_modify(self, entry: _Unknown) -> None:
        """Settle a modify whose outcome was unknown by checking which order is now live."""
        order, tt_id, previous = entry.order, entry.tt_id, entry.previous
        assert tt_id is not None
        assert previous is not None
        current = self._events.tt_id_of(order)
        if current is not None and current != tt_id:  # the stream adopted the replacement
            self._unknown.pop(order.identifier, None)
            return
        if not order.is_active():  # the original ended while superseded, so the replace cannot have happened
            self._unknown.pop(order.identifier, None)
            self._unsupersede(order, tt_id, previous)
            return
        external = order.client_order_id
        found, conclusive = self._find_order(lambda item: str(item.get("replaces-order-id")) == tt_id and item.get("external-identifier") == external, entry.recorded_at.date())
        replacement = self._with_id(found)
        if replacement is not None:
            self._unknown.pop(order.identifier, None)
            self._events.finish_replace(order, str(replacement["id"]))
            self._apply(replacement)
            self.tracker.process_trade_event(order, OrderEvent.MODIFIED)
            return
        if not conclusive or not self._counted_miss(entry):
            return
        self._unknown.pop(order.identifier, None)
        logger.error("Tastytrade did not show a replacement of order %s in two spaced lookups: the modify is treated as not done", order.identifier)
        self._restore(order, tt_id, previous)  # re-checks atomically: a stream-adopted replacement wins

    # --- market data, clock, news (Alpaca) ---------------------------------------------

    def news_provider(self) -> NewsProvider | None:
        """The news provider, built lazily from its factory; `None` when none is configured."""
        if self._news_provider is None and self._news_provider_factory is not None:
            self._news_provider = self._news_provider_factory()
        return self._news_provider

    def get_last_price(self, asset: Asset) -> Decimal | None:
        """Last traded price for `asset`, from market data."""
        return self._market_data.get_last_price(asset)

    def get_last_prices(self, assets: Sequence[Asset]) -> dict[Asset, Decimal | None]:
        """Last traded prices for several assets, from market data."""
        return self._market_data.get_last_prices(assets)

    def get_quote(self, asset: Asset) -> Quote | None:
        """Latest quote for `asset`, from market data."""
        return self._market_data.get_quote(asset)

    def get_bars(
        self,
        assets: Sequence[Asset],
        length: int,
        timestep: str = "day",
        *,
        include_after_hours: bool = True,
    ) -> dict[Asset, Bars]:
        """Fetch bars ending at the broker clock's current time."""
        return self._market_data.get_bars(assets, length, timestep, end=self.clock.now(), include_after_hours=include_after_hours)

    # --- stream ----------------------------------------------------------------------

    def start_stream(self) -> None:
        """Start the account streamer thread."""
        self._stream.start()

    def wait_for_stream(self, timeout: float) -> bool:
        """Whether the account stream is subscribed, waiting up to `timeout` seconds for it."""
        return self._stream.wait_subscribed(timeout)

    @property
    def stream_error(self) -> str | None:
        """Why the account stream last failed to connect or dropped, or None."""
        return self._stream.last_error

    def stop_stream(self, timeout: float = 5.0) -> None:
        """Stop the account streamer, waiting up to `timeout` seconds."""
        try:
            self._stream.stop(timeout)
        finally:
            self._session.close()
