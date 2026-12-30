"""`Broker` implementation simulating fills against a `BacktestDataSource`, with no network calls.

Cash and positions are Decimal-exact. Order submission here tracks the
order and queues it for the next bar; `on_advance`/`process_pending` (this module,
added alongside the fill engine) are what actually fill it -- see the module's second
half below the "--- fills" marker.
"""

from __future__ import annotations

import dataclasses
import functools
import logging
import threading
from collections.abc import Callable, Generator, Sequence
from contextlib import contextmanager
from dataclasses import dataclass
from datetime import date, datetime, timedelta
from decimal import Decimal
from typing import Any, ClassVar, cast
from uuid import uuid4

from trading_agent_framework.backtesting import fills
from trading_agent_framework.backtesting.data.base import BacktestDataSource
from trading_agent_framework.backtesting.delistings import HALT_SESSIONS, Ending, EndingLookup
from trading_agent_framework.backtesting.ledger import EquitySample, FillRecord, Ledger
from trading_agent_framework.brokers.base import Broker
from trading_agent_framework.brokers.fees import TradingFeeFactory
from trading_agent_framework.brokers.news import NewsProvider
from trading_agent_framework.brokers.shorting import free_cash, is_opening, refusal, short_value, signed_quantity
from trading_agent_framework.brokers.tracker import OrderTracker
from trading_agent_framework.config.env import find_project_root
from trading_agent_framework.entities.account import AccountBalances
from trading_agent_framework.entities.asset import Asset
from trading_agent_framework.entities.bars import Bars
from trading_agent_framework.entities.enums import OrderEvent, OrderIntent, OrderSide, OrderStatus, OrderType, PositionSide, TimeInForce
from trading_agent_framework.entities.order import Order
from trading_agent_framework.entities.position import Position
from trading_agent_framework.entities.quote import Quote
from trading_agent_framework.utils.clock import MARKET_TZ, MarketClock, MarketSession
from trading_agent_framework.utils.errors import BacktestDataError, BacktestError, BrokerError, OrderValidationError

logger = logging.getLogger(__name__)

_STOP_TYPES = (OrderType.STOP, OrderType.STOP_LIMIT, OrderType.TRAIL)
_VERBS = {OrderSide.BUY: "buying", OrderSide.SELL: "selling"}


@dataclass
class _PendingOrder:
    """An accepted order waiting to fill, with the last bar time it was evaluated against."""

    order: Order
    asset: Asset
    last_evaluated: datetime
    # True when `last_evaluated` was the raw submission instant rather than an exact bar-close
    # boundary -- i.e. a bar was still forming at submission. The first bar `_process_pending`
    # finds closing after `last_evaluated` is then that in-progress bar (the submitting bar) and
    # must be skipped once rather than used to fill: "nothing fills within the submitting bar".
    needs_skip: bool = False
    # A TRAIL order's high-water mark (sell) or low-water mark (buy), carried from bar to bar by
    # `fills.evaluate_trailing_stop`. Seeded with the latest close at submission, like a real broker
    # seeds it with the price at acceptance; the skipped forming bar does not move it (pessimistic).
    trail_reference: Decimal | None = None
    # DAY orders only: the open and close of the session the order works in. No bar up to `opens_at` is evaluated
    # (a live broker queues the order until the open); `expires_at` None never expires.
    opens_at: datetime | None = None
    expires_at: datetime | None = None
    # True once a bar closing by `expires_at` was evaluated. Daily bars only: without one (the session's bar is the
    # skipped forming bar) the order is not expired at all, so it still fills at the next open.
    bar_in_session: bool = False


@dataclass(frozen=True)
class _Projection:
    """What `BacktestBroker._pending` will have done to the account once it all fills."""

    cash: Decimal
    pending_sells: dict[Asset, Decimal]


_TWO_THREADS = (
    "BacktestBroker was entered from two threads at once: its account and order state is single-threaded. Serialize the caller (AgentManager does it for an agent holding a `mutates_trading` tool)"
)


def _tripwire[**P, R](*, write: bool) -> Callable[[Callable[P, R]], Callable[P, R]]:
    """Run a method that reads (`write=False`) or writes the simulated account inside `BacktestBroker._one_thread`."""

    def decorate(method: Callable[P, R]) -> Callable[P, R]:
        @functools.wraps(method)
        def run(*args: P.args, **kwargs: P.kwargs) -> R:
            with cast("BacktestBroker", args[0])._one_thread(write=write):
                return method(*args, **kwargs)

        return run

    return decorate


class BacktestBroker(Broker):
    """`Broker` implementation backed by simulated fills against a `BacktestDataSource`."""

    name: ClassVar[str] = "backtest"

    def __init__(
        self,
        strategy_name: str,
        *,
        data_source: BacktestDataSource,
        clock: MarketClock,
        sessions: Sequence[MarketSession],
        budget: Decimal,
        timestep: str = "day",
        fees: TradingFeeFactory | None = None,
        slippage: Decimal = Decimal(0),
        tracker: OrderTracker | None = None,
        news_source: NewsProvider | None = None,
        endings: Callable[[str, date, str | None], Ending] | None = None,
        allow_short: bool = False,
    ) -> None:
        """Create a simulated broker over a historical data source.

        Args:
            strategy_name: Name that prefixes every client order id.
            data_source: Point-in-time historical data; the only source of prices.
            clock: Simulated clock driving the run.
            sessions: Every session of the run, to tell a stock that stopped trading from one that is halted.
            budget: Starting cash.
            timestep: Bar size orders fill against (`day` or `minute`).
            fees: Fee schedule applied to fills; none when omitted.
            slippage: Fractional price slippage applied against the trader.
            tracker: Order tracker; a fresh one is created when omitted.
            news_source: News provider served to the agent's news tool; an Alpaca provider is built lazily when omitted.
            endings: Answers how a stock that stopped trading ended, from its symbol, last session and SEC company id; an
                `EndingLookup` is built lazily when omitted.
            allow_short: Whether stocks may be sold short; every stock is then shortable, at no borrowing cost.
        """
        super().__init__(strategy_name, tracker, clock=clock, is_paper=True)
        self.allow_short = allow_short
        self._data_source = data_source
        self._timestep = timestep
        self._fees = fees
        self._slippage = slippage
        self._cash = budget
        self._positions: dict[Asset, Position] = {}
        # With `allow_short` only: when and at what price each stock last filled (see `_free_cash`).
        self._last_fills: dict[Asset, tuple[datetime, Decimal]] = {}
        self._news_source = news_source
        self._pending: dict[str, _PendingOrder] = {}
        self._endings = endings
        self._run_end = sessions[-1].close if sessions else None
        # A last bar closing before this one leaves more than HALT_SESSIONS sessions without a bar.
        self._halt_start = sessions[-HALT_SESSIONS - 1].close if len(sessions) > HALT_SESSIONS else None
        self._last_closes: dict[Asset, datetime | None] = {}
        self.ledger = Ledger()
        # The tripwire (`_one_thread`): the threads inside (thread id -> depth), which of them writes, the first overlap.
        self._entry_lock = threading.Lock()
        self._inside: dict[int, int] = {}
        self._writer: int | None = None
        self._overlap: str | None = None

    @contextmanager
    def _one_thread(self, *, write: bool) -> Generator[None]:
        """Let readers in together but a writer only alone; an overlap with another thread's write raises `BacktestError`.

        Reads (`get_account`, `pull_positions`) may run on several threads at once: agents running in parallel may read the
        account in parallel and nothing changes meanwhile. A write (orders, fills) next to any other thread is the race
        (an account read iterated `_pending` while a submit added to it). Re-entering from the same thread is fine.
        The overlap is also remembered, and the next `on_advance` raises again: a tool that catches every exception
        (`submit_order`'s) would otherwise hide it. This locks nothing for the caller; live brokers get no such lock,
        so a backtest fails where a live run would race.
        """
        me = threading.get_ident()
        with self._entry_lock:
            others = self._inside.keys() - {me}
            if (self._writer is not None and self._writer != me) or (write and others):
                self._overlap = self._overlap or _TWO_THREADS
                raise BacktestError(_TWO_THREADS)
            self._inside[me] = self._inside.get(me, 0) + 1
            if write and self._writer is None:
                self._writer = me
        try:
            yield
        finally:
            with self._entry_lock:
                self._inside[me] -= 1
                if self._inside[me] == 0:
                    del self._inside[me]
                    if self._writer == me:
                        self._writer = None

    # --- Broker ABC: orders ------------------------------------------------------------

    def _conform_order(self, order: Order) -> Order:
        """Return `order` unchanged: there is no venue tick rounding to simulate."""
        return order  # no broker-specific tick rounding to simulate

    @_tripwire(write=True)
    def _submit_order(self, order: Order) -> Order:
        """Validate and accept `order` as pending; it fills on a later bar."""
        if order.notional is not None:
            raise OrderValidationError("backtesting only supports quantity-based orders, not notional orders")
        if order.order_type is OrderType.TRAIL and (order.trail_price is None) == (order.trail_percent is None):
            raise OrderValidationError("a trailing stop order needs exactly one of trail_price or trail_percent")
        last_close = self._last_bar_close(order.asset, self.clock.now())
        if last_close is not None and self._stopped(last_close, self.clock.now()):
            raise OrderValidationError(f"{order.asset.symbol} stopped trading on {last_close.astimezone(MARKET_TZ).date()}: it can no longer be bought or sold")
        # Reject against the projection (cash/holdings once every pending order fills) *before*
        # tracking, so a rejected order never enters the tracker and the caller -- an LLM agent
        # through `submit_order`, which turns the exception into `{"error": ...}` -- finds out
        # in the same iteration. Without this the only signal is the fill-time rejection below,
        # a session later, which the agent never sees and so repeats.
        projected_rejection = self._projected_rejection_reason(order)
        if projected_rejection is not None:
            raise OrderValidationError(projected_rejection)
        now = self.clock.now()
        session = self.clock.next_session() if order.time_in_force is TimeInForce.DAY else None
        self._register(order)
        found = self._latest_bar_with_time(order.asset, now)
        # Case 1: a bar closed exactly at `now` -- nothing is mid-formation, so the next bar to
        # close is already a safe fill bar. Case 2: no bar closed exactly at `now` (either none
        # has closed yet, or the latest one closed strictly earlier) -- a bar is currently
        # forming and must be skipped once before any fill (see `_PendingOrder.needs_skip`).
        needs_skip = found is None or found[1] < now
        trail_reference = found[0].close if order.order_type is OrderType.TRAIL and found is not None else None
        pending = _PendingOrder(order=order, asset=order.asset, last_evaluated=now, needs_skip=needs_skip, trail_reference=trail_reference)
        if session is not None:
            pending.opens_at, pending.expires_at = session.open, session.close
        self._pending[order.identifier] = pending
        return order

    def _register(self, order: Order) -> None:
        """Track `order` as accepted, under the strategy's prefix."""
        if not order.client_order_id:
            order.client_order_id = f"{self.strategy_name}:{order.identifier}"
        self.tracker.track_unprocessed(order)
        self.tracker.process_trade_event(order, OrderEvent.NEW)

    @_tripwire(write=True)
    def cancel_order(self, order: Order) -> None:
        """Drop a pending order and record the cancellation."""
        self._pending.pop(order.identifier, None)
        self.tracker.process_trade_event(order, OrderEvent.CANCELED)

    def pull_order(self, identifier: str) -> Order | None:
        """Look an order up in the tracker by identifier."""
        return self.tracker.get_tracked_order(identifier)

    def pull_orders(self, limit: int = 100) -> list[Order]:
        """Up to `limit` tracked orders."""
        return self.tracker.get_all_tracked_orders()[:limit]

    @_tripwire(write=False)
    def pull_positions(self) -> list[Position]:
        """The simulated open positions."""
        return list(self._positions.values())

    def news_provider(self) -> NewsProvider | None:
        """The injected news source, else GDELT's cached news before 2026-04-29 and Alpaca's from then on.

        Alpaca's provider is built from the `ALPACA_NEWS_*` credentials only when a window first reaches that date,
        so a backtest that stays before it needs no news credentials (missing ones then surface as `BrokerError`).
        """
        if self._news_source is None:
            # Deferred: importing this module must not pull in `alpaca` or pandas.
            from trading_agent_framework.backtesting.news import CutoffNewsProvider, GdeltNewsProvider
            from trading_agent_framework.brokers.alpaca.news import lazy_news_provider
            from trading_agent_framework.config.env import AlpacaCredentials

            gdelt = GdeltNewsProvider(company_name=lambda symbol, at: self._data_source.company_name(Asset(symbol), at))
            self._news_source = CutoffNewsProvider(gdelt, lazy_news_provider(AlpacaCredentials.for_news))
        return self._news_source

    def company_id(self, symbol: str) -> str | None:
        """SEC company id of the owner of a ticker at the simulated time; None when the data source does not know it."""
        return self._data_source.company_id(Asset(symbol.strip().upper()), self.clock.now())

    def company_name(self, symbol: str) -> str | None:
        """Name of the owner of a ticker at the simulated time; None when the data source does not know it."""
        return self._data_source.company_name(Asset(symbol.strip().upper()), self.clock.now())

    def ticker(self, symbol: str) -> str:
        """The ticker the stock traded under at the simulated time."""
        return self._data_source.ticker(Asset(symbol.strip().upper()), self.clock.now())

    @_tripwire(write=False)
    def get_account(self) -> AccountBalances:
        """Balances, with `buying_power` net of orders still pending and of the shorts (`shorting.free_cash`).

        `cash` and `portfolio_value` stay the settled, raw values: `Strategy.get_cash()`
        reads `cash`, and `cross_momentum.rebalance` adds its *own* estimate of pending sell
        proceeds to it, so netting `cash` here would make that strategy double-count. Only
        `buying_power` moves -- which is what a real broker does with open orders anyway. An
        agent sizes a buy against the smaller of it and its own `cash` + same-run sell proceeds,
        never against raw `cash` alone (that ignores the sell credit).
        """
        now = self.clock.now()
        portfolio_value = self._portfolio_value(now)
        return AccountBalances(cash=self._cash, portfolio_value=portfolio_value, buying_power=self._projection(now).cash)

    @_tripwire(write=True)
    def modify_order(self, order: Order, *, limit_price: Decimal | None = None, stop_price: Decimal | None = None) -> Order:
        """Replace a pending order with one carrying new limit/stop prices."""
        if order.identifier not in self._pending:
            raise BacktestError(f"order {order.identifier} is not pending; cannot modify")
        replacement = dataclasses.replace(
            order,
            identifier=uuid4().hex,
            limit_price=limit_price if limit_price is not None else order.limit_price,
            stop_price=stop_price if stop_price is not None else order.stop_price,
            status=OrderStatus.UNPROCESSED,
            transactions=[],
            filled_quantity=Decimal(0),
        )
        pending = self._pending.pop(order.identifier)
        pending.order = replacement
        self._pending[replacement.identifier] = pending
        self.tracker.mark_replaced(order, replacement)
        return replacement

    def preload_bars(self, assets: Sequence[Asset], start: datetime, end: datetime, timestep: str) -> None:
        """Batch-fetch `assets` at `timestep` for `[start, end]` before they are read.

        For a strategy that picks its symbols per session (the runner only preloads what it knows up
        front): one batched `load()` instead of one lazy fetch per symbol. `start`/`end` must be the
        data source's own window, or a source that caches per asset would keep a shorter frame.
        """
        self._data_source.load(assets, start, end, timestep)

    @_tripwire(write=True)
    def close_position(self, asset: Asset, fraction: Decimal = Decimal(1)) -> Order | None:
        """Close `fraction` of the position in `asset` at market (a short is bought back); `None` when flat."""
        position = self._positions.get(asset)
        if position is None:
            return None
        return self.submit_order(self._closing_order(position, (position.quantity * fraction).copy_abs()))

    def _closing_order(self, position: Position, quantity: Decimal) -> Order:
        """The market order that closes `quantity` shares of `position`."""
        side = OrderSide.SELL if position.side is PositionSide.LONG else OrderSide.BUY
        intent = OrderIntent.CLOSE if self.allow_short else None
        return Order(strategy_name=self.strategy_name, asset=position.asset, side=side, quantity=quantity, intent=intent)

    @_tripwire(write=True)
    def close_all_positions(self, cancel_orders: bool = True) -> list[Order]:
        """Cancel pending orders (by default) and close every position."""
        if cancel_orders:
            for pending in list(self._pending.values()):
                self.cancel_order(pending.order)
        closed: list[Order] = []
        for asset in list(self._positions):
            order = self.close_position(asset)
            if order is not None:
                closed.append(order)
        return closed

    def sync_open_orders(self) -> list[Order]:
        """Return no orders: a fresh backtest has no prior state to adopt."""
        return []  # a fresh backtest has no prior state to adopt

    # --- Broker ABC: market data --------------------------------------------------------

    def get_last_price(self, asset: Asset) -> Decimal | None:
        """Close of the latest bar at or before the simulated now; `None` without data."""
        bar = self._latest_bar(asset, self.clock.now())
        return bar.close if bar is not None else None

    def get_last_prices(self, assets: Sequence[Asset]) -> dict[Asset, Decimal | None]:
        """Last bar close for each asset."""
        return {asset: self.get_last_price(asset) for asset in assets}

    def get_quote(self, asset: Asset) -> Quote | None:
        """A synthetic quote built from the latest bar; `None` without data."""
        bar = self._latest_bar(asset, self.clock.now())
        if bar is None:
            return None
        return Quote(
            asset=asset,
            bid=bar.close,
            ask=bar.close,
            bid_size=None,
            ask_size=None,
            timestamp=self.clock.now(),
        )

    def get_bars(
        self,
        assets: Sequence[Asset],
        length: int,
        timestep: str = "day",
        *,
        include_after_hours: bool = True,
    ) -> dict[Asset, Bars]:
        """Historical bars up to the simulated now, never past it."""
        result: dict[Asset, Bars] = {}
        for asset in assets:
            if include_after_hours or timestep != "minute":
                bars = self._source_bars(asset, self.clock.now(), length, timestep)
            else:
                bars = self._regular_hours_bars(asset, self.clock.now(), length, timestep)
            if bars is not None:
                result[asset] = bars
        return result

    def _regular_hours_bars(self, asset: Asset, cutoff: datetime, length: int, timestep: str) -> Bars | None:
        """The last `length` intraday bars inside a regular session, read through `_source_bars` (the gate).

        A source's minute frames may carry extended hours (Alpaca's do), so the raw last `length` rows can
        span far fewer sessions than the caller asked for. Bars are stamped at their CLOSE: a row belongs to
        a session when `open < ts <= close`. `length` doubles until enough rows survive the filter or the
        source has no more history.
        """
        request = length
        while True:
            bars = self._source_bars(asset, cutoff, request, timestep)
            if bars is None or bars.df.empty:
                return bars
            df = bars.df
            index = cast(Any, df.index)
            first, last = index[0].to_pydatetime(), index[-1].to_pydatetime()
            sessions = self._data_source.sessions(first, last)
            inside = [any(s.open < ts <= s.close for s in sessions) for ts in index.to_pydatetime()]
            regular = df[inside]
            if len(regular) >= length or len(df) < request:
                return dataclasses.replace(bars, df=regular.tail(length))
            request *= 2

    def start_stream(self) -> None:
        """Do nothing: a backtest has no order stream."""
        pass

    def stop_stream(self, timeout: float = 5.0) -> None:
        """Do nothing: a backtest has no order stream."""
        pass

    # --- shared bar lookup -----------------------------------------------------------------

    def _source_bars(self, asset: Asset, cutoff: datetime, length: int, timestep: str) -> Bars | None:
        """THE gate (design spec, section 5.2): the single place this broker reads a `BacktestDataSource`.

        Every price request the strategy makes funnels through `get_bars`, `get_last_price`, `get_quote` or the fill engine to here.
        Also applies the spec's defensive assertion on what comes back.

        `bars()` is contractually "the last `length` bars closed at or before
        `cutoff`", and every source enforces that itself. This re-checks it anyway,
        once, because the cost of a source getting it wrong is not an exception but a
        backtest that looks great and is worthless -- "cheap insurance against a future
        provider with a sloppy index", as the spec puts it. It is exactly the net that
        would have caught `AlpacaBacktestData`'s bar-open fallback (fixed at its own
        root in `data/alpaca.py`) had it produced a *future*-dated row rather than a
        past-dated one.

        Only the "past the cutoff" direction is checked, per the spec. A deliberately
        absent "too far in the past" check has no principled threshold: a source
        legitimately returns a stale latest bar over a weekend, a holiday, a halt, or
        for a thinly-traded or delisted symbol, so any bound tight enough to catch a
        mis-indexed bar would also fire on ordinary data. That failure mode is
        addressed where it can be decided correctly -- at the source, which alone knows
        a bar's date has no session -- not by a heuristic here.
        """
        bars = self._data_source.bars(asset, cutoff, length, timestep)
        if bars is None or bars.df.empty:
            return bars
        try:
            latest = bars.df.index.max()
            past_cutoff = bool(cast(datetime, latest) > cutoff)
        except TypeError as exc:  # e.g. a tz-naive index compared against a tz-aware cutoff
            raise BacktestDataError(f"{self._data_source.name} returned bars for {asset.symbol} whose index cannot be compared against the {cutoff.isoformat()} cutoff: {exc}") from exc
        if past_cutoff:
            raise BacktestDataError(
                f"{self._data_source.name} returned a bar for {asset.symbol} closing at "
                f"{latest}, after the {cutoff.isoformat()} no-look-ahead cutoff; "
                "a data source must only return bars closed at or before the cutoff"
            )
        return bars

    def _latest_bar_with_time(self, asset: Asset, cutoff: datetime) -> tuple[fills.Bar, datetime] | None:
        """The newest bar at or before `cutoff` with its timestamp; `None` without data."""
        bars = self._source_bars(asset, cutoff, 1, self._timestep)
        if bars is None or bars.df.empty:
            return None
        row = bars.df.iloc[-1]
        bar = fills.Bar(
            open=Decimal(str(row["open"])),
            high=Decimal(str(row["high"])),
            low=Decimal(str(row["low"])),
            close=Decimal(str(row["close"])),
        )
        return bar, cast(Any, bars.df.index)[-1].to_pydatetime()

    def _latest_bar(self, asset: Asset, cutoff: datetime) -> fills.Bar | None:
        """The newest bar at or before `cutoff`; `None` without data."""
        found = self._latest_bar_with_time(asset, cutoff)
        return None if found is None else found[0]

    def _portfolio_value(self, cutoff: datetime) -> Decimal:
        """Cash plus positions valued at the latest bars up to `cutoff`."""
        return self._cash + self._positions_value(cutoff)

    def _positions_value(self, cutoff: datetime) -> Decimal:
        """Market value of all positions at the latest bars up to `cutoff`."""
        total = Decimal(0)
        for asset, position in self._positions.items():
            signed_qty = position.quantity if position.side is PositionSide.LONG else -position.quantity
            total += signed_qty * self._holding_price(asset, position, cutoff)
        return total

    def _holding_price(self, asset: Asset, position: Position, cutoff: datetime) -> Decimal:
        """Close of the latest bar up to `cutoff`, else what the position cost."""
        bar = self._latest_bar(asset, cutoff)
        return bar.close if bar is not None else (position.avg_fill_price or Decimal(0))

    def _free_cash(self, cutoff: datetime) -> Decimal:
        """Cash that may be spent, the shorts valued at the latest bars up to `cutoff`.

        A short filled after `cutoff` is valued at that fill: its proceeds entered cash at that price.
        """
        quantities: dict[str, Decimal] = {}
        prices: dict[str, Decimal] = {}
        for asset, position in self._positions.items():
            if position.side is PositionSide.SHORT:
                filled_at, fill_price = self._last_fills[asset]
                quantities[asset.symbol] = signed_quantity(position)
                prices[asset.symbol] = fill_price if filled_at > cutoff else self._holding_price(asset, position, cutoff)
        return free_cash(self._cash, short_value(quantities, prices))

    # --- pending-order projection -------------------------------------------------------

    def _estimated_price(self, order: Order, cutoff: datetime) -> Decimal | None:
        """Best guess at what `order` will fill at, or `None` when no price is available.

        A limit price is the bound the fill engine itself honours; everything else is
        estimated at the latest close, read through `_source_bars` so the no-look-ahead
        gate governs this path exactly like every other price read. With `allow_short`, a stop
        entry is priced at its stop.
        """
        if self.allow_short and is_opening(order) and order.stop_price is not None:
            return order.stop_price
        if order.limit_price is not None:
            return order.limit_price
        bar = self._latest_bar(order.asset, cutoff)
        return None if bar is None else bar.close

    def _projection(self, cutoff: datetime) -> _Projection:
        """Cash and per-asset sell quantity once every currently pending order has filled.

        Pending sells are *credited* here, deliberately: orders fill in submission order, so a
        rebalance that submits its sells before its buys really is funded by those sells (the
        reason the hard check lives at fill time in the first place). An order whose price can't
        be estimated contributes its quantity but no cash; `_rejection_reason` remains the net.

        With `allow_short`, cash means free cash: opening costs the order's value on both sides, closing gives it
        back (a cover spends it once and frees it twice), and a closing stop gives nothing as it may never trigger.
        """
        cash = self._free_cash(cutoff) if self.allow_short else self._cash
        pending_sells: dict[Asset, Decimal] = {}
        for pending in self._pending.values():
            order = pending.order
            if order.quantity is None:  # notional orders never reach `_pending`
                continue
            if order.side is OrderSide.SELL:
                pending_sells[order.asset] = pending_sells.get(order.asset, Decimal(0)) + order.quantity
            if self.allow_short and not is_opening(order) and order.order_type in _STOP_TYPES:
                continue
            price = self._estimated_price(order, cutoff)
            if price is None:
                continue
            _, fee, notional = self._execution_terms(order, price)
            if is_opening(order):
                cash -= notional + fee
            else:
                cash += notional - fee
        return _Projection(cash=cash, pending_sells=pending_sells)

    def _projected_rejection_reason(self, order: Order) -> str | None:
        """Why submitting `order` is already impossible given what is pending, else `None`.

        The submission-time mirror of `_rejection_reason`, which stays the authority at fill
        time: this one works off estimated prices, so it only rejects what is *certainly*
        impossible and lets anything it cannot price through.
        """
        if order.quantity is None:
            return None
        symbol = order.asset.symbol
        now = self.clock.now()
        projection = self._projection(now)
        if self.allow_short or order.intent is not None:
            # A position never crosses zero, so any open order on the closing side is a closing one.
            open_closing = sum((p.order.quantity or Decimal(0) for p in self._pending.values() if p.asset == order.asset and p.order.side is order.side), Decimal(0))
            refused = refusal(order, signed_quantity(self._positions.get(order.asset)), open_closing, allow_short=self.allow_short)
            if refused is not None or not is_opening(order):
                return refused
        elif order.side is OrderSide.SELL:
            existing = self._positions.get(order.asset)
            held = existing.quantity if existing is not None and existing.side is PositionSide.LONG else Decimal(0)
            available = held - projection.pending_sells.get(order.asset, Decimal(0))
            if order.quantity > available:
                pending_note = "" if available == held else f" ({held} held, the rest already pending sale)"
                return f"insufficient position: selling {order.quantity} {symbol}, available {available}{pending_note}"
            return None
        price = self._estimated_price(order, now)
        if price is None:
            return None  # unpriceable: let it through and let the fill-time check decide
        _, fee, notional = self._execution_terms(order, price)
        needed = notional + fee
        if needed > projection.cash:
            return f"insufficient buying power: {_VERBS[order.side]} {order.quantity} {symbol} needs about {needed} (fees included), buying power is {projection.cash}"
        return None

    # --- fills: called by BacktestClock.on_advance --------------------------------------

    @_tripwire(write=True)
    def on_advance(self, previous_now: datetime, new_now: datetime) -> None:
        """Registered as `BacktestClock.on_advance`: process fills, close stopped holdings, then sample equity; aborts after a two-thread overlap."""
        if self._overlap is not None:
            raise BacktestError(self._overlap)
        self._process_pending(new_now)
        self._settle_stopped(new_now)
        self._sample_equity(new_now)

    # --- stocks that stopped trading ----------------------------------------------------

    def _last_bar_close(self, asset: Asset, now: datetime) -> datetime | None:
        """When the last bar of `asset` in the whole run closes. It may lie in the future: never show it to the strategy.

        Not read through `_source_bars`, the only exception: `_stopped` compares it with `now` before anything uses it.
        """
        return None if self._run_end is None else self._data_source.last_bar_close(asset, now, self._run_end)

    def _stopped(self, last_close: datetime, now: datetime) -> bool:
        """Whether a stock with this last bar has stopped trading, as opposed to being halted at the end of the run."""
        return self._halt_start is not None and last_close < min(now, self._halt_start)

    def _settle_stopped(self, now: datetime) -> None:
        """Cancel the orders on every stock that stopped trading, and close the holding at what a holder received."""
        assets = {*self._positions, *(pending.asset for pending in self._pending.values())}
        # Kept only while the asset is held or ordered: another company can take the ticker later.
        for asset in self._last_closes.keys() - assets:
            del self._last_closes[asset]
        for asset in assets - self._last_closes.keys():
            self._last_closes[asset] = self._last_bar_close(asset, now)
        for asset, last_close in self._last_closes.items():
            if last_close is None or not self._stopped(last_close, now):
                continue
            for pending in [pending for pending in self._pending.values() if pending.asset == asset]:
                self.cancel_order(pending.order)
            position = self._positions.get(asset)
            if position is not None:
                self._close_stopped(position, last_close, now)

    def _close_stopped(self, position: Position, last_close: datetime, now: datetime) -> None:
        """Close a holding of a stock that stopped trading at its last price times the payout, without fee or slippage."""
        if self._endings is None:
            self._endings = EndingLookup(find_project_root())
        asset, last_session = position.asset, last_close.astimezone(MARKET_TZ).date()
        # Read at the last bar, not at `now`: another company can already own the ticker.
        ending = self._endings(asset.symbol, last_session, self._data_source.company_id(asset, last_close))
        price = self._holding_price(asset, position, last_close) * ending.payout
        order = self._closing_order(position, position.quantity)
        self._register(order)
        self._book(order, price, fee=Decimal(0), slippage=Decimal(0), time=now, event_kind=f"delisting: {ending.reason}")
        logger.info("%s stopped trading on %s (%s): %s shares closed for %s", asset.symbol, last_session, ending.reason, position.quantity, position.quantity * price)

    def _bars_after(self, asset: Asset, after: datetime, cutoff: datetime) -> list[tuple[fills.Bar, datetime]]:
        """Every bar of `asset` closing in `(after, cutoff]`, oldest first, read through `_source_bars`.

        One clock advance can span many bars (minute bars under a sleeptime of hours), so the fill
        engine walks them all instead of looking only at the latest. `_source_bars` returns the last
        `length` bars, so `length` doubles until the window reaches back past `after`.
        """
        length = 16
        while True:
            bars = self._source_bars(asset, cutoff, length, self._timestep)
            if bars is None or bars.df.empty:
                return []
            df = bars.df
            if len(df) < length or cast(Any, df.index)[0].to_pydatetime() <= after:
                break
            length *= 2
        window = df[df.index > after]
        return [
            (
                fills.Bar(
                    open=Decimal(str(row.open)),
                    high=Decimal(str(row.high)),
                    low=Decimal(str(row.low)),
                    close=Decimal(str(row.close)),
                ),
                bar_time.to_pydatetime(),
            )
            for bar_time, row in zip(cast(Any, window.index), cast(Any, window.itertuples(index=False)), strict=True)
        ]

    def _process_pending(self, cutoff: datetime) -> None:
        """Evaluate each pending order, in submission order, on every bar closed since it was last evaluated.

        Next-bar-open (design spec section 2): an order fills on the first bar after submission (a
        market order at its open) or, for a limit/stop, on the first later bar that triggers it --
        however many bars one clock advance spans. Submission order is what lets a sell fund a buy
        submitted after it, so each order is settled before the next one is looked at. A DAY order still
        unfilled when its session closes is canceled (see `_PendingOrder.bar_in_session` for the daily-bar exception).
        """
        for identifier in list(self._pending):
            pending = self._pending[identifier]
            for bar, bar_time in self._bars_after(pending.asset, pending.last_evaluated, cutoff):
                pending.last_evaluated = bar_time
                if pending.expires_at is not None and bar_time > pending.expires_at:
                    if pending.bar_in_session or self._timestep != "day":
                        break  # past its session: expired below, never filled on this bar
                    pending.expires_at = None
                if pending.needs_skip:
                    # This is the bar that was still forming at submission time -- "nothing fills
                    # within the submitting bar" (design spec section 2/6.1). Skip it once; the
                    # order becomes eligible starting with the next bar.
                    pending.needs_skip = False
                    continue
                if pending.opens_at is not None and bar_time <= pending.opens_at:
                    continue  # extended hours before the order's session
                if self._evaluate(identifier, pending, bar, bar_time):
                    break
                pending.bar_in_session = pending.expires_at is not None
            expirable = pending.bar_in_session or self._timestep != "day"
            if identifier in self._pending and expirable and pending.expires_at is not None and cutoff >= pending.expires_at:
                logger.debug("DAY order %s expired at the %s close", identifier, pending.expires_at.isoformat())
                self.cancel_order(pending.order)

    def _evaluate(self, identifier: str, pending: _PendingOrder, bar: fills.Bar, bar_time: datetime) -> bool:
        """Try to fill `pending` on `bar`; True once it has left the queue (filled, rejected or errored)."""
        order = pending.order
        try:
            if order.order_type is OrderType.TRAIL:
                reference = pending.trail_reference if pending.trail_reference is not None else bar.open
                result, pending.trail_reference = fills.evaluate_trailing_stop(
                    side=order.side,
                    bar=bar,
                    reference=reference,
                    trail_price=order.trail_price,
                    trail_percent=order.trail_percent,
                )
            else:
                result = fills.evaluate_fill(
                    order_type=order.order_type,
                    side=order.side,
                    bar=bar,
                    limit_price=order.limit_price,
                    stop_price=order.stop_price,
                    stop_limit_price=order.stop_limit_price,
                )
        except ValueError as exc:
            order.set_error(exc)
            self.tracker.process_trade_event(order, OrderEvent.ERROR)
            del self._pending[identifier]
            return True
        if result is None:
            return False  # still doesn't touch the trigger; retried on the next bar
        rejection = self._rejection_reason(order, result.price, bar_time)
        if rejection is not None:
            # The fill would overdraw cash, sell what isn't held or cross zero. Like a
            # real broker's rejection, the order fails whole and nothing (cash, positions, ledger) moves.
            logger.warning("Rejected order %s at %s: %s", order.identifier, bar_time.isoformat(), rejection)
            order.set_error(BrokerError(rejection))
            self.tracker.process_trade_event(order, OrderEvent.ERROR)
            del self._pending[identifier]
            return True
        self._fill(order, result.price, bar_time)
        del self._pending[identifier]
        return True

    def _execution_terms(self, order: Order, raw_price: Decimal) -> tuple[Decimal, Decimal, Decimal]:
        """`(execution_price, fee, notional)` for filling `order` at `raw_price`."""
        assert order.quantity is not None  # notional orders are rejected at submission
        execution_price = fills.apply_slippage(raw_price, order.side, slippage=self._slippage)
        notional = execution_price * order.quantity
        return execution_price, self._fee(order.side, order.quantity, notional), notional

    def _fee(self, side: OrderSide, quantity: Decimal, notional: Decimal) -> Decimal:
        """The broker's fee for one order -- a backtest fill is always the whole order."""
        if self._fees is None:
            return Decimal(0)
        zero = Decimal(0)
        if side is OrderSide.BUY:
            return self._fees.fees(buy_shares=quantity, sell_shares=zero, buy_value=notional, sell_value=zero).buy
        return self._fees.fees(buy_shares=zero, sell_shares=quantity, buy_value=zero, sell_value=notional).sell

    def _rejection_reason(self, order: Order, raw_price: Decimal, bar_time: datetime) -> str | None:
        """Why filling `order` at `raw_price` in the bar closing at `bar_time` is impossible, else `None`."""
        assert order.quantity is not None
        symbol = order.asset.symbol
        _, fee, notional = self._execution_terms(order, raw_price)
        cash = self._cash
        if self.allow_short or order.intent is not None:
            refused = refusal(order, signed_quantity(self._positions.get(order.asset)), Decimal(0), allow_short=self.allow_short)
            if refused is not None or not is_opening(order):
                return refused
            # The fill happens before its bar closes: the shorts are valued at the bars closed before that.
            cash = self._free_cash(bar_time - timedelta(microseconds=1))
        if is_opening(order):
            needed = notional + fee
            if needed > cash:
                return f"insufficient cash: {_VERBS[order.side]} {order.quantity} {symbol} needs {needed} (fees included), cash is {cash}"
            return None
        existing = self._positions.get(order.asset)
        held = existing.quantity if existing is not None and existing.side is PositionSide.LONG else Decimal(0)
        if order.quantity > held:
            return f"insufficient position: selling {order.quantity} {symbol}, holding {held}"
        return None

    def _fill(self, order: Order, raw_price: Decimal, bar_time: datetime) -> None:
        """Execute `order` at `raw_price` with slippage and fees."""
        execution_price, fee, _ = self._execution_terms(order, raw_price)
        self._book(order, execution_price, fee=fee, slippage=(execution_price - raw_price).copy_abs(), time=bar_time)

    def _book(self, order: Order, price: Decimal, *, fee: Decimal, slippage: Decimal, time: datetime, event_kind: str = "trade") -> None:
        """Record `order` as filled at `price`: move cash, update positions, the ledger and the tracker."""
        assert order.quantity is not None  # notional orders are rejected at submission
        quantity = order.quantity
        notional = price * quantity
        if order.side is OrderSide.BUY:
            self._cash -= notional + fee
        else:
            self._cash += notional - fee
        self._apply_to_position(order.asset, order.side, quantity, price)
        if self.allow_short:
            self._last_fills[order.asset] = (time, price)
        self.ledger.record_fill(
            FillRecord(
                time=time,
                identifier=order.identifier,
                symbol=order.asset.symbol,
                side=order.side,
                order_type=order.order_type,
                quantity=order.quantity,
                filled_quantity=quantity,
                price=price,
                trade_cost=fee,
                trade_slippage=slippage,
                event_kind=event_kind,
            )
        )
        order.avg_fill_price = price
        self.tracker.process_trade_event(order, OrderEvent.FILLED, price=price, filled_quantity=quantity)

    def _apply_to_position(self, asset: Asset, side: OrderSide, quantity: Decimal, price: Decimal) -> None:
        """Update the held quantity and average price after a fill."""
        existing = self._positions.get(asset)
        held = signed_quantity(existing)
        new_quantity = held + quantity if side is OrderSide.BUY else held - quantity
        assert held * new_quantity >= 0  # `_rejection_reason` never lets a fill take a position across zero
        if new_quantity == 0:
            self._positions.pop(asset, None)
            return
        # `avg_fill_price` is the position's average cost, as the live brokers report it: a fill that adds averages in
        # at its price (fees excluded), one that reduces leaves the cost of what remains unchanged.
        if abs(new_quantity) > abs(held):
            previous = existing.avg_fill_price if existing is not None and existing.avg_fill_price is not None else price
            average_cost = (abs(held) * previous + quantity * price) / abs(new_quantity)
        else:
            assert existing is not None  # a reducing fill leaves a remainder, so something was held
            average_cost = existing.avg_fill_price
        self._positions[asset] = Position(
            strategy_name=self.strategy_name,
            asset=asset,
            quantity=abs(new_quantity),
            side=PositionSide.LONG if new_quantity > 0 else PositionSide.SHORT,
            avg_fill_price=average_cost,
        )

    def _sample_equity(self, cutoff: datetime) -> None:
        """Record an equity sample (cash, positions value) in the ledger at `cutoff`."""
        positions_value = self._positions_value(cutoff)
        self.ledger.record_equity(
            EquitySample(
                time=cutoff,
                portfolio_value=self._cash + positions_value,
                cash=self._cash,
                positions_value=positions_value,
            )
        )
