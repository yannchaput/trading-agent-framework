"""`JanusBroker`: one strategy's slice of an account shared with other strategy processes.

It wraps the real broker. Reads (`get_account`, `pull_positions`) return only the slice the Janus ledger books
for this strategy; every order is checked against that slice and the real account inside the ledger's write
lock, then sent through the real broker and booked. Fills are copied from the shared tracker into the ledger
before each read and order (pull model) by the calling thread, strategy or agent worker; never by the stream thread.
The tracker adds up messages, so it is wrong once one is lost or sent twice: when the strategy asks the real broker
about an order (`pull_order`), that answer replaces the tracker's count.
"""

from __future__ import annotations

import dataclasses
import logging
from collections.abc import Callable, Iterable, Mapping, Sequence
from datetime import date, timedelta
from decimal import Decimal
from pathlib import Path
from typing import ClassVar

from trading_agent_framework.brokers.base import Broker
from trading_agent_framework.brokers.janus.config import load_budgets, load_short_strategies
from trading_agent_framework.brokers.janus.ledger import Holding, JanusLedger, LedgerOrder
from trading_agent_framework.brokers.news import NewsProvider
from trading_agent_framework.brokers.shorting import free_cash, is_opening, refusal, signed_quantity
from trading_agent_framework.entities.account import AccountBalances, DividendActivity
from trading_agent_framework.entities.asset import Asset
from trading_agent_framework.entities.bars import Bars
from trading_agent_framework.entities.enums import OrderIntent, OrderSide, OrderStatus, PositionSide
from trading_agent_framework.entities.order import Order
from trading_agent_framework.entities.position import Position
from trading_agent_framework.entities.quote import Quote
from trading_agent_framework.utils.errors import BrokerError, ConfigurationError, JanusRefusedError

logger = logging.getLogger(__name__)

type _Seen = tuple[OrderStatus, Decimal]
"""A tracked order's status and filled shares: any change means that a new message came."""

DividendFetcher = Callable[[date], list[DividendActivity]]
"""Returns the account's dividend activities paid strictly after the given day."""


def slice_balances(
    cash_flow: Decimal,
    budget: Decimal,
    holdings: dict[str, Holding],
    prices: Mapping[str, Decimal | None],
) -> AccountBalances:
    """A slice as an account: its budget plus its cash flow, and its shares at the last price.

    Args:
        cash_flow: The slice's sell proceeds and dividends minus its buy costs (`JanusLedger.cash_flow`).
        budget: The slice's budget from the Janus config.
        holdings: The slice's signed shares per symbol (`JanusLedger.holdings`).
        prices: Last price per symbol; a missing or None price values the shares at their average cost.

    Returns:
        The slice's balances; `buying_power` is its cash (no margin per slice), less twice the value of its shorts.
    """
    cash = budget + cash_flow
    values = [h.quantity * (prices.get(symbol) or h.average_cost) for symbol, h in holdings.items()]
    shorts = sum((-value for value in values if value < 0), Decimal(0))
    return AccountBalances(cash=cash, portfolio_value=cash + sum(values, Decimal(0)), buying_power=free_cash(cash, shorts))


def slice_values(real: Broker, ledger: JanusLedger, budgets: dict[str, Decimal]) -> dict[str, Decimal]:
    """Every configured slice's `portfolio_value`, its shares at the real broker's last price.

    Args:
        real: The real broker of the shared account.
        ledger: The Janus ledger.
        budgets: Strategy -> budget, from the Janus config.

    Returns:
        Strategy -> slice value, in the order of `budgets`.
    """
    holdings = {name: ledger.holdings(name) for name in budgets}
    prices = _last_prices(real, {symbol for held in holdings.values() for symbol in held})
    return {name: slice_balances(ledger.cash_flow(name), budget, holdings[name], prices).portfolio_value for name, budget in budgets.items()}


def unallocated(real: Broker, ledger: JanusLedger, budgets: dict[str, Decimal], account: AccountBalances | None = None) -> Decimal:
    """The real account's value that no configured slice owns; negative means the budgets do not fit.

    Args:
        real: The real broker of the shared account.
        ledger: The Janus ledger.
        budgets: Strategy -> budget, from the Janus config.
        account: The real account's balances when the caller already read them; read from `real` when None.

    Returns:
        The account's `portfolio_value` minus every configured slice's `portfolio_value`.
    """
    account_value = (account or real.get_account()).portfolio_value
    return account_value - sum(slice_values(real, ledger, budgets).values(), Decimal(0))


def _last_prices(real: Broker, symbols: Iterable[str]) -> dict[str, Decimal | None]:
    """Last price per symbol from the real broker; no request when there is no symbol."""
    assets = [Asset(symbol) for symbol in sorted(symbols)]
    if not assets:
        return {}
    return {asset.symbol: price for asset, price in real.get_last_prices(assets).items()}


def _positions_value(real: Broker, positions: list[Position]) -> Decimal:
    """Longs plus shorts, each at its current price, else the last price, else its average price."""
    prices = _last_prices(real, {p.asset.symbol for p in positions if p.current_price is None})
    return sum((abs(p.quantity) * (p.current_price or prices.get(p.asset.symbol) or p.avg_fill_price or Decimal(0)) for p in positions), Decimal(0))


def _row_opens(side: str, held: Decimal) -> bool:
    """Whether an open order of this side opens: a position never crosses zero, so one against the held shares closes."""
    return held >= 0 if side == OrderSide.BUY else held <= 0


def _fills(order: Order) -> Decimal:
    """Shares traded; a filled order traded all of them, even when the message of a part was lost or came twice."""
    return order.quantity if order.is_filled() and order.quantity is not None else order.filled_quantity


def _fill_price(order: Order) -> Decimal | None:
    """The broker's average fill price, else the average of the fills the tracker recorded."""
    if order.avg_fill_price is not None or not order.transactions:
        return order.avg_fill_price
    filled = sum((t.quantity for t in order.transactions), Decimal(0))
    return sum((t.quantity * t.price for t in order.transactions), Decimal(0)) / filled


class JanusBroker(Broker):
    """The real broker seen through one strategy's slice of a shared account.

    It shares the real broker's tracker, so the executor's listener and `Strategy.spendable_cash` see the real
    orders. It owns no connection: the caller closes the ledger.
    """

    name: ClassVar[str] = "janus"

    def __init__(self, real: Broker, ledger: JanusLedger, config: Path, fetch_dividends: DividendFetcher) -> None:
        """Wrap `real` for its strategy.

        Args:
            real: The real broker (its `strategy_name` names the slice).
            ledger: The Janus ledger shared by every strategy process of the account.
            config: The Janus config file, re-read at each order so a budget change needs no restart.
            fetch_dividends: Reads the account's dividend activities (see `DividendFetcher`).
        """
        super().__init__(real.strategy_name, real.tracker, clock=real.clock, is_paper=real.is_paper)
        self.real = real
        self.ledger = ledger
        self.config = config
        self.fetch_dividends = fetch_dividends
        self._dividend_day: date | None = None
        self._reads: dict[str, tuple[_Seen, Order]] = {}  # the real broker's last answer about a tracked order, and what the tracker said then
        self._verified_budget = self._budget()  # `supervise` checked that the budgets fit the account
        self._shorts = self._read_shorts()
        self.allow_short = self.strategy_name in self._shorts
        if self.allow_short:
            self.ledger.record_short_strategy(self.strategy_name)  # before any order: the ledger must read its sales as shorts for good
        elif left := self._open_shorts():
            logger.warning("Janus: %s is short %s without `allow_short` in the config: these shorts are counted, but it may not open new ones.", self.strategy_name, ", ".join(left))

    # --- the slice ---------------------------------------------------------------------

    def _budgets(self) -> dict[str, Decimal]:
        """Every strategy's budget, read from the config now.

        Raises:
            JanusRefusedError: The config is unreadable.
        """
        try:
            return load_budgets(self.config)
        except ConfigurationError as exc:
            raise JanusRefusedError(f"Janus refused: {exc}") from exc

    def _budget(self) -> Decimal:
        """This strategy's budget, read from the config now.

        Raises:
            JanusRefusedError: The config is unreadable or no longer lists this strategy.
        """
        try:
            return self._budgets()[self.strategy_name]
        except KeyError as exc:
            raise JanusRefusedError(f"Janus refused: strategy {self.strategy_name!r} is not in the Janus config {self.config}.") from exc

    def _read_shorts(self) -> frozenset[str]:
        """The strategies that may short, read from the config now.

        Raises:
            JanusRefusedError: The config is unreadable or an `allow_short` is invalid.
        """
        try:
            return load_short_strategies(self.config)
        except ConfigurationError as exc:
            raise JanusRefusedError(f"Janus refused: {exc}") from exc

    def _refresh_shorts(self) -> None:
        """Re-read which other strategies may short; this one keeps its own option until it restarts."""
        others = self._read_shorts() - {self.strategy_name}
        self._shorts = others | {self.strategy_name} if self.allow_short else others

    def _open_shorts(self) -> list[str]:
        """The stocks this slice is short, sorted; it may be left with some after its option was switched off."""
        return sorted(symbol for symbol, holding in self.ledger.holdings(self.strategy_name).items() if holding.quantity < 0)

    def _held(self, strategy: str, symbol: str) -> Decimal:
        """The signed shares a slice holds in one stock."""
        holding = self.ledger.holdings(strategy).get(symbol)
        return Decimal(0) if holding is None else holding.quantity

    def _sync_fills_locked(self) -> None:
        """Copy this strategy's fills into the ledger; the caller holds `write_lock()`.

        Raises:
            BrokerError: An order is filled but carries no fill price (booking it would corrupt the slice).
        """
        for row in self.ledger.open_orders(self.strategy_name):
            order = self._order_to_book(row.identifier)
            if order is None:
                continue
            if _fills(order) > 0 and _fill_price(order) is None:
                raise BrokerError(f"Janus: order {order.identifier} ({order.asset.symbol}) has filled shares but no fill price.")
            self._book_locked(row, order)

    def _book_locked(self, row: LedgerOrder, order: Order) -> None:
        """Write an order's status and total fill on its row; the caller holds `write_lock()`.

        Always a total, never an addition, so the same fill can be booked any number of times. Fewer shares than the
        row has are booked only when this process's own messages explain the excess (one came twice): otherwise
        another process, or an earlier read, simply knew more.
        """
        filled, price = _fills(order), _fill_price(order)
        if filled < row.filled_quantity:
            tracked = self.tracker.get_tracked_order(row.identifier)
            if tracked is None or tracked.filled_quantity < row.filled_quantity:
                return
        if (order.status.value, filled, price) != (row.status, row.filled_quantity, row.avg_fill_price):
            self.ledger.update_order(row.identifier, order.status, filled, price, self.clock.now())

    def _order_to_book(self, identifier: str) -> Order | None:
        """The order as the tracker sees it, unless the strategy asked the real broker about it: then that answer.

        It is asked again only when a message came since. The end of a tracked order always comes from the tracker:
        Alpaca shows `pending_cancel` as cancelled although the order can still fill.
        """
        tracked = self.tracker.get_tracked_order(identifier)
        if tracked is None or tracked.is_filled() or identifier not in self._reads:
            return tracked or self.real.pull_order(identifier)
        seen, answer = self._reads[identifier]
        if seen != (tracked.status, tracked.filled_quantity):
            answer = self._ask(identifier) or tracked
        return dataclasses.replace(answer, status=tracked.status)

    def _ask(self, identifier: str) -> Order | None:
        """The real broker's answer about an order, remembered while the order is tracked."""
        tracked = self.tracker.get_tracked_order(identifier)
        seen = None if tracked is None else (tracked.status, tracked.filled_quantity)  # before the request: a message during it counts as new
        answer = self.real.pull_order(identifier)
        if seen is not None and answer is not None:
            self._reads[identifier] = (seen, answer)
        return answer

    def _current_order(self, identifier: str) -> Order | None:
        """The order as the shared tracker sees it, else as the real broker reads it; None when unknown."""
        return self.tracker.get_tracked_order(identifier) or self.real.pull_order(identifier)

    def _sync(self) -> None:
        """Sync fills and, once a day, book new dividends; the dividend reads run before the write lock.

        Network calls stay outside the lock, which every process's orders wait on. A failed read is logged
        and retried at the next call: a dividend must never block an order.

        Raises:
            BrokerError: See `_sync_fills_locked`.
        """
        today = self.clock.now().date()
        fetched = self._fetch_dividends() if self._dividend_day != today else None
        with self.ledger.write_lock():
            self._sync_fills_locked()
            if fetched is not None:
                self._book_dividends_locked(*fetched)
        if fetched is not None:
            self._dividend_day = today

    def _fetch_dividends(self) -> tuple[list[DividendActivity], dict[str, Decimal]] | None:
        """New dividend activities and the account's shares per symbol; None when there is nothing to read or the read failed."""
        # From the day before the last booked one: a dividend posted after that day was booked is still read
        # (INSERT OR IGNORE dedupes). Before any, from the ledger's first order: older ones belong to no slice.
        start = self.ledger.last_dividend_day() or self.ledger.first_order_day()
        if start is None:
            return None
        try:
            activities = self.fetch_dividends(start - timedelta(days=1))
            account_shares = {position.asset.symbol: signed_quantity(position) for position in self.real.pull_positions()} if activities else {}
        except BrokerError as exc:
            logger.warning("Janus: dividends not booked, retried at the next call: %s", exc)
            return None
        return activities, account_shares

    def _book_dividends_locked(self, activities: list[DividendActivity], account_shares: dict[str, Decimal]) -> None:
        """Split each dividend between the slices by the shares they own; the caller holds `write_lock()`."""
        if not activities:
            return
        # Read once: booking a dividend changes no order, so neither the holdings nor the first fills move in the loop.
        strategies = self.ledger.strategies()
        holdings = {strategy: self.ledger.holdings(strategy) for strategy in strategies}
        paid = {activity.symbol for activity in activities}
        first_fills = {(strategy, symbol): self.ledger.first_fill_day(strategy, symbol) for strategy in strategies for symbol in paid}
        for activity in activities:
            shares = {}
            for strategy in strategies:
                holding = holdings[strategy].get(activity.symbol)
                if holding is not None and holding.quantity < 0:
                    logger.warning("Janus: %s paid a dividend on %s while %s is short: any charge stays outside the slices.", activity.symbol, activity.day, strategy)
                    continue
                first_fill = first_fills[strategy, activity.symbol]
                # A dividend paid before the strategy first bought the stock was earned by someone else.
                if holding is not None and first_fill is not None and activity.day >= first_fill:
                    shares[strategy] = holding.quantity
            # Split over the account's whole position: shares no slice owns keep their part unallocated.
            total = max(account_shares.get(activity.symbol, Decimal(0)), sum(shares.values(), Decimal(0)))
            self.ledger.record_dividend(activity.activity_id, activity.symbol, activity.day, activity.amount, shares, total_shares=total)

    def _synced_holdings(self) -> dict[str, Holding]:
        """Sync fills and dividends, then return this slice's holdings."""
        self._sync()
        return self.ledger.holdings(self.strategy_name)

    def get_account(self) -> AccountBalances:
        """This strategy's slice as an account (see `slice_balances`), after syncing fills.

        Raises:
            JanusRefusedError: The config no longer gives this strategy a budget.
        """
        holdings = self._synced_holdings()
        cash_flow = self.ledger.cash_flow(self.strategy_name)
        return slice_balances(cash_flow, self._budget(), holdings, _last_prices(self.real, holdings))

    def pull_positions(self) -> list[Position]:
        """This slice's shares only (never the account's), priced at the last price when known."""
        holdings = self._synced_holdings()
        prices = _last_prices(self.real, holdings)
        positions = []
        for symbol, holding in holdings.items():
            price = prices.get(symbol)
            positions.append(
                Position(
                    strategy_name=self.strategy_name,
                    asset=Asset(symbol),
                    quantity=abs(holding.quantity),
                    side=PositionSide.LONG if holding.quantity > 0 else PositionSide.SHORT,
                    avg_fill_price=holding.average_cost,
                    current_price=price,
                    market_value=None if price is None else holding.quantity * price,
                )
            )
        return positions

    # --- orders ------------------------------------------------------------------------

    def submit_order(self, order: Order) -> Order:
        """Check `order` against the slice and the account, send it through the real broker, book it.

        The check, the send and the booking run inside one ledger write lock, so two strategy processes
        cannot both spend the same money. A broker error books nothing.

        Raises:
            JanusRefusedError: The order does not fit the slice (cash or shares) or the account's buying power,
                or it is a notional sell, or the config no longer lists this strategy. When shorts are at stake
                (`_shorts_matter`), also: see `_check_with_shorts`.
            BrokerError: The real broker failed to send it.
        """
        self._sync()
        with self.ledger.write_lock():
            self._sync_fills_locked()  # again: a fill may have landed since
            if self._shorts_matter(order):
                self._check_with_shorts(order)
            elif order.side == OrderSide.SELL:
                self._check_sell(order)
            else:
                self._check_buy(order)
            sent = self.real.submit_order(order)
            self.ledger.record_order(self.strategy_name, sent, self.clock.now())
        return sent

    def _shorts_matter(self, order: Order) -> bool:
        """Whether `order` goes through the checks made for shorts: it has an intent, or some slice may short or is still short."""
        return order.intent is not None or bool(self._shorts or self._short_slices())

    def _short_slices(self) -> list[str]:
        """The strategies that hold a short, whatever their option says today."""
        return [name for name in self.ledger.strategies() if self.ledger.is_short_strategy(name) and any(h.quantity < 0 for h in self.ledger.holdings(name).values())]

    def _refused(self, order: Order, reason: str) -> JanusRefusedError:
        """A refusal naming the order and the slice."""
        size = f"${order.notional}" if order.quantity is None else str(order.quantity)
        return JanusRefusedError(f"Janus refused {order.side.value.upper()} {size} {order.asset.symbol} for {self.strategy_name}: {reason}")

    def _check_sell(self, order: Order) -> None:
        """Refuse a sell above the slice's shares minus its open sells (stops included); no short sale."""
        if order.quantity is None:
            raise self._refused(order, "notional sells are not supported, sell a share quantity.")
        held = self._held(self.strategy_name, order.asset.symbol)
        open_sells = sum(
            ((row.quantity or Decimal(0)) - row.filled_quantity for row in self.ledger.open_orders(self.strategy_name) if row.side == OrderSide.SELL and row.symbol == order.asset.symbol),
            Decimal(0),
        )
        if order.quantity > held - open_sells:
            raise self._refused(order, f"the slice holds {held} shares, {open_sells} of them already in open sells.")

    def _check_buy(self, order: Order) -> None:
        """Refuse a buy above the slice's cash after its open buys, then above the account's buying power.

        A budget changed since it was last verified is first checked to fit in the account with the others.
        """
        cost = self._buy_cost(order)
        budget = self._budget()
        self._refresh_shorts()
        if self._shorts:  # the config changed: another strategy may short now
            self._check_with_shorts(order)
            return
        account = self.real.get_account()
        self._check_budget(order, budget, account)
        cash, open_buys = self._cash_and_open_buys(budget)
        if cost > cash - open_buys:
            raise self._refused(order, f"it costs ${cost} but the slice has ${cash - open_buys} (cash ${cash} minus ${open_buys} held by open buys).")
        if cost > account.buying_power:
            raise self._refused(order, f"it costs ${cost} but the shared account's buying power is ${account.buying_power}.")

    def _check_budget(self, order: Order, budget: Decimal, account: AccountBalances) -> None:
        """Refuse when the budget changed since it was last verified and no longer fits in the account with the others."""
        if budget != self._verified_budget:
            # A budget edited at runtime must still fit in the account, as `supervise` checks at startup.
            short = -unallocated(self.real, self.ledger, self._budgets(), account)
            if short > 0:
                raise self._refused(order, f"its budget in the Janus config {self.config} is now ${budget} and the budgets exceed the account by ${short}.")
            self._verified_budget = budget

    def _check_with_shorts(self, order: Order) -> None:
        """The checks when a strategy of the config may short, for every slice, or when this slice still holds a short.

        An order opens or closes, never both. A closing one must fit in the slice's shares and in the account's
        real position (Alpaca no longer refuses an oversell); money, the config and the other slices never stop it.
        """
        symbol = order.asset.symbol
        held = self._held(self.strategy_name, symbol)
        rows = [row for row in self.ledger.open_orders(self.strategy_name) if row.symbol == symbol]
        same_side = sum(((row.quantity or Decimal(0)) - row.filled_quantity for row in rows if row.side == order.side), Decimal(0))
        if reason := refusal(order, held, same_side, allow_short=self.allow_short):
            raise self._refused(order, f"{reason}.")
        if is_opening(order):
            if held == 0 and any(row.side != order.side for row in rows):
                raise self._refused(order, "an opposite order is open in this stock: the two fills could cross zero.")
            self._check_opening(order)
            return
        assert order.quantity is not None  # `refusal` stops a closing notional order
        real = self._real_quantity(self.real.pull_positions(), symbol)
        closable = max(real if order.side == OrderSide.SELL else -real, Decimal(0))
        if order.quantity + same_side > closable:
            raise self._refused(order, f"the shared account holds {closable} shares to close, {same_side} of them already in this slice's open orders.")

    def _check_opening(self, order: Order) -> None:
        """Refuse an opening order in a stock another slice is in, or above the free money of the slice or of the account."""
        budget = self._budget()
        self._refresh_shorts()
        cost = order.quantity * order.stop_price if order.quantity is not None and order.stop_price else self._buy_cost(order)
        account = self.real.get_account()  # before the positions: an order filling in between is then in them, never missed
        self._check_budget(order, budget, account)
        self._check_no_open_order_elsewhere(order)
        positions = self.real.pull_positions()  # after the other slices' orders: one that just filled is then in the positions
        self._check_no_shares_elsewhere(order, positions)
        free = self._free_money(budget, order.side)
        if cost > free:
            raise self._refused(order, f"it costs ${cost} but the slice has ${free} (cash minus twice its shorts and its open opening orders).")
        account_free = min(account.buying_power, account.portfolio_value - _positions_value(self.real, positions))
        if cost > account_free:
            raise self._refused(order, f"it costs ${cost} but the shared account has ${account_free} free.")

    @staticmethod
    def _real_quantity(positions: list[Position], symbol: str) -> Decimal:
        """The account's signed shares in one stock."""
        return signed_quantity(next((p for p in positions if p.asset.symbol == symbol), None))

    def _other_slices(self) -> list[str]:
        """Every other strategy that ever sent an order."""
        return [name for name in self.ledger.strategies() if name != self.strategy_name]

    def _blockers(self) -> list[str]:
        """The slices that may not be in the same stock as this one: every other when this one may short, else those that may short or are still short."""
        shorting = {*self._shorts, *self._short_slices()}
        return [name for name in self._other_slices() if self.allow_short or name in shorting]

    def _blocking_rows(self, symbol: str) -> list[LedgerOrder]:
        """The blockers' orders in one stock that are open in the ledger."""
        return [row for name in self._blockers() for row in self.ledger.open_orders(name) if row.symbol == symbol]

    def _check_no_open_order_elsewhere(self, order: Order) -> None:
        """Refuse when a blocker has an order working in the stock.

        Its row may be stale (each process syncs its own rows only), so it is re-read at the broker, never written.
        """
        for row in self._blocking_rows(order.asset.symbol):
            try:
                current = self.real.pull_order(row.identifier)
            except BrokerError as exc:
                raise self._refused(order, f"an order of {row.strategy} in this stock could not be read ({exc}).") from exc
            if current is not None and (current.is_active() or current.status == OrderStatus.UNKNOWN):
                raise self._refused(order, f"{row.strategy} has an open order in this stock, and one of the two strategies may short.")

    def _check_no_shares_elsewhere(self, order: Order, positions: list[Position]) -> None:
        """Refuse when the account holds shares of the stock that neither this slice nor one it may share with owns.

        The account's position decides, not the blockers' ledger rows, which may be stale. A long-only slice is
        checked only where a blocker has something booked: elsewhere it shares the stock as before.
        """
        symbol = order.asset.symbol
        blockers = self._blockers()
        if not self.allow_short and not self._blocking_rows(symbol) and not any(self._held(name, symbol) for name in blockers):
            return
        sharing = [self.strategy_name, *(name for name in self._other_slices() if name not in blockers)]
        rest = self._real_quantity(positions, symbol) - sum((self._held(name, symbol) for name in sharing), Decimal(0))
        if rest != 0:
            raise self._refused(order, f"the account holds {rest} {symbol} shares of another strategy or of none, and a strategy that may short shares no stock.")

    def _free_money(self, budget: Decimal, side: OrderSide) -> Decimal:
        """What the slice may spend on an opening order of `side`: its free cash minus its open opening orders."""
        holdings = self.ledger.holdings(self.strategy_name)
        shorts = {symbol: holding for symbol, holding in holdings.items() if holding.quantity < 0}
        free = slice_balances(self.ledger.cash_flow(self.strategy_name), budget, shorts, _last_prices(self.real, shorts)).buying_power
        opening = []
        for row in self.ledger.open_orders(self.strategy_name):
            holding = holdings.get(row.symbol)
            if _row_opens(row.side, Decimal(0) if holding is None else holding.quantity):
                tracked = self.tracker.get_tracked_order(row.identifier)  # the ledger keeps no stop price
                opening.append((row, (tracked.stop_price if tracked else None) or row.limit_price))
        return free - self._open_value(opening, side)

    def _buy_cost(self, order: Order) -> Decimal:
        """A buy's cost: its notional, else its quantity at the limit, the stop limit or the last price."""
        if order.quantity is None:
            assert order.notional is not None  # an Order has exactly one of quantity and notional
            return order.notional
        price = order.limit_price or order.stop_limit_price or self.real.get_last_price(order.asset)
        if price is None:
            raise self._refused(order, "it has no limit price and the broker has no last price to cost it.")
        return order.quantity * price

    def _cash_and_open_buys(self, budget: Decimal) -> tuple[Decimal, Decimal]:
        """The slice's cash (its budget plus its cash flow) and the part of it its open buys hold; free cash is the difference."""
        return budget + self.ledger.cash_flow(self.strategy_name), self._open_buys_value()

    def _open_buys_value(self) -> Decimal:
        """The unfilled value of this slice's open buys, at their limit price else the last price (one batched request)."""
        return self._open_value([(row, row.limit_price) for row in self.ledger.open_orders(self.strategy_name) if row.side == OrderSide.BUY], OrderSide.BUY)

    def _open_value(self, rows: list[tuple[LedgerOrder, Decimal | None]], refused_side: OrderSide) -> Decimal:
        """The unfilled value of open orders, each at its own price, else the last price (one batched request).

        Args:
            rows: The orders with their own price, None when they have none.
            refused_side: The side of the order being checked, for the message when a price is missing.
        """
        prices = _last_prices(self.real, {row.symbol for row, own_price in rows if row.quantity is not None and not own_price})
        total = Decimal(0)
        for row, own_price in rows:
            if row.quantity is None:
                assert row.notional is not None
                total += row.notional - row.filled_quantity * (row.avg_fill_price or Decimal(0))
                continue
            price = own_price or prices.get(row.symbol)
            if price is None:
                raise JanusRefusedError(f"Janus refused a {refused_side} for {self.strategy_name}: no price to value its open {row.side} {row.identifier} ({row.symbol}).")
            total += (row.quantity - row.filled_quantity) * price
        return total

    def modify_order(
        self,
        order: Order,
        *,
        limit_price: Decimal | None = None,
        stop_price: Decimal | None = None,
    ) -> Order:
        """Replace `order`'s prices at the real broker and move its ledger row to the replacement.

        Raises:
            JanusRefusedError: A buy's higher limit costs more than the slice's free cash (cash minus open buys).
                When a strategy of the config may short: an opening order's higher stop or limit does.
        """
        self._sync()
        with self.ledger.write_lock():
            self._sync_fills_locked()  # again: a fill may have landed since
            old_limit = order.limit_price
            if self._shorts_matter(order):
                self._check_modify_with_shorts(order, limit_price, stop_price)
            elif order.side == OrderSide.BUY and limit_price is not None and old_limit is not None and limit_price > old_limit:
                extra = ((order.quantity or Decimal(0)) - order.filled_quantity) * (limit_price - old_limit)
                cash, open_buys = self._cash_and_open_buys(self._budget())
                if extra > cash - open_buys:
                    raise self._refused(order, f"raising the limit to ${limit_price} costs ${extra} more but the slice has ${cash - open_buys} free.")
            replacement = self.real.modify_order(order, limit_price=limit_price, stop_price=stop_price)
            self._book_replaced_locked(order)
            self.ledger.replace_order(order.identifier, replacement, self.clock.now())
        return replacement

    def _check_modify_with_shorts(self, order: Order, limit_price: Decimal | None, stop_price: Decimal | None) -> None:
        """Refuse new prices that make an opening order cost more than the slice's free money; a closing order always passes."""
        old = order.stop_price or order.limit_price
        new = stop_price or order.stop_price or limit_price or order.limit_price
        if old is None or new is None or new <= old or not _row_opens(order.side, self._held(self.strategy_name, order.asset.symbol)):
            return
        extra = ((order.quantity or Decimal(0)) - order.filled_quantity) * (new - old)
        free = self._free_money(self._budget(), order.side)
        if extra > free:
            raise self._refused(order, f"raising its price to ${new} costs ${extra} more but the slice has ${free} free.")

    def _book_replaced_locked(self, order: Order) -> None:
        """Re-read a replaced order at the broker and book its last fill; the caller holds `write_lock()`.

        Its row closes for good, so a fill that reached the broker before the replace but not yet the tracker is
        booked now. The modify already went through: a failed re-read or a fill without a price only logs a
        warning (the synced fills stay); it must not stop the replacement's booking.
        """
        try:
            final = self.real.pull_order(order.identifier)
        except BrokerError as exc:
            logger.warning("Janus: could not re-read replaced order %s (%s); kept its synced fills.", order.identifier, exc)
            return
        if final is None:
            return
        price = _fill_price(final)
        if final.filled_quantity > 0 and price is None:
            logger.warning("Janus: replaced order %s shows %s filled shares but no fill price; kept its synced fill.", final.identifier, final.filled_quantity)
            return
        self.ledger.update_order(order.identifier, final.status, final.filled_quantity, price, self.clock.now())

    def close_position(self, asset: Asset, fraction: Decimal = Decimal(1)) -> Order | None:
        """Close `fraction` of the slice's position in `asset` through `submit_order` (a short is bought back); `None` when it holds none."""
        holding = self._synced_holdings().get(asset.symbol)
        if holding is None:
            return None
        side = OrderSide.SELL if holding.quantity > 0 else OrderSide.BUY
        intent = OrderIntent.CLOSE if self.allow_short or holding.quantity < 0 else None
        return self.submit_order(Order(strategy_name=self.strategy_name, asset=asset, side=side, quantity=abs(holding.quantity) * fraction, intent=intent))

    def close_all_positions(self, cancel_orders: bool = True) -> list[Order]:
        """Cancel this slice's open orders (by default), then close each of its holdings.

        Each cancelled order is re-read at the broker (the cancel is asynchronous), so a protective stop whose
        cancel has landed frees its shares. A symbol still reserved by an open closing order is skipped with a
        warning: its close is refused, and the next call closes it.
        """
        if cancel_orders:
            for row in self.ledger.open_orders(self.strategy_name):
                order = self._current_order(row.identifier)
                if order is not None:
                    self.real.cancel_order(order)
                    self.real.refresh_order(order)
        closed = []
        for symbol in self._synced_holdings():
            try:
                order = self.close_position(Asset(symbol))
            except JanusRefusedError as exc:
                logger.warning("close_all_positions skipped %s: %s", symbol, exc)
                continue
            if order is not None:
                closed.append(order)
        return closed

    def _conform_order(self, order: Order) -> Order:
        """Unreachable: `submit_order` is overridden."""
        raise NotImplementedError("JanusBroker.submit_order sends through the real broker")

    def _submit_order(self, order: Order) -> Order:
        """Unreachable: `submit_order` is overridden."""
        raise NotImplementedError("JanusBroker.submit_order sends through the real broker")

    # --- forwarded to the real broker --------------------------------------------------

    def is_shortable(self, symbol: str) -> bool:
        """Whether this slice may short and the real broker can short `symbol` now."""
        return self.allow_short and self.real.is_shortable(symbol)

    def shorting_problem(self) -> str | None:
        """Why this slice cannot short: its config option is off, else the real broker's reason; None when it can."""
        if not self.allow_short:
            return f"Short selling is off for {self.strategy_name}: set its `allow_short` option to true in the Janus config {self.config}."
        return self.real.shorting_problem()

    def cancel_order(self, order: Order) -> None:
        """Cancel through the real broker; the ledger row closes when the cancel is synced."""
        self.real.cancel_order(order)

    def pull_order(self, identifier: str) -> Order | None:
        """The real broker's order; the slice learns its fills, those whose message was lost included.

        Also for an order whose row is closed: one that only read as cancelled may have filled more, or work again.
        """
        answer = self._ask(identifier)
        if answer is None or (_fills(answer) > 0 and _fill_price(answer) is None):
            return answer
        with self.ledger.write_lock():
            row = self.ledger.order(self.strategy_name, identifier)
            if row is not None and row.status not in (OrderStatus.FILL, "replaced"):  # nothing more can happen to those
                tracked = self.tracker.get_tracked_order(identifier)
                self._book_locked(row, answer if tracked is None else dataclasses.replace(answer, status=tracked.status))
        return answer

    def find_lost_order(self, order: Order) -> Order | None:
        """The real broker looks for it; once found, it is booked to this slice, as `submit_order` could not."""
        found = self.real.find_lost_order(order)
        if found is not None:
            with self.ledger.write_lock():
                if self.ledger.order(self.strategy_name, found.identifier) is None:
                    self.ledger.record_order(self.strategy_name, found, self.clock.now())
        return found

    def pull_orders(self, limit: int = 100) -> list[Order]:
        """The real broker's recent orders."""
        return self.real.pull_orders(limit)

    def sync_open_orders(self) -> list[Order]:
        """The real broker adopts this strategy's open orders into the shared tracker."""
        return self.real.sync_open_orders()

    def refresh_order(self, order: Order) -> None:
        """The real broker re-reads a tracked order's status."""
        self.real.refresh_order(order)

    def settle_unknown_orders(self) -> None:
        """The real broker settles its uncertain submits."""
        self.real.settle_unknown_orders()

    def news_provider(self) -> NewsProvider | None:
        """The real broker's news source."""
        return self.real.news_provider()

    def start_stream(self) -> None:
        """Start the real broker's order stream."""
        self.real.start_stream()

    def stop_stream(self, timeout: float = 5.0) -> None:
        """Stop the real broker's order stream."""
        self.real.stop_stream(timeout)

    def get_last_price(self, asset: Asset) -> Decimal | None:
        """The real broker's last price."""
        return self.real.get_last_price(asset)

    def get_last_prices(self, assets: Sequence[Asset]) -> dict[Asset, Decimal | None]:
        """The real broker's last prices."""
        return self.real.get_last_prices(assets)

    def get_quote(self, asset: Asset) -> Quote | None:
        """The real broker's quote."""
        return self.real.get_quote(asset)

    def get_bars(
        self,
        assets: Sequence[Asset],
        length: int,
        timestep: str = "day",
        *,
        include_after_hours: bool = True,
    ) -> dict[Asset, Bars]:
        """The real broker's bars."""
        return self.real.get_bars(assets, length, timestep, include_after_hours=include_after_hours)
