"""`JanusBroker`: one strategy's slice of an account shared with other strategy processes.

It wraps the real broker. Reads (`get_account`, `pull_positions`) return only the slice the Janus ledger books
for this strategy; every order is checked against that slice and the real account inside the ledger's write
lock, then sent through the real broker and booked. Fills are copied from the shared tracker into the ledger
before each read and order (pull model) by the calling thread, strategy or agent worker; never by the stream thread.
"""

from __future__ import annotations

import logging
from collections.abc import Callable, Iterable, Mapping, Sequence
from datetime import date, timedelta
from decimal import Decimal
from pathlib import Path
from typing import ClassVar

from trading_agent_framework.brokers.base import Broker
from trading_agent_framework.brokers.janus.config import load_budgets
from trading_agent_framework.brokers.janus.ledger import Holding, JanusLedger
from trading_agent_framework.brokers.news import NewsProvider
from trading_agent_framework.entities.account import AccountBalances, DividendActivity
from trading_agent_framework.entities.asset import Asset
from trading_agent_framework.entities.bars import Bars
from trading_agent_framework.entities.enums import OrderSide, PositionSide
from trading_agent_framework.entities.order import Order
from trading_agent_framework.entities.position import Position
from trading_agent_framework.entities.quote import Quote
from trading_agent_framework.utils.errors import BrokerError, ConfigurationError, JanusRefusedError

logger = logging.getLogger(__name__)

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
        holdings: The slice's shares per symbol (`JanusLedger.holdings`).
        prices: Last price per symbol; a missing or None price values the shares at their average cost.

    Returns:
        The slice's balances; `buying_power` is its cash (no margin per slice).
    """
    cash = budget + cash_flow
    shares = sum((h.quantity * (prices.get(symbol) or h.average_cost) for symbol, h in holdings.items()), Decimal(0))
    return AccountBalances(cash=cash, portfolio_value=cash + shares, buying_power=cash)


def slice_values(real: Broker, ledger: JanusLedger, budgets: dict[str, Decimal], shorts: frozenset[str] = frozenset()) -> dict[str, Decimal]:
    """Every configured slice's `portfolio_value`, its shares at the real broker's last price.

    Args:
        real: The real broker of the shared account.
        ledger: The Janus ledger.
        budgets: Strategy -> budget, from the Janus config.
        shorts: The strategies that may short (`load_short_strategies`): their short shares count against them.

    Returns:
        Strategy -> slice value, in the order of `budgets`.
    """
    holdings = {name: ledger.holdings(name, short=name in shorts) for name in budgets}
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
        self._verified_budget = self._budget()  # `supervise` checked that the budgets fit the account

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

    def _sync_fills_locked(self) -> None:
        """Copy this strategy's fills into the ledger; the caller holds `write_lock()`.

        Raises:
            BrokerError: An order is filled but carries no fill price (booking it would corrupt the slice).
        """
        for row in self.ledger.open_orders(self.strategy_name):
            order = self._current_order(row.identifier)
            if order is None:
                continue
            price = _fill_price(order)
            if order.filled_quantity > 0 and price is None:
                raise BrokerError(f"Janus: order {order.identifier} ({order.asset.symbol}) has filled shares but no fill price.")
            if (order.status.value, order.filled_quantity, price) != (row.status, row.filled_quantity, row.avg_fill_price):
                self.ledger.update_order(row.identifier, order.status, order.filled_quantity, price, self.clock.now())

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
            account_shares = {position.asset.symbol: position.quantity for position in self.real.pull_positions()} if activities else {}
        except BrokerError as exc:
            logger.warning("Janus: dividends not booked, retried at the next call: %s", exc)
            return None
        return activities, account_shares

    def _book_dividends_locked(self, activities: list[DividendActivity], account_shares: dict[str, Decimal]) -> None:
        """Split each dividend between the slices by their shares; the caller holds `write_lock()`."""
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
                    quantity=holding.quantity,
                    side=PositionSide.LONG,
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
                or it is a notional sell, or the config no longer lists this strategy.
            BrokerError: The real broker failed to send it.
        """
        self._sync()
        with self.ledger.write_lock():
            self._sync_fills_locked()  # again: a fill may have landed since
            if order.side == OrderSide.SELL:
                self._check_sell(order)
            else:
                self._check_buy(order)
            sent = self.real.submit_order(order)
            self.ledger.record_order(self.strategy_name, sent, self.clock.now())
        return sent

    def _refused(self, order: Order, reason: str) -> JanusRefusedError:
        """A refusal naming the order and the slice."""
        size = f"${order.notional}" if order.quantity is None else str(order.quantity)
        return JanusRefusedError(f"Janus refused {order.side.value.upper()} {size} {order.asset.symbol} for {self.strategy_name}: {reason}")

    def _check_sell(self, order: Order) -> None:
        """Refuse a sell above the slice's shares minus its open sells (stops included); no short sale."""
        if order.quantity is None:
            raise self._refused(order, "notional sells are not supported, sell a share quantity.")
        holding = self.ledger.holdings(self.strategy_name).get(order.asset.symbol)
        held = Decimal(0) if holding is None else holding.quantity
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
        account = self.real.get_account()
        if budget != self._verified_budget:
            # A budget edited at runtime must still fit in the account, as `supervise` checks at startup.
            short = -unallocated(self.real, self.ledger, self._budgets(), account)
            if short > 0:
                raise self._refused(order, f"its budget in the Janus config {self.config} is now ${budget} and the budgets exceed the account by ${short}.")
            self._verified_budget = budget
        cash, open_buys = self._cash_and_open_buys(budget)
        if cost > cash - open_buys:
            raise self._refused(order, f"it costs ${cost} but the slice has ${cash - open_buys} (cash ${cash} minus ${open_buys} held by open buys).")
        if cost > account.buying_power:
            raise self._refused(order, f"it costs ${cost} but the shared account's buying power is ${account.buying_power}.")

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
        buys = [row for row in self.ledger.open_orders(self.strategy_name) if row.side == OrderSide.BUY]
        prices = _last_prices(self.real, {row.symbol for row in buys if row.quantity is not None and not row.limit_price})
        total = Decimal(0)
        for row in buys:
            if row.quantity is None:
                assert row.notional is not None
                total += row.notional - row.filled_quantity * (row.avg_fill_price or Decimal(0))
                continue
            price = row.limit_price or prices.get(row.symbol)
            if price is None:
                raise JanusRefusedError(f"Janus refused a buy for {self.strategy_name}: no price to value its open buy {row.identifier} ({row.symbol}).")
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
        """
        self._sync()
        with self.ledger.write_lock():
            self._sync_fills_locked()  # again: a fill may have landed since
            old_limit = order.limit_price
            if order.side == OrderSide.BUY and limit_price is not None and old_limit is not None and limit_price > old_limit:
                extra = ((order.quantity or Decimal(0)) - order.filled_quantity) * (limit_price - old_limit)
                cash, open_buys = self._cash_and_open_buys(self._budget())
                if extra > cash - open_buys:
                    raise self._refused(order, f"raising the limit to ${limit_price} costs ${extra} more but the slice has ${cash - open_buys} free.")
            replacement = self.real.modify_order(order, limit_price=limit_price, stop_price=stop_price)
            self._book_replaced_locked(order)
            self.ledger.replace_order(order.identifier, replacement, self.clock.now())
        return replacement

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
        """Sell `fraction` of the slice's shares of `asset` through `submit_order`; `None` when it holds none."""
        holding = self._synced_holdings().get(asset.symbol)
        if holding is None:
            return None
        sell = Order(strategy_name=self.strategy_name, asset=asset, side=OrderSide.SELL, quantity=holding.quantity * fraction)
        return self.submit_order(sell)

    def close_all_positions(self, cancel_orders: bool = True) -> list[Order]:
        """Cancel this slice's open orders (by default), then sell each of its holdings.

        Each cancelled order is re-read at the broker (the cancel is asynchronous), so a protective stop whose
        cancel has landed frees its shares. A symbol still reserved by an open sell is skipped with a warning:
        its sell is refused, and the next call sells it.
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
                sold = self.close_position(Asset(symbol))
            except JanusRefusedError as exc:
                logger.warning("close_all_positions skipped %s: %s", symbol, exc)
                continue
            if sold is not None:
                closed.append(sold)
        return closed

    def _conform_order(self, order: Order) -> Order:
        """Unreachable: `submit_order` is overridden."""
        raise NotImplementedError("JanusBroker.submit_order sends through the real broker")

    def _submit_order(self, order: Order) -> Order:
        """Unreachable: `submit_order` is overridden."""
        raise NotImplementedError("JanusBroker.submit_order sends through the real broker")

    # --- forwarded to the real broker --------------------------------------------------

    def cancel_order(self, order: Order) -> None:
        """Cancel through the real broker; the ledger row closes when the cancel is synced."""
        self.real.cancel_order(order)

    def pull_order(self, identifier: str) -> Order | None:
        """The real broker's order."""
        return self.real.pull_order(identifier)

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
