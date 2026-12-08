"""`CrossMomentumStrategy.rebalance` cash budgeting.

The buys are sized from `Strategy.spendable_cash()` (the framework's figure: the smaller of buying power and cash
after open orders, less 2% of the book), read after this run's sells; the fake below models it.
"""

import json
from datetime import date, datetime, time, timedelta
from decimal import ROUND_DOWN, Decimal
from types import SimpleNamespace

import pandas as pd
import pytest
from tests.fakes import FakeBroker, FakeClock, et

from trading_agent_framework.config import TradingMode
from trading_agent_framework.entities.asset import Asset
from trading_agent_framework.entities.enums import OrderSide, OrderType, PositionSide, TimeInForce
from trading_agent_framework.entities.order import Order
from trading_agent_framework.utils.clock import MARKET_TZ
from trading_agent_framework.utils.errors import BacktestDataError, BrokerError, BrokerUncertainError, InsufficientFundsError, OrderValidationError
from trading_agent_strategies.cross_momentum.agent_cross_momentum import CrossMomentumStrategy
from trading_agent_strategies.cross_momentum.parameters import CONFIG

TODAY = date(2026, 10, 7)
RISING, FALLING = [1.0, 2.0, 3.0], [3.0, 2.0, 1.0]  # last close above / below the fake's 3-day SMA (2.0)


class FakeOrder(SimpleNamespace):
    """An order as the broker tracks it: `filled_quantity` and `is_active()` move as fills arrive."""

    def __init__(self, symbol, quantity, side):
        super().__init__(symbol=symbol, quantity=quantity, side=side, filled_quantity=0.0, active=True)

    def is_active(self):
        return self.active


class FakeStrategy:
    """Just enough of `Strategy` for `rebalance`; records the orders it places.

    `sell_fill` is the share of each sell that fills the moment it is submitted, its proceeds credited to the cash,
    as a live market sell at noon does; 0.0 (the default) is a backtest, where nothing fills before the next session.
    `live` makes it a paper/live run: `wait_for_orders_execution` fills every sell waited on. `cash_account` makes the
    buying power the cash less the open buys (an unfilled sell funds nothing yet); otherwise it never binds (margin).
    `buy_fee` is netted per open buy of this run, as a backtest's buying power nets the pending buys' fees.
    `errors` maps a symbol to the exception each of its submits raises (`reject` raises a plain RuntimeError).
    `ticks` is the price `Strategy.submit_order`'s budget check sees for a symbol (a live quote that moved since sizing):
    a buy above `spendable_cash()` at it raises `InsufficientFundsError` with the most that fits.
    """

    def __init__(
        self,
        *,
        cash,
        positions=(),
        last_prices=None,
        min_trade_pct=0.01,
        reject=(),
        errors=None,
        uncertain=(),
        price_errors=(),
        trend_assets=(),
        bars=None,
        sell_fill=0.0,
        open_orders=(),
        live=False,
        cash_account=False,
        buy_fee=0.0,
        ticks=None,
    ):
        self._ticks = ticks or {}
        self._sell_fill = sell_fill
        self._open_orders = list(open_orders)
        self.is_backtesting = not live
        self._cash_account = cash_account
        self._buy_fee = buy_fee
        self.waited: list[int] = []  # the number of orders of each wait_for_orders_execution call
        # Orders still open from an earlier rebalance (e.g. before a restart), as the broker's tracker reports them
        self.broker = SimpleNamespace(tracker=SimpleNamespace(get_active_orders=lambda: list(open_orders)))
        self.parameters = {
            "sell_rank_threshold": 35,
            "parking": {"symbol": "SHV", "trend_assets": tuple(trend_assets), "trend_sma_window": 3, "min_trade_pct": min_trade_pct},
        }
        self._cash = cash
        self._positions = list(positions)
        self._last_prices = last_prices or {}
        self._reject = set(reject)
        self._errors = dict(errors or {})  # symbol -> the exception every submit of it raises
        self._uncertain = set(uncertain)
        self.attempts: dict[str, int] = {}  # submit_order calls per symbol, the failed ones included
        self._price_errors = set(price_errors)
        self._bars = bars or {}
        self.portfolio_value = cash + sum(p.quantity * self._last_prices[p.asset.symbol] for p in self._positions)
        self.vars = SimpleNamespace(alpaca_rate_limiter=SimpleNamespace(wait=lambda: None))
        self.bar_requests = []
        self.orders = []
        self.warnings: list[str] = []
        self.infos: list[str] = []

    def get_historical_prices(self, symbol, length, timestep):
        self.bar_requests.append((symbol, length, timestep))
        bars = self._bars.get(symbol)
        if isinstance(bars, Exception):
            raise bars
        return bars

    def _market_date(self):
        return TODAY

    _rebalance_book = CrossMomentumStrategy._rebalance_book
    _send = CrossMomentumStrategy._send
    _sell_phase = CrossMomentumStrategy._sell_phase
    _park_targets = CrossMomentumStrategy._park_targets
    _buy_phase = CrossMomentumStrategy._buy_phase
    _sleeve_weights = CrossMomentumStrategy._sleeve_weights
    _trend_closes = CrossMomentumStrategy._trend_closes

    def get_positions(self):
        return self._positions

    def spendable_cash(self):
        """`Strategy.spendable_cash()` on this fake: open orders count for their unfilled part at the last price."""
        unfilled = [(o.side.value, float(o.quantity - o.filled_quantity), o.asset.symbol) for o in self._open_orders]
        unfilled += [(o.side, o.quantity - o.filled_quantity, o.symbol) for o in self.orders if o.is_active()]
        sells = sum(quantity * self._last_prices.get(symbol, 0.0) for side, quantity, symbol in unfilled if side == "sell")
        buys = sum(quantity * self._last_prices.get(symbol, 0.0) for side, quantity, symbol in unfilled if side == "buy")
        buys += self._buy_fee * sum(1 for o in self.orders if o.side == "buy" and o.is_active())
        buying_power = self._cash - buys if self._cash_account else float("inf")
        return Decimal(str(round(min(buying_power, self._cash + sells - buys) - 0.02 * self.portfolio_value, 2)))  # cents, as an account reports

    def wait_for_orders_execution(self, orders, timeout=None):
        self.waited.append(len(orders))
        for order in orders:
            self._cash += (order.quantity - order.filled_quantity) * self._last_prices[order.symbol]
            order.filled_quantity, order.active = order.quantity, False
        return True

    def get_last_price(self, symbol):
        if symbol in self._price_errors:
            raise BrokerError(f"no quote for {symbol}")
        return self._last_prices.get(symbol)

    def create_order(self, symbol, quantity, side, **kwargs):
        return FakeOrder(symbol, float(quantity), side)  # this fake's orders hold floats

    def submit_order(self, order):
        self.attempts[order.symbol] = self.attempts.get(order.symbol, 0) + 1
        if order.symbol in self._uncertain:
            raise BrokerUncertainError(f"timeout {order.symbol}")
        if order.symbol in self._reject:
            raise RuntimeError(f"rejected {order.symbol}")
        if order.symbol in self._errors:
            raise self._errors[order.symbol]
        if order.side == "buy" and order.symbol in self._ticks:
            price, spendable = Decimal(str(self._ticks[order.symbol])), self.spendable_cash()
            if Decimal(str(order.quantity)) * price > spendable:
                raise InsufficientFundsError(f"{order.symbol} ticked up", spendable=spendable, max_quantity=(spendable / price).quantize(Decimal("0.000001"), rounding=ROUND_DOWN))
        self.orders.append(order)
        if order.side == "sell" and self._sell_fill > 0:
            filled = order.quantity * self._sell_fill
            order.filled_quantity = filled
            order.active = self._sell_fill < 1.0
            self._cash += filled * self._last_prices[order.symbol]
        return order

    _price_or_zero = CrossMomentumStrategy._price_or_zero

    def log_info(self, message, *args, **kwargs):
        self.infos.append(message)

    def log_warning(self, message, *args, **kwargs):
        self.warnings.append(message)

    def log_error(self, message, *args, **kwargs):
        self.warnings.append(message)


def _target(symbol, weight, price, rank):
    return {"symbol": symbol, "target_weight": weight, "price": price, "rank": rank}


def _planned_buy_cost(fake, prices):
    return sum(o.quantity * prices[o.symbol] for o in fake.orders if o.side == "buy")


def test_the_strategy_has_no_cash_buffer_of_its_own():
    assert "cash_buffer_pct" not in CONFIG  # the framework keeps 2% of the book back (`Strategy.spendable_cash`)


def test_buys_spend_spendable_cash_and_no_more():
    prices = {"AAA": 100.0, "BBB": 50.0}
    fake = FakeStrategy(cash=1000.0, last_prices=prices)
    target = [_target("AAA", 0.5, 100.0, 1), _target("BBB", 0.5, 50.0, 2)]

    CrossMomentumStrategy.rebalance(fake, target, {"AAA": 1, "BBB": 2})

    assert _planned_buy_cost(fake, prices) == pytest.approx(1000.0 - 20.0)  # spendable: 1000 less 2% of the 1000 book


def test_the_buys_are_bounded_by_the_buying_power_in_spendable_cash():
    # A cash account with an open buy from an earlier run: buying power 1000 - 400 = 600, spendable 600 - 20 = 580
    prices = {"AAA": 10.0, "OPEN": 100.0}
    fake = FakeStrategy(cash=1000.0, last_prices=prices, cash_account=True, open_orders=[_open("OPEN", 4, "buy")])

    CrossMomentumStrategy.rebalance(fake, [_target("AAA", 0.9, 10.0, 1)], {"AAA": 1})

    assert _orders(fake, "AAA", "buy") == [58.0]


def test_this_runs_sell_proceeds_fund_the_buys_and_a_backtest_does_not_wait():
    prices = {"OLD": 10.0, "AAA": 100.0, "BBB": 50.0}
    held = _held("OLD", 100.0)  # worth 1000
    fake = FakeStrategy(cash=0.0, positions=[held], last_prices=prices)

    target = [_target("AAA", 0.5, 100.0, 1), _target("BBB", 0.5, 50.0, 2)]

    CrossMomentumStrategy.rebalance(fake, target, {"AAA": 1, "BBB": 2})  # OLD is unranked -> sold

    assert _planned_buy_cost(fake, prices) == pytest.approx(1000.0 - 20.0)
    assert fake.waited == []


def test_a_sell_filled_before_the_buys_are_sized_is_not_counted_twice():
    # Live: OLD's market sell fills at once, so its 1000 is already in the cash when the buys are sized
    prices = {"OLD": 10.0, "AAA": 100.0, "BBB": 50.0}
    fake = FakeStrategy(cash=0.0, positions=[_held("OLD", 100.0)], last_prices=prices, sell_fill=1.0)
    target = [_target("AAA", 0.5, 100.0, 1), _target("BBB", 0.5, 50.0, 2)]

    CrossMomentumStrategy.rebalance(fake, target, {"AAA": 1, "BBB": 2})

    assert _planned_buy_cost(fake, prices) <= 1000.0 - 20.0 + 1e-6


def test_only_the_unfilled_part_of_a_partly_filled_sell_is_added_to_the_cash():
    # Half of OLD fills at once (500 in the cash); the other 500 is still to come. Spendable: 1000 less 2% of the book.
    prices = {"OLD": 10.0, "AAA": 100.0, "BBB": 50.0}
    fake = FakeStrategy(cash=0.0, positions=[_held("OLD", 100.0)], last_prices=prices, sell_fill=0.5)
    target = [_target("AAA", 0.5, 100.0, 1), _target("BBB", 0.5, 50.0, 2)]

    CrossMomentumStrategy.rebalance(fake, target, {"AAA": 1, "BBB": 2})

    assert _planned_buy_cost(fake, prices) == pytest.approx(1000.0 - 20.0)


def test_live_buys_wait_for_this_runs_sells_to_fill():
    # A cash account credits a sell only once it fills: sized at once, the buys would get nothing from OLD's 1000
    prices = {"OLD": 10.0, "AAA": 100.0}
    fake = FakeStrategy(cash=0.0, positions=[_held("OLD", 100.0)], last_prices=prices, live=True, cash_account=True)

    CrossMomentumStrategy.rebalance(fake, [_target("AAA", 0.5, 100.0, 1)], {"AAA": 1})

    assert fake.waited == [1]
    assert _orders(fake, "AAA", "buy") == [5.0]


def test_live_buys_go_out_on_the_account_as_it_stands_when_the_sells_do_not_fill_in_time():
    prices = {"OLD": 10.0, "AAA": 100.0}
    fake = FakeStrategy(cash=0.0, positions=[_held("OLD", 100.0)], last_prices=prices, live=True)
    fake.wait_for_orders_execution = lambda orders, timeout=None: False  # the sell is still working after 30 s

    CrossMomentumStrategy.rebalance(fake, [_target("AAA", 0.5, 100.0, 1)], {"AAA": 1})

    assert "1 sell(s) did not fill within 30s: sizing the buys on the account as it stands" in fake.warnings
    assert _orders(fake, "AAA", "buy") == [5.0]  # a margin account: the open sell's 1000 still counts in spendable


def test_the_buy_budget_logs_how_many_sells_had_already_filled():
    prices = {"OLD": 10.0, "AAA": 100.0}
    fake = FakeStrategy(cash=0.0, positions=[_held("OLD", 100.0)], last_prices=prices, sell_fill=1.0)

    CrossMomentumStrategy.rebalance(fake, [_target("AAA", 0.5, 100.0, 1)], {"AAA": 1})

    assert any("1 of 1 sells already filled" in line for line in fake.infos)


def test_each_buy_is_capped_by_a_fresh_spendable_cash_that_nets_the_earlier_buys_fees():
    # A backtest's buying power nets each pending buy's fee: after AAA (300 + 1 fee) spendable is 679, not the 680 the
    # running figure says, and SHV's 680 target sized on that figure would be refused by `Strategy.submit_order`.
    fake = FakeStrategy(cash=1000.0, last_prices={"AAA": 100.0, "SHV": 50.0}, buy_fee=1.0)

    CrossMomentumStrategy.rebalance(fake, [_target("AAA", 0.3, 100.0, 1)], {"AAA": 1})

    assert _orders(fake, "AAA", "buy") == [3.0]
    assert _orders(fake, "SHV", "buy") == [13.58]


def test_the_last_buy_is_retried_at_the_most_that_fits_when_its_price_ticks_up():
    # BBB is sized at 100 to the 490 left; the check sees 100.01, so 4.9 shares are refused and 4.899510 fit
    fake = FakeStrategy(cash=1000.0, last_prices={"AAA": 100.0, "BBB": 100.0}, ticks={"BBB": 100.01})

    CrossMomentumStrategy.rebalance(fake, [_target("AAA", 0.49, 100.0, 1), _target("BBB", 0.49, 100.0, 2)], {"AAA": 1, "BBB": 2})

    assert _orders(fake, "AAA", "buy") == [4.9]
    assert _orders(fake, "BBB", "buy") == [4.89951]
    assert fake.attempts["BBB"] == 2


def test_a_retry_with_an_unknown_outcome_logs_the_retried_quantity():
    fake = FakeStrategy(cash=1000.0, last_prices={"AAA": 100.0, "BBB": 100.0}, ticks={"BBB": 100.01})
    submit = fake.submit_order

    def retry_times_out(order):  # BBB's first buy is refused for money; its retry at 4.89951 times out
        if order.symbol == "BBB" and fake.attempts.get("BBB"):
            raise BrokerUncertainError("timeout")
        return submit(order)

    fake.submit_order = retry_times_out

    CrossMomentumStrategy.rebalance(fake, [_target("AAA", 0.49, 100.0, 1), _target("BBB", 0.49, 100.0, 2)], {"AAA": 1, "BBB": 2})

    assert any(message.startswith("buy 4.89951 BBB (toward target): outcome unknown at the broker") for message in fake.warnings)


def test_a_parking_buy_is_retried_at_the_most_that_fits_when_its_price_ticks_up():
    fake = FakeStrategy(cash=1000.0, last_prices={"AAA": 100.0, "SHV": 50.0}, ticks={"SHV": 50.5})

    CrossMomentumStrategy.rebalance(fake, [_target("AAA", 0.3, 100.0, 1)], {"AAA": 1})

    assert _orders(fake, "SHV", "buy") == [13.465346]  # the 680 left, at 50.50 instead of 50.00 (13.6 shares)


def test_an_alpaca_buying_power_refusal_sizes_the_next_buy_on_the_brokers_figure():
    alpaca = BrokerError(json.dumps({"buying_power": "300", "code": 40310000, "message": "insufficient buying power"}))
    fake = FakeStrategy(cash=1000.0, last_prices={"AAA": 100.0, "BBB": 50.0}, errors={"AAA": alpaca})

    CrossMomentumStrategy.rebalance(fake, [_target("AAA", 0.4, 100.0, 1), _target("BBB", 0.4, 50.0, 2)], {"AAA": 1, "BBB": 2})

    assert _orders(fake, "BBB", "buy") == [5.6]  # the broker's 300 less 2% of the 1,000 book = 280, not the 580 we estimated
    assert "Resyncing available cash to broker-reported buying power: $300.00" in fake.warnings


def _overweight_book(**kwargs):
    """HELD (1,000) is kept, so AAA and BBB (980 each) compete for the 960 spendable: what AAA costs, BBB cannot have."""
    return FakeStrategy(cash=1000.0, positions=[_held("HELD", 100.0)], last_prices={"HELD": 10.0, "AAA": 100.0, "BBB": 50.0}, **kwargs)


_OVERWEIGHT_TARGET = [_target("HELD", 0.49, 10.0, 1), _target("AAA", 0.49, 100.0, 2), _target("BBB", 0.49, 50.0, 3)]


def test_a_buy_refused_by_validation_gives_its_cost_back_to_the_next_buy():
    fake = _overweight_book(errors={"AAA": OrderValidationError("quantity must be positive")})

    CrossMomentumStrategy.rebalance(fake, _OVERWEIGHT_TARGET, {"HELD": 1, "AAA": 2, "BBB": 3})

    assert _orders(fake, "BBB", "buy") == [19.2]  # refused before any request: BBB gets the 960


def test_a_buy_failing_with_any_other_broker_error_keeps_its_cost_spent():
    """Alpaca wraps a read timeout after the POST as a plain BrokerError and stops tracking the order: it may have gone through."""
    fake = _overweight_book(errors={"AAA": BrokerError("read timed out")})

    CrossMomentumStrategy.rebalance(fake, _OVERWEIGHT_TARGET, {"HELD": 1, "AAA": 2, "BBB": 3})

    assert _orders(fake, "BBB", "buy") == []  # AAA's 960 stays spent


def test_a_buy_refused_again_after_its_retry_gives_its_cost_back():
    refusal = InsufficientFundsError("AAA ticked up", spendable=Decimal(960), max_quantity=Decimal(9))
    fake = _overweight_book(errors={"AAA": refusal})

    CrossMomentumStrategy.rebalance(fake, _OVERWEIGHT_TARGET, {"HELD": 1, "AAA": 2, "BBB": 3})

    assert fake.attempts["AAA"] == 2  # the buy and its retry at 9, both refused
    assert _orders(fake, "BBB", "buy") == [19.2]


def test_an_unknown_buy_keeps_its_cost_from_the_next_buy():
    fake = _overweight_book(uncertain={"AAA"})

    CrossMomentumStrategy.rebalance(fake, _OVERWEIGHT_TARGET, {"HELD": 1, "AAA": 2, "BBB": 3})

    assert _orders(fake, "BBB", "buy") == []  # AAA may have taken the whole 960


def _held(symbol, quantity, side=PositionSide.LONG):
    return SimpleNamespace(asset=SimpleNamespace(symbol=symbol), quantity=quantity, side=side)


def _open(symbol, quantity, side):
    """An order an earlier rebalance sent that has not filled yet."""
    return Order(
        strategy_name="cross_momentum",
        asset=Asset(symbol=symbol),
        side=OrderSide(side),
        order_type=OrderType.MARKET,
        quantity=Decimal(str(quantity)),
        time_in_force=TimeInForce.DAY,
    )


def test_a_rerun_does_not_buy_again_what_an_open_buy_already_brings():
    # The first run's AAA buy (3 x 100 = the 0.3 target) is still open when the strategy restarts and rebalances again
    fake = FakeStrategy(cash=1000.0, last_prices={"AAA": 100.0, "SHV": 50.0}, open_orders=[_open("AAA", 3, "buy")])

    CrossMomentumStrategy.rebalance(fake, [_target("AAA", 0.3, 100.0, 1)], {"AAA": 1})

    assert _orders(fake, "AAA", "buy") == []


def test_cash_committed_to_an_open_buy_is_not_spent_again():
    # BBB's open buy (5 x 100) has not debited the cash yet: 1000 - 500 = 500, less 2% of the 1000 book = 480 for AAA
    fake = FakeStrategy(cash=1000.0, last_prices={"AAA": 50.0, "BBB": 100.0}, open_orders=[_open("BBB", 5, "buy")])

    CrossMomentumStrategy.rebalance(fake, [_target("AAA", 0.9, 50.0, 1)], {"AAA": 1})

    assert _orders(fake, "AAA", "buy") == [9.6]


def test_a_position_already_being_exited_is_not_sold_again_and_its_proceeds_fund_the_buys():
    # OLD's exit (10 x 100) is still open: no second sell, and its 1000 is counted, less 2% of the book
    fake = FakeStrategy(cash=0.0, positions=[_held("OLD", 10.0)], last_prices={"OLD": 100.0, "AAA": 50.0}, open_orders=[_open("OLD", 10, "sell")])

    CrossMomentumStrategy.rebalance(fake, [_target("AAA", 0.5, 50.0, 1)], {"AAA": 1})  # OLD is unranked

    assert _orders(fake, "OLD", "sell") == []
    assert _orders(fake, "AAA", "buy") == [10.0]


def test_a_trim_already_in_flight_is_not_sent_again():
    # 10 AAA held, 6 already being sold: 4 x 100 is the 0.4 target, nothing left to trim
    fake = FakeStrategy(cash=0.0, positions=[_held("AAA", 10.0)], last_prices={"AAA": 100.0}, open_orders=[_open("AAA", 6, "sell")])

    CrossMomentumStrategy.rebalance(fake, [_target("AAA", 0.4, 100.0, 1)], {"AAA": 1})

    assert _orders(fake, "AAA", "sell") == []


def test_a_short_position_is_not_sold_as_unranked():
    """IBKR and Tastytrade report a short as a positive quantity with side=SHORT: a sell would open more short."""
    fake = FakeStrategy(cash=1000.0, positions=[_held("OLD", 10.0, PositionSide.SHORT)], last_prices={"OLD": 100.0, "AAA": 50.0})

    CrossMomentumStrategy.rebalance(fake, [_target("AAA", 0.5, 50.0, 1)], {"AAA": 1})  # OLD is unranked

    assert _orders(fake, "OLD", "sell") == []


def _orders(fake, symbol, side):
    return [o.quantity for o in fake.orders if o.symbol == symbol and o.side == side]


def _bars(closes, *, today_close=None):
    """Daily bars stamped at the close on the sessions before TODAY, plus a partial bar for TODAY if given."""
    days = [TODAY - timedelta(days=len(closes) - i) for i in range(len(closes))]
    if today_close is not None:
        days.append(TODAY)
        closes = [*closes, today_close]
    index = pd.DatetimeIndex([datetime.combine(day, time(16), tzinfo=MARKET_TZ) for day in days])
    frame = pd.DataFrame({"close": closes}, index=index)
    return SimpleNamespace(empty=frame.empty, pandas_df=frame)


SLEEVE_PRICES = {"AAA": 100.0, "GLD": 10.0, "IEF": 10.0, "SHV": 50.0}


def _sleeve_fake(*, gld=RISING, ief=RISING, **kwargs):
    bars = {"GLD": gld if not isinstance(gld, list) else _bars(gld), "IEF": ief if not isinstance(ief, list) else _bars(ief)}
    kwargs.setdefault("cash", 1000.0)
    kwargs.setdefault("last_prices", dict(SLEEVE_PRICES))
    return FakeStrategy(trend_assets=("GLD", "IEF"), bars=bars, **kwargs)


def _sequence(fake):
    return [(o.symbol, o.side, o.quantity) for o in fake.orders]


def test_idle_cash_is_swept_into_shv():
    fake = FakeStrategy(cash=1000.0, last_prices={"AAA": 100.0, "SHV": 50.0})

    CrossMomentumStrategy.rebalance(fake, [_target("AAA", 0.3, 100.0, 1)], {"AAA": 1})

    assert _orders(fake, "AAA", "buy") == [3.0]
    assert _orders(fake, "SHV", "buy") == [13.6]  # 980 - 300 = 680 parked, the framework's 2% stays cash


def test_an_exposure_drop_trims_the_position_and_parks_the_proceeds():
    fake = FakeStrategy(cash=0.0, positions=[_held("AAA", 10.0)], last_prices={"AAA": 100.0, "SHV": 50.0})

    CrossMomentumStrategy.rebalance(fake, [_target("AAA", 0.4, 100.0, 1)], {"AAA": 1})

    assert _orders(fake, "AAA", "sell") == [6.0]
    assert _orders(fake, "SHV", "buy") == [11.6]  # target 980 - 400 = 580


def test_an_exposure_rise_sells_shv_before_funding_the_stock_buys():
    fake = FakeStrategy(cash=0.0, positions=[_held("SHV", 20.0)], last_prices={"AAA": 100.0, "SHV": 50.0})

    CrossMomentumStrategy.rebalance(fake, [_target("AAA", 0.9, 100.0, 1)], {"AAA": 1})

    assert [(o.symbol, o.side, o.quantity) for o in fake.orders] == [("SHV", "sell", 18.4), ("AAA", "buy", 9.0)]


def test_shv_within_its_band_is_left_alone_and_never_exited_as_unranked():
    fake = FakeStrategy(cash=500.0, positions=[_held("SHV", 10.0)], last_prices={"AAA": 100.0, "SHV": 50.0})

    CrossMomentumStrategy.rebalance(fake, [_target("AAA", 0.45, 100.0, 1)], {"AAA": 1})  # SHV target 500 = held

    assert _orders(fake, "SHV", "sell") == []
    assert _orders(fake, "SHV", "buy") == []


def test_zero_parking_target_sells_the_whole_shv_holding():
    fake = FakeStrategy(cash=0.0, positions=[_held("SHV", 3.333333)], last_prices={"AAA": 100.0, "SHV": 30.0})

    CrossMomentumStrategy.rebalance(fake, [_target("AAA", 1.0, 100.0, 1)], {"AAA": 1})

    assert _orders(fake, "SHV", "sell") == [3.333333]


def test_a_trim_below_the_minimum_trade_is_skipped():
    fake = FakeStrategy(cash=9950.0, positions=[_held("AAA", 0.5)], last_prices={"AAA": 100.0, "SHV": 50.0})

    # 50 held vs target 20: above the band, but the 30 trim is under 1% of 10 000
    CrossMomentumStrategy.rebalance(fake, [_target("AAA", 0.002, 100.0, 1)], {"AAA": 1})

    assert _orders(fake, "AAA", "sell") == []


def test_an_shv_buy_below_the_minimum_trade_is_skipped():
    fake = FakeStrategy(cash=1000.0, last_prices={"AAA": 100.0, "SHV": 50.0})

    CrossMomentumStrategy.rebalance(fake, [_target("AAA", 0.975, 100.0, 1)], {"AAA": 1})  # SHV target 5 < 10

    assert _orders(fake, "SHV", "buy") == []


def test_a_missing_shv_price_skips_parking_but_not_the_stock_orders():
    fake = FakeStrategy(cash=1000.0, last_prices={"AAA": 100.0})

    CrossMomentumStrategy.rebalance(fake, [_target("AAA", 0.3, 100.0, 1)], {"AAA": 1})

    assert _orders(fake, "AAA", "buy") == [3.0]
    assert [o for o in fake.orders if o.symbol == "SHV"] == []
    assert any("SHV" in message for message in fake.warnings)


def test_hysteresis_holdings_reduce_the_parking_target():
    prices = {"AAA": 100.0, "HYS": 50.0, "SHV": 50.0}
    fake = FakeStrategy(cash=800.0, positions=[_held("HYS", 4.0)], last_prices=prices)  # HYS worth 200

    CrossMomentumStrategy.rebalance(fake, [_target("AAA", 0.3, 100.0, 1)], {"AAA": 1, "HYS": 30})

    assert _orders(fake, "HYS", "sell") == []
    assert _orders(fake, "SHV", "buy") == [9.6]  # 980 - 300 - 200 = 480


def test_a_rejected_shv_buy_is_logged_and_does_not_raise():
    fake = FakeStrategy(cash=1000.0, last_prices={"AAA": 100.0, "SHV": 50.0}, reject={"SHV"})

    CrossMomentumStrategy.rebalance(fake, [_target("AAA", 0.3, 100.0, 1)], {"AAA": 1})

    assert _orders(fake, "AAA", "buy") == [3.0]
    assert any("SHV" in message for message in fake.warnings)


def test_an_unknown_buy_keeps_its_cost_and_is_logged_as_unknown():
    fake = FakeStrategy(cash=1000.0, last_prices={"AAA": 100.0, "BBB": 50.0}, uncertain={"AAA"})

    CrossMomentumStrategy.rebalance(fake, [_target("AAA", 0.5, 100.0, 1), _target("BBB", 0.5, 50.0, 2)], {"AAA": 1, "BBB": 2})

    assert _orders(fake, "BBB", "buy") == [9.6]  # 980 less AAA's 500 leaves 480
    assert fake.attempts["AAA"] == 1
    assert any("outcome unknown at the broker, not resent" in message for message in fake.warnings)
    assert not any("Failed to submit buy order for AAA" in message for message in fake.warnings)


def test_an_unknown_exit_brings_no_proceeds_and_is_counted_unconfirmed():
    fake = FakeStrategy(cash=0.0, positions=[_held("OLD", 10.0)], last_prices={"OLD": 100.0, "AAA": 50.0}, uncertain={"OLD"})

    CrossMomentumStrategy.rebalance(fake, [_target("AAA", 0.5, 50.0, 1)], {"AAA": 1})

    assert _orders(fake, "AAA", "buy") == []
    assert fake.attempts["OLD"] == 1
    assert any("1 sold (1 unconfirmed)" in message for message in fake.infos)
    assert any("outcome unknown at the broker, not resent" in message for message in fake.warnings)


def test_an_unknown_trim_is_not_resent():
    fake = FakeStrategy(cash=0.0, positions=[_held("AAA", 10.0)], last_prices={"AAA": 100.0}, uncertain={"AAA"})

    CrossMomentumStrategy.rebalance(fake, [_target("AAA", 0.4, 100.0, 1)], {"AAA": 1})

    assert fake.attempts["AAA"] == 1
    assert any("outcome unknown at the broker, not resent" in message for message in fake.warnings)


def test_an_unknown_parking_sell_brings_no_proceeds_to_the_stock_buy():
    fake = FakeStrategy(cash=0.0, positions=[_held("SHV", 20.0)], last_prices={"AAA": 100.0, "SHV": 50.0}, uncertain={"SHV"})

    CrossMomentumStrategy.rebalance(fake, [_target("AAA", 0.9, 100.0, 1)], {"AAA": 1})

    # Portfolio 20 x 50 = 1000; AAA target 0.9 -> 900, SHV target 980 - 900 = 80 (1.6 shares), so 18.4 SHV are sold.
    # Known outcome (test_an_exposure_rise_sells_shv_...): the 18.4 x 50 = 920 proceeds, less 20, fund a 9-share AAA buy.
    # Unknown outcome: the sell brings nothing, the budget stays at the cash of 0, so no AAA share is bought.
    assert fake.attempts["SHV"] == 1
    assert _orders(fake, "AAA", "buy") == []
    assert any("sell 18.4 SHV" in message and "outcome unknown at the broker, not resent" in message for message in fake.warnings)
    assert not any("Failed to submit parking sell order" in message for message in fake.warnings)


def test_an_unknown_parking_buy_is_not_resent_nor_logged_as_failed():
    fake = FakeStrategy(cash=1000.0, last_prices={"AAA": 100.0, "SHV": 50.0}, uncertain={"SHV"})

    CrossMomentumStrategy.rebalance(fake, [_target("AAA", 0.3, 100.0, 1)], {"AAA": 1})

    # Same setup as test_idle_cash_is_swept_into_shv: AAA 3 shares, then 13.6 SHV; here the SHV buy is unknown
    assert _orders(fake, "AAA", "buy") == [3.0]
    assert fake.attempts["SHV"] == 1
    assert any("buy 13.6 SHV" in message and "outcome unknown at the broker, not resent" in message for message in fake.warnings)
    assert not any("Failed to submit parking buy order" in message for message in fake.warnings)


def test_backtests_preload_the_sleeve_symbols_once():
    fake = SimpleNamespace(parameters={"parking": {"symbol": "SHV", "trend_assets": ("GLD", "IEF")}}, vars=SimpleNamespace(universe=["AAA", "SHV", "BBB"]))

    assets = CrossMomentumStrategy._backtest_preload_assets(fake)

    assert [a.symbol for a in assets] == ["AAA", "SHV", "BBB", "GLD", "IEF"]
    fake.vars.universe = ["AAA"]
    assert CrossMomentumStrategy._backtest_preload_assets(fake) == [Asset(symbol=s) for s in ("AAA", "SHV", "GLD", "IEF")]


def test_a_failing_shv_quote_skips_parking_but_not_the_stock_orders():
    fake = FakeStrategy(cash=1000.0, last_prices={"AAA": 100.0, "SHV": 50.0}, price_errors={"SHV"})

    CrossMomentumStrategy.rebalance(fake, [_target("AAA", 0.3, 100.0, 1)], {"AAA": 1})

    assert _orders(fake, "AAA", "buy") == [3.0]
    assert [o for o in fake.orders if o.symbol == "SHV"] == []
    assert any("SHV" in message for message in fake.warnings)


def test_a_failing_quote_for_a_hysteresis_holding_does_not_abort_the_rebalance():
    prices = {"AAA": 100.0, "HYS": 50.0, "SHV": 50.0}
    fake = FakeStrategy(cash=800.0, positions=[_held("HYS", 4.0)], last_prices=prices, price_errors={"HYS"})

    CrossMomentumStrategy.rebalance(fake, [_target("AAA", 0.3, 100.0, 1)], {"AAA": 1, "HYS": 30})

    assert _orders(fake, "AAA", "buy") == [3.0]
    assert any("HYS" in message for message in fake.warnings)


def test_a_target_already_held_at_its_target_value_logs_a_holding_line():
    fake = FakeStrategy(cash=700.0, positions=[_held("AAA", 3.0)], last_prices={"AAA": 100.0, "SHV": 50.0})

    CrossMomentumStrategy.rebalance(fake, [_target("AAA", 0.3, 100.0, 4)], {"AAA": 4})

    assert _orders(fake, "AAA", "buy") == []
    assert "Holding AAA (rank 4, $300 vs target $300): no buy needed" in fake.infos


def test_a_target_above_its_target_but_inside_the_trim_band_logs_a_holding_line():
    fake = FakeStrategy(cash=690.0, positions=[_held("AAA", 3.1)], last_prices={"AAA": 100.0, "SHV": 50.0})

    CrossMomentumStrategy.rebalance(fake, [_target("AAA", 0.3, 100.0, 2)], {"AAA": 2})

    assert "Holding AAA (rank 2, $310 vs target $300): no buy needed" in fake.infos


def test_a_target_that_gets_a_buy_has_no_holding_line():
    fake = FakeStrategy(cash=1000.0, last_prices={"AAA": 100.0, "SHV": 50.0})

    CrossMomentumStrategy.rebalance(fake, [_target("AAA", 0.3, 100.0, 1)], {"AAA": 1})

    assert not any(line.startswith("Holding") for line in fake.infos)


def test_the_summary_counts_targets_held_kept_and_sold():
    fake = FakeStrategy(
        cash=500.0,
        positions=[_held("AAA", 3.0), _held("KEEP", 10.0), _held("OLD", 10.0)],
        last_prices={"AAA": 100.0, "BBB": 50.0, "KEEP": 10.0, "OLD": 10.0, "SHV": 50.0},
    )
    target = [_target("AAA", 0.3, 100.0, 1), _target("BBB", 0.2, 50.0, 2)]

    CrossMomentumStrategy.rebalance(fake, target, {"AAA": 1, "BBB": 2, "KEEP": 30})  # OLD is unranked -> sold

    assert "Rebalance summary: 2 targets (1 already held, 1 not held), 1 kept under hysteresis, 1 sold" in fake.infos


def test_no_summary_when_there_is_no_target():
    fake = FakeStrategy(cash=1000.0, last_prices={"SHV": 50.0})

    CrossMomentumStrategy.rebalance(fake, [], {})

    assert fake.infos == []


def test_buys_are_sized_at_the_last_trade_not_the_completed_close():
    fake = FakeStrategy(cash=1000.0, last_prices={"AAA": 50.0, "SHV": 50.0})

    CrossMomentumStrategy.rebalance(fake, [_target("AAA", 0.3, 100.0, 1)], {"AAA": 1})  # closed at 100, trades at 50

    assert _orders(fake, "AAA", "buy") == [6.0]


def test_trims_are_sized_at_the_last_trade():
    fake = FakeStrategy(cash=0.0, positions=[_held("AAA", 10.0)], last_prices={"AAA": 100.0, "SHV": 50.0})

    CrossMomentumStrategy.rebalance(fake, [_target("AAA", 0.4, 80.0, 1)], {"AAA": 1})  # closed at 80, trades at 100

    assert _orders(fake, "AAA", "sell") == [6.0]  # worth 1000 against a 400 target


def test_a_target_without_a_price_is_neither_bought_nor_trimmed():
    fake = FakeStrategy(cash=1000.0, last_prices={"BBB": 50.0, "SHV": 50.0}, price_errors={"AAA"})

    CrossMomentumStrategy.rebalance(fake, [_target("AAA", 0.3, 100.0, 1), _target("BBB", 0.3, 50.0, 2)], {"AAA": 1, "BBB": 2})

    assert _orders(fake, "AAA", "buy") == []
    assert _orders(fake, "BBB", "buy") == [6.0]
    assert any("AAA" in message and "no buy or trim" in message for message in fake.warnings)


# ── Trend sleeve ───────────────────────────────────────────────────────────────
# With cash 1000 and AAA at 30%, the parking target is 980 - 300 = 680: 340 per trend asset that trends.


def test_idle_cash_with_both_trends_on_is_split_between_gld_and_ief():
    fake = _sleeve_fake()

    CrossMomentumStrategy.rebalance(fake, [_target("AAA", 0.3, 100.0, 1)], {"AAA": 1})

    assert _sequence(fake) == [("AAA", "buy", 3.0), ("GLD", "buy", 34.0), ("IEF", "buy", 34.0)]


def test_sleeve_symbols_are_never_sold_as_unranked():
    held = [_held("GLD", 32.5), _held("IEF", 32.5), _held("SHV", 0.5)]
    fake = _sleeve_fake(cash=325.0, positions=held)  # pv 325 + 325 + 325 + 25 = 1000

    CrossMomentumStrategy.rebalance(fake, [_target("AAA", 0.3, 100.0, 1)], {"AAA": 1})

    assert [o for o in fake.orders if o.side == "sell" and o.symbol != "SHV"] == []
    assert not any("not ranked" in message for message in fake.warnings)


def test_a_trend_turning_off_sells_the_whole_holding_and_parks_it_in_shv():
    fake = _sleeve_fake(ief=FALLING, cash=350.0, positions=[_held("GLD", 32.5), _held("IEF", 32.5)])

    CrossMomentumStrategy.rebalance(fake, [_target("AAA", 0.3, 100.0, 1)], {"AAA": 1})

    assert _orders(fake, "IEF", "sell") == [32.5]
    assert _orders(fake, "GLD", "sell") == [] and _orders(fake, "GLD", "buy") == []
    assert _orders(fake, "SHV", "buy") == [6.8]  # SHV target 340


def test_trend_assets_are_bought_before_shv_and_within_the_cash_left():
    fake = _sleeve_fake(ief=FALLING)

    CrossMomentumStrategy.rebalance(fake, [_target("AAA", 0.3, 100.0, 1)], {"AAA": 1})

    assert _sequence(fake) == [("AAA", "buy", 3.0), ("GLD", "buy", 34.0), ("SHV", "buy", 6.8)]
    assert _planned_buy_cost(fake, SLEEVE_PRICES) <= 1000.0 - 20.0 + 1e-6


def test_a_refused_sleeve_buy_gives_its_cost_back_to_the_next_sleeve_asset():
    # An earlier open buy (ZZZ, 300) leaves 680 - AAA's 300 = 380 for the sleeve: GLD's 340 is refused, so IEF gets its 340
    fake = _sleeve_fake(errors={"GLD": OrderValidationError("not tradable")}, last_prices={**SLEEVE_PRICES, "ZZZ": 100.0}, open_orders=[_open("ZZZ", 3, "buy")])

    CrossMomentumStrategy.rebalance(fake, [_target("AAA", 0.3, 100.0, 1)], {"AAA": 1})

    assert _sequence(fake) == [("AAA", "buy", 3.0), ("IEF", "buy", 34.0)]


def test_a_sleeve_buy_failing_with_any_other_broker_error_keeps_its_cost_spent():
    fake = _sleeve_fake(errors={"GLD": BrokerError("read timed out")}, last_prices={**SLEEVE_PRICES, "ZZZ": 100.0}, open_orders=[_open("ZZZ", 3, "buy")])

    CrossMomentumStrategy.rebalance(fake, [_target("AAA", 0.3, 100.0, 1)], {"AAA": 1})

    assert _sequence(fake) == [("AAA", "buy", 3.0), ("IEF", "buy", 4.0)]  # GLD's 340 stays spent: 40 is left for IEF


def test_a_missing_price_for_one_sleeve_asset_skips_only_that_asset():
    fake = _sleeve_fake(price_errors={"GLD"})

    CrossMomentumStrategy.rebalance(fake, [_target("AAA", 0.3, 100.0, 1)], {"AAA": 1})

    assert _sequence(fake) == [("AAA", "buy", 3.0), ("IEF", "buy", 34.0)]
    assert any("GLD" in message for message in fake.warnings)


def test_a_failed_bars_fetch_for_a_trend_asset_sends_its_half_to_shv():
    fake = _sleeve_fake(gld=BrokerError("no bars"))

    CrossMomentumStrategy.rebalance(fake, [_target("AAA", 0.3, 100.0, 1)], {"AAA": 1})

    assert _sequence(fake) == [("AAA", "buy", 3.0), ("IEF", "buy", 34.0), ("SHV", "buy", 6.8)]
    assert any("GLD" in message for message in fake.warnings)


def test_a_backtest_data_error_for_a_trend_asset_sends_its_half_to_shv():
    fake = _sleeve_fake(gld=BacktestDataError("bars cannot be compared against the cutoff"))

    CrossMomentumStrategy.rebalance(fake, [_target("AAA", 0.3, 100.0, 1)], {"AAA": 1})

    assert _sequence(fake) == [("AAA", "buy", 3.0), ("IEF", "buy", 34.0), ("SHV", "buy", 6.8)]
    assert any("GLD" in message for message in fake.warnings)


def test_an_unexpected_trend_fetch_error_aborts_before_any_order_is_sent():
    fake = _sleeve_fake(gld=RuntimeError("boom"), cash=900.0, positions=[_held("OLD", 10.0)], last_prices={**SLEEVE_PRICES, "OLD": 10.0})  # OLD is unranked: it would be sold

    with pytest.raises(RuntimeError, match="boom"):
        CrossMomentumStrategy.rebalance(fake, [_target("AAA", 0.3, 100.0, 1)], {"AAA": 1})

    assert fake.orders == []


def test_the_first_deployment_sells_shv_and_buys_the_trend_assets():
    # pv 1000 (20 SHV x 50), parking target 980 - 300 = 680: GLD 340, IEF 340, SHV 0
    fake = _sleeve_fake(cash=0.0, positions=[_held("SHV", 20.0)])

    CrossMomentumStrategy.rebalance(fake, [_target("AAA", 0.3, 100.0, 1)], {"AAA": 1})

    assert _sequence(fake) == [("SHV", "sell", 20.0), ("AAA", "buy", 3.0), ("GLD", "buy", 34.0), ("IEF", "buy", 34.0)]
    assert _planned_buy_cost(fake, SLEEVE_PRICES) <= 0.0 + 20.0 * 50.0 - 1000.0 * 0.02 + 1e-6


def test_empty_bars_for_a_trend_asset_send_its_half_to_shv():
    fake = _sleeve_fake(gld=_bars([]))

    CrossMomentumStrategy.rebalance(fake, [_target("AAA", 0.3, 100.0, 1)], {"AAA": 1})

    assert _sequence(fake) == [("AAA", "buy", 3.0), ("IEF", "buy", 34.0), ("SHV", "buy", 6.8)]
    assert any("GLD" in message for message in fake.warnings)


def test_a_partial_bar_for_today_is_ignored_by_the_trend_test():
    fake = _sleeve_fake(gld=_bars(FALLING, today_close=100.0))  # with today's bar GLD would read as trending

    CrossMomentumStrategy.rebalance(fake, [_target("AAA", 0.3, 100.0, 1)], {"AAA": 1})

    assert _orders(fake, "GLD", "buy") == []
    assert _orders(fake, "SHV", "buy") == [6.8]


def test_the_trend_assets_are_read_over_the_strategy_history_window():
    fake = _sleeve_fake()

    CrossMomentumStrategy.rebalance(fake, [_target("AAA", 0.3, 100.0, 1)], {"AAA": 1})

    assert fake.bar_requests == [("GLD", 301, "day"), ("IEF", 301, "day")]


def test_the_sleeve_reading_is_logged():
    fake = _sleeve_fake(ief=FALLING)

    CrossMomentumStrategy.rebalance(fake, [_target("AAA", 0.3, 100.0, 1)], {"AAA": 1})

    assert "Sleeve: GLD on (close 3.00 > SMA3 2.00), IEF off (close 1.00 <= SMA3 2.00) -> SHV 50% / GLD 50% / IEF 0%" in fake.infos


def test_sleeve_symbols_are_removed_from_the_universe():
    broker = FakeBroker(FakeClock(et(2026, 10, 6, 7), []))

    strategy = CrossMomentumStrategy(broker, mode=TradingMode.BACKTESTING, universe=["AAA", "GLD", "SHV", "BBB", "IEF"])

    assert strategy.vars.universe == ["AAA", "BBB"]


# --- the scan's Yahoo bars are released once the rebalance, their last reader, is done -------------------


def test_the_rebalance_releases_the_scans_yahoo_bars():
    prices = {"AAA": 100.0, "BBB": 50.0}
    fake = FakeStrategy(cash=1000.0, last_prices=prices)
    fake.vars.yahoo_bars = {"AAA": object()}  # ~15 MB live; stale until next week if kept

    CrossMomentumStrategy.rebalance(fake, [_target("AAA", 0.5, 100.0, 1), _target("BBB", 0.5, 50.0, 2)], {"AAA": 1, "BBB": 2})

    assert fake.vars.yahoo_bars == {}


def test_a_rebalance_with_no_target_still_releases_them():
    fake = FakeStrategy(cash=1000.0)
    fake.vars.yahoo_bars = {"AAA": object()}

    CrossMomentumStrategy.rebalance(fake, [], {})

    assert fake.vars.yahoo_bars == {}


def test_a_rebalance_that_raises_still_releases_them():
    fake = FakeStrategy(cash=1000.0, last_prices={"AAA": 100.0})
    fake.vars.yahoo_bars = {"AAA": object()}
    fake.get_positions = lambda: (_ for _ in ()).throw(RuntimeError("broker down"))

    with pytest.raises(RuntimeError):
        CrossMomentumStrategy.rebalance(fake, [_target("AAA", 1.0, 100.0, 1)], {"AAA": 1})

    assert fake.vars.yahoo_bars == {}


def test_a_stock_buy_cut_to_the_leftover_budget_below_the_minimum_trade_is_skipped():
    # Spendable is $0.06: the buy would shrink to 0.0006 AAA, under the broker's $1 minimum order (Alpaca refuses it)
    prices = {"AAA": 100.0, "BBB": 10.0}
    fake = FakeStrategy(cash=20.06, positions=[_held("BBB", 98.0)], last_prices=prices)

    CrossMomentumStrategy.rebalance(fake, [_target("AAA", 0.5, 100.0, 1)], {"AAA": 1, "BBB": 30})

    assert _orders(fake, "AAA", "buy") == []
