from __future__ import annotations

from collections.abc import Sequence
from dataclasses import replace
from datetime import UTC, date, datetime, timedelta
from decimal import ROUND_DOWN, ROUND_UP
from decimal import Decimal as D
from functools import partial
from pathlib import Path
from typing import Any

import pandas as pd
import pytest
from alpaca.data.timeframe import TimeFrameUnit
from tests.fakes import FakeBroker, FakeClock, FakeRegimeSource, bar_payload, et, make_alpaca_barset, make_alpaca_calendar, make_bars_frame

from trading_agent_framework.backtesting.broker import BacktestBroker
from trading_agent_framework.backtesting.data.alpaca import AlpacaBacktestData
from trading_agent_framework.backtesting.data.chunked import YearChunkedData
from trading_agent_framework.backtesting.data.spliced import SplicedDailyData
from trading_agent_framework.backtesting.data.yahoo import YahooBacktestData
from trading_agent_framework.brokers.fees import TradingFeeFactory
from trading_agent_framework.config.env import BrokerKind, TradingMode
from trading_agent_framework.core.strategy import DAILY_WARMUP_FLOOR
from trading_agent_framework.entities import AccountBalances, Asset, Order, OrderEvent, OrderSide, OrderStatus, OrderType, Position, PositionSide, Quote, TimeInForce
from trading_agent_framework.utils.clock import MARKET_TZ
from trading_agent_framework.utils.errors import BrokerError, ConfigurationError
from trading_agent_framework.utils.strategy_factory import build_strategy
from trading_agent_strategies.fallout_defensive_swing_leveraged.agent_fallout_defensive_swing_leveraged import FalloutDefensiveSwingLeveragedStrategy, _status
from trading_agent_strategies.fallout_defensive_swing_leveraged.rule import Mode, Sleeve, SleeveParams

NAME = "fallout_defensive_swing_leveraged"
TODAY = date(2026, 11, 30)
PRICES = {"SPY": D(700), "SSO": D(80), "UPRO": D(100), "QQQ": D(600), "QLD": D(90), "TQQQ": D(60), "SHV": D(110)}
RISING = [100 + i * 0.5 for i in range(300)]  # tier 3
FALLING = [500 - 0.003 * i * i for i in range(300)]  # accelerating fall: under its EMA, MACD down -> tier 0


def _daily(closes: Sequence[float]) -> pd.DataFrame:
    frame = make_bars_frame(closes)
    frame.index = pd.bdate_range(end=et(2026, 11, 27), periods=len(closes), name="timestamp")
    return frame


class FillingBroker(FakeBroker):
    """Limit orders fill at the quote while the strategy waits; the quote is the last price -/+ 0.01.

    `stuck` symbols never fill (until canceled), `ignores_cancel` never confirms the cancel, and `partial`
    symbols fill that fraction once, then stay open until canceled.
    """

    def __init__(self, clock: FakeClock) -> None:
        super().__init__(clock, strategy_name=NAME)
        self.fake_clock = clock
        self.account = AccountBalances(cash=D(10000), portfolio_value=D(10000), buying_power=D(10000))
        self.bar_frames = {symbol: _daily(RISING) for symbol in PRICES}
        self.bar_frames["QQQ"] = _daily(FALLING)
        for symbol, price in PRICES.items():
            self.price(symbol, price)
        self.stuck: set[str] = set()
        self.partial: dict[str, D] = {}
        self.rejected: set[str] = set()
        self.ignores_cancel = False
        self.refused: list[Order] = []
        self.refusal = "rejected"
        self.unseen: list[Order] = []
        self.positions_error = False
        clock.on_wait = self.process_orders

    def price(self, symbol: str, last: D) -> None:
        self.last_prices[symbol] = last
        self.quotes[symbol] = Quote(Asset(symbol), last - D("0.01"), last + D("0.01"), None, None, self.clock.now())

    def _submit_order(self, order: Order) -> Order:
        symbol = order.asset.symbol
        if symbol in self.rejected or (order.order_type is OrderType.STOP and f"{symbol}-stop" in self.rejected):
            self.refused.append(order)
            raise BrokerError(self.refusal)
        return super()._submit_order(order)

    def sync_open_orders(self) -> list[Order]:
        adopted, self.unseen = self.unseen, []  # open at the broker, unknown to the tracker
        for order in adopted:
            self.tracker.track_unprocessed(order)
        return adopted

    def pull_positions(self) -> list[Position]:
        if self.positions_error:
            raise BrokerError("positions down")
        return super().pull_positions()

    def quantity(self, symbol: str) -> D:
        return next((p.quantity for p in self.positions if p.asset.symbol == symbol), D(0))

    def triggered(self, order: Order) -> bool:
        last = self.last_prices[order.asset.symbol]
        if order.stop_price is not None:
            return last <= order.stop_price
        assert order.limit_price is not None
        return last <= order.limit_price if order.side is OrderSide.BUY else last >= order.limit_price

    def process_orders(self) -> None:
        for order in self.tracker.get_active_orders():
            symbol = order.asset.symbol
            if symbol in self.stuck or not self.triggered(order):
                if order in self.canceled and not self.ignores_cancel:
                    self.tracker.process_trade_event(order, OrderEvent.CANCELED)
            elif symbol in self.partial:
                assert order.quantity is not None
                self.fill(order, (order.quantity * self.partial.pop(symbol)).quantize(D("0.000001"), ROUND_DOWN))
                self.stuck.add(symbol)
            else:
                self.fill(order)

    def fill(self, order: Order, quantity: D | None = None) -> None:
        assert order.quantity is not None
        buy = order.side is OrderSide.BUY
        quote = self.quotes[order.asset.symbol]
        price = quote.ask if buy else quote.bid
        assert price is not None
        event = OrderEvent.FILLED if quantity is None else OrderEvent.PARTIALLY_FILLED
        quantity = order.quantity if quantity is None else quantity
        order.avg_fill_price = price
        self.tracker.process_trade_event(order, event, price=price, filled_quantity=quantity)
        change = quantity if buy else -quantity
        self.hold(order.asset.symbol, self.quantity(order.asset.symbol) + change)
        cash = self.account.cash - change * price
        book = cash + sum((p.quantity * self.last_prices[p.asset.symbol] for p in self.positions), D(0))
        self.account = AccountBalances(cash=cash, portfolio_value=book, buying_power=cash)

    def hold(self, symbol: str, quantity: D) -> None:
        self.positions = [p for p in self.positions if p.asset.symbol != symbol]
        if quantity > 0:
            self.positions.append(Position(strategy_name=NAME, asset=Asset(symbol), quantity=quantity, side=PositionSide.LONG))


def _use_3x_and_one_atr_stop(strategy: FalloutDefensiveSwingLeveragedStrategy) -> None:
    """Most tests exercise the 3x tier and a one-ATR stop; the shipped defaults (no 3x, 1.5 ATR) have their own test."""
    strategy.parameters["adx_x3"] = 30
    strategy.parameters["stop_atr"] = D(1)


def _setup(tmp_path: Path, shipped_defaults: bool = False) -> tuple[FillingBroker, FalloutDefensiveSwingLeveragedStrategy]:
    broker = FillingBroker(FakeClock(et(2026, 11, 30, 9, 31)))
    strategy = FalloutDefensiveSwingLeveragedStrategy(broker, mode=TradingMode.PAPER, project_root=tmp_path, fees=TradingFeeFactory(BrokerKind.ALPACA))
    strategy.initialize()
    if not shipped_defaults:
        _use_3x_and_one_atr_stop(strategy)
    return broker, strategy


def _next_session(broker: FillingBroker) -> None:
    broker.fake_clock.advance(24 * 3600)


def _orders(broker: FillingBroker) -> list[tuple[OrderSide, str]]:
    return [(o.side, o.asset.symbol) for o in broker.submitted]


def test_factory_builds_the_strategy() -> None:
    strategy = build_strategy(NAME, FakeBroker(FakeClock(et(2026, 11, 30, 10)), strategy_name=NAME), TradingMode.PAPER)

    assert isinstance(strategy, FalloutDefensiveSwingLeveragedStrategy)


@pytest.mark.parametrize(("mode", "kind"), [(TradingMode.PAPER, BrokerKind.TASTYTRADE), (TradingMode.LIVE, BrokerKind.IBKR), (TradingMode.BACKTESTING, BrokerKind.TASTYTRADE)])
def test_initialize_refuses_a_broker_other_than_alpaca(tmp_path: Path, mode: TradingMode, kind: BrokerKind) -> None:
    broker = FillingBroker(FakeClock(et(2026, 11, 30, 9, 31)))
    strategy = FalloutDefensiveSwingLeveragedStrategy(broker, mode=mode, project_root=tmp_path, fees=TradingFeeFactory(kind))

    with pytest.raises(ConfigurationError) as error:
        strategy.initialize()

    assert str(error.value) == f"This broker {kind} does not support one of the requested feature (fractional trade, stop order). Exiting now"
    assert not broker.submitted


def test_initialize_ticks_every_minute_from_0931(tmp_path: Path) -> None:
    _, strategy = _setup(tmp_path)

    assert strategy.sleeptime == "1M"
    assert f"{strategy.iteration_start_time:%H:%M}" == "09:31"
    assert strategy.state_file().name == f"{NAME}_state_paper.json"


STATUS_PARAMS = SleeveParams(funds={1: "SPY", 2: "SSO", 3: "UPRO"}, park="SHV", stop_atr=D(1), buyback_dip=D("0.01"))
STOPPED = Sleeve(mode=Mode.STOPPED, tier=2, sale_price=D("44.457760"), stop_session=date(2025, 1, 10))


@pytest.mark.parametrize(
    ("sleeve", "expected"),
    [
        (STOPPED, "STOPPED: sold at 44.46 on 2025-01-10, awaiting buy-back -> limit buy SSO at 44.01"),
        (replace(STOPPED, stop_session=TODAY), "STOPPED: sold at 44.46 on 2026-11-30, awaiting buy-back -> limit buy SSO at 44.01 from the next session"),
        (
            Sleeve(mode=Mode.INVESTED, held="QQQ", want="QQQ", quantity=D("9.461210"), stop_price=D("498.10")),
            "INVESTED: 9.46 QQQ, stop 498.10 -> keep, place today's stop",
        ),
        (Sleeve(mode=Mode.INVESTED, held="QQQ", want="QLD", quantity=D("9.461210")), "INVESTED: 9.46 QQQ, signal now wants QLD -> sell QQQ, then buy QLD"),
        (Sleeve(mode=Mode.PARKED, held="SHV", want="SHV", quantity=D("55.1")), "PARKED: 55.10 SHV -> keep"),
        (Sleeve(mode=Mode.PARKED, held="SHV", want="SSO", quantity=D("55.1")), "PARKED: 55.10 SHV, signal now wants SSO -> sell SHV, then buy SSO"),
        (Sleeve(want="UPRO"), "NO POSITION -> buy UPRO"),
    ],
)
def test_status_says_where_the_sleeve_stands_and_what_comes_next(sleeve: Sleeve, expected: str) -> None:
    assert _status(sleeve, TODAY, STATUS_PARAMS) == expected


def test_shipped_defaults_cap_a_strong_trend_at_the_2x_fund_with_a_1_5_atr_stop(tmp_path: Path) -> None:
    broker, strategy = _setup(tmp_path, shipped_defaults=True)

    strategy.on_trading_iteration()

    assert _orders(broker) == [(OrderSide.BUY, "SSO"), (OrderSide.BUY, "SHV")]  # ADX is far above 30, yet never the 3x fund
    spy = strategy.store.load()["spy"]
    assert (spy.held, spy.tier) == ("SSO", 2)
    assert spy.stop_price == spy.entry_price - D(3)  # 1.5 ATR: every bar of the frame has a range of 2


def test_parking_off_buys_the_index_of_a_falling_sleeve_instead_of_the_park_fund(tmp_path: Path) -> None:
    broker, strategy = _setup(tmp_path, shipped_defaults=True)
    strategy.parameters["park_below_ema"] = False

    strategy.on_trading_iteration()

    assert _orders(broker) == [(OrderSide.BUY, "SSO"), (OrderSide.BUY, "QQQ")]
    assert strategy.store.load()["qqq"].tier == 1


def test_volatility_cap_replaces_adx_for_the_2x_tier(tmp_path: Path, caplog: pytest.LogCaptureFixture) -> None:
    broker, strategy = _setup(tmp_path, shipped_defaults=True)
    strategy.parameters["vol_x2"] = 0.0  # no index is ever under a zero cap: the strong trend stays at 1x
    caplog.set_level("INFO")

    strategy.on_trading_iteration()

    assert _orders(broker) == [(OrderSide.BUY, "SPY"), (OrderSide.BUY, "SHV")]
    assert "[spy] tier 1 (" in caplog.text
    assert "ADX 100.0, vol 0.0%, MACD " in caplog.text  # the log line carries the realised volatility (a straight line: 0%)


def test_macd_condition_keeps_a_trend_without_momentum_at_1x(tmp_path: Path) -> None:
    broker, strategy = _setup(tmp_path, shipped_defaults=True)
    strategy.parameters["macd_x2"] = True  # the SPY frame is a straight line: ADX far above 20, MACD not above its signal

    strategy.on_trading_iteration()

    assert _orders(broker) == [(OrderSide.BUY, "SPY"), (OrderSide.BUY, "SHV")]


def test_sma_condition_reaches_the_signals(tmp_path: Path) -> None:
    broker, strategy = _setup(tmp_path, shipped_defaults=True)
    strategy.parameters["sma_x2"] = 100_000  # longer than any history: the SMA is never known, so never 2x

    strategy.on_trading_iteration()

    assert _orders(broker) == [(OrderSide.BUY, "SPY"), (OrderSide.BUY, "SHV")]


def test_first_tick_buys_the_tier_fund_and_parks_the_other_sleeve(tmp_path: Path, caplog: pytest.LogCaptureFixture) -> None:
    broker, strategy = _setup(tmp_path)
    caplog.set_level("INFO")

    strategy.on_trading_iteration()

    assert _orders(broker) == [(OrderSide.BUY, "UPRO"), (OrderSide.BUY, "SHV")]
    assert [o.order_type for o in broker.submitted] == [OrderType.LIMIT, OrderType.LIMIT]
    sleeves = strategy.store.load()
    spy, qqq = sleeves["spy"], sleeves["qqq"]
    assert (spy.mode, spy.held, spy.quantity, spy.tier, spy.planned_session) == (Mode.INVESTED, "UPRO", broker.quantity("UPRO"), 3, TODAY)
    assert spy.entry_price == D("100.01")  # the average fill price
    assert spy.stop_price == D("100.01") - D(2)  # one ATR: every bar of the frame has a range of 2
    assert (qqq.mode, qqq.held, qqq.quantity, qqq.stop_price) == (Mode.PARKED, "SHV", broker.quantity("SHV"), None)
    assert "[spy] tier 3 (overperforming) = 3x UPRO (close 249.50, EMA100 " in caplog.text
    assert "[qqq] tier 0 (weak) = SHV (close " in caplog.text
    assert "MACD down) | NO POSITION -> buy SHV" in caplog.text


def test_each_buy_is_49_percent_of_the_book_at_most(tmp_path: Path) -> None:
    broker, strategy = _setup(tmp_path)

    strategy.on_trading_iteration()

    for order in broker.submitted:
        assert order.quantity is not None and order.limit_price is not None
        assert D("4899") < order.quantity * order.limit_price <= D("4900")
        assert -int(order.quantity.as_tuple().exponent) <= 6


def test_a_buy_is_capped_by_the_spendable_cash(tmp_path: Path) -> None:
    broker, strategy = _setup(tmp_path)
    broker.account = AccountBalances(cash=D(1200), portfolio_value=D(10000), buying_power=D(1200))

    strategy.on_trading_iteration()

    first = broker.submitted[0]
    assert first.quantity is not None and first.limit_price is not None
    assert D(999) < first.quantity * first.limit_price <= D(1000)


def test_no_cash_sends_no_order(tmp_path: Path, caplog: pytest.LogCaptureFixture) -> None:
    broker, strategy = _setup(tmp_path)
    broker.account = AccountBalances(cash=D(100), portfolio_value=D(10000), buying_power=D(100))

    strategy.on_trading_iteration()

    assert broker.submitted == []
    assert "no cash to buy UPRO" in caplog.text


def test_limits_are_the_quote_plus_or_minus_the_offset_rounded_to_the_cent(tmp_path: Path) -> None:
    broker, strategy = _setup(tmp_path)

    assert strategy._marketable_limit("UPRO", OrderSide.BUY) == (D("100.01") * D("1.002")).quantize(D("0.01"), ROUND_UP)
    assert strategy._marketable_limit("UPRO", OrderSide.SELL) == (D("99.99") * D("0.998")).quantize(D("0.01"), ROUND_DOWN)

    broker.quotes["UPRO"] = replace(broker.quotes["UPRO"], bid=None)  # one-sided: the last trade
    assert strategy._marketable_limit("UPRO", OrderSide.BUY) == D("100.20")


def test_no_price_at_all_skips_that_sleeve(tmp_path: Path, caplog: pytest.LogCaptureFixture) -> None:
    broker, strategy = _setup(tmp_path)
    del broker.quotes["UPRO"], broker.last_prices["UPRO"]

    strategy.on_trading_iteration()

    assert _orders(broker) == [(OrderSide.BUY, "SHV")]
    assert "no price for UPRO" in caplog.text


def test_tier_change_sells_the_old_fund_and_buys_the_new_one_on_the_next_tick(tmp_path: Path) -> None:
    broker, strategy = _setup(tmp_path)
    strategy.on_trading_iteration()
    held, count = broker.quantity("UPRO"), len(broker.submitted)

    _next_session(broker)
    strategy.parameters["adx_x3"] = 101  # same bars, now tier 2
    strategy.on_trading_iteration()

    # the account may not show the proceeds yet: nothing is bought on the tick of the sale
    assert _orders(broker)[count:] == [(OrderSide.SELL, "UPRO")]
    sold = strategy.store.load()["spy"]
    assert (sold.mode, sold.held, sold.quantity, sold.want) == (Mode.FRESH, None, 0, "SSO")

    strategy.on_trading_iteration()

    assert _orders(broker)[count:] == [(OrderSide.SELL, "UPRO"), (OrderSide.BUY, "SSO")]
    assert broker.submitted[count].quantity == held
    assert broker.submitted[count].limit_price == D("99.79")
    spy = strategy.store.load()["spy"]
    assert (spy.mode, spy.held, spy.quantity) == (Mode.INVESTED, "SSO", broker.quantity("SSO"))


def test_second_tick_of_a_session_neither_replans_nor_reads_bars_again(tmp_path: Path) -> None:
    broker, strategy = _setup(tmp_path)
    strategy.on_trading_iteration()
    count, reads = len(broker.submitted), len(broker.bars_calls)

    strategy.parameters["adx_x3"] = 101
    strategy.on_trading_iteration()

    assert [o.order_type for o in broker.submitted[count:]] == [OrderType.STOP]  # the entry's stop, no switch
    assert len(broker.bars_calls) == reads


def test_today_s_partial_bar_is_not_read(tmp_path: Path) -> None:
    broker, strategy = _setup(tmp_path)
    frame = _daily(RISING)
    partial = frame.iloc[-1:].copy()
    partial.index = pd.DatetimeIndex([et(2026, 11, 30)], name="timestamp")
    broker.bar_frames["SPY"] = pd.concat([frame, partial])

    assert len(strategy._daily_frame("SPY")) == 299


def test_unfilled_buy_is_canceled_and_retried_next_tick(tmp_path: Path) -> None:
    broker, strategy = _setup(tmp_path)
    broker.stuck = {"UPRO"}
    strategy.on_trading_iteration()
    assert [o.asset.symbol for o in broker.canceled] == ["UPRO"]
    assert strategy.store.load()["spy"].mode is Mode.FRESH

    broker.stuck = set()
    strategy.on_trading_iteration()

    assert broker.quantity("UPRO") > 0
    assert strategy.store.load()["spy"].mode is Mode.INVESTED


def test_partly_filled_buy_records_the_filled_quantity(tmp_path: Path) -> None:
    broker, strategy = _setup(tmp_path)
    broker.partial = {"UPRO": D("0.4")}

    strategy.on_trading_iteration()

    spy = strategy.store.load()["spy"]
    assert (spy.mode, spy.quantity) == (Mode.INVESTED, broker.quantity("UPRO"))


def test_partly_filled_sale_keeps_the_rest_and_buys_only_after_all_is_sold(tmp_path: Path) -> None:
    broker, strategy = _setup(tmp_path)
    strategy.on_trading_iteration()
    count = len(broker.submitted)
    _next_session(broker)
    strategy.parameters["adx_x3"] = 101
    broker.partial = {"UPRO": D("0.5")}

    strategy.on_trading_iteration()

    assert _orders(broker)[count:] == [(OrderSide.SELL, "UPRO")]
    spy = strategy.store.load()["spy"]
    assert (spy.held, spy.quantity, spy.mode) == ("UPRO", broker.quantity("UPRO"), Mode.INVESTED)

    broker.stuck = set()
    strategy.on_trading_iteration()

    assert _orders(broker)[count + 1 :] == [(OrderSide.SELL, "UPRO")]
    assert broker.quantity("UPRO") == 0

    strategy.on_trading_iteration()

    assert _orders(broker)[count + 2 :] == [(OrderSide.BUY, "SSO")]


def test_an_order_still_active_skips_only_its_sleeve_and_its_fill_is_recorded_later(tmp_path: Path, caplog: pytest.LogCaptureFixture) -> None:
    broker, strategy = _setup(tmp_path)
    broker.stuck, broker.ignores_cancel = {"UPRO"}, True

    strategy.on_trading_iteration()
    strategy.on_trading_iteration()

    assert _orders(broker) == [(OrderSide.BUY, "UPRO"), (OrderSide.BUY, "SHV")]
    assert strategy.store.load()["qqq"].mode is Mode.PARKED

    broker.stuck = set()
    broker.process_orders()  # it fills after all
    strategy.on_trading_iteration()

    assert [o.order_type for o in broker.submitted[2:]] == [OrderType.STOP]
    spy = strategy.store.load()["spy"]
    assert (spy.mode, spy.quantity) == (Mode.INVESTED, broker.quantity("UPRO"))


def test_a_refused_order_is_logged_and_the_other_sleeve_still_trades(tmp_path: Path, caplog: pytest.LogCaptureFixture) -> None:
    broker, strategy = _setup(tmp_path)
    broker.rejected = {"UPRO"}

    strategy.on_trading_iteration()

    assert _orders(broker) == [(OrderSide.BUY, "SHV")]
    assert "submitting buy UPRO failed" in caplog.text


def test_missing_bars_skips_only_that_sleeve_and_is_retried(tmp_path: Path, caplog: pytest.LogCaptureFixture) -> None:
    broker, strategy = _setup(tmp_path)
    qqq = broker.bar_frames.pop("QQQ")

    strategy.on_trading_iteration()
    strategy.on_trading_iteration()

    assert broker.quantity("UPRO") > 0 and broker.quantity("SHV") == 0
    assert caplog.text.count("no daily bars for QQQ") == 1

    broker.bar_frames["QQQ"] = qqq
    strategy.on_trading_iteration()

    assert broker.quantity("SHV") > 0


def test_a_bars_error_or_a_short_history_skips_the_sleeve(tmp_path: Path, caplog: pytest.LogCaptureFixture) -> None:
    broker, strategy = _setup(tmp_path)
    broker.bar_frames["SPY"] = _daily(RISING[:50])
    broker.bar_frames["QQQ"] = _daily(FALLING[:50])

    strategy.on_trading_iteration()
    strategy.on_trading_iteration()

    assert broker.submitted == []
    assert caplog.text.count("not enough daily bars for SPY") == 1

    broker.market_data_error = BrokerError("down")
    _next_session(broker)
    strategy.on_trading_iteration()

    assert "no daily bars for SPY: down" in caplog.text


def test_a_fund_without_an_atr_is_not_bought(tmp_path: Path, caplog: pytest.LogCaptureFixture) -> None:
    broker, strategy = _setup(tmp_path)
    del broker.bar_frames["UPRO"], broker.bar_frames["SHV"]  # the park fund needs no ATR

    strategy.on_trading_iteration()

    assert _orders(broker) == [(OrderSide.BUY, "SHV")]
    assert "no ATR for UPRO" in caplog.text


def test_a_stopped_sleeve_is_left_alone(tmp_path: Path) -> None:
    broker, strategy = _setup(tmp_path)
    stopped = Sleeve(mode=Mode.STOPPED, tier=3, sale_price=D(95), planned_session=TODAY)
    strategy.store.save({"spy": stopped})

    strategy.on_trading_iteration()

    assert _orders(broker) == [(OrderSide.BUY, "SHV")]
    assert strategy.store.load()["spy"] == stopped


def test_each_sleeve_sells_only_its_own_share_of_the_park_fund(tmp_path: Path) -> None:
    broker, strategy = _setup(tmp_path)
    broker.hold("SHV", D(70))
    strategy.store.save(
        {
            "spy": Sleeve(mode=Mode.PARKED, held="SHV", quantity=D(30), want="SHV", tier=0),
            "qqq": Sleeve(mode=Mode.PARKED, held="SHV", quantity=D(40), want="SHV", tier=0),
        }
    )

    strategy.on_trading_iteration()

    assert [(o.side, o.asset.symbol, o.quantity) for o in broker.submitted][0] == (OrderSide.SELL, "SHV", D(30))
    assert broker.quantity("SHV") == D(40)
    assert strategy.store.load()["qqq"].quantity == D(40)


def _invested_with_a_stop(broker: FillingBroker, strategy: FalloutDefensiveSwingLeveragedStrategy) -> Order:
    strategy.on_trading_iteration()
    stop = broker.submit_order(strategy.create_order("UPRO", broker.quantity("UPRO"), OrderSide.SELL, stop_price=D(98)))
    sleeves = strategy.store.load()
    sleeves["spy"] = replace(sleeves["spy"], stop_order_id=stop.identifier)
    strategy.store.save(sleeves)
    _next_session(broker)
    strategy.parameters["adx_x3"] = 101
    return stop


def test_the_stop_is_canceled_before_the_switch_sale(tmp_path: Path) -> None:
    broker, strategy = _setup(tmp_path)
    stop = _invested_with_a_stop(broker, strategy)

    strategy.on_trading_iteration()

    assert stop.is_canceled()
    spy = strategy.store.load()["spy"]
    assert (spy.held, spy.stop_order_id) == (None, None)
    assert broker.quantity("UPRO") == 0


def test_no_switch_sale_while_the_stop_cancel_is_unconfirmed(tmp_path: Path) -> None:
    broker, strategy = _setup(tmp_path)
    _invested_with_a_stop(broker, strategy)
    broker.ignores_cancel = True
    count = len(broker.submitted)

    strategy.on_trading_iteration()

    assert broker.submitted[count:] == []
    assert strategy.store.load()["spy"].held == "UPRO"


def test_backtest_defaults(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    seen: dict[str, Any] = {}
    monkeypatch.setattr("trading_agent_framework.core.strategy.Strategy.run_backtesting", lambda self, **kwargs: seen.update(kwargs))
    _, strategy = _setup(tmp_path)

    strategy.run_backtesting()

    assert seen["timestep"] == "minute" and seen["agent_telemetry"] is False
    assert seen["data_source"].func is YearChunkedData
    window = seen["data_source"].keywords["inner"](datetime(2016, 1, 4, tzinfo=MARKET_TZ), datetime(2016, 2, 1, tzinfo=MARKET_TZ))
    assert isinstance(window, SplicedDailyData)  # Alpaca's bars, Yahoo's daily history before them (Alpaca has none before 2016)
    assert (type(window._inner), type(window._history)) == (AlpacaBacktestData, YahooBacktestData)
    assert seen["fees"] is strategy.fees and "warmup_trading_days" not in seen
    assert "warmup_trading_days" not in strategy.parameters  # the daily preload is the only warm-up
    assert set(seen["daily_assets"]) == {Asset(s) for s in ("SPY", "SSO", "UPRO", "QQQ", "QLD", "TQQQ")}  # both signals and every fund
    assert strategy.resolved_window() == (et(2025, 1, 6), et(2026, 12, 4))
    assert strategy.parameters["budget"] == 10000 and strategy.parameters["weight"] == D("0.49")


class _AlpacaHistory:
    """Both Alpaca clients a backtest data source uses: weekday sessions and slowly rising bars within the requested range."""

    def price(self, stamp: datetime) -> float:
        return 100 + (stamp.date() - date(2025, 1, 1)).days * 0.1

    def get_calendar(self, filters: Any) -> list[object]:
        return [make_alpaca_calendar(f"{day:%Y-%m-%d}") for day in pd.bdate_range(filters.start, filters.end)]

    def get_stock_bars(self, request_params: Any) -> Any:
        eastern = et(2026, 1, 1).tzinfo
        first, last = (stamp.replace(tzinfo=UTC).astimezone(eastern).date() for stamp in (request_params.start, request_params.end))  # naive UTC
        days = pd.bdate_range(first, last)
        if request_params.timeframe.unit == TimeFrameUnit.Day:
            stamps = [et(day.year, day.month, day.day) for day in days]
        else:
            stamps = [et(day.year, day.month, day.day, 9, 30) + timedelta(minutes=i) for day in days for i in range(390)]
        payload = [bar_payload(stamp.isoformat(), self.price(stamp)) for stamp in stamps]
        return make_alpaca_barset({symbol: payload for symbol in request_params.symbol_or_symbols})


def test_a_minute_backtest_reads_warmed_up_daily_bars_from_its_first_tick(tmp_path: Path) -> None:
    """The funds are not the benchmark: without the daily preload the data source would only have bars from the start."""
    placeholder = FakeBroker(FakeClock(et(2026, 11, 30, 9, 0)), strategy_name=NAME)
    strategy = FalloutDefensiveSwingLeveragedStrategy(placeholder, mode=TradingMode.BACKTESTING, project_root=tmp_path, fees=TradingFeeFactory(BrokerKind.ALPACA))
    strategy.regime_source = FakeRegimeSource()
    _use_3x_and_one_atr_stop(strategy)
    history: Any = _AlpacaHistory()

    strategy.run_backtesting(
        start=et(2026, 11, 30),
        end=et(2026, 11, 30, 23, 59),
        data_source=partial(YearChunkedData, inner=partial(AlpacaBacktestData, client=history, trading_client=history)),
    )

    # a steady rise is tier 3 for both; the buys filled on minute bars and their stops come from daily ATRs
    sleeves = strategy.store.load()
    assert {name: (s.mode, s.held) for name, s in sleeves.items()} == {"spy": (Mode.INVESTED, "UPRO"), "qqq": (Mode.INVESTED, "TQQQ")}
    assert all(s.quantity > 0 and s.stop_price is not None for s in sleeves.values())
    assert len(strategy._daily_frame("QQQ")) == len(strategy._daily_frame("SPY")) >= DAILY_WARMUP_FLOOR  # a fund gets what the benchmark gets


# --- stops, buy-backs and reconciliation ---------------------------------------------------


def _tick(broker: FillingBroker, strategy: FalloutDefensiveSwingLeveragedStrategy) -> None:
    """A minute later: the broker fills what the current prices trigger, then the strategy ticks."""
    broker.fake_clock.advance(60)
    broker.process_orders()
    strategy.on_trading_iteration()


def _new_day(broker: FillingBroker, strategy: FalloutDefensiveSwingLeveragedStrategy) -> None:
    """Expire the DAY orders, move to the next session's first tick and run it."""
    for order in broker.tracker.get_active_orders():
        broker.tracker.process_trade_event(order, OrderEvent.CANCELED)
    _next_session(broker)
    strategy.on_trading_iteration()


def _protected(tmp_path: Path) -> tuple[FillingBroker, FalloutDefensiveSwingLeveragedStrategy]:
    """UPRO bought on the first tick, its stop placed on the second; the QQQ sleeve parked."""
    broker, strategy = _setup(tmp_path)
    strategy.on_trading_iteration()
    _tick(broker, strategy)
    return broker, strategy


def _spy(strategy: FalloutDefensiveSwingLeveragedStrategy) -> Sleeve:
    return strategy.store.load()["spy"]


def _order(broker: FillingBroker, identifier: str | None) -> Order:
    assert identifier is not None
    order = broker.tracker.get_tracked_order(identifier)
    assert order is not None
    return order


def _stops(broker: FillingBroker, symbol: str = "UPRO") -> list[Order]:
    return [o for o in broker.submitted if o.order_type is OrderType.STOP and o.asset.symbol == symbol]


def _buys(broker: FillingBroker, symbol: str = "UPRO") -> list[Order]:
    return [o for o in broker.submitted if o.side is OrderSide.BUY and o.asset.symbol == symbol]


def _stopped_out(tmp_path: Path) -> tuple[FillingBroker, FalloutDefensiveSwingLeveragedStrategy, D]:
    """The UPRO stop has filled and been recorded; also returns the sale price."""
    broker, strategy = _protected(tmp_path)
    broker.price("UPRO", D(97))
    _tick(broker, strategy)
    return broker, strategy, D("96.99")


def test_entry_fill_gets_a_day_stop_one_atr_under_it(tmp_path: Path) -> None:
    broker, strategy = _setup(tmp_path)
    strategy.on_trading_iteration()
    assert _stops(broker) == []

    _tick(broker, strategy)

    stop = _order(broker, _spy(strategy).stop_order_id)
    assert (stop.order_type, stop.side, stop.time_in_force) == (OrderType.STOP, OrderSide.SELL, TimeInForce.DAY)
    assert (stop.quantity, stop.stop_price) == (broker.quantity("UPRO"), D("98.01"))
    _tick(broker, strategy)
    assert len(_stops(broker)) == 1
    assert not [o for o in broker.submitted if o.asset.symbol == "SHV" and o.side is OrderSide.SELL]


def test_stop_fill_moves_the_sleeve_to_stopped_and_cash(tmp_path: Path) -> None:
    broker, strategy = _protected(tmp_path)
    parked = broker.quantity("SHV")
    broker.price("UPRO", D(97))

    _tick(broker, strategy)

    spy = _spy(strategy)
    assert (spy.mode, spy.sale_price, spy.stop_session, spy.stop_order_id) == (Mode.STOPPED, D("96.99"), TODAY, None)
    assert (broker.quantity("UPRO"), broker.quantity("SHV")) == (0, parked)


def test_no_buyback_on_the_stop_session(tmp_path: Path) -> None:
    broker, strategy, _ = _stopped_out(tmp_path)

    _tick(broker, strategy)

    assert len(_buys(broker)) == 1


def test_buyback_is_placed_next_session_one_percent_under_the_sale(tmp_path: Path) -> None:
    broker, strategy, sale = _stopped_out(tmp_path)

    _new_day(broker, strategy)
    _tick(broker, strategy)

    order = _order(broker, _spy(strategy).buyback_order_id)
    assert (order.asset.symbol, order.time_in_force) == ("UPRO", TimeInForce.DAY)
    assert order.limit_price == (sale * D("0.99")).quantize(D("0.01"), ROUND_DOWN)
    assert order.quantity is not None and order.limit_price is not None
    assert D("4700") < order.quantity * order.limit_price <= D("4900")  # capped by the spendable cash
    assert len(_buys(broker)) == 2  # one live buy-back, never a second one


def test_buyback_fill_reinvests_with_a_new_stop(tmp_path: Path) -> None:
    broker, strategy, _ = _stopped_out(tmp_path)
    _new_day(broker, strategy)
    broker.price("UPRO", D(95))

    _tick(broker, strategy)

    spy = _spy(strategy)
    assert (spy.mode, spy.quantity, spy.entry_price, spy.buyback_order_id) == (Mode.INVESTED, broker.quantity("UPRO"), D("95.01"), None)
    assert _order(broker, spy.stop_order_id).quantity == broker.quantity("UPRO")


def test_a_partly_filled_buyback_is_canceled_and_protected(tmp_path: Path) -> None:
    broker, strategy, _ = _stopped_out(tmp_path)
    _new_day(broker, strategy)
    broker.price("UPRO", D(95))
    broker.partial = {"UPRO": D("0.4")}

    _tick(broker, strategy)  # partly filled: canceled
    broker.stuck = set()
    _tick(broker, strategy)  # recorded and protected

    spy = _spy(strategy)
    assert (spy.mode, spy.quantity) == (Mode.INVESTED, broker.quantity("UPRO"))
    assert _order(broker, spy.stop_order_id).quantity == broker.quantity("UPRO")
    assert len(_buys(broker)) == 2


def test_tier_change_cancels_the_buyback(tmp_path: Path) -> None:
    broker, strategy, _ = _stopped_out(tmp_path)
    _new_day(broker, strategy)
    buyback = _order(broker, _spy(strategy).buyback_order_id)
    _next_session(broker)  # no expiry: the order is still live when the tier changes
    strategy.parameters["adx_x3"] = 101

    strategy.on_trading_iteration()

    assert buyback.is_canceled()
    assert broker.quantity("SSO") > 0
    assert _spy(strategy).buyback_order_id is None


def test_buyback_wait_runs_out_and_the_sleeve_buys_at_the_market(tmp_path: Path) -> None:
    broker, strategy, _ = _stopped_out(tmp_path)
    _new_day(broker, strategy)
    buyback = _order(broker, _spy(strategy).buyback_order_id)
    _next_session(broker)
    strategy.parameters["buyback_days"] = 2  # the stop sale was two days ago: the tier is unchanged (3) but the wait is over

    strategy.on_trading_iteration()

    assert buyback.is_canceled()
    assert broker.quantity("UPRO") > 0  # bought again, not through the old dip limit
    assert _spy(strategy).buyback_order_id is None


def test_an_unconfirmed_buyback_cancel_delays_the_new_tier(tmp_path: Path) -> None:
    broker, strategy, _ = _stopped_out(tmp_path)
    _new_day(broker, strategy)
    _next_session(broker)
    strategy.parameters["adx_x3"] = 101
    broker.ignores_cancel = True

    strategy.on_trading_iteration()

    assert broker.quantity("SSO") == 0 and _spy(strategy).mode is Mode.STOPPED


def test_gap_under_the_stop_sells_at_once(tmp_path: Path) -> None:
    broker, strategy = _protected(tmp_path)
    for order in broker.tracker.get_active_orders():
        broker.tracker.process_trade_event(order, OrderEvent.CANCELED)  # the DAY stop expires
    broker.price("UPRO", D(90))
    _next_session(broker)

    strategy.on_trading_iteration()

    sale = broker.submitted[-1]
    assert (sale.order_type, sale.side, sale.asset.symbol) == (OrderType.LIMIT, OrderSide.SELL, "UPRO")
    spy = _spy(strategy)
    assert (spy.mode, spy.sale_price, broker.quantity("UPRO")) == (Mode.STOPPED, D("89.99"), 0)


def test_restart_keeps_the_resting_stop(tmp_path: Path) -> None:
    broker, _ = _protected(tmp_path)
    restarted = FalloutDefensiveSwingLeveragedStrategy(broker, mode=TradingMode.PAPER, project_root=tmp_path, fees=TradingFeeFactory(BrokerKind.ALPACA))
    restarted.initialize()
    _use_3x_and_one_atr_stop(restarted)

    _tick(broker, restarted)

    assert len(_stops(broker)) == 1 and broker.canceled == []


def test_a_stop_filled_while_down_is_read_from_the_broker(tmp_path: Path) -> None:
    broker, strategy = _protected(tmp_path)
    broker.price("UPRO", D(97))
    broker.process_orders()
    stop = _stops(broker)[0]
    broker.tracker.untrack(stop)  # a restarted process does not track a final order
    broker.remote_orders[stop.identifier] = stop
    _next_session(broker)

    strategy.on_trading_iteration()

    spy = _spy(strategy)
    assert (spy.mode, spy.stop_session) == (Mode.STOPPED, TODAY)  # the session of the stop, not of the read
    assert len(_buys(broker)) == 2  # so the buy-back goes out today


def test_partial_entry_gets_a_stop_on_the_filled_quantity(tmp_path: Path) -> None:
    broker, strategy = _setup(tmp_path)
    broker.partial = {"UPRO": D("0.4")}
    strategy.on_trading_iteration()
    broker.stuck = set()

    _tick(broker, strategy)

    assert _order(broker, _spy(strategy).stop_order_id).quantity == broker.quantity("UPRO")
    assert len(_buys(broker)) == 1  # not topped up


def test_a_partly_filled_stop_is_left_working_then_applied_once(tmp_path: Path) -> None:
    broker, strategy = _protected(tmp_path)
    held = broker.quantity("UPRO")
    broker.price("UPRO", D(97))
    broker.partial = {"UPRO": D("0.4")}
    _tick(broker, strategy)
    assert _spy(strategy).quantity == held and len(_stops(broker)) == 1

    stop = _stops(broker)[0]
    broker.tracker.process_trade_event(stop, OrderEvent.CANCELED)
    broker.price("UPRO", D(100))
    broker.stuck = set()
    _tick(broker, strategy)

    assert _spy(strategy).quantity == broker.quantity("UPRO") == held - stop.filled_quantity
    assert _stops(broker)[-1].quantity == broker.quantity("UPRO")
    _tick(broker, strategy)
    assert _spy(strategy).quantity == broker.quantity("UPRO")


def test_a_stop_filled_before_the_switch_sale_is_not_sold_twice(tmp_path: Path) -> None:
    broker, strategy = _protected(tmp_path)
    broker.price("UPRO", D(97))
    broker.process_orders()
    strategy.parameters["adx_x3"] = 101
    _next_session(broker)

    strategy.on_trading_iteration()

    assert not [o for o in broker.submitted if o.asset.symbol == "UPRO" and o.order_type is OrderType.LIMIT and o.side is OrderSide.SELL]


@pytest.mark.parametrize("part", [None, D("0.4")])
def test_a_stop_filling_during_its_cancel_stops_the_switch_sale(tmp_path: Path, part: D | None) -> None:
    broker, strategy = _protected(tmp_path)
    strategy.parameters["adx_x3"] = 101
    _next_session(broker)
    broker.price("UPRO", D(97))
    if part is not None:
        broker.partial = {"UPRO": part}
    held = broker.quantity("UPRO")
    count = len(broker.submitted)

    strategy.on_trading_iteration()

    assert [o for o in broker.submitted[count:] if o.asset.symbol == "UPRO"] == []
    if part is None:
        assert (_spy(strategy).mode, _spy(strategy).want) == (Mode.FRESH, "SSO")
    else:
        broker.stuck = set()
        stop = _stops(broker)[0]
        if stop.is_active():
            broker.tracker.process_trade_event(stop, OrderEvent.CANCELED)
        _tick(broker, strategy)
        sale = broker.submitted[-1]
        assert (sale.side, sale.asset.symbol, sale.quantity) == (OrderSide.SELL, "UPRO", held - stop.filled_quantity)


def test_no_stop_while_a_switch_is_pending(tmp_path: Path) -> None:
    broker, strategy = _protected(tmp_path)
    strategy.parameters["adx_x3"] = 101
    broker.stuck = {"UPRO"}

    _new_day(broker, strategy)
    _tick(broker, strategy)

    assert len(_stops(broker)) == 1


def test_a_stop_is_placed_even_when_the_session_cannot_be_planned(tmp_path: Path) -> None:
    broker, strategy = _protected(tmp_path)
    del broker.bar_frames["SPY"]

    _new_day(broker, strategy)

    assert len(_stops(broker)) == 2


PDT_REFUSAL = '{"code":40310100,"message":"trade denied due to pattern day trading protection"}'


def test_refused_stop_waits_for_the_next_session(tmp_path: Path, caplog: pytest.LogCaptureFixture) -> None:
    broker, strategy = _setup(tmp_path)
    broker.rejected, broker.refusal = {"UPRO-stop"}, PDT_REFUSAL

    strategy.on_trading_iteration()
    _tick(broker, strategy)
    _tick(broker, strategy)

    assert len(broker.refused) == 1 and "pattern day trader" in caplog.text
    broker.rejected = set()
    _new_day(broker, strategy)
    assert len(_stops(broker)) == 1


def test_a_stop_rejected_after_acceptance_is_placed_again(tmp_path: Path) -> None:
    broker, strategy = _protected(tmp_path)
    broker.tracker.process_trade_event(_stops(broker)[0], OrderEvent.ERROR)

    _tick(broker, strategy)

    assert len(_stops(broker)) == 2


def test_adopts_an_unowned_fund_position_with_a_stop(tmp_path: Path) -> None:
    broker, strategy = _setup(tmp_path)
    broker.hold("SSO", D(3))

    strategy.on_trading_iteration()

    assert "spy" not in strategy.store.load() and _buys(broker) == []  # one read: the sleeve waits

    _tick(broker, strategy)

    spy = _spy(strategy)
    assert (spy.mode, spy.held, spy.quantity) == (Mode.INVESTED, "SSO", 3)
    assert spy.stop_price == D(80) - D(2)  # no average cost on this position: the last price
    assert _buys(broker) == []


def test_orphan_park_shares_go_to_one_sleeve(tmp_path: Path) -> None:
    broker, strategy = _setup(tmp_path)
    broker.hold("SHV", D(10))
    strategy.store.save({"qqq": Sleeve(want="SHV", tier=0, planned_session=TODAY)})

    strategy.on_trading_iteration()
    strategy.on_trading_iteration()  # a growth is believed the second time

    qqq = strategy.store.load()["qqq"]
    assert (qqq.mode, qqq.held, qqq.quantity) == (Mode.PARKED, "SHV", 10)
    assert _buys(broker, "SHV") == []


@pytest.mark.parametrize(("account", "spy", "qqq"), [(75, 30, 45), (50, 30, 20), (20, 20, 0)])
def test_park_shares_are_matched_to_the_account(tmp_path: Path, account: int, spy: int, qqq: int) -> None:
    broker, strategy = _setup(tmp_path)
    broker.hold("SHV", D(account))
    strategy.parameters["adx_x2"] = strategy.parameters["adx_x3"] = 101
    strategy.store.save(
        {
            "spy": Sleeve(mode=Mode.PARKED, held="SHV", quantity=D(30), want="SHV", tier=0, planned_session=TODAY),
            "qqq": Sleeve(mode=Mode.PARKED, held="SHV", quantity=D(40), want="SHV", tier=0, planned_session=TODAY),
        }
    )

    strategy.on_trading_iteration()
    strategy.on_trading_iteration()  # a shrink is believed the second time

    sleeves = strategy.store.load()
    assert (sleeves["spy"].quantity, sleeves["qqq"].quantity) == (spy, qqq)
    assert sleeves["qqq"].mode is (Mode.PARKED if qqq else Mode.FRESH)


def test_an_empty_positions_read_is_not_a_sale_until_seen_twice(tmp_path: Path) -> None:
    broker, strategy = _setup(tmp_path)
    strategy.on_trading_iteration()
    positions, broker.positions = broker.positions, []

    _tick(broker, strategy)

    assert _spy(strategy).mode is Mode.INVESTED and _stops(broker) == []
    broker.positions = positions
    _tick(broker, strategy)
    assert len(_stops(broker)) == 1


def test_shares_gone_on_two_reads_stop_the_sleeve_at_the_last_price(tmp_path: Path) -> None:
    broker, strategy = _setup(tmp_path)
    strategy.on_trading_iteration()
    broker.positions = []

    _tick(broker, strategy)
    _tick(broker, strategy)

    sleeves = strategy.store.load()
    assert (sleeves["spy"].mode, sleeves["spy"].sale_price) == (Mode.STOPPED, D(100))
    assert (sleeves["qqq"].mode, sleeves["qqq"].quantity) == (Mode.FRESH, 0)


def test_a_failed_positions_read_does_nothing(tmp_path: Path, caplog: pytest.LogCaptureFixture) -> None:
    broker, strategy = _setup(tmp_path)
    broker.positions_error = True

    strategy.on_trading_iteration()

    assert broker.submitted == [] and "positions down" in caplog.text


def test_an_unknown_open_order_is_canceled_before_trading(tmp_path: Path) -> None:
    broker, strategy = _setup(tmp_path)
    stray = strategy.create_order("UPRO", 10, OrderSide.BUY, limit_price=D(90))
    broker.unseen = [stray]

    strategy.on_trading_iteration()

    assert stray.is_canceled()
    assert len(_buys(broker)) == 1


def test_a_sleeve_waits_while_an_unknown_order_cannot_be_canceled(tmp_path: Path) -> None:
    broker, strategy = _setup(tmp_path)
    broker.unseen = [strategy.create_order("UPRO", 10, OrderSide.BUY, limit_price=D(90))]
    broker.ignores_cancel = True

    strategy.on_trading_iteration()

    assert _orders(broker) == [(OrderSide.BUY, "SHV")]


def test_an_unrecorded_stop_at_the_broker_is_adopted(tmp_path: Path) -> None:
    broker, strategy = _setup(tmp_path)
    strategy.on_trading_iteration()
    stop = strategy.create_order("UPRO", broker.quantity("UPRO"), OrderSide.SELL, stop_price=D(98))
    broker.unseen = [stop]  # accepted although the submit raised
    strategy.store.save({**strategy.store.load(), "spy": replace(_spy(strategy), stop_refused_session=TODAY)})

    _tick(broker, strategy)

    spy = _spy(strategy)
    assert (spy.stop_order_id, spy.stop_refused_session) == (stop.identifier, None)
    assert broker.canceled == [] and _stops(broker) == []


def test_a_rule_error_in_one_sleeve_does_not_stop_the_other(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture) -> None:
    broker, strategy = _setup(tmp_path)
    original = strategy._plan

    def plan(name: str, sleeve: Sleeve, today: date) -> Sleeve | None:
        if name == "spy":
            raise ValueError("boom")
        return original(name, sleeve, today)

    monkeypatch.setattr(strategy, "_plan", plan)

    strategy.on_trading_iteration()

    assert _orders(broker) == [(OrderSide.BUY, "SHV")] and "[spy] boom" in caplog.text


def test_an_over_fill_is_logged(tmp_path: Path, caplog: pytest.LogCaptureFixture) -> None:
    broker, strategy = _setup(tmp_path)
    broker.partial = {"UPRO": D("1.5")}

    strategy.on_trading_iteration()
    for order in broker.tracker.get_active_orders():
        broker.tracker.process_trade_event(order, OrderEvent.CANCELED)
    _tick(broker, strategy)

    assert "over-fill" in caplog.text


def test_a_stop_sale_is_not_re_adopted_from_a_positions_read_that_lags(tmp_path: Path) -> None:
    broker, strategy = _protected(tmp_path)
    positions = broker.positions
    broker.price("UPRO", D(97))
    broker.fake_clock.advance(60)
    broker.process_orders()
    broker.positions = positions  # still shows the sold shares

    strategy.on_trading_iteration()

    assert _spy(strategy).mode is Mode.STOPPED


class _AlpacaDrop(_AlpacaHistory):
    """The same rise, with a 5 point drop from 2026-12-01 11:00 and 2 more from 2026-12-02 11:00."""

    def price(self, stamp: datetime) -> float:
        drop = 5 if stamp >= et(2026, 12, 1, 11) else 0
        return super().price(stamp) - drop - (2 if stamp >= et(2026, 12, 2, 11) else 0)


def test_a_minute_backtest_stops_out_and_buys_back(tmp_path: Path) -> None:
    """Against the real `BacktestBroker`: DAY stops expire and are placed again, one fills, the buy-back fills next session."""
    placeholder = FakeBroker(FakeClock(et(2026, 11, 30, 9, 0)), strategy_name=NAME)
    strategy = FalloutDefensiveSwingLeveragedStrategy(placeholder, mode=TradingMode.BACKTESTING, project_root=tmp_path, fees=TradingFeeFactory(BrokerKind.ALPACA))
    strategy.regime_source = FakeRegimeSource()
    _use_3x_and_one_atr_stop(strategy)
    history: Any = _AlpacaDrop()

    strategy.run_backtesting(
        start=et(2026, 11, 30),
        end=et(2026, 12, 2, 23, 59),
        data_source=partial(YearChunkedData, inner=partial(AlpacaBacktestData, client=history, trading_client=history)),
    )

    broker = strategy.broker
    assert isinstance(broker, BacktestBroker)
    fills = [(f.time.astimezone(MARKET_TZ).day, f.side, f.order_type, f.symbol) for f in broker.ledger.fills if f.symbol == "UPRO"]
    assert fills == [
        (30, OrderSide.BUY, OrderType.LIMIT, "UPRO"),
        (1, OrderSide.SELL, OrderType.STOP, "UPRO"),
        (2, OrderSide.BUY, OrderType.LIMIT, "UPRO"),
    ]
    assert any(o.order_type is OrderType.STOP for o in broker.tracker.canceled.snapshot())  # the first session's stop expired
    assert strategy.store.load()["spy"].mode is Mode.INVESTED


def test_an_adopted_order_that_is_already_canceled_is_left_alone(tmp_path: Path) -> None:
    broker, strategy = _setup(tmp_path)
    ending = strategy.create_order("UPRO", 10, OrderSide.BUY, limit_price=D(90))
    ending.status = OrderStatus.CANCELED  # Alpaca lists a pending cancel as open
    broker.unseen = [ending]

    strategy.on_trading_iteration()

    assert broker.canceled == [] and broker.quantity("UPRO") > 0


def test_a_failed_order_lookup_keeps_the_stop_id_and_sends_nothing(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture) -> None:
    broker, strategy = _protected(tmp_path)
    stop = _stops(broker)[0]
    broker.tracker.untrack(stop)  # only the broker can say what became of it
    broker.unseen = []

    def fail(identifier: str) -> Order | None:
        raise BrokerError("lookup down")

    monkeypatch.setattr(broker, "pull_order", fail)
    count = len(broker.submitted)
    strategy.parameters["adx_x3"] = 101
    _next_session(broker)

    strategy.on_trading_iteration()

    assert _spy(strategy).stop_order_id == stop.identifier
    assert [o for o in broker.submitted[count:] if o.asset.symbol == "UPRO"] == []
    assert "lookup down" in caplog.text


def test_a_buyback_fill_waits_for_the_atr_and_is_never_bought_again(tmp_path: Path) -> None:
    broker, strategy, _ = _stopped_out(tmp_path)
    _new_day(broker, strategy)
    broker.price("UPRO", D(95))
    frame = broker.bar_frames.pop("UPRO")
    strategy._frames.pop("UPRO", None)

    _tick(broker, strategy)
    _tick(broker, strategy)

    assert _spy(strategy).mode is Mode.STOPPED and len(_buys(broker)) == 2
    broker.bar_frames["UPRO"] = frame
    _tick(broker, strategy)
    assert (_spy(strategy).mode, _spy(strategy).quantity) == (Mode.INVESTED, broker.quantity("UPRO"))


def test_a_stop_refused_for_another_reason_is_retried_next_tick(tmp_path: Path) -> None:
    broker, strategy = _setup(tmp_path)
    broker.rejected, broker.refusal = {"UPRO-stop"}, "connection reset"
    strategy.on_trading_iteration()
    _tick(broker, strategy)
    assert _spy(strategy).stop_refused_session is None

    broker.rejected = set()
    _tick(broker, strategy)

    assert len(_stops(broker)) == 1


def test_a_crossed_stop_sells_even_on_a_refused_day(tmp_path: Path) -> None:
    broker, strategy = _setup(tmp_path)
    broker.rejected, broker.refusal = {"UPRO-stop"}, PDT_REFUSAL
    strategy.on_trading_iteration()
    _tick(broker, strategy)
    broker.price("UPRO", D(90))

    _tick(broker, strategy)

    assert (_spy(strategy).mode, broker.quantity("UPRO")) == (Mode.STOPPED, 0)


# --- lost stream events ----------------------------------------------------------------------


def _filled_unheard(broker: FillingBroker, order: Order, price: D) -> None:
    """The broker filled `order` but no event arrived: the tracker still has it active, REST knows better."""
    assert order.quantity is not None
    broker.remote_orders[order.identifier] = replace(order, status=OrderStatus.FILL, filled_quantity=order.quantity, avg_fill_price=price, transactions=[])
    broker.hold(order.asset.symbol, broker.quantity(order.asset.symbol) + (order.quantity if order.side is OrderSide.BUY else -order.quantity))


def test_a_lost_stop_fill_is_read_next_session_and_applied_once(tmp_path: Path) -> None:
    broker, strategy = _protected(tmp_path)
    stop = _stops(broker)[0]
    _filled_unheard(broker, stop, D(97))
    _next_session(broker)

    strategy.on_trading_iteration()

    spy = _spy(strategy)
    assert (spy.mode, spy.sale_price, spy.stop_session, spy.stop_order_id) == (Mode.STOPPED, 97, TODAY, None)
    assert stop not in broker.tracker.get_active_orders()
    _tick(broker, strategy)
    assert _spy(strategy).sale_price == 97


def test_a_failed_stop_cancel_reads_the_fill_and_sells_nothing_twice(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    broker, strategy = _protected(tmp_path)
    stop = _stops(broker)[0]
    strategy.parameters["adx_x3"] = 101
    strategy.store.save({**strategy.store.load(), "spy": replace(_spy(strategy), planned_session=None)})
    count = len(broker.submitted)

    def refuse(order: Order) -> None:
        _filled_unheard(broker, stop, D(97))
        raise BrokerError("order is not cancelable")

    monkeypatch.setattr(broker, "cancel_order", refuse)

    _tick(broker, strategy)

    assert broker.submitted[count:] == []
    assert (_spy(strategy).mode, _spy(strategy).want) == (Mode.FRESH, "SSO")


def test_a_buyback_whose_expiry_was_lost_is_placed_again(tmp_path: Path) -> None:
    broker, strategy, _ = _stopped_out(tmp_path)
    _new_day(broker, strategy)
    first = _order(broker, _spy(strategy).buyback_order_id)
    broker.remote_orders[first.identifier] = replace(first, status=OrderStatus.EXPIRED, transactions=[])
    _next_session(broker)

    strategy.on_trading_iteration()

    assert _spy(strategy).buyback_order_id not in (None, first.identifier)
    assert first not in broker.tracker.get_active_orders()


def test_a_lost_switch_fill_is_read_on_a_later_tick(tmp_path: Path) -> None:
    broker, strategy = _setup(tmp_path)
    broker.stuck, broker.ignores_cancel = {"UPRO"}, True
    strategy.on_trading_iteration()
    _filled_unheard(broker, broker.submitted[0], D("100.01"))

    _tick(broker, strategy)

    assert (_spy(strategy).mode, _spy(strategy).quantity) == (Mode.INVESTED, broker.quantity("UPRO"))
    assert len(_buys(broker)) == 1


def test_an_unknown_order_final_at_the_broker_does_not_block(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    broker, strategy = _setup(tmp_path)
    stray = strategy.create_order("UPRO", 10, OrderSide.BUY, limit_price=D(90))
    broker.unseen = [stray]
    broker.remote_orders[stray.identifier] = replace(stray, status=OrderStatus.CANCELED, transactions=[])

    def refuse(order: Order) -> None:
        raise BrokerError("order is not cancelable")

    monkeypatch.setattr(broker, "cancel_order", refuse)

    strategy.on_trading_iteration()

    assert broker.quantity("UPRO") > 0


# --- fund splits -----------------------------------------------------------------------------


@pytest.mark.parametrize(("ratio", "price"), [(D(2), D(50)), (D("0.1"), D(1000))])
def test_a_split_scales_the_sleeve_on_the_second_read(tmp_path: Path, ratio: D, price: D) -> None:
    broker, strategy = _protected(tmp_path)
    before = _spy(strategy)
    assert before.entry_price is not None and before.stop_price is not None
    for order in broker.tracker.get_active_orders():
        broker.tracker.process_trade_event(order, OrderEvent.CANCELED)  # the DAY stop expires
    broker.hold("UPRO", before.quantity * ratio)
    broker.price("UPRO", price)
    _next_session(broker)
    count = len(broker.submitted)

    strategy.on_trading_iteration()

    assert broker.submitted[count:] == [] and _spy(strategy).quantity == before.quantity

    _tick(broker, strategy)

    spy = _spy(strategy)
    assert broker.submitted[count:] == []  # nothing is sold or placed on the tick the split is applied
    assert (spy.mode, spy.quantity) == (Mode.INVESTED, before.quantity * ratio)
    assert (spy.entry_price, spy.stop_price) == (before.entry_price / ratio, before.stop_price / ratio)

    _tick(broker, strategy)

    assert [(o.order_type, o.quantity) for o in broker.submitted[count:]] == [(OrderType.STOP, spy.quantity)]


def test_a_split_replaces_a_resting_stop(tmp_path: Path) -> None:
    broker, strategy = _protected(tmp_path)
    old = _stops(broker)[0]
    broker.hold("UPRO", broker.quantity("UPRO") * 2)
    broker.price("UPRO", D(50))
    broker.stuck = {"UPRO"}  # the broker does not trigger the old stop on a split

    _tick(broker, strategy)
    assert not old.is_canceled()
    _tick(broker, strategy)
    _tick(broker, strategy)

    new = _order(broker, _spy(strategy).stop_order_id)
    assert old.is_canceled()
    assert (new.quantity, new.stop_price) == (broker.quantity("UPRO"), D("49.00"))


def test_an_unclean_ratio_is_not_a_split(tmp_path: Path) -> None:
    broker, strategy = _protected(tmp_path)
    for order in broker.tracker.get_active_orders():
        broker.tracker.process_trade_event(order, OrderEvent.CANCELED)
    stop_price = _spy(strategy).stop_price
    broker.hold("UPRO", broker.quantity("UPRO") * D("1.5"))
    _next_session(broker)

    strategy.on_trading_iteration()
    _tick(broker, strategy)  # found shares are believed the second time

    assert (_spy(strategy).quantity, _spy(strategy).stop_price) == (broker.quantity("UPRO"), stop_price)


def test_a_half_sale_at_an_unchanged_price_is_not_a_split(tmp_path: Path) -> None:
    broker, strategy = _protected(tmp_path)
    for order in broker.tracker.get_active_orders():
        broker.tracker.process_trade_event(order, OrderEvent.CANCELED)
    before = _spy(strategy)
    broker.hold("UPRO", before.quantity / 2)
    _next_session(broker)
    count = len(broker.submitted)

    strategy.on_trading_iteration()
    _tick(broker, strategy)
    _tick(broker, strategy)

    spy = _spy(strategy)
    assert (spy.quantity, spy.entry_price, spy.stop_price) == (broker.quantity("UPRO"), before.entry_price, before.stop_price)
    assert [(o.order_type, o.quantity) for o in broker.submitted[count:]] == [(OrderType.STOP, spy.quantity)]


def test_a_split_after_a_large_gain_rescales_and_sells_nothing(tmp_path: Path) -> None:
    broker, strategy = _protected(tmp_path)
    entry = _spy(strategy).entry_price
    assert entry is not None
    broker.price("UPRO", D(150))
    _new_day(broker, strategy)  # this session's price is remembered
    assert _spy(strategy).seen_price == D(150)
    for order in broker.tracker.get_active_orders():
        broker.tracker.process_trade_event(order, OrderEvent.CANCELED)
    before = _spy(strategy)
    assert before.stop_price is not None
    strategy = FalloutDefensiveSwingLeveragedStrategy(broker, mode=TradingMode.PAPER, project_root=tmp_path, fees=TradingFeeFactory(BrokerKind.ALPACA))  # restart
    broker.hold("UPRO", before.quantity * 2)
    broker.price("UPRO", D(75))
    strategy.initialize()
    _use_3x_and_one_atr_stop(strategy)
    _next_session(broker)
    count = len(broker.submitted)

    strategy.on_trading_iteration()
    assert broker.submitted[count:] == []
    strategy.on_trading_iteration()

    spy = _spy(strategy)
    assert broker.submitted[count:] == []
    assert (spy.quantity, spy.entry_price, spy.stop_price, spy.seen_price) == (before.quantity * 2, entry / 2, before.stop_price / 2, D(75))


def test_found_shares_need_two_consecutive_reads(tmp_path: Path) -> None:
    broker, strategy = _protected(tmp_path)  # the parked QQQ sleeve has no order that would hide a difference
    held = broker.quantity("SHV")
    for extra in (3, 0, 3):
        broker.hold("SHV", held + extra)
        _tick(broker, strategy)

        assert strategy.store.load()["qqq"].quantity == held

    _tick(broker, strategy)

    assert strategy.store.load()["qqq"].quantity == held + 3


def test_an_unremovable_park_order_still_protects_the_other_sleeve(tmp_path: Path) -> None:
    broker, strategy = _setup(tmp_path)
    strategy.on_trading_iteration()
    broker.unseen = [strategy.create_order("SHV", 1, OrderSide.BUY, limit_price=D(90))]
    broker.ignores_cancel = True
    _new_day(broker, strategy)

    assert [o.quantity for o in _stops(broker)] == [_spy(strategy).quantity]
    assert _spy(strategy).planned_session == TODAY  # not planned: no switch while the park order is unknown


def test_an_unremovable_park_order_does_not_protect_a_sleeve_with_missing_shares(tmp_path: Path) -> None:
    broker, strategy = _setup(tmp_path)
    strategy.on_trading_iteration()
    broker.unseen = [strategy.create_order("SHV", 1, OrderSide.BUY, limit_price=D(90))]
    broker.ignores_cancel = True
    broker.positions = []

    _tick(broker, strategy)

    assert _stops(broker) == []


def test_each_order_says_why_it_is_sent(tmp_path: Path, caplog: pytest.LogCaptureFixture) -> None:
    broker, strategy = _setup(tmp_path)
    caplog.set_level("INFO")

    strategy.on_trading_iteration()  # entry
    strategy.on_trading_iteration()  # its stop
    quantity = f"{broker.quantity('UPRO'):.2f}"

    assert f"[spy] ENTRY BUY sent: buy {quantity} UPRO, limit 100.22" in caplog.text
    assert f"[spy] STOP ORDER sent: sell {quantity} UPRO if price falls to 98.01" in caplog.text

    _next_session(broker)
    strategy.parameters["adx_x3"] = 101  # now tier 2
    strategy.on_trading_iteration()

    assert f"[spy] SWITCH SELL sent: sell {quantity} UPRO, limit 99.79" in caplog.text


def test_a_stop_exit_the_stop_out_and_the_buyback_are_told_apart(tmp_path: Path, caplog: pytest.LogCaptureFixture) -> None:
    broker, strategy = _setup(tmp_path)
    strategy.on_trading_iteration()
    quantity = f"{broker.quantity('UPRO'):.2f}"
    caplog.set_level("INFO")
    broker.price("UPRO", D(95))  # already under the stop before one rests

    strategy.on_trading_iteration()
    _next_session(broker)
    strategy.on_trading_iteration()

    assert f"[spy] STOP EXIT sent: sell {quantity} UPRO, limit 94.80 (price already under stop 98.01)" in caplog.text
    assert f"[spy] STOPPED OUT: sold {quantity} UPRO at 94.99" in caplog.text
    assert "[spy] BUY-BACK sent: buy " in caplog.text
    assert "UPRO, limit 94.04" in caplog.text


@pytest.mark.parametrize(("hook", "word"), [("on_filled_order", "filled"), ("on_partially_filled_order", "partially filled")])
def test_a_fill_repeats_the_purpose_of_its_order(tmp_path: Path, caplog: pytest.LogCaptureFixture, hook: str, word: str) -> None:
    broker, strategy = _setup(tmp_path)
    strategy.on_trading_iteration()
    order = broker.submitted[0]
    caplog.set_level("INFO")

    getattr(strategy, hook)(None, order, D("100.010000"), D("1.5"), 1)

    assert f"[spy] ENTRY BUY {word}: buy 1.50 UPRO at 100.01" in caplog.text

    caplog.clear()
    strategy._purposes.clear()  # as after a restart
    getattr(strategy, hook)(None, order, D(100), D(1), 1)

    assert f"{word}: buy 1.00 UPRO at 100.00" in caplog.text
    assert "ENTRY BUY" not in caplog.text


def test_a_refused_order_is_not_announced_as_sent(tmp_path: Path, caplog: pytest.LogCaptureFixture) -> None:
    broker, strategy = _setup(tmp_path)
    broker.rejected = {"UPRO"}
    caplog.set_level("INFO")

    strategy.on_trading_iteration()

    assert "[spy] ENTRY BUY sent" not in caplog.text
    assert "[qqq] ENTRY BUY sent: buy " in caplog.text


def test_a_partly_filled_stop_is_not_logged_as_stopped_out(tmp_path: Path, caplog: pytest.LogCaptureFixture) -> None:
    broker, strategy = _protected(tmp_path)
    stop = _order(broker, _spy(strategy).stop_order_id)
    held = broker.quantity("UPRO")
    broker.partial = {"UPRO": D("0.5")}
    broker.price("UPRO", D(97))
    broker.process_orders()  # half of the stop fills
    broker.tracker.process_trade_event(stop, OrderEvent.CANCELED)
    caplog.set_level("INFO")

    strategy.on_trading_iteration()

    left = held - stop.filled_quantity
    assert f"[spy] STOP PARTLY FILLED: sold {stop.filled_quantity:.2f} UPRO at 96.99, {left:.2f} left" in caplog.text
    assert "STOPPED OUT" not in caplog.text
