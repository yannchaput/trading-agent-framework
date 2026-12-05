from __future__ import annotations

from collections.abc import Sequence
from dataclasses import replace
from datetime import UTC, date, timedelta
from decimal import ROUND_DOWN, ROUND_UP
from decimal import Decimal as D
from functools import partial
from pathlib import Path
from typing import Any

import pandas as pd
import pytest
from alpaca.data.timeframe import TimeFrameUnit
from tests.fakes import FakeBroker, FakeClock, FakeRegimeSource, bar_payload, et, make_alpaca_barset, make_alpaca_calendar, make_bars_frame

from trading_agent_framework.backtesting.data.alpaca import AlpacaBacktestData
from trading_agent_framework.backtesting.data.chunked import YearChunkedData
from trading_agent_framework.brokers.fees import TradingFeeFactory
from trading_agent_framework.config.env import BrokerKind, TradingMode
from trading_agent_framework.entities import AccountBalances, Asset, Order, OrderEvent, OrderSide, OrderType, Position, PositionSide, Quote
from trading_agent_framework.utils.errors import BrokerError
from trading_agent_strategies.fallout_defensive_swing_leveraged.agent_fallout_defensive_swing_leveraged import FalloutDefensiveSwingLeveragedStrategy
from trading_agent_strategies.fallout_defensive_swing_leveraged.rule import Mode, Sleeve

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
        clock.on_wait = self.process_orders

    def price(self, symbol: str, last: D) -> None:
        self.last_prices[symbol] = last
        self.quotes[symbol] = Quote(Asset(symbol), last - D("0.01"), last + D("0.01"), None, None, self.clock.now())

    def _submit_order(self, order: Order) -> Order:
        if order.asset.symbol in self.rejected:
            raise BrokerError("rejected")
        return super()._submit_order(order)

    def quantity(self, symbol: str) -> D:
        return next((p.quantity for p in self.positions if p.asset.symbol == symbol), D(0))

    def process_orders(self) -> None:
        for order in self.tracker.get_active_orders():
            symbol = order.asset.symbol
            if order.order_type is not OrderType.LIMIT or symbol in self.stuck:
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


def _setup(tmp_path: Path) -> tuple[FillingBroker, FalloutDefensiveSwingLeveragedStrategy]:
    broker = FillingBroker(FakeClock(et(2026, 11, 30, 9, 31)))
    strategy = FalloutDefensiveSwingLeveragedStrategy(broker, mode=TradingMode.PAPER, project_root=tmp_path, fees=TradingFeeFactory(BrokerKind.ALPACA))
    strategy.initialize()
    return broker, strategy


def _next_session(broker: FillingBroker) -> None:
    broker.fake_clock.advance(24 * 3600)


def _orders(broker: FillingBroker) -> list[tuple[OrderSide, str]]:
    return [(o.side, o.asset.symbol) for o in broker.submitted]


def test_initialize_ticks_every_minute_from_0931(tmp_path: Path) -> None:
    _, strategy = _setup(tmp_path)

    assert strategy.sleeptime == "1M"
    assert f"{strategy.iteration_start_time:%H:%M}" == "09:31"
    assert strategy.state_file().name == f"{NAME}_state_paper.json"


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
    assert "[spy] tier 3 (close 249.50, EMA100 " in caplog.text
    assert "MACD down) FRESH cash 0 -> want SHV" in caplog.text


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

    assert (len(broker.submitted), len(broker.bars_calls)) == (count, reads)


def test_today_s_partial_bar_is_not_read(tmp_path: Path) -> None:
    broker, strategy = _setup(tmp_path)
    frame = _daily(RISING)
    partial = frame.iloc[-1:].copy()
    partial.index = pd.DatetimeIndex([et(2026, 11, 30)], name="timestamp")
    broker.bar_frames["SPY"] = pd.concat([frame, partial])

    assert len(strategy._daily_frames(["SPY"])["SPY"]) == 299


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

    assert len(broker.submitted) == 2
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
    assert (seen["data_source"].func, seen["data_source"].keywords) == (YearChunkedData, {"inner": AlpacaBacktestData})
    assert seen["fees"] is strategy.fees and "warmup_trading_days" not in seen
    assert "warmup_trading_days" not in strategy.parameters  # the daily preload is the only warm-up
    assert strategy.resolved_window() == (et(2025, 1, 2), et(2026, 12, 4))
    assert strategy.parameters["budget"] == 10000 and strategy.parameters["weight"] == D("0.49")


class _AlpacaHistory:
    """Both Alpaca clients a backtest data source uses: weekday sessions and slowly rising bars within the requested range."""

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
        payload = [bar_payload(stamp.isoformat(), 100 + (stamp.date() - date(2025, 1, 1)).days * 0.1) for stamp in stamps]
        return make_alpaca_barset({symbol: payload for symbol in request_params.symbol_or_symbols})


def test_a_minute_backtest_reads_warmed_up_daily_bars_from_its_first_tick(tmp_path: Path) -> None:
    """The funds are not the benchmark: without the daily preload the data source would only have bars from the start."""
    placeholder = FakeBroker(FakeClock(et(2026, 11, 30, 9, 0)), strategy_name=NAME)
    strategy = FalloutDefensiveSwingLeveragedStrategy(placeholder, mode=TradingMode.BACKTESTING, project_root=tmp_path, fees=TradingFeeFactory(BrokerKind.ALPACA))
    strategy.regime_source = FakeRegimeSource()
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
    assert len(strategy._daily_frames(["QQQ"])["QQQ"]) == 300
