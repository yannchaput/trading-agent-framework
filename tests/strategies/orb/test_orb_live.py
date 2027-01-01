"""ORB on paper and live: whole days through the executor, on a fake Alpaca, with everything that can interrupt one."""

from __future__ import annotations

import dataclasses
import itertools
import json
import logging
import subprocess
import sys
import threading
from collections import Counter
from collections.abc import Callable, Iterator, Sequence
from datetime import UTC, date, datetime, time, timedelta
from decimal import Decimal as D
from pathlib import Path

import alpaca.data.models as alpaca_data_models
import pandas as pd
import pytest
from alpaca.data.enums import Adjustment, DataFeed
from alpaca.data.requests import StockBarsRequest
from tests.fakes import ET, FakeClock, FakeTradingClient, make_alpaca_calendar, make_api_error, make_session
from tests.strategies.common.all_stocks.all_stocks_helpers import daily_bars
from tests.strategies.orb.test_orb_desk import LiveBroker
from tests.strategies.orb.test_orb_strategy import DAY, DAYS, DOWN, UP, Market, _at, _wide

from trading_agent_framework.brokers.base import Broker
from trading_agent_framework.brokers.janus.broker import JanusBroker
from trading_agent_framework.brokers.janus.ledger import JanusLedger
from trading_agent_framework.config.env import TradingMode
from trading_agent_framework.entities.asset import Asset
from trading_agent_framework.entities.enums import ACTIVE_ORDER_STATUSES, OrderIntent, OrderSide, OrderStatus, OrderType, PositionSide
from trading_agent_framework.entities.order import Order
from trading_agent_framework.entities.position import Position
from trading_agent_framework.utils.clock import MarketSession
from trading_agent_framework.utils.errors import BacktestDataError, BrokerError, ConfigurationError, FatalStrategyError
from trading_agent_strategies.common.json_state import atomic_write_json
from trading_agent_strategies.common.opening import strategy as opening_strategy
from trading_agent_strategies.common.opening.bars import Pick
from trading_agent_strategies.common.opening.live_data import alpaca_data_feed, daily_frames, live_list, still_changing
from trading_agent_strategies.common.opening.lost_orders import SentOrder
from trading_agent_strategies.common.opening.state import OpeningState, encode_state, load_state, lock_state
from trading_agent_strategies.common.opening.trades import OpeningTrade
from trading_agent_strategies.orb import OrbStrategy, agent_orb
from trading_agent_strategies.orb.parameters import OrbParameters

NEXT_DAY = date(2016, 3, 16)
OPEN, CLOSED = OrderIntent.OPEN, OrderIntent.CLOSE
_ledgers: list[JanusLedger] = []  # opened by the running test
_processes: list[OrbStrategy] = []  # started by the running test, and not dead yet


class Killed(BaseException):
    """The process dies: nothing of the strategy runs after it."""


class ScriptedClock(FakeClock):
    """A clock on which things happen at given times, while the strategy waits."""

    def __init__(self, now: datetime, sessions: Sequence[MarketSession]) -> None:
        super().__init__(now, sessions)
        self.script: list[tuple[datetime, Callable[[], None]]] = []

    def at(self, moment: datetime, action: Callable[[], None]) -> None:
        self.script.append((moment, action))
        self.script.sort(key=lambda item: item[0])

    def wait(self, seconds: float, wake: threading.Event) -> None:
        if self.script and self.script[0][0] <= self.now() + timedelta(seconds=seconds):
            moment, action = self.script.pop(0)
            self.advance(max((moment - self.now()).total_seconds(), 0))
            action()
        else:
            super().wait(seconds, wake)


class LiveMarket(Market):
    """Alpaca's bars with the stocks' own daily ones, adjusted or as traded."""

    def __init__(self) -> None:
        super().__init__()
        self.daily: dict[str, pd.DataFrame] = {}
        self.before_request: Callable[[StockBarsRequest], None] = lambda request: None
        self.hidden_by: dict[str, str] = {}  # the stock beside which another one is left out of an answer

    def get_stock_bars(self, request_params: StockBarsRequest) -> alpaca_data_models.BarSet:
        self.before_request(request_params)
        if request_params.timeframe.value != "1Day":
            return super().get_stock_bars(request_params)
        self.requests.append(request_params)
        assert request_params.start is not None and request_params.end is not None
        first, last = (moment.replace(tzinfo=UTC).astimezone(ET).date() for moment in (request_params.start, request_params.end))
        if self.fails("1Day", first):
            raise RuntimeError("connection lost")
        columns = ["open", "high", "low", "close", "volume"]
        payload = {}
        for symbol in request_params.symbol_or_symbols:
            bars = self.daily.get(symbol)
            if self.hidden_by.get(symbol) in request_params.symbol_or_symbols:
                continue
            if bars is None or (bars := bars.loc[first.isoformat() : last.isoformat()]).empty:
                continue
            if request_params.adjustment is Adjustment.RAW:
                bars = bars.assign(close=bars["traded_close"], volume=bars["traded_volume"])
            payload[symbol] = [
                {"t": datetime.combine(stamp.date(), datetime.min.time(), ET).astimezone(UTC).isoformat(), "o": o, "h": h, "l": low, "c": c, "v": volume, "n": 10, "vw": c}
                for stamp, (o, h, low, c, volume) in zip(pd.DatetimeIndex(bars.index), bars[columns].itertuples(index=False, name=None), strict=True)
            ]
        return alpaca_data_models.BarSet(payload)

    def count(self, timeframe: str) -> int:
        return sum(request.timeframe.value == timeframe for request in self.requests)


class LiveDay:
    """The account, the market and the files that survive the strategy's process; `start` runs a new process."""

    def __init__(self, folder: Path, monkeypatch: pytest.MonkeyPatch, *, janus: bool = False, closes: dict[date, str] | None = None) -> None:
        self.folder, self.janus = folder, janus
        self.market = LiveMarket()
        self.market.daily = {"AAA": daily_bars(DAYS, 100.0), "BBB": _wide(daily_bars(DAYS, 50.0), 4.0)}
        closes = closes or {}
        self.sessions = [make_session(day, close_at=time.fromisoformat(closes.get(day, "16:00"))) for day in DAYS]
        self.last_day = DAY
        self.trading = FakeTradingClient()
        self.trading.calendar_response = [make_alpaca_calendar(day.isoformat(), close_at=closes.get(day, "16:00")) for day in DAYS]
        self.settings = OrbParameters()
        self.venue: LiveBroker | None = None
        self.sent: list[tuple[datetime, Order]] = []
        self.set_list("AAA", "BBB")
        monkeypatch.setattr("trading_agent_framework.brokers.alpaca.client.build_trading_client", lambda credentials: self.trading)
        monkeypatch.setattr(opening_strategy, "build_stock_data_client", lambda credentials: self.market)
        monkeypatch.setattr(opening_strategy, "default_output_dir", lambda: folder)
        monkeypatch.setenv("ALPACA_DATA_API_KEY", "key")
        monkeypatch.setenv("ALPACA_DATA_API_SECRET", "secret")
        monkeypatch.delenv("ALPACA_DATA_FEED", raising=False)

    def set_list(self, *symbols: str) -> None:
        (self.folder / "us_stock_universe_all.json").write_text(json.dumps({"date": "2016-03-01", "symbols": list(symbols)}))

    def breakouts(self, *days: date) -> None:
        """AAA is picked long at 101 and BBB short at 49 on each of these days."""
        for day in days:
            self.market.opening |= {("AAA", day): UP, ("BBB", day): DOWN}

    @property
    def broker(self) -> LiveBroker:
        assert self.venue is not None
        return self.venue

    @property
    def state(self) -> Path:
        return self.folder / "data" / "orb" / "orb_state_paper.json"

    def new_clock(self, at: datetime) -> None:
        """The clock of a new process, after the end of the last one."""
        end_processes()
        self.clock = ScriptedClock(at, [session for session in self.sessions if session.open.date() <= self.last_day])

    def start(self, at: datetime) -> OrbStrategy:
        """A new process at this time: the venue keeps its positions and orders, everything else is new."""
        self.new_clock(at)
        old, self.venue = self.venue, LiveBroker(self.clock)
        self.venue.last_prices = {"AAA": D(100), "BBB": D(50)}
        self.venue.account = dataclasses.replace(self.venue.account, cash=D(25000), buying_power=D(50000))
        if old is not None:
            self.venue.positions = old.positions
            known = {order.identifier: order for order in old.tracker.get_all_tracked_orders()} | old.remote_orders
            for order in known.values():
                # As `sync_open_orders` and `pull_order` read them: without an intent.
                copy = dataclasses.replace(order, intent=None, transactions=[], status=OrderStatus.NEW if order.status is OrderStatus.UNPROCESSED else order.status)
                if copy.status in ACTIVE_ORDER_STATUSES:
                    self.venue.orders_to_sync.append(copy)
                else:
                    self.venue.remote_orders[copy.identifier] = copy
            for order in old.submitted:  # those that ended are untracked
                if order.status in (OrderStatus.FILL, OrderStatus.CANCELED):
                    self.venue.remote_orders.setdefault(order.identifier, dataclasses.replace(order, intent=None, transactions=[]))
        venue = self.venue
        venue.pull_orders = lambda limit=100: [*venue.remote_orders.values(), *(order for order in venue.tracker.get_all_tracked_orders() if order.identifier not in venue.remote_orders)]
        submit = venue._submit_order

        def note(order: Order) -> Order:
            self.sent.append((self.clock.now(), order))
            return submit(order)

        self.venue._submit_order = note
        broker: Broker = self.venue
        if self.janus:
            config = self.folder / "janus.json"
            config.write_text(json.dumps({"strategies": [{"name": "orb", "budget": 25000, "allow_short": True}]}))
            _ledgers.append(JanusLedger(self.folder / "ledger.db"))
            broker = JanusBroker(self.venue, _ledgers[-1], config, lambda after: [])
        return self.launch(broker)

    def launch(self, broker: Broker) -> OrbStrategy:
        """The strategy's process on this broker."""
        self.strategy = OrbStrategy(broker, mode=TradingMode.PAPER, project_root=self.folder, settings=self.settings)
        self.strategy.run_id = "run"
        _processes.append(self.strategy)
        return self.strategy

    def run(self, at: datetime) -> None:
        self.start(at).executor.run()

    def run_until_killed(self, at: datetime, end: datetime) -> None:
        self.start(at)
        self.clock.at(end, self.kill)
        self.dies()

    def dies(self) -> None:
        """Run the process until something in the day kills it."""
        with pytest.raises(Killed):
            self.strategy.executor.run()

    def die_on_next_submit(self, *, listed: bool = True) -> None:
        """The next order is accepted and kills the process before the answer; `listed`: the broker shows it as open."""
        accept = self.broker._submit_order

        def die(order: Order) -> Order:
            accept(order)
            if listed:
                order.status = OrderStatus.NEW
                self.broker.remote_orders[order.identifier] = dataclasses.replace(order)
            self.kill()
            raise AssertionError

        self.broker._submit_order = die

    def kill(self) -> None:
        self.strategy.on_strategy_end = lambda: None  # a dead process ends nothing
        raise Killed

    # --- what the market does ---

    def order(self, symbol: str, intent: OrderIntent) -> Order:
        """The last stop order sent for the stock with this intent, as this process's venue follows it."""
        sent = [order for _, order in self.sent if order.asset.symbol == symbol and order.order_type is OrderType.STOP and order.intent is intent][-1]
        return self.broker.get_tracked_order(sent.identifier) or sent

    def fill(self, symbol: str, intent: OrderIntent = OPEN) -> None:
        order = self.order(symbol, intent)
        assert order.stop_price is not None
        self.broker.fill(order, order.stop_price)

    def fill_both_at(self, moment: datetime) -> None:
        self.clock.at(moment, lambda: self.fill("AAA"))
        self.clock.at(moment, lambda: self.fill("BBB"))

    def orders(self) -> list[tuple[str, str, OrderSide, OrderType]]:
        return [(f"{moment:%H:%M}", order.asset.symbol, order.side, order.order_type) for moment, order in self.sent]

    def markets(self) -> list[tuple[str, str]]:
        return [(f"{moment:%d %H:%M}", order.asset.symbol) for moment, order in self.sent if order.order_type is OrderType.MARKET]

    def entries(self) -> list[str]:
        return [order.asset.symbol for _, order in self.sent if order.intent is OPEN]


def end_processes() -> None:
    """What the system does when a process dies: its files are closed."""
    while _processes:
        if (lock := _processes.pop()._lock) is not None:
            lock.close()


@pytest.fixture
def day(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> LiveDay:
    day = LiveDay(tmp_path, monkeypatch)
    day.breakouts(DAY)
    return day


@pytest.fixture(params=["direct", "janus"])
def any_day(request: pytest.FixtureRequest, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> LiveDay:
    day = LiveDay(tmp_path, monkeypatch, janus=request.param == "janus")
    day.breakouts(DAY)
    return day


@pytest.fixture(autouse=True)
def _around_each_test(caplog: pytest.LogCaptureFixture) -> Iterator[None]:
    caplog.set_level(logging.INFO)
    yield
    end_processes()
    while _ledgers:
        _ledgers.pop().close()


def _logged(caplog: pytest.LogCaptureFixture, level: int = logging.ERROR) -> list[str]:
    return [record.getMessage() for record in caplog.records if record.levelno == level]


# --- a normal day ----------------------------------------------------------------------


@pytest.mark.parametrize(("minutes", "close", "exit_at"), [(1, "16:00", "15:59"), (5, "16:00", "15:55"), (1, "13:00", "12:59"), (5, "13:00", "12:55")])
def test_a_normal_day_from_the_opening_bars_to_the_exit(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, minutes: int, close: str, exit_at: str) -> None:
    day = LiveDay(tmp_path, monkeypatch, closes={DAY: close})
    day.breakouts(DAY)
    day.settings = OrbParameters(exit_minutes_before_close=minutes)
    day.start(_at(DAY, "08:00"))
    day.fill_both_at(_at(DAY, "09:50"))

    day.strategy.executor.run()

    assert day.orders() == [
        ("09:35", "AAA", OrderSide.BUY, OrderType.STOP),
        ("09:35", "BBB", OrderSide.SELL, OrderType.STOP),
        ("09:50", "AAA", OrderSide.SELL, OrderType.STOP),
        ("09:50", "BBB", OrderSide.BUY, OrderType.STOP),
        (exit_at, "AAA", OrderSide.SELL, OrderType.MARKET),
        (exit_at, "BBB", OrderSide.BUY, OrderType.MARKET),
    ]
    assert day.broker.positions == [] and day.strategy.desk.trades == {}


def test_a_backtest_exits_at_the_same_time_as_paper_and_live(tmp_path: Path) -> None:
    strategy = OrbStrategy(LiveBroker(FakeClock(_at(DAY, "08:00"))), mode=TradingMode.BACKTESTING, project_root=tmp_path)
    strategy.initialize()
    assert strategy.minutes_before_closing == 5


def test_an_exit_at_the_close_or_later_is_refused() -> None:
    with pytest.raises(ValueError, match="exit_minutes_before_close"):
        OrbParameters(exit_minutes_before_close=0)


def test_nothing_is_sent_on_a_holiday(day: LiveDay) -> None:
    holiday = [session for session in day.sessions if session.open.date() != DAY]
    day.sessions, day.last_day = holiday, NEXT_DAY
    day.breakouts(NEXT_DAY)
    day.run(_at(DAY, "08:00"))
    assert {moment.date() for moment, _ in day.sent} == {NEXT_DAY}


def test_a_refusal_by_janus_leaves_the_other_stocks_trading(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture) -> None:
    day = LiveDay(tmp_path, monkeypatch, janus=True)
    day.breakouts(DAY)
    day.start(_at(DAY, "08:00"))
    day.broker.positions = [Position(strategy_name="two", asset=Asset("AAA"), quantity=D(3), side=PositionSide.LONG, avg_fill_price=D(100))]  # another slice's
    day.strategy.executor.run()
    assert day.entries() == ["BBB"]
    assert any("Janus refused" in message and "AAA" in message for message in _logged(caplog))


# --- the data --------------------------------------------------------------------------


def _month_of(volumes: dict[str, tuple[float, float]]) -> LiveMarket:
    """Stocks with a dollar volume on the last session of February, and another one every other day."""
    market = LiveMarket()
    for symbol, (last_of_february, others) in volumes.items():
        bars = daily_bars(DAYS, 100.0, volume=others)
        bars.loc["2016-02-29", ["volume", "traded_volume"]] = last_of_february
        market.daily[symbol] = bars
    return market


@pytest.mark.parametrize("today", [date(2016, 3, 1), date(2016, 3, 17)])
def test_the_months_list_is_ranked_before_the_month_whatever_the_day(today: date) -> None:
    market = _month_of({"OLD": (9000.0, 1.0), "MID": (5000.0, 1.0), "NEW": (10.0, 1e6), "LOW": (20.0, 1.0)})
    market.daily["CHEAP"] = daily_bars(DAYS, 5.0, volume=1e9)  # the price must be above $5
    sessions = [make_session(day) for day in DAYS if day <= today]
    assert live_list(["CHEAP", "GONE", "LOW", "MID", "NEW", "OLD"], sessions, today, market, OrbParameters(universe_size=3)) == ["OLD", "MID", "LOW"]
    assert {request.end.date() for request in market.requests if request.end} == {date(2016, 3, 1)}  # midnight in New York is the next day in UTC


def test_the_daily_bars_are_the_last_100_sessions_as_adjusted_and_as_traded() -> None:
    days = [day.date() for day in pd.bdate_range(end=date(2016, 3, 14), periods=130)]
    market = LiveMarket()
    market.daily["AAA"] = daily_bars([*days, DAY], 100.0, volume=1000.0, split=4.0)
    [(ticker, frame)] = daily_frames(["AAA", "GONE"], [make_session(day) for day in days], market).items()
    assert (ticker, len(frame), frame.index[-1].date()) == ("AAA", 100, date(2016, 3, 14))
    assert frame.iloc[-1][["close", "volume", "traded_close", "traded_volume"]].to_list() == [25.0, 4000.0, 100.0, 1000.0]


def test_the_list_is_ranked_once_a_month(day: LiveDay) -> None:
    ranked_on: list[date] = []
    day.market.before_request = lambda request: ranked_on.append(request.start.date()) if request.timeframe.value == "1Day" and request.start else None
    day.run(_at(DAY, "08:00"))
    assert ranked_on.count(date(2016, 2, 29)) == 2  # adjusted and as traded
    day.last_day = NEXT_DAY
    day.run(_at(NEXT_DAY, "08:00"))
    assert ranked_on.count(date(2016, 2, 29)) == 2


def test_a_new_month_gets_its_own_list(day: LiveDay) -> None:
    first = date(2016, 4, 1)
    day.last_day = first
    new = daily_bars(DAYS, 100.0, volume=1.0)
    new.loc["2016-03-31", ["volume", "traded_volume"]] = 1e6
    day.market.daily["NEW"] = new
    day.set_list("AAA", "BBB", "NEW")
    day.settings = OrbParameters(universe_size=2)
    day.breakouts(first)
    day.start(_at(date(2016, 3, 31), "08:00"))
    lists: list[list[str]] = []
    for morning in (date(2016, 3, 31), first):
        day.clock.at(_at(morning, "09:00"), lambda: lists.append(json.loads(day.state.read_text())["month_list"]))
    day.strategy.executor.run()
    assert lists == [["AAA", "BBB"], ["NEW", "AAA"]]


def test_a_stock_alpaca_leaves_out_beside_another_one_is_asked_for_again() -> None:
    market = LiveMarket()
    market.daily = dict.fromkeys(["DD", "DOW"], daily_bars(DAYS, 100.0))
    market.hidden_by = {"DOW": "DD"}
    assert set(daily_frames(["DD", "DOW"], [make_session(day) for day in DAYS], market)) == {"DD", "DOW"}


def test_an_answer_without_any_daily_bar_is_a_failure() -> None:
    with pytest.raises(BacktestDataError, match="no daily bar"):
        daily_frames(["AAA"], [make_session(day) for day in DAYS], LiveMarket())


@pytest.mark.parametrize(("feed", "missing", "trades"), [("iex", 41, False), ("iex", 39, True), ("sip", 11, False), ("sip", 9, True)])
def test_a_day_with_too_few_opening_bars_is_not_traded(day: LiveDay, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture, feed: str, missing: int, trades: bool) -> None:
    monkeypatch.setenv("ALPACA_DATA_FEED", feed)
    quiet = [f"Q{number:02d}" for number in range(98)]
    day.market.daily |= dict.fromkeys(quiet, daily_bars(DAYS, 100.0))
    day.market.without_opening = {(symbol, DAY) for symbol in quiet[:missing]}
    day.set_list("AAA", "BBB", *quiet)
    day.run(_at(DAY, "08:00"))
    assert day.entries() == (["AAA", "BBB"] if trades else [])
    assert any("no trade today" in message for message in _logged(caplog)) is not trades
    assert {request.feed for request in day.market.requests if request.timeframe.value == "5Min"} == {DataFeed(feed)}
    assert {request.feed for request in day.market.requests if request.timeframe.value == "1Day"} == {DataFeed.SIP}


@pytest.mark.parametrize(("feed", "warnings"), [("iex", 1), ("sip", 0)])
def test_one_warning_says_that_iex_picks_differ_from_a_backtests(day: LiveDay, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture, feed: str, warnings: int) -> None:
    monkeypatch.setenv("ALPACA_DATA_FEED", feed)
    day.run(_at(DAY, "08:00"))
    assert len([message for message in _logged(caplog, logging.WARNING) if "IEX" in message and "backtest" in message]) == warnings
    assert len([message for message in _logged(caplog, logging.WARNING) if "account of its own" in message]) == 1


@pytest.mark.parametrize(("late", "entry"), [(12, "09:35:20"), (300, None)])
def test_late_opening_bars_are_read_again_for_at_most_30_seconds(day: LiveDay, late: int, entry: str | None) -> None:
    arrives = _at(DAY, "09:35") + timedelta(seconds=late)
    reads: list[datetime] = []

    def before(request: StockBarsRequest) -> None:
        if request.timeframe.value == "5Min" and request.start and request.start.date() == DAY:
            reads.append(day.clock.now())
            day.market.without_opening = set() if day.clock.now() >= arrives else {("AAA", DAY), ("BBB", DAY)}

    day.market.before_request = before
    day.run(_at(DAY, "08:00"))
    seconds = [(read - _at(DAY, "09:35")).total_seconds() for read in reads]
    # 15 is the first complete answer, 20 the one that confirms that nothing more comes; the last one, for the log, is at the close.
    assert seconds == ([0, 5, 10, 15, 20, 385 * 60] if entry else [0, 5, 10, 15, 20, 25, 30])
    assert [f"{moment:%H:%M:%S}" for moment, _ in day.sent] == ([entry, entry] if entry else [])


@pytest.mark.parametrize(("grows_for", "entry", "changing"), [(12, "09:35:20", 0), (300, "09:35:30", 1)])
def test_the_opening_bars_are_read_until_they_stop_changing(day: LiveDay, caplog: pytest.LogCaptureFixture, grows_for: int, entry: str, changing: int) -> None:
    """Every stock is there from the first reading, but AAA's bar still grows."""
    reads = 0

    def before(request: StockBarsRequest) -> None:
        nonlocal reads
        if request.timeframe.value == "5Min" and request.start and request.start.date() == DAY:
            reads += 1
            open_, high, low, close, volume = UP
            growing = day.clock.now() < _at(DAY, "09:35") + timedelta(seconds=grows_for)
            day.market.opening["AAA", DAY] = (open_, high, low, close, volume - 100 + reads) if growing else UP

    day.market.before_request = before
    day.run(_at(DAY, "08:00"))
    assert [f"{moment:%H:%M:%S}" for moment, _ in day.sent] == [entry, entry]
    took = entry.removeprefix("09:35:")
    assert any(f"opening bars read for {took} s" in message and f"{changing} stocks still changed" in message for message in _logged(caplog, logging.INFO))


def _today_as(day: LiveDay, bar: Callable[[], tuple[float, float, float, float, float]]) -> list[tuple[str, set[str]]]:
    """AAA's opening bar of today is what `bar` says at each reading; returns the list of these readings, which grows."""
    reads: list[tuple[str, set[str]]] = []

    def before(request: StockBarsRequest) -> None:
        if request.timeframe.value == "5Min" and request.start and request.start.date() == DAY:
            reads.append((f"{day.clock.now():%H:%M:%S}", set(request.symbol_or_symbols)))
            day.market.opening["AAA", DAY] = bar()

    day.market.before_request = before
    return reads


UNFINISHED = (100.0, 100.5, 99.5, 100.2, 2500.0)  # UP without its last minute


@pytest.mark.parametrize(("late", "entry", "changes"), [(7, "09:35:15", "0, 1, 0"), (12, "09:35:20", "0, 0, 1, 0")])
def test_two_equal_readings_before_0935_15_may_both_be_unfinished(day: LiveDay, caplog: pytest.LogCaptureFixture, late: int, entry: str, changes: str) -> None:
    """The last minute comes late for every stock: until then the readings are equal, and wrong."""
    _today_as(day, lambda: UP if day.clock.now() >= _at(DAY, "09:35") + timedelta(seconds=late) else UNFINISHED)
    day.run(_at(DAY, "08:00"))
    assert [(f"{moment:%H:%M:%S}", order.stop_price) for moment, order in day.sent] == [(entry, D(101)), (entry, D(49))]
    assert any(f"changed at each reading: {changes}" in message for message in _logged(caplog, logging.INFO))


def test_a_start_after_0935_15_needs_two_readings_only(day: LiveDay) -> None:
    reads = _today_as(day, lambda: UP)
    day.run(_at(DAY, "09:37"))
    assert [moment for moment, _ in reads] == ["09:37:00", "09:37:05", "16:00:00"]


@pytest.mark.parametrize("changed", [True, False])
def test_the_picks_bars_are_read_once_more_after_the_close_for_the_log_only(day: LiveDay, caplog: pytest.LogCaptureFixture, changed: bool) -> None:
    day.set_list("AAA", "BBB", "QQQ")
    day.settings = OrbParameters(max_missing_iex=0.5)
    later = (100.0, 101.5, 99.5, 100.8, 3000.0)
    reads = _today_as(day, lambda: later if changed and day.clock.now() >= _at(DAY, "09:35:30") else UP)
    day.run(_at(DAY, "08:00"))
    assert [read for read in reads if read[0] > "09:35:59"] == [("16:00:00", {"AAA", "BBB"})]
    assert [order.stop_price for _, order in day.sent] == [D(101), D(49)] and day.broker.canceled[0].stop_price == D(101)
    told = [message for message in _logged(caplog, logging.WARNING if changed else logging.INFO) if "since the entries" in message]
    assert len(told) == 1 and f"{int(changed)} of 2" in told[0]
    assert ("AAA high 101.0 -> 101.5, low 99.5 -> 99.5" in told[0]) is changed


@pytest.mark.parametrize(("error", "waits"), [(RuntimeError("connection lost"), []), (make_api_error(429), [60.0])], ids=["failure", "too many requests"])
def test_a_failed_reading_for_the_log_is_one_line(day: LiveDay, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture, error: Exception, waits: list[float]) -> None:
    """After the close, too many requests may be waited out once: no order is pending any more."""
    waited: list[float] = []
    monkeypatch.setattr("trading_agent_strategies.common.all_stocks.intraday.sleep", waited.append)

    def bar() -> tuple[float, float, float, float, float]:
        if day.clock.now() >= _at(DAY, "16:00"):
            raise error
        return UP

    reads = _today_as(day, bar)
    day.run(_at(DAY, "08:00"))
    assert waited == waits and len([moment for moment, _ in reads if moment >= "09:36:00"]) == 1 + len(waits)
    assert len([message for message in _logged(caplog, logging.WARNING) if "since the entries" in message]) == 1
    assert _logged(caplog) == [] and day.entries() == ["AAA", "BBB"]


def test_the_reading_for_the_log_follows_an_early_close(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    day = LiveDay(tmp_path, monkeypatch, closes={DAY: "13:00"})
    day.breakouts(DAY)
    reads = _today_as(day, lambda: UP)
    day.run(_at(DAY, "08:00"))
    assert [moment for moment, _ in reads if moment > "09:35:59"] == ["13:00:00"]


def test_no_reading_for_the_log_without_a_pick(day: LiveDay) -> None:
    day.market.opening["BBB", DAY] = (50.0, 50.2, 49.0, 50.0, 2000.0)  # neither up nor down
    reads = _today_as(day, lambda: (100.0, 101.0, 99.5, 100.0, 3000.0))
    day.run(_at(DAY, "08:00"))
    assert day.sent == [] and reads and max(moment for moment, _ in reads) == "09:35:15"


def test_no_reading_for_the_log_after_a_restart(day: LiveDay) -> None:
    reads = _today_as(day, lambda: UP)
    day.run_until_killed(_at(DAY, "08:00"), _at(DAY, "10:30"))
    day.run(_at(DAY, "11:00"))
    assert max(moment for moment, _ in reads) == "09:35:15"


def test_the_bars_of_a_day_without_its_last_hook_are_not_compared_the_next_day(day: LiveDay, caplog: pytest.LogCaptureFixture) -> None:
    """The machine sleeps from the afternoon to the next one: the second day has no selection, only a close."""
    day.last_day = NEXT_DAY
    day.start(_at(DAY, "08:00"))
    day.clock.at(_at(DAY, "15:30"), lambda: day.clock.advance((_at(NEXT_DAY, "11:00") - day.clock.now()).total_seconds()))
    day.strategy.executor.run()
    assert day.clock.now() >= _at(NEXT_DAY, "16:00")
    assert not [record for record in caplog.records if "since the entries" in record.getMessage()]


@pytest.mark.parametrize("place", [1, 2, 3, 4], ids=["high", "low", "close", "volume"])
def test_a_change_of_one_figure_is_a_change(place: int) -> None:
    columns = ["open", "high", "low", "close", "volume"]
    other = list(UP)
    other[place] += 0.5
    before = {Asset("AAA"): pd.DataFrame([UP], columns=columns), Asset("BBB"): pd.DataFrame([DOWN], columns=columns)}
    assert still_changing(before, before) == 0
    assert still_changing(before, before | {Asset("AAA"): pd.DataFrame([other], columns=columns)}) == 1
    assert still_changing({}, before) == still_changing(before, {}) == 2


def test_opening_bars_that_are_all_late_are_waited_for(day: LiveDay) -> None:
    """Without a bar for 100 stocks a past day is a failed answer; today, five seconds after 09:35, it is only early."""
    many = [f"Q{number:03d}" for number in range(100)]
    day.market.daily |= dict.fromkeys(many, daily_bars(DAYS, 100.0))
    day.set_list("AAA", "BBB", *many)
    late = {(symbol, DAY) for symbol in ("AAA", "BBB", *many)}
    day.market.without_opening = late
    day.start(_at(DAY, "08:00"))
    day.clock.at(_at(DAY, "09:35") + timedelta(seconds=8), late.clear)
    day.strategy.executor.run()
    assert [f"{moment:%H:%M:%S}" for moment, _ in day.sent] == ["09:35:15", "09:35:15"]


def test_the_opening_bars_of_today_are_not_kept_on_disk(day: LiveDay) -> None:
    day.run(_at(DAY, "08:00"))
    files = {path.stem for path in (day.folder / "cache" / "intraday" / "live" / "iex").rglob("*.parquet")}
    assert len(files) == 14 and max(files) == "2016-03-14"


def test_a_past_day_without_any_opening_bar_is_an_outage_not_a_quiet_day(day: LiveDay, caplog: pytest.LogCaptureFixture) -> None:
    many = [f"Q{number:03d}" for number in range(100)]
    day.market.daily |= dict.fromkeys(many, daily_bars(DAYS, 100.0))
    day.set_list("AAA", "BBB", *many)
    lost = {(symbol, date(2016, 3, 14)) for symbol in ("AAA", "BBB", *many)}
    day.market.without_opening = lost
    day.start(_at(DAY, "08:00"))
    day.clock.at(_at(DAY, "09:00"), lost.clear)
    day.strategy.executor.run()
    assert any("2016-03-14" in message for message in _logged(caplog)) is False  # logged with its traceback by the executor
    assert any("before_market_opens failed" in message for message in _logged(caplog))
    assert day.entries() == ["AAA", "BBB"]  # read again at 09:35


def test_yesterday_is_a_past_day_for_a_process_that_runs_for_days(day: LiveDay) -> None:
    many = [f"Q{number:03d}" for number in range(100)]
    day.market.daily |= dict.fromkeys(many, daily_bars(DAYS, 100.0))
    day.set_list("AAA", "BBB", *many)
    day.last_day = NEXT_DAY
    day.breakouts(NEXT_DAY)
    day.start(_at(DAY, "08:00"))
    lost = {(symbol, DAY) for symbol in ("AAA", "BBB", *many)}
    day.clock.at(_at(NEXT_DAY, "08:00"), lambda: setattr(day.market, "without_opening", lost))
    day.clock.at(_at(NEXT_DAY, "09:00"), lost.clear)
    day.strategy.executor.run()
    [kept] = (day.folder / "cache" / "intraday" / "live" / "iex").rglob(f"{DAY}.parquet")
    assert pd.read_parquet(kept)["volume"].notna().any()


def test_a_batch_without_any_answer_is_asked_for_again() -> None:
    """The second batch comes back empty once: its stocks must not be missing for a month."""
    symbols = [f"S{number:03d}" for number in range(200)]
    market = LiveMarket()
    asked: list[bool] = []

    def before(request: StockBarsRequest) -> None:
        asked.append(symbols[-1] in request.symbol_or_symbols)
        first_time = asked[-1] and sum(asked) <= 2  # the adjusted and the traded bars
        market.daily = {} if first_time else dict.fromkeys(symbols, daily_bars(DAYS, 100.0))

    market.before_request = before
    assert set(daily_frames(symbols, [make_session(day) for day in DAYS], market)) == set(symbols)


@pytest.mark.parametrize(("listed", "missing", "fails"), [(150, 150, True), (150, 149, False), (99, 99, False)])
def test_stocks_without_daily_bars_are_reported_and_a_whole_batch_is_an_outage(caplog: pytest.LogCaptureFixture, listed: int, missing: int, fails: bool) -> None:
    # The first batch of 150 has its bars, the second lacks `missing` of its stocks.
    symbols = [f"S{number:03d}" for number in range(150 + listed)]
    market = LiveMarket()
    market.daily = dict.fromkeys([*symbols[:150], *symbols[150 + missing :]], daily_bars(DAYS, 100.0))
    sessions = [make_session(day) for day in DAYS]
    if fails:
        with pytest.raises(BacktestDataError, match="150 stocks"):
            live_list(symbols, sessions, DAY, market, OrbParameters())
        return
    assert len(live_list(symbols, sessions, DAY, market, OrbParameters())) == len(market.daily)
    assert any(f"no daily bar for {missing} of {len(symbols)} stocks" in message for message in _logged(caplog, logging.WARNING))


@pytest.mark.parametrize("known", [True, False], ids=["Alpaca has the split", "no split"])
def test_a_split_effective_today_is_read_from_the_adjusted_bars(day: LiveDay, monkeypatch: pytest.MonkeyPatch, known: bool) -> None:
    """A 4-for-1 split this morning: Alpaca's bars through yesterday are already adjusted for it, what was traded is not."""
    if known:
        day.market.daily["AAA"] = _wide(daily_bars(DAYS, 400.0, volume=250.0, split=4.0), 1.0)
        day.market.opening |= {("AAA", past): (400.0, 404.0, 396.0, 400.0, 250.0) for past in DAYS if past < DAY}
    seen: list[dict[str, agent_orb.Candidate]] = []
    select = agent_orb.select
    monkeypatch.setattr(agent_orb, "select", lambda candidates, *args: (seen.append(dict(candidates)), select(candidates, *args))[1])
    day.run(_at(DAY, "08:00"))
    assert (seen[0]["AAA"].relative_volume, seen[0]["AAA"].atr) == pytest.approx((3.0, 2.0))


def test_the_previous_day_of_a_live_morning_is_the_last_session_before_it(day: LiveDay, monkeypatch: pytest.MonkeyPatch) -> None:
    seen: list[date] = []
    choose = OrbStrategy.choose
    monkeypatch.setattr(OrbStrategy, "choose", lambda self, candidates, previous_day: (seen.append(previous_day), choose(self, candidates, previous_day))[1])
    day.run(_at(DAY, "08:00"))
    assert seen == [DAYS[DAYS.index(DAY) - 1]]


# --- late starts -----------------------------------------------------------------------


def test_a_first_start_at_11_enters_nothing_and_downloads_nothing(day: LiveDay, caplog: pytest.LogCaptureFixture) -> None:
    day.run(_at(DAY, "11:00"))
    assert day.sent == [] and day.market.requests == []
    assert len([message for message in _logged(caplog, logging.WARNING) if "no entry today" in message]) == 1


def test_a_start_at_0937_still_trades(day: LiveDay) -> None:
    day.run(_at(DAY, "09:37"))
    assert day.entries() == ["AAA", "BBB"]


def test_a_preparation_that_ends_after_the_deadline_enters_nothing(day: LiveDay) -> None:
    def slow(request: StockBarsRequest) -> None:
        day.clock.advance(20)

    day.market.before_request = slow
    day.run(_at(DAY, "09:37"))
    assert day.market.requests and day.sent == []


def test_no_entry_leaves_at_or_after_the_deadline(day: LiveDay) -> None:
    day.start(_at(DAY, "08:00"))
    shortable = day.broker.is_shortable
    accepted = day.broker._submit_order

    def slow(order: Order) -> Order:
        day.clock.advance((_at(DAY, "09:40") - day.clock.now()).total_seconds())
        return accepted(order)

    day.broker._submit_order = slow
    day.broker.is_shortable = lambda symbol: shortable(symbol)
    day.strategy.executor.run()
    assert day.entries() == ["AAA"]


def test_a_failed_download_before_the_open_is_tried_again_at_0935(day: LiveDay) -> None:
    day.start(_at(DAY, "08:00"))
    day.market.fails = lambda timeframe, asked: day.clock.now() < _at(DAY, "09:35")
    day.strategy.executor.run()
    assert day.entries() == ["AAA", "BBB"]


@pytest.mark.parametrize(("start", "tries"), [("08:00", ["08:30", "08:31", "08:32", "08:33", "08:34", "09:35"]), ("09:28", ["09:28", "09:29", "09:35"])])
def test_a_failed_preparation_is_tried_again_a_few_times_before_the_open(day: LiveDay, start: str, tries: list[str]) -> None:
    day.start(_at(DAY, start))
    seen: list[str] = []

    def fails(timeframe: str, asked: date) -> bool:
        seen.append(f"{day.clock.now():%H:%M}")
        return day.clock.now() < _at(DAY, "09:35")

    day.market.fails = fails
    day.strategy.executor.run()
    assert [moment for moment in dict.fromkeys(seen) if moment <= "09:35"] == tries
    assert day.entries() == ["AAA", "BBB"]


def test_a_preparation_that_works_the_second_time_is_not_done_again(day: LiveDay, caplog: pytest.LogCaptureFixture) -> None:
    day.start(_at(DAY, "08:00"))
    day.market.fails = lambda timeframe, asked: day.clock.now() < _at(DAY, "08:31")
    day.strategy.executor.run()
    assert len([message for message in _logged(caplog, logging.INFO) if "ready: 2 stocks" in message]) == 1
    assert _logged(caplog) == [] and day.entries() == ["AAA", "BBB"]


def test_a_stop_during_the_tries_ends_them(day: LiveDay) -> None:
    day.start(_at(DAY, "08:00"))
    seen: list[datetime] = []
    day.market.fails = lambda timeframe, asked: seen.append(day.clock.now()) is None
    day.clock.at(_at(DAY, "08:30") + timedelta(seconds=30), day.strategy.stop)
    day.strategy.executor.run()
    assert set(seen) == {_at(DAY, "08:30")}


def test_a_failed_selection_is_tried_again_until_the_deadline(day: LiveDay) -> None:
    day.start(_at(DAY, "08:00"))
    day.market.fails = lambda timeframe, asked: _at(DAY, "09:35") <= day.clock.now() < _at(DAY, "09:37")
    day.strategy.executor.run()
    assert [f"{moment:%H:%M}" for moment, _ in day.sent] == ["09:37", "09:37"]


# --- the state file --------------------------------------------------------------------


def _full_state() -> OpeningState:
    now = _at(DAY, "09:35")
    trade = OpeningTrade(
        symbol="AAA",
        side=PositionSide.LONG,
        entry_level=D("101"),
        stop_price=D("100.80"),
        quantity=D(12),
        entry_order_id="e1",
        stop_order_id="s2",
        entered=D(12),
        entry_price=D("101.013333333333333333"),
        exits={"s1": (D(3), D("302.40")), "s2": (D(0), D(0))},
        exit_reason="close",
        close_refusals=1,
        skip_passes=1,
        day=DAY,
    )
    waiting = OpeningTrade(symbol="CCC", side=PositionSide.SHORT, entry_level=D(9), stop_price=D("9.1"), quantity=D(5), entry_order_id="e3", entry_type=OrderType.LIMIT, day=DAY)
    entry = Order("orb", Asset("BBB"), OrderSide.SELL, order_type=OrderType.STOP, quantity=D(24), stop_price=D(49), intent=OPEN, client_order_id="orb:b1", identifier="b1")
    close = Order("orb", Asset("DDD"), OrderSide.SELL, quantity=D(2), intent=CLOSED, client_order_id="orb:d1", identifier="d1")
    pick = Pick("BBB", PositionSide.SHORT, D(49), D("49.80"), D(24), 2.5, 8.0)
    limit = Order("orb", Asset("EEE"), OrderSide.SELL, order_type=OrderType.LIMIT, quantity=D(7), limit_price=D("20.01"), intent=OPEN, client_order_id="orb:l1", identifier="l1")
    limit_pick = Pick("EEE", PositionSide.SHORT, D("20.01"), D("20.50"), D(7), 6.0, 3.0, OrderType.LIMIT)
    return OpeningState(
        day=DAY,
        month="2016-03",
        month_list=["BBB", "AAA"],
        trades={"AAA": trade, "CCC": waiting},
        sent=[SentOrder(entry, now, pick), SentOrder(close, now, None), SentOrder(limit, now, limit_pick)],
        cancelled_at={"s1": now},
    )


def test_the_state_survives_the_file(day: LiveDay) -> None:
    day.start(_at(DAY, "08:00"))
    state = _full_state()
    assert atomic_write_json(day.state, encode_state(state), log=day.strategy._log)
    loaded = load_state(day.state, "orb")
    assert dataclasses.replace(loaded, sent=[]) == dataclasses.replace(state, sent=[])
    assert [dataclasses.asdict(sent.order) for sent in loaded.sent] == [dataclasses.asdict(sent.order) for sent in state.sent]
    assert [(sent.at, sent.pick) for sent in loaded.sent] == [(sent.at, sent.pick) for sent in state.sent]
    assert json.loads(day.state.read_text())["trades"]["AAA"]["entry_price"] == "101.013333333333333333"  # text: a number would lose digits


def _without(field: str) -> Callable[[str], str]:
    def damage(text: str) -> str:
        saved = json.loads(text)
        del saved["trades"]["AAA"][field]
        return json.dumps(saved)

    return damage


@pytest.mark.parametrize(
    "damage",
    [
        lambda text: "",
        lambda text: text[:50],
        lambda text: "[]",
        lambda text: text.replace('"version": 2', '"version": 99'),
        lambda text: text.replace('"version": 2', '"version": 1'),
        lambda text: text.replace("100.80", "a lot"),
        _without("day"),
        _without("quantity"),
    ],
    ids=["empty", "cut", "not an object", "another version", "the version before", "not a number", "no day", "no quantity"],
)
def test_an_unreadable_state_stops_the_start_and_is_left_as_it_is(day: LiveDay, damage: Callable[[str], str]) -> None:
    day.start(_at(DAY, "08:00"))
    atomic_write_json(day.state, encode_state(_full_state()), log=day.strategy._log)
    damaged = damage(day.state.read_text())
    day.state.write_text(damaged)
    with pytest.raises(FatalStrategyError, match="orb_state_paper.json") as failure:
        day.strategy.executor.run()
    assert "account" in str(failure.value)
    assert day.sent == [] and day.state.read_text() == damaged


def _trade_open_at(day: LiveDay, killed_at: str) -> None:
    """AAA is held, 12 shares long, when the process dies."""
    day.start(_at(DAY, "08:00"))
    day.clock.at(_at(DAY, "09:50"), lambda: day.fill("AAA"))
    day.clock.at(_at(DAY, killed_at), day.kill)
    day.dies()


@pytest.mark.parametrize("why", ["no data key", "ctrl-c"])
def test_a_start_that_fails_names_the_trades_still_open(day: LiveDay, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture, why: str) -> None:
    _trade_open_at(day, "10:30")
    day.start(_at(DAY, "11:00"))
    caplog.clear()
    if why == "no data key":
        monkeypatch.delenv("ALPACA_DATA_API_KEY")
        with pytest.raises(ConfigurationError, match="ALPACA_DATA_API_KEY"):
            day.strategy.executor.run()
    else:
        monkeypatch.setattr(day.strategy, "get_positions", _interrupt)
        day.strategy.executor.run()
    assert any("AAA" in message and "12 shares long" in message and "orb did not start" in message for message in _logged(caplog))
    lock_state(day.state, "orb").close()  # free again


def _cannot_short(day: LiveDay, monkeypatch: pytest.MonkeyPatch, how: str) -> None:
    """The account may not short any more, or nobody can tell."""

    def check() -> str:
        if how == "failed check":
            raise BrokerError("the account cannot be read")
        return "the account cannot be read by short sellers"

    monkeypatch.setattr(day.broker, "shorting_problem", check)


@pytest.mark.parametrize("how", ["obstacle", "failed check"])
def test_open_trades_are_managed_and_closed_without_shorting_but_nothing_is_entered(day: LiveDay, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture, how: str) -> None:
    _trade_open_at(day, "10:30")
    day.sent.clear()
    day.last_day = NEXT_DAY
    day.breakouts(NEXT_DAY)
    day.start(_at(DAY, "11:00"))
    _cannot_short(day, monkeypatch, how)
    caplog.clear()
    day.strategy.executor.run()
    assert day.markets() == [("15 15:55", "AAA")] and day.broker.positions == []
    assert day.entries() == []  # not on the next day either
    assert len([message for message in _logged(caplog) if "the account cannot be read" in message]) == 2  # once a day


@pytest.mark.parametrize(("started", "entered"), [((DAY, "11:00"), ["AAA", "BBB"]), ((NEXT_DAY, "08:00"), [])], ids=["the day before", "the same day"])
def test_entries_start_again_the_day_after_a_start_without_shorting(
    day: LiveDay, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture, started: tuple[date, str], entered: list[str]
) -> None:
    """The obstacle is gone at 09:00 of the next day."""
    _trade_open_at(day, "10:30")
    day.sent.clear()
    day.last_day = NEXT_DAY
    day.breakouts(NEXT_DAY)
    day.start(_at(*started))
    _cannot_short(day, monkeypatch, "failed check")
    day.clock.at(_at(NEXT_DAY, "09:00"), lambda: monkeypatch.setattr(day.broker, "shorting_problem", lambda: None))
    caplog.clear()
    day.strategy.executor.run()
    assert day.entries() == entered
    assert len([message for message in _logged(caplog) if "the account cannot be read" in message]) == 1


def test_an_order_without_an_answer_is_followed_without_shorting(day: LiveDay, monkeypatch: pytest.MonkeyPatch) -> None:
    """The process died while it sent an entry, which was accepted and has filled since: no trade is saved, only the order."""
    day.start(_at(DAY, "08:00"))
    day.die_on_next_submit(listed=False)
    day.dies()
    day.fill("AAA")
    day.sent.clear()
    day.start(_at(DAY, "09:36"))
    _cannot_short(day, monkeypatch, "obstacle")
    day.strategy.executor.run()
    assert day.orders() == [("09:36", "AAA", OrderSide.SELL, OrderType.STOP), ("15:55", "AAA", OrderSide.SELL, OrderType.MARKET)]
    assert day.broker.positions == []


@pytest.mark.parametrize(("how", "error"), [("obstacle", FatalStrategyError), ("failed check", BrokerError)])
def test_without_open_trades_a_broker_that_cannot_short_is_refused(day: LiveDay, monkeypatch: pytest.MonkeyPatch, how: str, error: type[Exception]) -> None:
    day.start(_at(DAY, "08:00"))
    _cannot_short(day, monkeypatch, how)
    with pytest.raises(error, match="the account cannot be read"):
        day.strategy.executor.run()
    assert day.sent == []


def test_a_start_goes_on_when_the_positions_cannot_be_read(day: LiveDay, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture) -> None:
    _trade_open_at(day, "10:30")
    day.start(_at(DAY, "11:00"))
    read = day.broker.pull_positions

    def busy() -> list[Position]:
        raise BrokerError("503")

    monkeypatch.setattr(day.broker, "pull_positions", busy)
    day.clock.at(_at(DAY, "12:00"), lambda: monkeypatch.setattr(day.broker, "pull_positions", read))
    day.strategy.executor.run()
    assert any("503" in message for message in _logged(caplog, logging.WARNING))
    assert day.markets() == [("15 15:55", "AAA")] and day.broker.positions == []


def test_a_second_process_is_refused_until_the_first_one_dies(day: LiveDay) -> None:
    first = day.start(_at(DAY, "08:00"))
    first.initialize()
    second = OrbStrategy(day.broker, mode=TradingMode.PAPER, project_root=day.folder, settings=day.settings)
    with pytest.raises(FatalStrategyError, match="another orb process"):
        second.initialize()
    end_processes()
    second.initialize()
    assert second._lock is not None
    second._lock.close()


def test_the_lock_goes_with_a_process_that_is_killed(tmp_path: Path) -> None:
    path = tmp_path / "orb_state_paper.json"
    code = f"from pathlib import Path; from trading_agent_strategies.common.opening.state import lock_state; lock = lock_state(Path({str(path)!r}), 'orb'); print('locked', flush=True); input()"
    with subprocess.Popen([sys.executable, "-c", code], stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True) as other:
        assert other.stdout is not None and other.stdout.readline() == "locked\n"
        with pytest.raises(FatalStrategyError, match="another orb process"):
            lock_state(path, "orb")
        other.kill()
    lock_state(path, "orb").close()


def test_a_backtest_beside_a_paper_run_needs_no_lock(day: LiveDay) -> None:
    day.start(_at(DAY, "08:00")).initialize()
    OrbStrategy(day.broker, mode=TradingMode.BACKTESTING, project_root=day.folder).initialize()


def test_an_entry_without_an_answer_keeps_its_intent_after_a_restart(any_day: LiveDay, caplog: pytest.LogCaptureFixture) -> None:
    """The order is known from `sent` only: no trade was saved for it yet."""
    day = any_day
    day.start(_at(DAY, "08:00"))
    day.die_on_next_submit()
    day.dies()
    strategy = day.start(_at(DAY, "09:36"))
    strategy.broker.sync_open_orders()
    caplog.clear()
    strategy.initialize()
    assert [(order.asset.symbol, order.intent) for order in strategy.broker.tracker.get_active_orders()] == [("AAA", OPEN)]
    assert _logged(caplog) == []


def test_a_state_file_that_cannot_be_written_is_told_to_the_caller(day: LiveDay, caplog: pytest.LogCaptureFixture) -> None:
    day.start(_at(DAY, "08:00"))

    def a_folder_in_its_place() -> None:
        day.state.unlink()
        (day.state / "in the way").mkdir(parents=True)

    day.clock.at(_at(DAY, "09:34"), a_folder_in_its_place)
    day.strategy.executor.run()
    assert day.sent == []
    assert any("state file cannot be written" in message and "no entry" in message for message in _logged(caplog))


def test_an_order_is_in_the_file_before_the_broker_gets_it(day: LiveDay) -> None:
    day.start(_at(DAY, "08:00"))
    known: list[bool] = []
    accept = day.broker._submit_order

    def look(order: Order) -> Order:
        known.append(order.client_order_id in day.state.read_text())
        return accept(order)

    day.broker._submit_order = look
    day.fill_both_at(_at(DAY, "09:50"))
    day.strategy.executor.run()
    assert known == [True] * 6


def test_without_a_state_file_no_entry_is_sent_but_the_closes_are(day: LiveDay, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture) -> None:
    day.last_day = NEXT_DAY
    day.breakouts(NEXT_DAY)
    day.start(_at(DAY, "08:00"))
    day.fill_both_at(_at(DAY, "09:50"))
    day.clock.at(_at(DAY, "12:00"), lambda: monkeypatch.setattr(opening_strategy, "atomic_write_json", lambda *args, **kwargs: False))
    day.strategy.executor.run()
    assert day.markets() == [("15 15:55", "AAA"), ("15 15:55", "BBB")]
    assert day.entries() == ["AAA", "BBB"]  # of the first day only
    assert any("state" in message and "no entry" in message for message in _logged(caplog))


def test_the_state_is_written_only_when_it_changed(day: LiveDay, monkeypatch: pytest.MonkeyPatch) -> None:
    written: list[str] = []

    def note(path: Path, payload: dict[str, object], **kwargs: object) -> bool:
        written.append(json.dumps(payload, default=str))
        return True

    monkeypatch.setattr(opening_strategy, "atomic_write_json", note)
    day.start(_at(DAY, "08:00"))
    day.fill_both_at(_at(DAY, "09:50"))
    day.strategy.executor.run()
    assert len(written) < 40 and all(one != other for one, other in itertools.pairwise(written))


def test_a_full_disk_is_told_once_until_saving_works_again(day: LiveDay, caplog: pytest.LogCaptureFixture) -> None:
    day.start(_at(DAY, "08:00"))
    folder = day.state.parent

    def full(at: str, until: str) -> None:
        # The folder refuses new files, as a full disk does.
        day.clock.at(_at(DAY, at), lambda: folder.chmod(0o500))
        day.clock.at(_at(DAY, until), lambda: folder.chmod(0o700))

    full("09:49", "10:30")
    full("15:50", "16:30")
    day.fill_both_at(_at(DAY, "09:50"))
    try:
        day.strategy.executor.run()
    finally:
        folder.chmod(0o700)
    assert len([message for message in _logged(caplog, logging.WARNING) if "could not be saved" in message]) == 2
    assert len([message for message in _logged(caplog, logging.INFO) if "can be saved again" in message]) == 1
    assert len([order for _, order in day.sent if order.intent is CLOSED]) == 4 and day.broker.positions == []


# --- limit entries ------------------------------------------------------------------------


def _short_bbb_at_a_limit(monkeypatch: pytest.MonkeyPatch) -> None:
    """The day's only trade is a short of BBB at 50.01 or above."""
    pick = Pick("BBB", PositionSide.SHORT, D("50.01"), D("50.50"), D(24), 2.5, 8.0, OrderType.LIMIT)
    monkeypatch.setattr(agent_orb, "select", lambda *args: [pick])


def test_a_limit_entry_works_until_the_check_of_0940(any_day: LiveDay, monkeypatch: pytest.MonkeyPatch) -> None:
    day = any_day
    _short_bbb_at_a_limit(monkeypatch)
    day.start(_at(DAY, "08:00"))
    cancelled: list[str] = []
    cancel = day.broker.cancel_order

    def note(order: Order) -> None:
        cancelled.append(f"{day.clock.now():%H:%M:%S}")
        cancel(order)

    day.broker.cancel_order = note
    day.strategy.executor.run()
    assert day.orders() == [("09:35", "BBB", OrderSide.SELL, OrderType.LIMIT)]
    assert cancelled == ["09:40:00"] and day.strategy.desk.trades == {}


@pytest.mark.parametrize("answered", [True, False])
def test_a_limit_entry_found_by_a_restart_after_the_deadline_is_cancelled_at_once(any_day: LiveDay, monkeypatch: pytest.MonkeyPatch, answered: bool) -> None:
    day = any_day
    _short_bbb_at_a_limit(monkeypatch)
    day.start(_at(DAY, "08:00"))
    if answered:
        day.clock.at(_at(DAY, "09:37"), day.kill)
    else:
        day.die_on_next_submit()
    day.dies()
    day.start(_at(DAY, "11:00"))
    day.clock.at(_at(DAY, "11:01"), day.kill)
    day.dies()
    assert [order.asset.symbol for order in day.broker.canceled] == ["BBB"]
    assert day.entries() == ["BBB"] and day.strategy.desk.trades == {}


def test_from_the_exit_time_on_the_late_entries_are_left_to_the_exit(day: LiveDay, monkeypatch: pytest.MonkeyPatch) -> None:
    """The check of 15:54 takes until after 15:55."""
    day.start(_at(DAY, "08:00"))
    desk = day.strategy.desk
    reconcile, cancel_late = desk.reconcile, desk.cancel_late_entries
    calls: list[datetime] = []

    def slow(until: datetime | None = None) -> None:
        reconcile(until)
        if day.clock.now() >= _at(DAY, "15:54"):
            day.clock.advance(70)

    def note() -> None:
        calls.append(day.clock.now())
        cancel_late()

    monkeypatch.setattr(desk, "reconcile", slow)
    monkeypatch.setattr(desk, "cancel_late_entries", note)
    day.strategy.executor.run()
    assert (calls[0], calls[-1]) == (_at(DAY, "09:40"), _at(DAY, "15:53"))


# --- crash and restart -------------------------------------------------------------------


def test_a_restart_at_11_keeps_the_trade_its_stop_and_the_intents(any_day: LiveDay) -> None:
    day = any_day
    day.start(_at(DAY, "08:00"))
    day.clock.at(_at(DAY, "09:50"), lambda: day.fill("AAA"))
    day.clock.at(_at(DAY, "10:30"), day.kill)
    day.dies()
    day.start(_at(DAY, "11:00"))
    seen: list[tuple[str, OrderIntent | None]] = []
    day.clock.at(_at(DAY, "11:30"), lambda: seen.extend((order.asset.symbol, order.intent) for order in day.broker.tracker.get_active_orders()))
    day.strategy.executor.run()
    assert sorted(seen) == [("AAA", CLOSED), ("BBB", OPEN)]
    assert day.entries() == ["AAA", "BBB"]
    assert day.markets() == [("15 15:55", "AAA")] and day.broker.positions == []


def test_a_restart_during_the_entries_does_not_enter_twice(any_day: LiveDay) -> None:
    day = any_day
    day.start(_at(DAY, "08:00"))
    day.die_on_next_submit()
    day.dies()
    day.start(_at(DAY, "09:36"))
    day.clock.at(_at(DAY, "09:50"), lambda: day.fill("AAA"))
    day.strategy.executor.run()
    assert day.entries() == ["AAA"]  # followed although nobody booked it, and the second stock is not entered late
    assert day.markets() == [("15 15:55", "AAA")] and day.broker.positions == []
    if day.janus:
        assert _ledgers[-1].open_orders("orb") == []


def test_an_entry_filled_while_the_process_was_dead_gets_its_stop(any_day: LiveDay) -> None:
    day = any_day
    day.run_until_killed(_at(DAY, "08:00"), _at(DAY, "10:00"))
    day.fill("AAA")
    day.start(_at(DAY, "11:00"))
    day.strategy.executor.run()
    assert ("11:00", "AAA", OrderSide.SELL, OrderType.STOP) in day.orders()
    assert day.markets() == [("15 15:55", "AAA")] and day.broker.positions == []


def test_a_restart_in_the_middle_of_the_exit_finishes_it(any_day: LiveDay) -> None:
    day = any_day
    day.start(_at(DAY, "08:00"))
    day.fill_both_at(_at(DAY, "09:50"))
    day.clock.at(_at(DAY, "15:50"), lambda: setattr(day.broker, "refuse", lambda order: BrokerError("busy") if order.order_type is OrderType.MARKET else None))
    day.clock.at(_at(DAY, "15:55") + timedelta(seconds=7), day.kill)
    day.dies()
    assert len(day.broker.positions) == 2
    day.sent.clear()
    day.run(_at(DAY, "15:55") + timedelta(seconds=20))
    assert sorted(symbol for _, symbol in day.markets()) == ["AAA", "BBB"] and day.broker.positions == []


def test_a_start_after_the_close_waits_for_the_next_open_to_close_what_is_left(any_day: LiveDay, caplog: pytest.LogCaptureFixture) -> None:
    day = any_day
    day.start(_at(DAY, "08:00"))
    day.fill_both_at(_at(DAY, "09:50"))
    day.clock.at(_at(DAY, "15:00"), day.kill)
    day.dies()
    for symbol in ("AAA", "BBB"):  # a day order ends at the close
        day.order(symbol, CLOSED).status = OrderStatus.CANCELED
    day.last_day = NEXT_DAY
    day.run(_at(DAY, "16:30"))
    assert day.markets() == [("16 09:30", "AAA"), ("16 09:30", "BBB")] and day.broker.positions == []
    assert len([message for message in _logged(caplog) if "2016-03-15 was not finished" in message]) == 2


def test_a_close_queued_overnight_is_followed_not_doubled(any_day: LiveDay) -> None:
    day = any_day
    day.last_day = NEXT_DAY
    day.start(_at(DAY, "08:00"))
    day.clock.at(_at(DAY, "09:50"), lambda: day.fill("AAA"))

    def close_that_stays() -> None:
        day.broker.fills_markets = False

    day.clock.at(_at(DAY, "15:54"), close_that_stays)
    day.clock.at(_at(DAY, "16:10"), day.kill)
    day.dies()
    [close] = [order for _, order in day.sent if order.order_type is OrderType.MARKET]
    day.start(_at(NEXT_DAY, "08:00"))
    queued = next(order for order in day.broker.orders_to_sync if order.identifier == close.identifier)
    day.clock.at(_at(NEXT_DAY, "09:31"), lambda: day.broker.fill(queued, D(100)))
    day.strategy.executor.run()
    assert len(day.markets()) == 1 and day.broker.positions == []


def test_the_20_seconds_of_a_cancel_hold_after_a_restart(day: LiveDay) -> None:
    """The rest of a partly filled entry read as cancelled just before the crash: it may still fill, so nothing is sent beside it yet."""
    day.start(_at(DAY, "08:00"))

    def partial() -> None:
        day.broker.confirms_cancels = False
        day.broker.partial_at_venue(day.order("AAA", OPEN), D(5), D(101))

    day.clock.at(_at(DAY, "09:49") + timedelta(seconds=30), partial)
    day.clock.at(_at(DAY, "09:50") + timedelta(seconds=2), day.kill)
    day.dies()
    day.broker.remote_orders[day.order("AAA", OPEN).identifier].status = OrderStatus.CANCELED
    day.sent = [(moment, order) for moment, order in day.sent if moment < _at(DAY, "09:50")]
    day.start(_at(DAY, "09:50") + timedelta(seconds=5))
    day.strategy.executor.run()
    stops = [moment for moment, order in day.sent if order.order_type is OrderType.STOP and order.intent is CLOSED]
    assert stops and stops[0] >= _at(DAY, "09:50") + timedelta(seconds=20)


def test_nothing_that_no_saved_trade_explains_is_touched(any_day: LiveDay, caplog: pytest.LogCaptureFixture) -> None:
    day = any_day
    day.start(_at(DAY, "08:00"))
    day.broker.positions = [Position(strategy_name="orb", asset=Asset("ZZZ"), quantity=D(7), side=PositionSide.LONG, avg_fill_price=D(10))]
    stranger = Order("orb", Asset("YYY"), OrderSide.SELL, order_type=OrderType.STOP, quantity=D(3), stop_price=D(9), identifier="y1", client_order_id="orb:y1", status=OrderStatus.NEW)
    day.broker.orders_to_sync = [stranger]
    day.strategy.executor.run()
    assert {order.asset.symbol for _, order in day.sent} == {"AAA", "BBB"}
    assert stranger not in day.broker.canceled and [position.asset.symbol for position in day.broker.positions] == ["ZZZ"]
    assert any("YYY" in message and "no saved trade" in message for message in _logged(caplog))


def test_a_position_without_a_saved_trade_is_named_at_the_start(day: LiveDay, caplog: pytest.LogCaptureFixture) -> None:
    day.start(_at(DAY, "08:00"))
    day.broker.positions = [Position(strategy_name="orb", asset=Asset("ZZZ"), quantity=D(7), side=PositionSide.LONG, avg_fill_price=D(10))]
    day.strategy.executor.run()
    assert any("ZZZ" in message and "no saved trade" in message for message in _logged(caplog, logging.WARNING))


def test_the_check_of_a_minute_leaves_the_stocks_to_the_exit_once_it_is_time(day: LiveDay) -> None:
    """Both stops are lost at 15:53; sending AAA's again takes until after 15:55, so BBB is closed, not protected again."""
    day.start(_at(DAY, "08:00"))
    day.fill_both_at(_at(DAY, "09:50"))
    accept = day.broker._submit_order

    def slow(order: Order) -> Order:
        day.clock.advance(70)
        day.broker._submit_order = accept
        return accept(order)

    def lose_both() -> None:
        for symbol in ("AAA", "BBB"):
            day.broker._tell_canceled(day.order(symbol, CLOSED))
        day.broker._submit_order = slow

    day.clock.at(_at(DAY, "15:53") + timedelta(seconds=30), lose_both)
    day.strategy.executor.run()
    late = [(order.asset.symbol, order.order_type) for moment, order in day.sent if moment >= _at(DAY, "15:54")]
    assert late == [("AAA", OrderType.STOP), ("AAA", OrderType.MARKET), ("BBB", OrderType.MARKET)]


# --- fills while the entries are sent ------------------------------------------------------


@pytest.mark.parametrize("fills", ["whole", "in two parts"])
def test_a_fill_is_protected_before_the_next_entry_is_sent(any_day: LiveDay, fills: str) -> None:
    day = any_day
    day.start(_at(DAY, "08:00"))
    accept = day.broker._submit_order

    def fill_at_once(order: Order) -> Order:
        accepted = accept(order)
        if order.asset.symbol == "AAA" and order.intent is OPEN:
            day.broker.fill(accepted, D(101), *([D(5)] if fills == "in two parts" else []))
            if fills == "in two parts":
                day.broker.fill(accepted, D(101), D(7))
        return accepted

    day.broker._submit_order = fill_at_once
    day.strategy.executor.run()
    assert day.orders() == [
        ("09:35", "AAA", OrderSide.BUY, OrderType.STOP),
        ("09:35", "AAA", OrderSide.SELL, OrderType.STOP),
        ("09:35", "BBB", OrderSide.SELL, OrderType.STOP),
        ("15:55", "AAA", OrderSide.SELL, OrderType.MARKET),
    ]
    assert day.sent[1][1].quantity == 12 and day.broker.positions == []


def test_a_stop_between_two_entries_sends_no_other(any_day: LiveDay) -> None:
    day = any_day
    day.start(_at(DAY, "08:00"))
    accept = day.broker._submit_order

    def stop_after_it(order: Order) -> Order:
        day.strategy.stop()
        return accept(order)

    day.broker._submit_order = stop_after_it
    day.strategy.executor.run()
    assert day.entries() == ["AAA"] and day.strategy.desk.trades == {}


def test_a_trade_that_begins_and_ends_while_the_entries_are_sent_is_booked_once(any_day: LiveDay) -> None:
    """The entry and its stop both fill at once: the hooks finish the trade inside `enter`."""
    day = any_day
    day.start(_at(DAY, "08:00"))
    accept = day.broker._submit_order

    def fill_at_once(order: Order) -> Order:
        accepted = accept(order)
        if order.asset.symbol == "AAA":
            assert order.stop_price is not None
            day.broker.fill(accepted, order.stop_price)
        return accepted

    day.broker._submit_order = fill_at_once
    day.strategy.executor.run()
    assert [(symbol, kind) for _, symbol, _, kind in day.orders()] == [("AAA", OrderType.STOP), ("AAA", OrderType.STOP), ("BBB", OrderType.STOP)]
    assert day.strategy.desk.trades == {} and day.broker.positions == []


# --- stopping early ----------------------------------------------------------------------


def _interrupt() -> None:
    raise KeyboardInterrupt


@pytest.mark.parametrize("how", ["stop", "ctrl-c"])
def test_a_stop_during_the_day_closes_everything_first(any_day: LiveDay, how: str) -> None:
    day = any_day
    day.start(_at(DAY, "08:00"))
    day.clock.at(_at(DAY, "09:50"), lambda: day.fill("AAA"))
    day.clock.at(_at(DAY, "11:00"), day.strategy.stop if how == "stop" else _interrupt)
    day.strategy.executor.run()
    assert day.markets() == [("15 11:00", "AAA")] and day.broker.positions == []
    assert [order.asset.symbol for order in day.broker.canceled] == ["AAA", "BBB"]  # AAA's stop and BBB's resting entry
    assert day.clock.now() < _at(DAY, "11:01")


@pytest.mark.parametrize("which", ["first", "second"])
def test_a_stop_while_the_entries_are_sent_leaves_nothing_open(any_day: LiveDay, which: str) -> None:
    day = any_day
    day.start(_at(DAY, "08:00"))
    accept = day.broker._submit_order

    def interrupted(order: Order) -> Order:
        accept(order)
        if order.asset.symbol == ("AAA" if which == "first" else "BBB") and order.intent is OPEN:
            # Accepted, then Ctrl-C before the answer.
            day.broker.remote_orders[order.identifier] = dataclasses.replace(order, status=OrderStatus.NEW)
            day.broker.tracker.untrack(order)
            cancel = day.broker.cancel_order

            def cancel_at_venue(cancelled: Order) -> None:
                if cancelled.identifier in day.broker.remote_orders:
                    day.broker.remote_orders[cancelled.identifier].status = OrderStatus.CANCELED
                cancel(cancelled)

            day.broker.cancel_order = cancel_at_venue
            raise KeyboardInterrupt
        return order

    day.broker._submit_order = interrupted
    day.strategy.executor.run()
    assert {order.asset.symbol for order in day.broker.canceled} == ({"AAA"} if which == "first" else {"AAA", "BBB"})
    assert day.strategy.desk.trades == {}


def test_a_stop_while_the_opening_bars_are_read_sends_no_entry(day: LiveDay) -> None:
    day.start(_at(DAY, "08:00"))
    day.clock.at(_at(DAY, "09:35") + timedelta(seconds=3), day.strategy.stop)
    day.strategy.executor.run()
    assert day.sent == []


def test_a_second_ctrl_c_leaves_at_once(day: LiveDay, caplog: pytest.LogCaptureFixture) -> None:
    day.start(_at(DAY, "08:00"))
    day.clock.at(_at(DAY, "09:50"), lambda: day.fill("AAA"))

    def first() -> None:
        day.broker.confirms_cancels = False  # the close is refused until the cancel of the stop is confirmed
        day.clock.at(_at(DAY, "11:00") + timedelta(seconds=3), _interrupt)
        raise KeyboardInterrupt

    day.clock.at(_at(DAY, "11:00"), first)
    with pytest.raises(KeyboardInterrupt):
        day.strategy.executor.run()
    assert day.clock.now() <= _at(DAY, "11:00") + timedelta(seconds=5)
    assert any("AAA" in message and "12 shares long" in message for message in _logged(caplog))


def test_two_ctrl_c_during_the_exit_are_enough_too(day: LiveDay) -> None:
    day.start(_at(DAY, "08:00"))
    day.clock.at(_at(DAY, "09:50"), lambda: day.fill("AAA"))
    day.clock.at(_at(DAY, "15:00"), lambda: setattr(day.broker, "confirms_cancels", False))
    for second in (1, 3):
        day.clock.at(_at(DAY, "15:55") + timedelta(seconds=second), _interrupt)
    day.strategy.executor.run()
    assert day.clock.now() <= _at(DAY, "15:55") + timedelta(seconds=5)
    assert len(day.broker.positions) == 1


@pytest.mark.parametrize("how", ["stop", "ctrl-c"])
def test_a_stop_while_the_market_is_closed_sends_nothing_and_says_what_is_left(any_day: LiveDay, caplog: pytest.LogCaptureFixture, how: str) -> None:
    day = any_day
    day.last_day = NEXT_DAY
    day.start(_at(DAY, "08:00"))
    day.clock.at(_at(DAY, "09:50"), lambda: day.fill("AAA"))
    day.clock.at(_at(DAY, "15:50"), lambda: setattr(day.broker, "refuse", lambda order: BrokerError("halted")))
    day.clock.at(_at(DAY, "19:59"), caplog.clear)
    day.clock.at(_at(DAY, "20:00"), day.strategy.stop if how == "stop" else _interrupt)
    day.strategy.executor.run()
    assert any("AAA" in message and "12 shares long" in message for message in _logged(caplog))
    assert max(moment for moment, _ in day.sent) < _at(DAY, "16:00")


def test_a_bad_minute_does_not_close_the_positions(day: LiveDay, monkeypatch: pytest.MonkeyPatch) -> None:
    day.start(_at(DAY, "08:00"))
    day.clock.at(_at(DAY, "09:50"), lambda: day.fill("AAA"))
    check = day.strategy.desk.reconcile

    def fails_at_noon(*args: datetime) -> None:
        if f"{day.clock.now():%H:%M}" == "12:00":
            raise RuntimeError("boom")
        check(*args)

    monkeypatch.setattr(day.strategy.desk, "reconcile", fails_at_noon)
    day.strategy.executor.run()
    assert day.markets() == [("15 15:55", "AAA")]


# --- a machine asleep over the exit --------------------------------------------------------


@pytest.mark.parametrize(("wakes", "closed_at"), [("15 17:00", "16 09:30"), ("16 08:00", "16 09:30"), ("16 10:00", "16 10:00")])
def test_a_machine_asleep_over_the_exit_closes_at_the_next_open(any_day: LiveDay, caplog: pytest.LogCaptureFixture, wakes: str, closed_at: str) -> None:
    day = any_day
    day.last_day = NEXT_DAY
    day.start(_at(DAY, "08:00"))
    day.clock.at(_at(DAY, "09:50"), lambda: day.fill("AAA"))
    wake = datetime.strptime(f"2016-03-{wakes}", "%Y-%m-%d %H:%M").replace(tzinfo=ET)

    def sleep_through() -> None:
        day.clock.advance((wake - day.clock.now()).total_seconds())
        day.broker._tell_canceled(day.order("AAA", CLOSED))  # the day's orders expired at the close
        day.broker._tell_canceled(day.order("BBB", OPEN))

    day.clock.at(_at(DAY, "15:30"), sleep_through)
    day.strategy.executor.run()
    assert day.markets() == [(closed_at, "AAA")] and day.broker.positions == []
    assert any("not finished" in message and "AAA" in message for message in _logged(caplog))


def test_an_entry_filled_just_before_the_sleep_is_not_protected_at_night(day: LiveDay) -> None:
    day.last_day = NEXT_DAY
    day.start(_at(DAY, "08:00"))

    def sleep_through() -> None:
        day.clock.advance((_at(DAY, "20:00") - day.clock.now()).total_seconds())
        day.fill("AAA")

    day.clock.at(_at(DAY, "15:30"), sleep_through)
    day.strategy.executor.run()
    assert [f"{moment:%d %H:%M}" for moment, order in day.sent if order.asset.symbol == "AAA"] == ["15 09:35", "16 09:30"]


# --- requests ------------------------------------------------------------------------------


@pytest.mark.parametrize("janus", [False, True], ids=["direct", "janus"])
def test_a_quiet_minute_with_20_trades_costs_one_request_a_trade(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, janus: bool) -> None:
    day = LiveDay(tmp_path, monkeypatch, janus=janus)
    symbols = [f"S{number:02d}" for number in range(20)]
    day.market.daily = dict.fromkeys(symbols, daily_bars(DAYS, 100.0))
    day.market.opening = {(symbol, DAY): UP for symbol in symbols}
    day.set_list(*symbols)
    day.start(_at(DAY, "08:00"))
    day.broker.last_prices = dict.fromkeys(symbols, D(100))
    day.clock.at(_at(DAY, "09:50"), lambda: [day.fill(symbol) for symbol in symbols] and None)
    calls: Counter[str] = Counter()

    def watch(name: str) -> None:
        call = getattr(day.broker, name)

        def counted(*args: object, **kwargs: object) -> object:
            if _at(DAY, "11:00") <= day.clock.now() < _at(DAY, "11:10"):
                calls[name] += 1
            return call(*args, **kwargs)

        monkeypatch.setattr(day.broker, name, counted)

    for name in ("pull_order", "pull_orders", "pull_positions", "get_account", "get_last_prices", "_submit_order", "cancel_order"):
        watch(name)
    day.strategy.executor.run()
    assert len(day.markets()) == 20
    # Each minute: one read per working stop, and the executor's account value (under Janus the prices of the slice).
    assert calls == {"pull_order": 200, "get_last_prices" if janus else "get_account": 10}


def test_the_requests_of_a_morning_with_1000_stocks(day: LiveDay, monkeypatch: pytest.MonkeyPatch) -> None:
    symbols = [f"S{number:04d}" for number in range(1000)]
    bars = daily_bars(DAYS, 100.0)
    day.market.daily = dict.fromkeys(symbols, bars)
    day.set_list(*symbols)
    day.run(_at(DAY, "08:00"))
    # 7 batches of 150 stocks at most, adjusted and as traded: once for the month's list, once for the daily bars.
    assert day.market.count("1Day") == 28
    # 2 batches of 500 for each of the 14 past days, then four readings of today.
    assert day.market.count("5Min") == 28 + 8


@pytest.mark.parametrize(("raw", "expected"), [(None, "iex"), ("", "iex"), ("iex", "iex"), (" SIP ", "sip")])
def test_alpaca_data_feed(raw: str | None, expected: str) -> None:
    assert alpaca_data_feed({} if raw is None else {"ALPACA_DATA_FEED": raw}) == expected


def test_alpaca_data_feed_rejects_an_unknown_feed() -> None:
    with pytest.raises(ConfigurationError, match="ALPACA_DATA_FEED"):
        alpaca_data_feed({"ALPACA_DATA_FEED": "otc"})
