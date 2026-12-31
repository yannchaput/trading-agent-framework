"""ORB on paper and live: whole days through the executor, on a fake Alpaca, with everything that can interrupt one."""

from __future__ import annotations

import dataclasses
import json
import logging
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
from tests.fakes import ET, FakeClock, FakeTradingClient, make_alpaca_calendar, make_session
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
from trading_agent_framework.utils.errors import BacktestDataError, BrokerError, FatalStrategyError
from trading_agent_strategies.orb import OrbStrategy, agent_orb
from trading_agent_strategies.orb.live_data import daily_frames, live_list
from trading_agent_strategies.orb.lost_orders import SentOrder
from trading_agent_strategies.orb.parameters import OrbParameters
from trading_agent_strategies.orb.signals import Pick
from trading_agent_strategies.orb.state import OrbState, StateFile
from trading_agent_strategies.orb.trades import OrbTrade

NEXT_DAY = date(2016, 3, 16)
OPEN, CLOSED = OrderIntent.OPEN, OrderIntent.CLOSE
_ledgers: list[JanusLedger] = []  # opened by the running test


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
        monkeypatch.setattr(agent_orb, "build_stock_data_client", lambda credentials: self.market)
        monkeypatch.setattr(agent_orb, "default_output_dir", lambda: folder)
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

    def start(self, at: datetime) -> OrbStrategy:
        """A new process at this time: the venue keeps its positions and orders, everything else is new."""
        self.clock = ScriptedClock(at, [session for session in self.sessions if session.open.date() <= self.last_day])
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
        self.strategy = OrbStrategy(broker, mode=TradingMode.PAPER, project_root=self.folder, settings=self.settings)
        self.strategy.run_id = "run"
        return self.strategy

    def run(self, at: datetime) -> None:
        self.start(at).executor.run()

    def run_until_killed(self, at: datetime, end: datetime) -> None:
        self.start(at)
        self.clock.at(end, self.kill)
        with pytest.raises(Killed):
            self.strategy.executor.run()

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


def test_a_backtest_ignores_the_exit_time_of_paper_and_live(tmp_path: Path) -> None:
    strategy = OrbStrategy(LiveBroker(FakeClock(_at(DAY, "08:00"))), mode=TradingMode.BACKTESTING, project_root=tmp_path, settings=OrbParameters(exit_minutes_before_close=5))
    strategy.initialize()
    assert strategy.minutes_before_closing == 1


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
    # 15 is the first complete answer, 20 the one that confirms that nothing more comes.
    assert seconds == ([0, 5, 10, 15, 20] if entry else [0, 5, 10, 15, 20, 25, 30])
    assert [f"{moment:%H:%M:%S}" for moment, _ in day.sent] == ([entry, entry] if entry else [])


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


def test_a_failed_selection_is_tried_again_until_the_deadline(day: LiveDay) -> None:
    day.start(_at(DAY, "08:00"))
    day.market.fails = lambda timeframe, asked: _at(DAY, "09:35") <= day.clock.now() < _at(DAY, "09:37")
    day.strategy.executor.run()
    assert [f"{moment:%H:%M}" for moment, _ in day.sent] == ["09:37", "09:37"]


# --- the state file --------------------------------------------------------------------


def _full_state() -> OrbState:
    now = _at(DAY, "09:35")
    trade = OrbTrade(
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
    waiting = OrbTrade(symbol="CCC", side=PositionSide.SHORT, entry_level=D(9), stop_price=D("9.1"), quantity=D(5), entry_order_id="e3", day=DAY)
    entry = Order("orb", Asset("BBB"), OrderSide.SELL, order_type=OrderType.STOP, quantity=D(24), stop_price=D(49), intent=OPEN, client_order_id="orb:b1", identifier="b1")
    close = Order("orb", Asset("DDD"), OrderSide.SELL, quantity=D(2), intent=CLOSED, client_order_id="orb:d1", identifier="d1")
    pick = Pick("BBB", PositionSide.SHORT, D(49), D("49.80"), D(24), 2.5, 8.0)
    return OrbState(
        day=DAY, month="2016-03", month_list=["BBB", "AAA"], trades={"AAA": trade, "CCC": waiting}, sent=[SentOrder(entry, now, pick), SentOrder(close, now, None)], cancelled_at={"s1": now}
    )


def test_the_state_survives_the_file(day: LiveDay) -> None:
    day.start(_at(DAY, "08:00"))
    state = _full_state()
    assert StateFile(day.state, day.strategy._log).save(state)
    loaded = StateFile(day.state, day.strategy._log).load()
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
        lambda text: text.replace('"version": 1', '"version": 99'),
        lambda text: text.replace("100.80", "a lot"),
        _without("day"),
        _without("quantity"),
    ],
    ids=["empty", "cut", "not an object", "another version", "not a number", "no day", "no quantity"],
)
def test_an_unreadable_state_stops_the_start_and_is_left_as_it_is(day: LiveDay, damage: Callable[[str], str]) -> None:
    day.start(_at(DAY, "08:00"))
    StateFile(day.state, day.strategy._log).save(_full_state())
    damaged = damage(day.state.read_text())
    day.state.write_text(damaged)
    with pytest.raises(FatalStrategyError, match="orb_state_paper.json") as failure:
        day.strategy.executor.run()
    assert "account" in str(failure.value)
    assert day.sent == [] and day.state.read_text() == damaged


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
    day.clock.at(_at(DAY, "12:00"), lambda: monkeypatch.setattr(StateFile, "save", lambda self, state: False))
    day.strategy.executor.run()
    assert day.markets() == [("15 15:59", "AAA"), ("15 15:59", "BBB")]
    assert day.entries() == ["AAA", "BBB"]  # of the first day only
    assert any("state" in message and "no entry" in message for message in _logged(caplog))


# --- crash and restart -------------------------------------------------------------------


def test_a_restart_at_11_keeps_the_trade_its_stop_and_the_intents(any_day: LiveDay) -> None:
    day = any_day
    day.start(_at(DAY, "08:00"))
    day.clock.at(_at(DAY, "09:50"), lambda: day.fill("AAA"))
    day.clock.at(_at(DAY, "10:30"), day.kill)
    with pytest.raises(Killed):
        day.strategy.executor.run()
    day.start(_at(DAY, "11:00"))
    seen: list[tuple[str, OrderIntent | None]] = []
    day.clock.at(_at(DAY, "11:30"), lambda: seen.extend((order.asset.symbol, order.intent) for order in day.broker.tracker.get_active_orders()))
    day.strategy.executor.run()
    assert sorted(seen) == [("AAA", CLOSED), ("BBB", OPEN)]
    assert day.entries() == ["AAA", "BBB"]
    assert day.markets() == [("15 15:59", "AAA")] and day.broker.positions == []


def test_a_restart_during_the_entries_does_not_enter_twice(any_day: LiveDay) -> None:
    day = any_day
    day.start(_at(DAY, "08:00"))
    accept = day.broker._submit_order

    def die_after_the_first(order: Order) -> Order:
        accept(order)
        order.status = OrderStatus.NEW
        day.broker.remote_orders[order.identifier] = dataclasses.replace(order)
        day.kill()
        raise AssertionError

    day.broker._submit_order = die_after_the_first
    with pytest.raises(Killed):
        day.strategy.executor.run()
    day.start(_at(DAY, "09:36"))
    day.clock.at(_at(DAY, "09:50"), lambda: day.fill("AAA"))
    day.strategy.executor.run()
    assert day.entries() == ["AAA"]  # followed although nobody booked it, and the second stock is not entered late
    assert day.markets() == [("15 15:59", "AAA")] and day.broker.positions == []
    if day.janus:
        assert _ledgers[-1].open_orders("orb") == []


def test_an_entry_filled_while_the_process_was_dead_gets_its_stop(any_day: LiveDay) -> None:
    day = any_day
    day.run_until_killed(_at(DAY, "08:00"), _at(DAY, "10:00"))
    day.fill("AAA")
    day.start(_at(DAY, "11:00"))
    day.strategy.executor.run()
    assert ("11:00", "AAA", OrderSide.SELL, OrderType.STOP) in day.orders()
    assert day.markets() == [("15 15:59", "AAA")] and day.broker.positions == []


def test_a_restart_in_the_middle_of_the_exit_finishes_it(any_day: LiveDay) -> None:
    day = any_day
    day.start(_at(DAY, "08:00"))
    day.fill_both_at(_at(DAY, "09:50"))
    day.clock.at(_at(DAY, "15:50"), lambda: setattr(day.broker, "refuse", lambda order: BrokerError("busy") if order.order_type is OrderType.MARKET else None))
    day.clock.at(_at(DAY, "15:59") + timedelta(seconds=7), day.kill)
    with pytest.raises(Killed):
        day.strategy.executor.run()
    assert len(day.broker.positions) == 2
    day.sent.clear()
    day.run(_at(DAY, "15:59") + timedelta(seconds=20))
    assert sorted(symbol for _, symbol in day.markets()) == ["AAA", "BBB"] and day.broker.positions == []


def test_a_start_after_the_close_waits_for_the_next_open_to_close_what_is_left(any_day: LiveDay, caplog: pytest.LogCaptureFixture) -> None:
    day = any_day
    day.start(_at(DAY, "08:00"))
    day.fill_both_at(_at(DAY, "09:50"))
    day.clock.at(_at(DAY, "15:00"), day.kill)
    with pytest.raises(Killed):
        day.strategy.executor.run()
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

    day.clock.at(_at(DAY, "15:58"), close_that_stays)
    day.clock.at(_at(DAY, "16:10"), day.kill)
    with pytest.raises(Killed):
        day.strategy.executor.run()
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
    with pytest.raises(Killed):
        day.strategy.executor.run()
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
        day.clock.at(_at(DAY, "15:59") + timedelta(seconds=second), _interrupt)
    day.strategy.executor.run()
    assert day.clock.now() <= _at(DAY, "15:59") + timedelta(seconds=5)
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
    assert day.markets() == [("15 15:59", "AAA")]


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
    # 2 batches of 500 for each of the 14 past days, then two readings of today.
    assert day.market.count("5Min") == 28 + 4
