"""The earnings_open strategy: whole days through `run_backtesting`, and on paper on a fake Alpaca and a fake SEC."""

from __future__ import annotations

import json
import logging
import os
import re
from collections.abc import Iterator, Mapping, Sequence
from datetime import date, datetime, timedelta
from decimal import Decimal as D
from pathlib import Path
from typing import Any

import alpaca.data.models as alpaca_data_models
import pytest
from alpaca.data.enums import DataFeed
from alpaca.data.requests import StockLatestQuoteRequest
from tests.fakes import make_alpaca_quote
from tests.strategies.common.all_stocks.all_stocks_helpers import daily_bars, stocks_with_bars
from tests.strategies.earnings_open.test_earnings_open_earnings import _recent, _Sec
from tests.strategies.orb.test_orb_live import LiveDay, LiveMarket, _logged, _processes, end_processes
from tests.strategies.orb.test_orb_strategy import DAY, DAYS, Bar, Market, Rig, _at, _errors, _trades

from trading_agent_framework.backtesting.runner import BacktestResult
from trading_agent_framework.brokers.base import Broker
from trading_agent_framework.config.env import TradingMode
from trading_agent_framework.entities.enums import OrderIntent, OrderSide, OrderType
from trading_agent_framework.fundamentals.edgar_client import SecEdgarClient
from trading_agent_framework.utils.errors import BacktestError, ConfigurationError, FatalStrategyError
from trading_agent_strategies.common.all_stocks.listings import Listing
from trading_agent_strategies.earnings_open import EarningsOpenStrategy, agent_earnings_open

USUAL = 200_000.0  # shares of a usual opening bar: these stocks are cheap to trade
BEFORE = DAYS[DAYS.index(DAY) - 14 : DAYS.index(DAY)]
RELEASE = _recent(_at(DAY, "08:00"))
NOTHING = _recent()
TICKERS = "company_tickers.json"
BUY, SELL = OrderSide.BUY, OrderSide.SELL


def _long(times: float, usual: float = USUAL) -> Bar:
    """An opening bar 2% above the close of 100, rising to 103, with this many times the usual volume."""
    return (102.0, 104.0, 101.5, 103.0, times * usual)


def _short(times: float) -> Bar:
    """2% below the close of 100, falling to 97: a short that Rule 201 does not block."""
    return (98.0, 98.5, 96.0, 97.0, times * USUAL)


def _blocked(times: float, close: float = 90.0) -> Bar:
    """8% below the close of 100, with a low 11% below it: no short sale at the bid."""
    return (92.0, 92.5, 89.0, close, times * USUAL)


def _trade_today(market: Market, bars: Mapping[str, Bar], usual: float = USUAL) -> None:
    """These opening bars today, after 14 with the usual volume."""
    for symbol, bar in bars.items():
        market.opening |= {(symbol, day): (100.0, 101.0, 99.0, 100.0, usual) for day in BEFORE}
        market.opening[symbol, DAY] = bar


def _minutes(price: float) -> dict[str, Bar]:
    """A day at one price, by the time each bar closes."""
    return {closes: (price, price, price, price, 500.0) for closes in ("09:35", "09:36", "12:30", "15:54", "16:00")}


def _chosen(lines: Sequence[str]) -> list[str]:
    """What the log says of each chosen trade."""
    return [found[0] for line in lines if (found := re.search(r"chosen \d{4}-.*quantity \d+", line))]


class WatchedEarningsOpen(EarningsOpenStrategy):
    """Notes how many positions are held after each close."""

    def initialize(self) -> None:
        super().initialize()
        self.held_after_close: list[int] = []

    def after_market_closes(self) -> None:
        self.held_after_close.append(len(self.get_positions()))


@pytest.fixture
def sec(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> _Sec:
    """The SEC the strategy asks; a stock's company has its ticker as identifier."""
    sec = _Sec(tmp_path / "sec", {})

    def client(root: Path, *, timeout: float = 30.0) -> SecEdgarClient:
        sec.client.timeout = timeout
        return sec.client

    monkeypatch.setattr(agent_earnings_open, "default_client", client)
    return sec


def _answer(sec: _Sec, answers: Mapping[str, object]) -> None:
    """What the SEC answers about each stock."""
    sec.answers |= {f"CIK{symbol}.json": answer for symbol, answer in answers.items()}


# --- backtest --------------------------------------------------------------------------


class BacktestDay(Rig):
    """One day of backtest with these opening bars."""

    def trade(self, bars: Mapping[str, Bar], *, before: float = 100.0, usual: float = USUAL) -> None:
        """Stocks that closed at `before` until today."""
        self.stocks = stocks_with_bars(self.folder / "universe", {Listing(t, t, t, t, t, DAYS[0], DAYS[-1]): daily_bars(DAYS, before) for t in bars})
        _trade_today(self.market, bars, usual)
        for symbol, bar in bars.items():
            self.market.minutes[symbol, DAY] = _minutes(bar[3])

    def go(self) -> BacktestResult:
        return self.run(strategy=WatchedEarningsOpen)


@pytest.fixture
def rig(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, sec: _Sec) -> BacktestDay:
    return BacktestDay(tmp_path, monkeypatch)


def _entries(result: BacktestResult) -> list[tuple[str, str, float]]:
    """Symbol, side and shares of each fill of the morning."""
    return [(symbol, side, quantity) for symbol, side, moment, quantity, _ in _trades(result) if moment < "03-15 12:00"]


def _log(result: BacktestResult) -> list[str]:
    [log] = result.run_dir.glob("*.log")
    return log.read_text().splitlines()


def test_only_a_stock_that_reported_is_traded(rig: BacktestDay, sec: _Sec) -> None:
    rig.trade({"AAA": _long(6), "BBB": _long(6), "QUIET": _long(4)})
    _answer(sec, {"AAA": RELEASE, "BBB": NOTHING})

    result = rig.go()

    assert [symbol for symbol, _, _ in _entries(result)] == ["AAA"]
    assert sorted(sec.asked) == ["CIKAAA.json", "CIKBBB.json"]  # QUIET fails another rule: the SEC is not asked
    assert sec.client.timeout == 30.0


def test_the_release_must_come_after_the_last_session(rig: BacktestDay, sec: _Sec) -> None:
    rig.trade({"AAA": _long(6), "BBB": _long(6)})
    _answer(sec, {"AAA": _recent(_at(DAYS[DAYS.index(DAY) - 1], "15:59")), "BBB": _recent(_at(DAYS[DAYS.index(DAY) - 1], "16:00"))})

    assert [symbol for symbol, _, _ in _entries(rig.go())] == ["BBB"]


def test_sizes_follow_the_volume(rig: BacktestDay, sec: _Sec) -> None:
    """$10,000: 20% at 103 makes 19 shares, 10% at 97 makes 10."""
    rig.trade({"AAA": _long(12), "BBB": _short(6)})
    _answer(sec, {"AAA": RELEASE, "BBB": RELEASE})

    result = rig.go()

    assert _entries(result) == [("AAA", "buy", 19), ("BBB", "sell", 10)]
    assert _chosen(_log(result)) == [
        "chosen 2016-03-15 AAA: long, market, relative volume 12.00, share 0.200000, quantity 19",
        "chosen 2016-03-15 BBB: short, market, relative volume 6.00, share 0.100000, quantity 10",
    ]


@pytest.mark.parametrize("longs", [4, 0], ids=["longs and shorts", "shorts"])
def test_a_busy_day_is_accepted_whole_by_the_money_check(rig: BacktestDay, sec: _Sec, longs: int) -> None:
    """Eight trades that want 160% of the portfolio, at about $20: whole shares leave nearly nothing unspent."""
    symbols = [f"S{number}" for number in range(8)]
    usual = 5_000_000.0
    bars: dict[str, Bar] = {s: (20.4, 20.8, 20.2, 20.6, 12 * usual) if number < longs else (19.6, 19.8, 19.2, 19.4, 12 * usual) for number, s in enumerate(symbols)}
    rig.trade(bars, before=20.0, usual=usual)
    _answer(sec, dict.fromkeys(symbols, RELEASE))

    result = rig.go()

    entries = _entries(result)
    assert sorted((symbol, side) for symbol, side, _ in entries) == [(s, "buy" if number < longs else "sell") for number, s in enumerate(symbols)]
    invested = sum(quantity * bars[symbol][3] for symbol, _, quantity in entries)
    assert 9_600 < invested <= 9_800
    assert _errors(result) == []


def test_a_blocked_short_sells_one_cent_above_the_opening_bar(rig: BacktestDay, sec: _Sec) -> None:
    rig.trade({"AAA": _blocked(6), "BBB": _blocked(6)})
    rig.market.minutes["AAA", DAY] = _minutes(90.0) | {"09:37": (90.0, 90.5, 90.0, 90.4, 500.0)}
    _answer(sec, {"AAA": RELEASE, "BBB": RELEASE})

    result = rig.go()

    assert [(symbol, side, moment, quantity) for symbol, side, moment, quantity, _ in _trades(result)] == [("AAA", "sell", "03-15 09:37", 11), ("AAA", "buy", "03-15 15:56", 11)]
    assert _chosen(_log(result))[0] == "chosen 2016-03-15 AAA: short, limit, relative volume 6.00, share 0.100000, quantity 11"


def test_a_stock_too_expensive_for_one_share_is_logged_and_not_traded(rig: BacktestDay, sec: _Sec) -> None:
    rig.trade({"AAA": (1020.0, 1040.0, 1015.0, 1030.0, 6 * USUAL)}, before=1000.0)
    _answer(sec, {"AAA": RELEASE})

    result = rig.go()

    assert _trades(result) == []
    assert _chosen(_log(result)) == ["chosen 2016-03-15 AAA: long, market, relative volume 6.00, share 0.100000, quantity 0"]


def test_a_company_is_the_one_of_that_day(rig: BacktestDay, sec: _Sec) -> None:
    """Another company took the ticker in April, and today's list of the SEC only knows that one."""
    rig.trade({"AAA": _long(6)})
    taken = date(2016, 4, 1)
    old, new = [day for day in DAYS if day < taken], [day for day in DAYS if day >= taken]
    listings = {Listing("AAA@2016-03-31", "AAA@2016-03-31", "AAA", "0000000042", "OLD", old[0], old[-1]): daily_bars(old, 100.0)}
    listings[Listing("AAA", "AAA", "AAA", "0000000043", "AAA", new[0], new[-1])] = daily_bars(new, 100.0)
    rig.stocks = stocks_with_bars(rig.folder / "two", listings)
    _answer(sec, {"0000000042": RELEASE})

    assert [symbol for symbol, _, _ in _entries(rig.go())] == ["AAA"]
    assert sec.asked == ["CIK0000000042.json"]


def test_a_stock_without_a_company_is_skipped_in_a_backtest(rig: BacktestDay, sec: _Sec) -> None:
    rig.trade({"AAA": _long(6)})
    rig.stocks = stocks_with_bars(rig.folder / "unknown", {Listing("AAA", "AAA", "AAA", None, "AAA", DAYS[0], DAYS[-1]): daily_bars(DAYS, 100.0)})

    result = rig.go()

    assert _trades(result) == [] and sec.asked == [] and _errors(result) == []
    assert any("AAA: no known SEC company" in line for line in _log(result))


def test_a_backtest_ends_when_the_sec_does_not_answer(rig: BacktestDay, sec: _Sec) -> None:
    rig.trade({"AAA": _long(6), "BBB": _long(6)})
    _answer(sec, {"AAA": RELEASE, "BBB": 503})  # one of two is enough

    with pytest.raises(BacktestError, match="BBB.*503") as failure:
        rig.go()

    assert isinstance(failure.value.__cause__, FatalStrategyError)


def test_nothing_is_held_after_an_early_close(rig: BacktestDay, sec: _Sec) -> None:
    rig.closes[DAY] = "13:00"
    rig.trade({"AAA": _long(6), "BBB": _short(6)})
    _answer(sec, {"AAA": RELEASE, "BBB": RELEASE})

    result = rig.go()

    assert [(symbol, moment) for symbol, _, moment, _, _ in _trades(result)][2:] == [("AAA", "03-15 12:56"), ("BBB", "03-15 12:56")]
    assert isinstance(rig.strategy, WatchedEarningsOpen) and rig.strategy.held_after_close == [0]


# --- paper and live --------------------------------------------------------------------


class QuotedMarket(LiveMarket):
    """Alpaca with a bid for some stocks."""

    def __init__(self) -> None:
        super().__init__()
        self.bids: dict[str, float] = {}
        self.quotes_fail = False
        self.quote_requests: list[StockLatestQuoteRequest] = []

    def get_stock_latest_quote(self, request_params: object) -> dict[str, alpaca_data_models.Quote]:
        assert isinstance(request_params, StockLatestQuoteRequest)
        self.quote_requests.append(request_params)
        if self.quotes_fail:
            raise TimeoutError("stalled")
        return {symbol: make_alpaca_quote(symbol, bid=self.bids[symbol]) for symbol in request_params.symbol_or_symbols if symbol in self.bids}


class PaperDay(LiveDay):
    """One day on paper with these opening bars, on SIP unless the test says otherwise."""

    market: QuotedMarket

    def __init__(self, folder: Path, monkeypatch: pytest.MonkeyPatch, sec: _Sec) -> None:
        super().__init__(folder, monkeypatch)
        self.market = QuotedMarket()
        self.sec = sec
        self.mode = TradingMode.PAPER
        monkeypatch.setenv("ALPACA_DATA_FEED", "sip")

    def trade(self, bars: Mapping[str, Bar]) -> None:
        self.market.daily = dict.fromkeys(bars, daily_bars(DAYS, 100.0))
        self.set_list(*bars)
        _trade_today(self.market, bars)
        self.sec.answers[TICKERS] = {str(number): {"cik_str": number, "ticker": symbol, "title": symbol} for number, symbol in enumerate(bars, start=1)}

    def answer(self, *answers: object) -> None:
        """What the SEC answers about each stock, in the order of `trade`."""
        self.sec.answers |= {f"CIK{number:010d}.json": answer for number, answer in enumerate(answers, start=1)}

    def launch(self, broker: Broker) -> EarningsOpenStrategy:
        strategy = EarningsOpenStrategy(broker, mode=self.mode, project_root=self.folder)
        strategy.run_id = "run"
        self.strategy = strategy
        _processes.append(strategy)
        return strategy

    def opened(self) -> list[tuple[str, str, OrderSide, OrderType, D | None]]:
        """Time, symbol, side, type and limit of each entry sent."""
        return [(f"{moment:%H:%M}", o.asset.symbol, o.side, o.order_type, o.limit_price) for moment, o in self.sent if o.intent is OrderIntent.OPEN]


@pytest.fixture
def day(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, sec: _Sec, caplog: pytest.LogCaptureFixture) -> Iterator[PaperDay]:
    caplog.set_level(logging.INFO)
    yield PaperDay(tmp_path, monkeypatch, sec)
    end_processes()


MORNING = _at(DAY, "08:00")


def test_a_paper_day_enters_protects_and_closes(day: PaperDay, sec: _Sec) -> None:
    day.trade({"AAA": _long(6), "BBB": _short(12), "CCC": _long(7)})
    day.answer(RELEASE, RELEASE, NOTHING)

    day.run(MORNING)

    assert day.orders() == [
        ("09:35", "BBB", SELL, OrderType.MARKET),  # the highest relative volume first
        ("09:35", "BBB", BUY, OrderType.STOP),
        ("09:35", "AAA", BUY, OrderType.MARKET),
        ("09:35", "AAA", SELL, OrderType.STOP),
        ("15:55", "BBB", BUY, OrderType.MARKET),
        ("15:55", "AAA", SELL, OrderType.MARKET),
    ]
    assert day.broker.positions == []
    assert sec.client.timeout == 5.0


def test_a_blocked_short_is_a_limit_just_above_the_national_bid(day: PaperDay, caplog: pytest.LogCaptureFixture) -> None:
    day.trade({"AAA": _blocked(12), "BBB": _blocked(7), "CCC": _short(6)})
    day.answer(RELEASE, RELEASE, RELEASE)
    day.market.bids = {"AAA": 89.2, "BBB": 89.123}

    day.run(MORNING)

    assert day.opened() == [
        ("09:35", "AAA", SELL, OrderType.LIMIT, D("89.21")),
        ("09:35", "BBB", SELL, OrderType.LIMIT, D("89.14")),
        ("09:35", "CCC", SELL, OrderType.MARKET, None),
    ]
    assert [(request.symbol_or_symbols, request.feed) for request in day.market.quote_requests] == [(["AAA", "BBB"], DataFeed.SIP)]
    assert _chosen(_logged(caplog, logging.INFO))[0].startswith("chosen 2016-03-15 AAA: short, limit, ")


@pytest.mark.parametrize(("bid", "entered"), [(71.0, False), (72.0, True), (108.0, True), (109.0, False), (None, False)])
def test_a_bid_far_from_the_bar_is_not_used(day: PaperDay, caplog: pytest.LogCaptureFixture, bid: float | None, entered: bool) -> None:
    """The opening bar closes at 90: 72 and 108 are exactly 20% away."""
    day.trade({"AAA": _blocked(6)})
    day.answer(RELEASE)
    day.market.bids = {} if bid is None else {"AAA": bid}

    day.run(MORNING)

    assert len(day.opened()) == entered
    assert _logged(caplog) == []


def test_sizes_are_those_of_the_trades_left(day: PaperDay, caplog: pytest.LogCaptureFixture) -> None:
    """Five strong trades fit at 98 / 5 = 19.6%; the sixth, without a bid, must not shrink them."""
    symbols = ["AAA", "BBB", "CCC", "DDD", "EEE"]
    day.trade(dict.fromkeys(symbols, _long(12)) | {"ZZZ": _blocked(12)})
    day.answer(*[RELEASE] * 6)

    day.run(MORNING)

    chosen = _chosen(_logged(caplog, logging.INFO))
    assert len(chosen) == 5 and all("share 0.196000" in line for line in chosen)


def test_a_stock_too_expensive_for_one_share_does_not_shrink_the_others(day: PaperDay, caplog: pytest.LogCaptureFixture) -> None:
    """Six strong trades get 16.3% each, too little for a share of the first one: the five others get 98 / 5 = 19.6%."""
    symbols = ["AAA", "BBB", "CCC", "DDD", "EEE"]
    price = 2 * float(day.start(MORNING).get_portfolio_value())
    day.trade({"HIGH": (1.02 * price, 1.04 * price, 1.01 * price, 1.03 * price, 13 * USUAL)} | dict.fromkeys(symbols, _long(12)))
    day.market.daily["HIGH"] = daily_bars(DAYS, price)
    day.answer(*[RELEASE] * 6)

    day.run(MORNING)

    first, *others = _chosen(_logged(caplog, logging.INFO))
    assert first == "chosen 2016-03-15 HIGH: long, market, relative volume 13.00, share 0.163333, quantity 0"
    assert [line.split()[2] for line in others] == [f"{symbol}:" for symbol in symbols]
    assert all("share 0.196000" in line for line in others)
    assert [symbol for _, symbol, *_ in day.opened()] == symbols


def test_a_failed_bid_request_drops_the_blocked_shorts_only(day: PaperDay, caplog: pytest.LogCaptureFixture) -> None:
    day.trade({"AAA": _blocked(12), "BBB": _long(6)})
    day.answer(RELEASE, RELEASE)
    day.market.quotes_fail = True

    day.run(MORNING)

    assert [(moment, symbol) for moment, symbol, *_ in day.opened()] == [("09:35", "BBB")]
    [error] = _logged(caplog)
    assert "stalled" in error and "AAA" in error


@pytest.mark.parametrize(("feed", "entered"), [("iex", ["AAA"]), ("sip", ["BBB"])])
def test_iex_skips_blocked_shorts_and_the_cost_rule(day: PaperDay, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture, feed: str, entered: list[str]) -> None:
    """AAA trades too few dollars for the cost rule, BBB is a blocked short."""
    monkeypatch.setenv("ALPACA_DATA_FEED", feed)
    day.trade({"BBB": _blocked(7), "AAA": _long(6, usual=1000.0)})
    _trade_today(day.market, {"AAA": _long(6, usual=1000.0)}, usual=1000.0)
    day.answer(RELEASE, RELEASE)
    day.market.bids = {"BBB": 89.0}

    day.run(MORNING)

    assert [symbol for _, symbol, *_ in day.opened()] == entered
    assert len(day.market.quote_requests) == (feed == "sip")
    assert len([m for m in _logged(caplog, logging.WARNING) if "spread" in m and "blocked" in m]) == (feed == "iex")


def test_iex_warns_once_a_day_although_the_choice_is_tried_again(day: PaperDay, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture) -> None:
    monkeypatch.setenv("ALPACA_DATA_FEED", "iex")
    day.last_day = DAY + timedelta(days=1)
    day.trade({"AAA": _long(6)})
    day.answer(503)

    day.run(MORNING)

    warnings = [record for record in caplog.records if "spread" in record.getMessage() and "blocked" in record.getMessage()]
    assert len(warnings) == 2


def test_real_money_does_not_start_on_iex(day: PaperDay, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("ALPACA_DATA_FEED", "iex")
    day.mode = TradingMode.LIVE
    day.trade({"AAA": _long(6)})
    day.answer(RELEASE)

    with pytest.raises(ConfigurationError, match="ALPACA_DATA_FEED=sip"):
        day.run(MORNING)

    assert day.sent == []


@pytest.mark.parametrize(("feed", "entries"), [("iex", 1), ("sip", 2)])
def test_real_money_on_iex_only_closes_what_is_open(day: PaperDay, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture, feed: str, entries: int) -> None:
    """A trade entered on SIP, a restart at noon on this feed, then a second day with a good opening."""
    tomorrow = DAY + timedelta(days=1)
    day.mode, day.last_day = TradingMode.LIVE, tomorrow
    day.trade({"AAA": _long(6)})
    day.market.opening["AAA", tomorrow] = _long(12)
    day.answer(_recent(_at(DAY, "08:00"), _at(tomorrow, "08:00")))
    day.run_until_killed(MORNING, _at(DAY, "12:00"))
    monkeypatch.setenv("ALPACA_DATA_FEED", feed)

    day.run(_at(DAY, "12:05"))

    assert len(day.opened()) == entries
    assert day.broker.positions == []
    assert len([message for message in _logged(caplog) if "ALPACA_DATA_FEED=sip" in message]) == (feed == "iex")


def test_a_stock_without_a_company_is_skipped_on_paper(day: PaperDay, sec: _Sec, caplog: pytest.LogCaptureFixture) -> None:
    day.trade({"AAA": _long(6), "BBB": _long(7)})
    day.answer(RELEASE)
    sec.answers[TICKERS] = {"0": {"cik_str": 1, "ticker": "AAA", "title": "AAA"}}

    day.run(MORNING)

    assert [symbol for _, symbol, *_ in day.opened()] == ["AAA"]
    assert any("BBB: no known SEC company" in message for message in _logged(caplog, logging.INFO))
    assert _logged(caplog) == []


def test_one_stock_the_sec_does_not_answer_for_is_skipped_with_an_error(day: PaperDay, caplog: pytest.LogCaptureFixture) -> None:
    day.trade({"AAA": _long(6), "BBB": _long(7)})
    day.answer(RELEASE, 503)

    day.run(MORNING)

    assert [(moment, symbol) for moment, symbol, *_ in day.opened()] == [("09:35", "AAA")]
    [error] = _logged(caplog)
    assert "BBB" in error and "503" in error


@pytest.mark.parametrize("failing", ["CIK0000000001.json", TICKERS])
def test_a_failed_sec_is_asked_again_until_0940(day: PaperDay, sec: _Sec, failing: str) -> None:
    day.trade({"AAA": _long(6)})
    day.answer(RELEASE)
    good, sec.answers[failing] = sec.answers[failing], 503
    day.start(MORNING)
    day.clock.at(_at(DAY, "09:35") + timedelta(seconds=50), lambda: sec.answers.update({failing: good}))

    day.strategy.executor.run()

    assert [(moment, symbol) for moment, symbol, *_ in day.opened()] == [("09:36", "AAA")]


def test_a_sec_that_never_answers_means_no_entry_after_0940(day: PaperDay, sec: _Sec, caplog: pytest.LogCaptureFixture) -> None:
    day.trade({"AAA": _long(6)})
    day.answer(503)
    asked_at: list[datetime] = []
    day.start(MORNING)
    choose = day.strategy.choose
    day.strategy.choose = lambda *args: (asked_at.append(day.clock.now()), choose(*args))[1]

    day.strategy.executor.run()

    assert day.opened() == []
    assert [f"{moment:%H:%M}" for moment in asked_at] == ["09:35", "09:36", "09:37", "09:38", "09:39"]


def test_a_day_without_a_setup_is_no_failure(day: PaperDay, sec: _Sec, caplog: pytest.LogCaptureFixture) -> None:
    day.trade({"AAA": _long(4)})

    day.run(MORNING)

    assert day.sent == [] and sec.asked == [TICKERS] and _logged(caplog) == []


# --- the SEC's list of tickers, paper and live ---------------------------------------------


def _old_tickers(sec: _Sec, cik: int, at: datetime) -> Path:
    """A copy of the SEC's list read at this time, in which AAA is this company."""
    path = sec.client.cache_dir / TICKERS
    path.write_text(json.dumps({"0": {"cik_str": cik, "ticker": "AAA", "title": "AAA"}}), encoding="utf-8")
    os.utime(path, (at.timestamp(), at.timestamp()))
    return path


def test_a_ticker_that_changed_company_is_todays(day: PaperDay, sec: _Sec) -> None:
    """The company that had the ticker until yesterday reported: nothing may be traded on it."""
    day.trade({"AAA": _long(6)})
    day.answer(NOTHING)
    sec.answers["CIK0000000009.json"] = RELEASE
    _old_tickers(sec, 9, _at(BEFORE[-1], "08:30"))

    day.run(MORNING)

    assert sec.asked == [TICKERS, "CIK0000000001.json"] and day.sent == []


def test_the_list_of_tickers_is_read_once_each_morning(day: PaperDay, sec: _Sec) -> None:
    """The copy of a morning is a few seconds less than a day old the next one, and is read again all the same."""
    day.last_day = DAY + timedelta(days=1)
    day.trade({"AAA": _long(6)})
    day.answer(RELEASE)
    path = _old_tickers(sec, 1, _at(BEFORE[-1], "08:30") + timedelta(seconds=2))
    asked_at: list[str] = []
    read = sec.client.tickers_by_cik

    def note(**kwargs: Any) -> dict[str, set[str]]:
        asked_at.append(f"{day.clock.now():%d %H:%M}")
        tickers = read(**kwargs)
        os.utime(path, (day.clock.now().timestamp() + 2,) * 2)
        return tickers

    sec.client.tickers_by_cik = note

    day.run(MORNING)

    assert asked_at == ["15 08:30", "16 08:30"]
    assert sec.asked.count(TICKERS) == 2


def test_a_late_start_reads_the_list_of_tickers_too(day: PaperDay, sec: _Sec) -> None:
    day.trade({"AAA": _long(6)})
    day.answer(RELEASE)
    _old_tickers(sec, 9, _at(BEFORE[-1], "08:30"))

    day.run(_at(DAY, "09:36"))

    assert sec.asked == [TICKERS, "CIK0000000001.json"]
    assert [symbol for _, symbol, *_ in day.opened()] == ["AAA"]


def test_an_old_list_of_tickers_serves_when_the_new_one_fails(day: PaperDay, sec: _Sec, caplog: pytest.LogCaptureFixture) -> None:
    day.trade({"AAA": _long(6)})
    day.answer(RELEASE)
    sec.answers[TICKERS] = 503
    _old_tickers(sec, 1, _at(BEFORE[-1], "08:30"))

    day.run(MORNING)

    assert [(moment, symbol) for moment, symbol, *_ in day.opened()] == [("09:35", "AAA")]
    assert _logged(caplog) == [] and any("using the cached copy" in message for message in _logged(caplog, logging.WARNING))


def test_a_failed_refresh_is_tried_once_a_day(day: PaperDay, sec: _Sec) -> None:
    """The preparation fails until 08:33 for another reason, and is made again each minute."""
    day.trade({"AAA": _long(6)})
    day.answer(RELEASE)
    sec.answers[TICKERS] = 503
    _old_tickers(sec, 1, _at(BEFORE[-1], "08:30"))
    day.start(MORNING)
    day.market.fails = lambda timeframe, asked: day.clock.now() < _at(DAY, "08:33")

    day.strategy.executor.run()

    assert sec.asked == [TICKERS, "CIK0000000001.json"]
    assert [symbol for _, symbol, *_ in day.opened()] == ["AAA"]


def test_an_empty_list_of_tickers_is_an_error(day: PaperDay, sec: _Sec, caplog: pytest.LogCaptureFixture) -> None:
    day.trade({"AAA": _long(6)})
    sec.answers[TICKERS] = {}

    day.run(MORNING)

    [error] = _logged(caplog)
    assert "list of tickers" in error and "empty" in error


def test_a_morning_without_any_list_of_tickers_is_an_error_and_the_choice_asks_again(day: PaperDay, sec: _Sec, caplog: pytest.LogCaptureFixture) -> None:
    day.trade({"AAA": _long(6)})
    day.answer(RELEASE)
    good, sec.answers[TICKERS] = sec.answers[TICKERS], 503
    day.start(MORNING)
    day.clock.at(_at(DAY, "09:00"), lambda: sec.answers.update({TICKERS: good}))

    day.strategy.executor.run()

    [error] = _logged(caplog)
    assert "list of tickers" in error and "503" in error
    assert [(moment, symbol) for moment, symbol, *_ in day.opened()] == [("09:35", "AAA")]


def test_paper_does_not_start_without_access_to_the_sec(day: PaperDay, monkeypatch: pytest.MonkeyPatch) -> None:
    def refuse(root: Path, *, timeout: float = 30.0) -> SecEdgarClient:
        raise ConfigurationError("Missing or blank SEC_EDGAR_USER_AGENT environment variable")

    monkeypatch.setattr(agent_earnings_open, "default_client", refuse)
    day.trade({"AAA": _long(6)})

    with pytest.raises(ConfigurationError, match="SEC_EDGAR_USER_AGENT"):
        day.run(MORNING)
