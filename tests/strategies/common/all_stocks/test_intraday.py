"""One day of intraday bars for live and dead companies."""

from __future__ import annotations

from datetime import UTC, date, datetime, time
from pathlib import Path

import pytest
from alpaca.data.enums import Adjustment, DataFeed
from tests.fakes import ET
from tests.strategies.common.all_stocks.all_stocks_helpers import FakeIntradayClient, daily_bars, stocks_with_bars, weekdays

from trading_agent_framework.backtesting.data.day_cache import DayFetch
from trading_agent_framework.entities.asset import Asset
from trading_agent_framework.utils.errors import BacktestDataError
from trading_agent_strategies.common.all_stocks import intraday
from trading_agent_strategies.common.all_stocks.build import AllStocks
from trading_agent_strategies.common.all_stocks.intraday import intraday_fetch, listing_key
from trading_agent_strategies.common.all_stocks.listings import Listing

DAY = date(2016, 3, 1)
DAYS = weekdays(date(2016, 2, 1), date(2016, 3, 31))
AAPL, DOW, BIG, SAVE = Asset("AAPL"), Asset("DOW"), Asset("BIG"), Asset("SAVE")


def _live(ticker: str) -> Listing:
    return Listing(ticker, ticker, ticker, None, ticker, DAYS[0], date(2026, 12, 24))


def _dead(ticker: str, last: date) -> Listing:
    key = f"{ticker}@{last}"
    return Listing(key, key, ticker, None, ticker, DAYS[0], last)


@pytest.fixture
def stocks(tmp_path: Path) -> AllStocks:
    """Two stocks of today at 100 dollars, and two dead ones at 50, split 2 for 1 since."""
    live = {_live(ticker): daily_bars(DAYS, 100.0) for ticker in ("AAPL", "DOW")}
    dead = {_dead("BIG", date(2024, 9, 9)): daily_bars(DAYS, 50.0, split=2.0), _dead("SAVE", date(2024, 11, 18)): daily_bars(DAYS, 50.0, split=2.0)}
    return stocks_with_bars(tmp_path, live | dead)


def _fetch(client: FakeIntradayClient, stocks: AllStocks | None = None) -> DayFetch:
    return intraday_fetch(client, feed="sip", minutes=5, start=time(9, 30), end=time(9, 35), stocks=stocks)


def test_a_thousand_stocks_make_two_requests_of_the_opening_bar() -> None:
    client = FakeIntradayClient(lambda symbol, asof: 100.0)
    assets = [Asset(f"S{number}") for number in range(1000)]

    frames = _fetch(client)(DAY, assets)

    assert [len(request.symbol_or_symbols) for request in client.requests] == [500, 500]
    request = client.requests[0]
    assert (request.feed, request.adjustment, request.timeframe.value, request.asof) == (DataFeed.SIP, Adjustment.RAW, "5Min", None)
    assert request.start == datetime(2016, 3, 1, 9, 30, tzinfo=ET).astimezone(UTC).replace(tzinfo=None)
    assert request.end == datetime(2016, 3, 1, 9, 34, 59, tzinfo=ET).astimezone(UTC).replace(tzinfo=None)
    assert list(frames) == assets
    assert list(frames[assets[0]].index) == [datetime(2016, 3, 1, 9, 35, tzinfo=ET)]  # its close


def test_a_failed_download_raises() -> None:
    client = FakeIntradayClient(lambda symbol, asof: 100.0)
    client.error = RuntimeError("connection lost")

    with pytest.raises(BacktestDataError, match="2016-03-01.*connection lost"):
        _fetch(client)(DAY, [AAPL])


def test_dead_companies_are_asked_as_of_the_day(stocks: AllStocks) -> None:
    client = FakeIntradayClient(lambda symbol, asof: 100.0 if symbol == "AAPL" else 50.0)

    frames = _fetch(client, stocks)(DAY, [AAPL, BIG, SAVE])

    assert client.requested() == [(["AAPL"], None), (["BIG", "SAVE"], "2016-03-01")]
    assert set(frames) == {AAPL, BIG, SAVE}


def test_a_missing_dead_company_is_asked_again_as_of_its_last_month(stocks: AllStocks) -> None:
    client = FakeIntradayClient(lambda symbol, asof: 50.0 if asof != "2016-03-01" else None)  # they took their ticker later

    frames = _fetch(client, stocks)(DAY, [BIG, SAVE])

    assert client.requested() == [(["BIG", "SAVE"], "2016-03-01"), (["BIG"], "2024-09-09"), (["SAVE"], "2024-11-18")]
    assert set(frames) == {BIG, SAVE}


@pytest.mark.parametrize(
    ("price", "kept"),
    [
        (52.0, True),  # within 2% of the day's high, 51
        (52.1, False),
        (48.1, True),  # within 2% of the day's low, 49
        (47.9, False),
    ],
)
def test_bars_outside_the_days_range_are_another_companys(stocks: AllStocks, price: float, kept: bool) -> None:
    client = FakeIntradayClient(lambda symbol, asof: price)

    frames = _fetch(client, stocks)(DAY, [BIG])

    assert (set(frames), len(client.requests)) == (({BIG}, 1) if kept else (set(), 2))


@pytest.mark.parametrize(("price", "kept"), [(50.0, True), (7.0, False)])
def test_one_wild_print_does_not_remove_a_day_of_minutes(stocks: AllStocks, price: float, kept: bool) -> None:
    client = FakeIntradayClient(lambda symbol, asof: price)
    client.first_price = {"BIG": 80.0 if kept else 50.0}
    fetch = intraday_fetch(client, feed="sip", minutes=1, start=time(9, 30), end=time(16, 0), stocks=stocks)

    assert [len(frame) for frame in fetch(DAY, [BIG]).values()] == ([390] if kept else [])


def test_an_empty_answer_for_stocks_that_traded_raises(stocks: AllStocks) -> None:
    client = FakeIntradayClient(lambda symbol, asof: None)

    with pytest.raises(BacktestDataError, match="2016-03-01.*AAPL, DOW, BIG"):
        _fetch(client, stocks)(DAY, [AAPL, DOW, BIG])


def test_stocks_that_traded_but_have_no_bar_are_named_in_one_warning(stocks: AllStocks, caplog: pytest.LogCaptureFixture) -> None:
    client = FakeIntradayClient(lambda symbol, asof: {"AAPL": 100.0, "SAVE": 7.0}.get(symbol))  # SAVE's are another company's

    assert set(_fetch(client, stocks)(DAY, [AAPL, DOW, BIG, SAVE, Asset("SPY")])) == {AAPL}

    [record] = caplog.records
    assert (record.levelname, "DOW, BIG, SAVE" in record.getMessage(), "SPY" in record.getMessage()) == ("WARNING", True, False)


def test_answers_that_are_all_another_companys_do_not_stop_a_run(tmp_path: Path) -> None:
    dead = [_dead(ticker, date(2024, 9, 9)) for ticker in ("BIG", "SAVE", "TUP")]
    client = FakeIntradayClient(lambda symbol, asof: 7.0)

    assert _fetch(client, stocks_with_bars(tmp_path, dict.fromkeys(dead, daily_bars(DAYS, 50.0))))(DAY, [BIG, SAVE, Asset("TUP")]) == {}


def test_one_or_two_stocks_without_a_bar_do_not_stop_a_run(stocks: AllStocks, caplog: pytest.LogCaptureFixture) -> None:
    client = FakeIntradayClient(lambda symbol, asof: None)

    assert _fetch(client, stocks)(DAY, [AAPL, BIG]) == {}
    assert len(caplog.records) == 1


def test_a_bar_of_another_company_is_replaced_by_the_right_one(stocks: AllStocks) -> None:
    client = FakeIntradayClient(lambda symbol, asof: 7.0 if asof == "2016-03-01" else 50.0)

    assert _fetch(client, stocks)(DAY, [BIG])[BIG]["close"].tolist() == [50.0]


def test_a_stock_left_out_beside_another_one_is_asked_again_without_it(stocks: AllStocks) -> None:
    client = FakeIntradayClient(lambda symbol, asof: 100.0)
    client.hidden_by = {"DOW": "AAPL"}

    frames = _fetch(client, stocks)(DAY, [AAPL, DOW])

    assert client.requested() == [(["AAPL", "DOW"], None), (["DOW"], None)]
    assert set(frames) == {AAPL, DOW}


@pytest.mark.parametrize(("older", "kept"), [(100.0, True), (7.0, False)])
def test_a_stock_of_today_whose_security_number_changed_is_asked_as_of_the_day(stocks: AllStocks, older: float, kept: bool) -> None:
    client = FakeIntradayClient(lambda symbol, asof: older if asof else None)

    frames = _fetch(client, stocks)(DAY, [AAPL])

    assert client.requested() == [(["AAPL"], None), (["AAPL"], "2016-03-01")]
    assert (AAPL in frames) == kept


def test_a_dead_company_that_did_not_trade_that_day_is_not_asked(stocks: AllStocks) -> None:
    client = FakeIntradayClient(lambda symbol, asof: 50.0)

    assert _fetch(client, stocks)(date(2016, 4, 1), [BIG]) == {}
    assert client.requests == []


def test_the_key_is_the_company_that_owns_the_ticker_that_day(tmp_path: Path) -> None:
    old = Listing("BBBY@2023-06-14", "BBBY@2023-06-14", "BBBY", "1", "Bed Bath", date(2016, 1, 4), date(2023, 5, 2))
    new = Listing("BBBY", "BBBY", "BBBY", "2", "Beyond", date(2025, 8, 29), date(2026, 12, 24))
    key = listing_key(stocks_with_bars(tmp_path, {old: daily_bars([], 1.0), new: daily_bars([], 1.0)}))

    assert key(Asset("BBBY"), date(2023, 5, 2)) == "BBBY@2023-06-14"
    assert key(Asset("BBBY"), date(2025, 8, 29)) == "BBBY"
    assert key(Asset("SPY"), DAY) == "SPY"


class _TooManyRequests(Exception):
    """What the SDK raises on a 429, once its own three short retries are spent."""

    status_code = 429


def test_a_download_over_the_request_limit_waits_a_minute_and_goes_on(monkeypatch: pytest.MonkeyPatch) -> None:
    client = FakeIntradayClient(lambda symbol, asof: 100.0)
    client.error = _TooManyRequests("too many requests")
    waits: list[float] = []

    def sleep(seconds: float) -> None:
        waits.append(seconds)
        client.error = None

    monkeypatch.setattr(intraday, "sleep", sleep)

    assert set(_fetch(client)(DAY, [AAPL])) == {AAPL}
    assert waits == [60.0]


def test_a_request_limit_that_lasts_raises(monkeypatch: pytest.MonkeyPatch) -> None:
    client = FakeIntradayClient(lambda symbol, asof: 100.0)
    client.error = _TooManyRequests("too many requests")
    monkeypatch.setattr(intraday, "sleep", lambda seconds: None)

    with pytest.raises(BacktestDataError, match="too many requests"):
        _fetch(client)(DAY, [AAPL])
    assert len(client.requests) == 2
