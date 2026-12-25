from __future__ import annotations

import inspect
import json
import logging
import sys
import threading
from dataclasses import replace
from datetime import UTC, date, datetime, tzinfo
from itertools import product
from pathlib import Path
from typing import Any

import httpx
import pandas as pd
import pytest
from tests.fakes import FakeCorporateActionsClient, FakeTradingClient, make_alpaca_calendar
from tests.strategies.common.all_stocks.all_stocks_helpers import Company, FakeBarsClient, weekdays

from trading_agent_framework.fundamentals.edgar_client import SecEdgarClient
from trading_agent_framework.utils.errors import UniverseHistoryError
from trading_agent_strategies.common import batch_us_stock_universe as batch
from trading_agent_strategies.common.all_stocks import build
from trading_agent_strategies.common.all_stocks.build import ALL_STOCKS, TOP_STOCKS, AllStocks, UniverseSpec, all_stocks_parameters, ensure_all_stocks, save_live_list, universe_parameters
from trading_agent_strategies.common.batch_us_stock_universe import HistoryPool
from trading_agent_strategies.common.universe_history import UniverseHistory

TODAY = date(2024, 9, 2)
YESTERDAY = date(2024, 8, 30)  # the last session before TODAY, a Monday
OLD = date(2022, 1, 3)
JANUARY, MARCH = date(2024, 1, 1), date(2024, 3, 1)
_COLUMNS = "adsh\tcik\tname\tsic\tform\tfiled\tinstance\n"


class Market:
    """The faked sources of a build: today's stocks, their bars, the SEC file and the corporate actions."""

    def __init__(self, tmp_path: Path) -> None:
        self.tmp_path = tmp_path
        self.today = TODAY
        self.live = ["AAPL"]
        self.unanswered: list[str] = []
        self.bars = FakeBarsClient(YESTERDAY, [Company("AAPL", OLD, YESTERDAY)])
        self.actions = FakeCorporateActionsClient()
        self.filings: list[tuple[int, str, str, str]] = []  # cik, name, ticker, YYYYMMDD
        self.tickers: dict[str, int] = {"AAPL": 320193}
        self.unpublished: set[str] = set()

    def _sec(self, request: httpx.Request) -> httpx.Response:
        if "company_tickers" in request.url.path:
            return httpx.Response(200, json={str(i): {"cik_str": cik, "ticker": ticker} for i, (ticker, cik) in enumerate(self.tickers.items())})
        raise AssertionError(f"unexpected SEC request {request.url}")

    def edgar(self) -> SecEdgarClient:
        market = self

        class Edgar(SecEdgarClient):
            def get_filers_table(self, year: int, quarter: int) -> str:
                from trading_agent_framework.utils.errors import FundamentalsNotFoundError

                if f"{year}q{quarter}" in market.unpublished:
                    raise FundamentalsNotFoundError("404")
                rows = [f for f in market.filings if (int(f[3][:4]), (int(f[3][4:6]) + 2) // 3) == (year, quarter)]
                return _COLUMNS + "".join(f"a\t{cik}\t{name}\t5331\t10-Q\t{filed}\t{ticker.lower()}-20240101_htm.xml\n" for cik, name, ticker, filed in rows)

        return Edgar("Test test@example.com", self.tmp_path / "sec", min_request_interval_seconds=0.0, transport=httpx.MockTransport(self._sec))

    def build(self, start: date = JANUARY, end: date = MARCH, spec: UniverseSpec = ALL_STOCKS) -> AllStocks:
        calendar = FakeTradingClient()
        calendar.calendar_response = [make_alpaca_calendar(day.isoformat()) for day in weekdays(OLD, date(2024, 9, 30))]
        return ensure_all_stocks(
            start,
            end,
            spec=spec,
            output_dir=self.tmp_path / "out",
            cache_dir=self.tmp_path / "cache",
            today=lambda: self.today,
            pool=lambda: HistoryPool(self.live, self.unanswered),
            edgar=self.edgar(),
            bars_client=self.bars,
            actions_client=self.actions,
            calendar_client=calendar,
        )

    def add(self, ticker: str, **price: float) -> None:
        """Add a stock of today that trades $200M a day at $100 unless `price` says otherwise."""
        self.live.append(ticker)
        self.bars.companies.append(Company(ticker, OLD, YESTERDAY, **{"volume": 2e6, **price}))

    def add_funds(self) -> None:
        """Prices for the funds the top stocks are cached with."""
        self.bars.companies += [Company(ticker, OLD, YESTERDAY, volume=5e6) for ticker in TOP_STOCKS.funds]

    def fail(self, ticker: str, last: date, *, cik: int = 768835) -> None:
        """Add a company that stopped trading on `last`, known from one filing."""
        self.bars.companies.append(Company(ticker, OLD, last))
        self.filings.append((cik, f"{ticker} INC", ticker, "20231207"))


@pytest.fixture
def market(tmp_path: Path) -> Market:
    return Market(tmp_path)


def test_a_dead_stock_is_listed_until_it_stops(market: Market) -> None:
    market.fail("BIG", date(2024, 2, 14))

    built = market.build()

    assert {month: sorted(symbols) for month, symbols in built.history.months.items()} == {"2024-01": ["AAPL", "BIG"], "2024-02": ["AAPL", "BIG"], "2024-03": ["AAPL"]}
    big = next(listing for listing in built.listings if listing.ticker == "BIG")
    assert (big.key, big.cik, big.last_session) == ("BIG@2023-12-07", "0000768835", date(2024, 2, 14))
    assert built.counts == {"live": 1, "dead": 1, "dead_without_bars": 0, "still_trading": 0, "filers_without_ticker": 0}


def test_a_stock_known_only_from_a_merger_is_listed(market: Market) -> None:
    market.bars.companies.append(Company("FRC", OLD, date(2024, 2, 14)))
    market.actions.add_merger("FRC", date(2024, 2, 15))

    assert "FRC" in market.build().history.months["2024-01"]


def test_a_reused_ticker_belongs_to_one_company_at_a_time(market: Market) -> None:
    """Alpaca serves today's BBBY with its OSTK years, which overlap Bed Bath & Beyond's."""
    market.fail("BBBY", date(2023, 11, 30), cik=886158)
    market.live.append("BBBY")
    market.tickers["BBBY"] = 1130713
    market.bars.companies.append(Company("BBBY", OLD, YESTERDAY, renamed=date(2024, 8, 1)))

    built = market.build()

    old, new = sorted((listing for listing in built.listings if listing.ticker == "BBBY"), key=lambda listing: listing.first_session)
    assert (old.cik, old.last_session) == ("0000886158", date(2023, 11, 30))
    assert (new.cik, new.first_session) == ("0001130713", date(2023, 12, 1))
    assert "BBBY" not in built.history.months["2024-01"]  # the new owner has under 63 sessions, the old one is gone
    assert built.history.months["2024-03"].count("BBBY") == 1


def test_a_company_found_under_two_tickers_is_listed_once(market: Market) -> None:
    """Audacy was found as AUD and as AUDA: Alpaca serves the same bars for both."""
    market.fail("AUD", date(2024, 2, 14))
    market.bars.companies.append(Company("AUDA", OLD, date(2024, 2, 14), volume=market.bars.companies[-1].volume))
    market.actions.add_worthless("AUDA", date(2024, 8, 9))

    built = market.build()

    assert [(listing.ticker, listing.cik) for listing in built.listings] == [("AAPL", "0000320193"), ("AUD", "0000768835")]
    assert "AUDA" not in built.history.months["2024-01"]


def test_a_company_that_changed_its_ticker_is_listed_under_the_last_one_it_traded_with(market: Market) -> None:
    """ATI Physical Therapy filed as FAII, a blank-check company, and ended as ATIP; its later over-the-counter ticker is not it."""
    last = date(2024, 2, 14)
    market.fail("FAII", last, cik=1815849)
    volume = market.bars.companies[-1].volume
    market.bars.companies += [Company("ATIP", OLD, last, volume=volume), Company("ATIPQ", OLD, last, volume=volume)]
    market.actions.add_merger("ATIP", date(2024, 3, 4))  # asked for as of a week before: after its last session, but nearest to it
    market.filings.append((1815849, "ATI PHYSICAL THERAPY", "ATIPQ", "20240320"))

    built = market.build()

    assert [(listing.ticker, listing.cik) for listing in built.listings] == [("AAPL", "0000320193"), ("ATIP", "0001815849")]


def test_a_company_that_changed_its_ticker_and_went_on_trading_is_listed_once(market: Market) -> None:
    """Owens & Minor was OMI until 2025; Alpaca serves ACH with the bars of its whole life, and the SEC does not know ACH."""
    market.fail("OMI", date(2024, 2, 14), cik=75252)
    market.live.append("ACH")
    market.bars.companies.append(Company("ACH", OLD, YESTERDAY, volume=market.bars.companies[-1].volume))

    built = market.build()

    assert [(listing.key, listing.cik) for listing in built.listings] == [("AAPL", "0000320193"), ("ACH", "0000075252")]
    assert sorted(built.history.months["2024-01"]) == ["AAPL", "ACH"]


def test_a_company_that_took_a_used_ticker_has_it_only_after_its_old_one(market: Market) -> None:
    """Black Hills was BKH until 2026, then HZN; Horizon Global was HZN until 2023, so HZN has no older bars of Black Hills."""
    renamed = date(2024, 2, 14)
    market.fail("BKH", renamed)
    volume = market.bars.companies[-1].volume
    market.bars.companies.append(Company("HZN", OLD, date(2023, 2, 7)))
    market.filings.append((1637655, "HORIZON GLOBAL", "HZN", "20230110"))
    market.live.append("HZN")
    market.tickers["HZN"] = 1130464
    market.bars.companies.append(Company("HZN", OLD, YESTERDAY, volume=volume, renamed=date(2023, 7, 3)))

    built = market.build()

    periods = {listing.key: (listing.first_session, listing.last_session) for listing in built.listings if listing.ticker != "AAPL"}
    assert periods["BKH@2023-12-07"][1] == renamed
    assert periods["HZN@2023-01-10"][1] == date(2023, 2, 7)
    assert periods["HZN"] == (date(2024, 2, 15), YESTERDAY)
    assert sorted(built.history.months["2024-01"]) == ["AAPL", "BKH"]


def _add_barrick(market: Market, *, randgold_report: str = "20230110", barrick_cik: int = 756894) -> None:
    """GOLD was Randgold, then Barrick from the next session on, which became B: Barnes had B until 2024."""
    last_randgold, last_as_gold = date(2023, 6, 30), date(2024, 5, 8)
    market.bars.companies += [
        Company("GOLD", OLD, last_randgold, traded=80.0),
        Company("GOLD", date(2023, 7, 3), last_as_gold, volume=5000.0),
        Company("B", OLD, date(2024, 1, 24)),
        Company("B", OLD, YESTERDAY, volume=5000.0, renamed=date(2024, 5, 9)),
    ]
    market.bars.joined_tickers = {"GOLD"}
    market.filings += [(1175580, "RANDGOLD RESOURCES LTD", "GOLD", randgold_report), (9984, "BARNES GROUP INC", "B", "20231029"), (756894, "BARRICK GOLD CORP", "ABX", "20230322")]
    market.live.append("B")
    market.tickers["B"] = barrick_cik


def test_a_ticker_taken_over_overnight_is_cut_where_the_next_company_starts(market: Market) -> None:
    _add_barrick(market)

    listings = {listing.key: listing for listing in market.build().listings}

    randgold, barrick = listings["GOLD@2023-01-10"], listings["GOLD@2024-05-08"]
    assert (randgold.cik, randgold.name, randgold.last_session) == ("0001175580", "RANDGOLD RESOURCES LTD", date(2023, 6, 30))
    assert (barrick.cik, barrick.name, barrick.file) == ("0000756894", "BARRICK GOLD CORP", randgold.file)
    assert (barrick.first_session, barrick.last_session) == (date(2023, 7, 3), date(2024, 5, 8))
    assert listings["B"].first_session == date(2024, 5, 9)
    assert listings["B@2023-10-29"].last_session == date(2024, 1, 24)


def test_a_series_is_not_cut_when_its_company_is_known_after_the_change(market: Market) -> None:
    """LION's report is from after the change: the prices up to its last session are its own."""
    _add_barrick(market, randgold_report="20240110")

    gold = [listing for listing in market.build().listings if listing.ticker == "GOLD"]

    assert [(listing.cik, listing.last_session) for listing in gold] == [("0001175580", date(2024, 5, 8))]


def test_a_series_is_not_cut_when_both_tickers_are_one_company(market: Market) -> None:
    """ESV and VAL have one SEC id."""
    _add_barrick(market, barrick_cik=1175580)
    market.actions.add_merger("GOLD", date(2023, 1, 17))

    gold = [listing for listing in market.build().listings if listing.ticker == "GOLD"]

    assert [(listing.cik, listing.last_session) for listing in gold] == [("0001175580", date(2024, 5, 8))]


def test_only_the_last_old_ticker_is_kept_beside_a_new_one_that_starts_later(market: Market) -> None:
    market.fail("ONE", date(2023, 10, 31))
    volume = market.bars.companies[-1].volume
    market.bars.companies.append(Company("TWO", OLD, date(2024, 2, 14), volume=volume))
    market.filings.append((768835, "TWO INC", "TWO", "20240110"))
    market.bars.companies.append(Company("NEW", OLD, date(2023, 2, 7)))
    market.filings.append((1637655, "ANOTHER COMPANY", "NEW", "20230110"))
    market.live.append("NEW")
    market.tickers["NEW"] = 1130464
    market.bars.companies.append(Company("NEW", OLD, YESTERDAY, volume=volume, renamed=date(2023, 7, 3)))

    keys = [listing.key for listing in market.build().listings]

    assert keys == ["AAPL", "NEW", "NEW@2023-01-10", "TWO@2024-01-10"]


def test_one_equal_bar_does_not_make_two_stocks_one(market: Market) -> None:
    last = date(2024, 2, 14)
    market.fail("GONE", last)
    other = Company("LIVE", OLD, YESTERDAY)
    market.live.append("LIVE")
    market.bars.companies.append(other)
    market.bars.volumes = {("LIVE", last): market.bars.companies[1].volume}

    assert [listing.ticker for listing in market.build().listings] == ["AAPL", "GONE", "LIVE"]


def test_a_stock_whose_security_number_changed_keeps_its_older_prices(market: Market) -> None:
    """Tandem's reverse split of 2017 gave it a new number; Alpaca lists such changes from 2023 on only."""
    market.live.append("TNDM")
    market.bars.companies.append(Company("TNDM", OLD, YESTERDAY, renumbered=date(2024, 6, 3)))

    built = market.build()

    assert "TNDM" in built.history.months["2024-01"]
    sessions = {listing.key: (listing.first_session, listing.last_session) for listing in built.listings}
    assert sessions == {"AAPL": sessions["AAPL"], "TNDM": sessions["AAPL"]}


def test_a_stock_cut_by_an_earlier_version_is_repaired_from_the_cache(market: Market) -> None:
    change = date(2024, 6, 3)
    market.live.append("TNDM")
    market.bars.companies.append(Company("TNDM", change, YESTERDAY))
    assert "TNDM" not in market.build().history.months["2024-01"]
    (market.tmp_path / "out" / ALL_STOCKS.history_file).unlink()
    market.bars.companies[-1] = Company("TNDM", OLD, YESTERDAY, renumbered=change)
    market.bars.requests = []

    assert "TNDM" in market.build().history.months["2024-01"]

    assert market.bars.requested() == [(["TNDM"], "2024-05-27")] * 2  # a look at the days around the change, then every price


def test_a_new_company_under_the_same_ticker_does_not_get_the_older_ones_prices(market: Market) -> None:
    """INBX was bought in 2024 and its spin-off took the ticker the next day."""
    change = date(2024, 6, 3)
    market.live.append("INBX")
    market.bars.companies += [Company("INBX", OLD, date(2024, 5, 31)), Company("INBX", change, YESTERDAY)]

    built = market.build()

    assert "INBX" not in built.history.months["2024-01"]
    assert [listing.first_session for listing in built.listings if listing.key == "INBX"] == [change]


@pytest.mark.parametrize(
    ("volume", "price"),
    [
        pytest.param(0.0, 100.0, id="the older stock no longer traded (ARRY)"),
        pytest.param(5000.0, 4.0, id="new shares after a bankruptcy (TDW)"),
    ],
)
def test_older_prices_joined_to_another_stock_are_not_kept(market: Market, volume: float, price: float) -> None:
    """Alpaca puts the years of an earlier stock in front of today's one, up to the day before, and both end with the same bars."""
    change = date(2024, 6, 3)
    today = Company("ARRY", change, YESTERDAY)
    market.live.append("ARRY")
    market.bars.companies.append(today)
    market.bars.older["ARRY"] = Company("ARRY", OLD, date(2024, 5, 31), adjusted=price, traded=price)
    market.bars.volumes = {("ARRY", day): volume for day in weekdays(OLD, date(2024, 5, 31))}

    built = market.build()

    assert "ARRY" not in built.history.months["2024-01"]
    assert [listing.first_session for listing in built.listings if listing.key == "ARRY"] == [change]


def test_no_price_volume_or_size_limit(market: Market) -> None:
    market.today = date(2024, 1, 10)
    market.live = ["".join(letters) for letters in product("ABCDEFGHIJK", repeat=3)]
    market.tickers = {}
    market.bars.companies = [Company(ticker, date(2023, 9, 20), YESTERDAY, traded=0.3, volume=10.0) for ticker in market.live]

    assert len(market.build(JANUARY, JANUARY).history.months["2024-01"]) == 11**3


def test_under_63_sessions_is_not_listed(market: Market) -> None:
    market.live.append("NEW")
    market.bars.companies.append(Company("NEW", date(2023, 12, 1), YESTERDAY))

    months = market.build().history.months

    assert "NEW" not in months["2024-02"]
    assert "NEW" in months["2024-03"]


def test_a_dead_candidate_still_trading_is_dropped(market: Market) -> None:
    market.fail("FUND", YESTERDAY)

    built = market.build()

    assert [listing.ticker for listing in built.listings] == ["AAPL"]
    assert (built.counts["dead"], built.counts["still_trading"]) == (0, 1)


def test_two_companies_in_one_price_series_are_two_listings(market: Market) -> None:
    """Alpaca serves Bed Bath's last $0.08 and Beyond's first $9 two years later in one `BBBY` series."""
    market.bars.joined = True
    market.fail("BBBY", date(2023, 11, 30), cik=886158)
    market.live.append("BBBY")
    market.tickers["BBBY"] = 1130713
    market.bars.companies.append(Company("BBBY", date(2024, 6, 3), YESTERDAY))

    built = market.build()

    assert [(listing.key, listing.file, listing.cik, listing.first_session, listing.last_session) for listing in built.listings if listing.ticker == "BBBY"] == [
        ("BBBY", "BBBY", "0001130713", date(2024, 6, 3), YESTERDAY),
        ("BBBY@2023-12-07", "BBBY@2023-12-07", "0000886158", date(2022, 10, 24), date(2023, 11, 30)),
    ]


def test_an_earlier_company_found_only_in_a_live_series_is_listed(market: Market) -> None:
    """Without a filing of its own candidate, the first life of a live ticker is a dead company; its filings name it."""
    market.bars.joined = True
    market.live.append("DBD")
    market.tickers["DBD"] = 28823
    market.filings.append((28823, "DIEBOLD NIXDORF", "DBD", "20231107"))
    market.bars.companies += [Company("DBD", OLD, date(2024, 2, 14), adjusted=2.0), Company("DBD", date(2024, 4, 30), YESTERDAY, adjusted=100.0)]

    built = market.build()

    old, new = sorted((listing for listing in built.listings if listing.ticker == "DBD"), key=lambda listing: listing.first_session)
    assert (old.key, old.file, old.cik, old.name, old.last_session) == ("DBD@2024-02-14", "DBD", "0000028823", "DIEBOLD NIXDORF", date(2024, 2, 14))
    assert (new.key, new.file, new.first_session) == ("DBD", "DBD", date(2024, 4, 30))
    assert (built.counts["live"], built.counts["dead"]) == (2, 1)
    assert market.build() == built


def test_missing_newest_quarter_warns(market: Market, caplog: pytest.LogCaptureFixture) -> None:
    market.unpublished = {"2024q1"}

    with caplog.at_level(logging.WARNING):
        market.build()

    assert "2024 Q1" in caplog.text


def test_missing_older_quarter_raises(market: Market) -> None:
    market.unpublished = {"2023q2"}

    with pytest.raises(UniverseHistoryError, match="2023 Q2"):
        market.build()


def test_a_quarter_that_is_not_over_is_not_asked_for(market: Market) -> None:
    market.unpublished = {"2024q3"}

    market.build(JANUARY, date(2024, 8, 1))


def test_live_stocks_without_bars_save_nothing(market: Market, tmp_path: Path) -> None:
    market.live.append("GONE")

    with pytest.raises(UniverseHistoryError, match="GONE"):
        market.build()

    assert not (tmp_path / "out").exists()


def test_dead_stocks_without_bars_are_counted(market: Market) -> None:
    market.filings.append((1, "NO BARS INC", "NOB", "20231207"))

    built = market.build()

    assert built.counts["dead_without_bars"] == 1
    assert "NOB" not in built.history.months["2024-01"]


def test_second_call_downloads_nothing(market: Market) -> None:
    market.fail("BIG", date(2024, 2, 14))
    first = market.build()
    market.bars.requests.clear()

    assert market.build() == first
    assert market.build(JANUARY, JANUARY) == first
    assert market.bars.requests == []


def test_a_new_month_rebuilds_every_month_from_one_pool(market: Market) -> None:
    market.build(JANUARY, JANUARY)
    market.live = ["AAPL", "MSFT"]
    market.bars.companies.append(Company("MSFT", OLD, YESTERDAY))
    market.today = date(2024, 9, 3)
    (market.tmp_path / "cache" / "pool.json").unlink()

    months = market.build(MARCH, MARCH).history.months

    assert {month: sorted(symbols) for month, symbols in months.items()} == dict.fromkeys(["2024-01", "2024-02", "2024-03"], ["AAPL", "MSFT"])


def test_start_before_alpacas_first_day_is_refused(market: Market) -> None:
    with pytest.raises(UniverseHistoryError, match="2017-03.*2016-01-04"):
        market.build(date(2017, 2, 1), date(2017, 3, 1))


def test_march_2017_is_the_first_month(market: Market) -> None:
    market.bars.fail_after = 1

    with pytest.raises(UniverseHistoryError, match="connection lost"):
        market.build(date(2017, 3, 1), date(2017, 3, 31))

    start = market.bars.requests[0].start
    assert start is not None and start.date() == date(2016, 1, 4)


@pytest.fixture
def top_market(market: Market) -> Market:
    """A market with the funds, where AAPL passes the filters of the top stocks."""
    market.add_funds()
    market.bars.companies[0].volume = 3e6
    return market


def test_the_filters_are_the_only_difference(top_market: Market) -> None:
    top_market.add("LOW", traded=5.0, volume=1e8)
    top_market.add("THIN", volume=1e4)
    top_market.fail("BIG", date(2024, 2, 14))
    top_market.bars.companies[-1].volume = 1e6

    everything = top_market.build().history.months
    top_market.tmp_path /= "top"
    top = top_market.build(spec=TOP_STOCKS)

    assert {month: sorted(symbols) for month, symbols in everything.items()} == {
        "2024-01": ["AAPL", "BIG", "LOW", "THIN"],
        "2024-02": ["AAPL", "BIG", "LOW", "THIN"],
        "2024-03": ["AAPL", "LOW", "THIN"],
    }
    assert top.history.months == {"2024-01": ("AAPL", "BIG"), "2024-02": ("AAPL", "BIG"), "2024-03": ("AAPL",)}


def test_parameters_name_the_mode_and_the_counts(market: Market) -> None:
    assert all_stocks_parameters(market.build()) == {
        "mode": "all_stocks_point_in_time",
        "history_built": "2024-09-02",
        "live": 1,
        "dead": 0,
        "dead_without_bars": 0,
        "still_trading": 0,
        "filers_without_ticker": 0,
    }


def test_the_live_list_has_every_symbol(tmp_path: Path) -> None:
    path = save_live_list(["MSFT", "AAPL"], tmp_path, TODAY)

    assert path == tmp_path / "us_stock_universe_all.json"
    saved = json.loads(path.read_text())
    assert (saved["date"], saved["symbols"]) == ("2024-09-02", ["AAPL", "MSFT"])


def _run_cli(monkeypatch: pytest.MonkeyPatch, *arguments: str) -> None:
    monkeypatch.setattr(sys, "argv", ["batch-universe", *arguments])
    batch.main()


def test_cli_saves_the_live_list(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(batch, "build_history_pool", lambda: HistoryPool(["AAPL"], []))

    _run_cli(monkeypatch, "--all-stocks", "--output-dir", str(tmp_path))

    assert json.loads((tmp_path / "us_stock_universe_all.json").read_text())["symbols"] == ["AAPL"]


def test_cli_builds_the_history(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, market: Market) -> None:
    built = market.build()
    calls = []

    def fake(start: date, end: date, *, output_dir: Path) -> AllStocks:
        calls.append((start, end, output_dir))
        return built

    monkeypatch.setattr(build, "ensure_all_stocks", fake)

    _run_cli(monkeypatch, "--all-stocks", "--history", "--start", "2024-01", "--end", "2024-03", "--output-dir", str(tmp_path))

    assert calls == [(JANUARY, MARCH, tmp_path)]


@pytest.mark.parametrize("arguments", [["--all-stocks", "--history"], ["--history"]])
def test_cli_exits_on_a_failed_build(arguments: list[str], tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    def failing(*_: object, **__: object) -> AllStocks:
        raise UniverseHistoryError("no bars")

    monkeypatch.setattr(build, "ensure_all_stocks", failing)

    with pytest.raises(SystemExit):
        _run_cli(monkeypatch, *arguments, "--start", "2024-01", "--output-dir", str(tmp_path))


def test_the_top_stocks_are_cut_to_the_largest_dollar_volume(top_market: Market) -> None:
    top_market.add("MSFT", volume=5e6)
    top_market.add("SMALL", volume=1e6)

    built = top_market.build(JANUARY, JANUARY, replace(TOP_STOCKS, top_n=2))

    assert built.history.months == {"2024-01": ("MSFT", "AAPL")}


def test_the_funds_are_cached_and_never_listed(top_market: Market) -> None:
    built = top_market.build(spec=TOP_STOCKS)

    assert sorted(listing.ticker for listing in built.listings) == ["AAPL", "GLD", "IEF", "SHV", "SPY"]
    assert set(built.history.months.values()) == {("AAPL",)}
    assert (built.counts["live"], built.history.pool_size) == (1, 1)


def test_a_fund_without_bars_saves_nothing(top_market: Market) -> None:
    top_market.bars.companies = [company for company in top_market.bars.companies if company.ticker != "SHV"]

    with pytest.raises(UniverseHistoryError, match="SHV"):
        top_market.build(spec=TOP_STOCKS)

    assert not (top_market.tmp_path / "out").exists()


def test_prices_that_stop_before_the_window_are_downloaded_again(market: Market) -> None:
    """Otherwise every stock would look delisted at the end of the window."""
    market.today = date(2024, 8, 5)
    market.build(JANUARY, date(2024, 8, 2))
    market.today = TODAY
    market.bars.requests.clear()

    market.build(JANUARY, date(2024, 8, 2))
    assert market.bars.requests == []

    built = market.build(JANUARY, YESTERDAY)
    assert market.bars.requests != []
    assert built.listings[0].last_session == YESTERDAY


def test_a_window_ending_today_is_built_once_a_day(market: Market) -> None:
    """Even on the first session of a month, which has no bar yet."""
    assert market.build(JANUARY, TODAY).history.months["2024-09"] == ("AAPL",)
    market.bars.requests.clear()

    market.build(JANUARY, TODAY)

    assert market.bars.requests == []


def _save(market: Market, history: UniverseHistory) -> Path:
    path = market.tmp_path / "out" / TOP_STOCKS.history_file
    history.save(path)
    return path


@pytest.mark.parametrize("change", [{"source": "yahoo"}, {"min_price": 5.0}, {"min_dollar_volume": 1.0}, {"top_n": 10}, {"lookback": 20}])
def test_a_history_built_another_way_is_replaced(top_market: Market, change: dict[str, object]) -> None:
    """Its months are dropped too: a Yahoo history starts in 2016, before the first month Alpaca allows."""
    saved = replace(UniverseHistory(TODAY, TODAY, 1200, 10.0, 20e6, 63, {"2016-01": ("OLD",), "2024-01": ("OLD",)}), **change)
    path = _save(top_market, saved)

    built = top_market.build(JANUARY, JANUARY, TOP_STOCKS)

    assert built.history.months == {"2024-01": ("AAPL",)}
    assert UniverseHistory.load(path) == built.history


def test_an_unreadable_history_is_an_error(market: Market) -> None:
    path = market.tmp_path / "out" / ALL_STOCKS.history_file
    path.parent.mkdir()
    path.write_text("{")

    with pytest.raises(UniverseHistoryError, match="unreadable"):
        market.build()


def test_old_yahoo_prices_are_refused(top_market: Market) -> None:
    bars = top_market.tmp_path / "cache" / "bars"
    bars.mkdir(parents=True)
    pd.DataFrame({"Close": [1.0], "Adj Close": [1.0]}, index=pd.DatetimeIndex(["2024-01-02"])).to_parquet(bars / "AAPL.parquet")
    (bars / "index.json").write_text(json.dumps({"AAPL": ["2015-01-01", "2024-09-02"]}))

    with pytest.raises(UniverseHistoryError, match="move .*cache"):
        top_market.build(spec=TOP_STOCKS)


def test_a_month_without_any_stock_is_refused(top_market: Market) -> None:
    top_market.bars.companies[0].traded = 5.0

    with pytest.raises(UniverseHistoryError, match="2024-01"):
        top_market.build(spec=TOP_STOCKS)

    assert not (top_market.tmp_path / "out").exists()


def test_the_parameters_of_the_top_stocks(top_market: Market) -> None:
    top_market.fail("BIG", date(2024, 2, 14))

    assert universe_parameters(top_market.build(spec=TOP_STOCKS)) == {
        "mode": "point_in_time",
        "history_built": "2024-09-02",
        "pool_date": "2024-09-02",
        "top_n": 1200,
        "pool_size": 1,
        "unanswered_count": 0,
        "bars_absent_count": 0,
        "live": 1,
        "dead": 1,
        "dead_without_bars": 0,
        "still_trading": 0,
        "filers_without_ticker": 0,
    }


def test_a_build_waits_for_another_one_and_uses_its_result(market: Market) -> None:
    first = market.build()
    (saved := market.tmp_path / "out" / ALL_STOCKS.history_file).rename(hidden := market.tmp_path / "hidden")
    market.bars.requests.clear()
    locked = threading.Event()

    def other_run() -> None:
        with batch._build_lock(market.tmp_path / "cache"):
            locked.set()
            threading.Event().wait(0.3)
            hidden.rename(saved)

    thread = threading.Thread(target=other_run)
    thread.start()
    assert locked.wait(5)

    assert market.build() == first
    thread.join()
    assert market.bars.requests == []


def test_a_pool_is_reused_until_the_next_month(market: Market) -> None:
    market.unanswered = ["UN1"]
    market.build(JANUARY, JANUARY)
    market.live, market.unanswered = ["AAPL", "MSFT"], []
    market.bars.companies.append(Company("MSFT", OLD, YESTERDAY))

    reused = market.build(JANUARY, MARCH).history
    market.today = date(2024, 10, 1)
    fresh = market.build(JANUARY, date(2024, 9, 2)).history

    assert (reused.pool_size, reused.unanswered) == (1, ("UN1",))
    assert (fresh.pool_size, fresh.unanswered) == (2, ())


def test_one_percent_of_stocks_without_bars_is_recorded_and_more_is_refused(market: Market) -> None:
    for i in range(98):
        market.add(f"S{i}")
    market.live.append("GONE")
    assert market.build().history.bars_absent == ("GONE",)

    market.live.append("LOST")
    (market.tmp_path / "cache" / "pool.json").unlink()
    with pytest.raises(UniverseHistoryError, match="2 of 101.*GONE, LOST"):
        market.build(JANUARY, date(2024, 4, 1))


def test_cli_builds_the_filtered_history(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, top_market: Market, capsys: pytest.CaptureFixture[str]) -> None:
    built = top_market.build(spec=TOP_STOCKS)
    calls = []

    def fake(start: date, end: date, *, output_dir: Path) -> AllStocks:
        calls.append((start, end, output_dir))
        return built

    monkeypatch.setattr(build, "ensure_universe_history", fake)

    _run_cli(monkeypatch, "--history", "--start", "2024-01", "--end", "2024-03", "--output-dir", str(tmp_path))

    assert calls == [(JANUARY, MARCH, tmp_path)]
    assert "2024-03: 1 symbols" in capsys.readouterr().out


def test_the_build_reads_the_annual_reports_of_foreign_companies() -> None:
    """Kirkland Lake Gold only filed 40-Fs."""

    class _Edgar:
        def get_filers_table(self, year: int, quarter: int) -> str:
            return "adsh\tcik\tname\tsic\tform\tfiled\tinstance\na\t1713443\tKIRKLAND LAKE GOLD LTD.\t1040\t40-F\t20210401\tkl-20201231.xml\n"

    edgar: Any = _Edgar()
    filers, _ = build._filers(edgar, date(2021, 4, 1), date(2021, 6, 30), date(2021, 8, 1))

    assert [filer.ticker for filer in filers] == ["KL"]


@pytest.mark.parametrize(
    ("now", "expected"),
    [
        pytest.param(datetime(2026, 12, 25, 3, 11, tzinfo=UTC), date(2026, 12, 24), id="the 25th in Paris, still the 24th in New York"),
        pytest.param(datetime(2026, 12, 25, 5, 10, tzinfo=UTC), date(2026, 12, 24), id="ten past midnight: Alpaca still refuses the prices of the 24th"),
        pytest.param(datetime(2026, 12, 25, 5, 20, tzinfo=UTC), date(2026, 12, 25), id="twenty past midnight"),
    ],
)
def test_the_build_date_is_the_one_in_new_york(monkeypatch: pytest.MonkeyPatch, now: datetime, expected: date) -> None:
    class _Clock(datetime):
        @classmethod
        def now(cls, tz: tzinfo | None = None) -> datetime:
            return now.astimezone(tz)

    monkeypatch.setattr(build, "datetime", _Clock)

    assert inspect.signature(ensure_all_stocks).parameters["today"].default() == expected
