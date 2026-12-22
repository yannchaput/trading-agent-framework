from __future__ import annotations

import json
import logging
import sys
from datetime import date
from itertools import product
from pathlib import Path

import httpx
import pytest
from tests.fakes import FakeCorporateActionsClient, FakeTradingClient, make_alpaca_calendar
from tests.strategies.common.all_stocks.all_stocks_helpers import Company, FakeBarsClient, weekdays

from trading_agent_framework.fundamentals.edgar_client import SecEdgarClient
from trading_agent_framework.utils.errors import UniverseHistoryError
from trading_agent_strategies.common import batch_us_stock_universe as batch
from trading_agent_strategies.common.all_stocks import build
from trading_agent_strategies.common.all_stocks.build import AllStocks, all_stocks_parameters, ensure_all_stocks, save_live_list
from trading_agent_strategies.common.batch_us_stock_universe import HistoryPool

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

    def build(self, start: date = JANUARY, end: date = MARCH) -> AllStocks:
        calendar = FakeTradingClient()
        calendar.calendar_response = [make_alpaca_calendar(day.isoformat()) for day in weekdays(OLD, YESTERDAY)]
        return ensure_all_stocks(
            start,
            end,
            output_dir=self.tmp_path / "out",
            cache_dir=self.tmp_path / "cache",
            today=lambda: self.today,
            pool=lambda: HistoryPool(self.live, []),
            edgar=self.edgar(),
            bars_client=self.bars,
            actions_client=self.actions,
            calendar_client=calendar,
        )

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
    market.bars.companies += [Company("ATIP", OLD, last), Company("ATIPQ", OLD, last)]
    market.actions.add_merger("ATIP", date(2024, 3, 4))  # asked for as of a week before: after its last session, but nearest to it
    market.filings.append((1815849, "ATI PHYSICAL THERAPY", "ATIPQ", "20240320"))

    built = market.build()

    assert [(listing.ticker, listing.cik) for listing in built.listings] == [("AAPL", "0000320193"), ("ATIP", "0001815849")]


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
        ("BBBY@2023-12-07", "BBBY@2023-12-07", "0000886158", date(2022, 11, 28), date(2023, 11, 30)),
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
    with pytest.raises(UniverseHistoryError, match="2016-01-04"):
        market.build(date(2017, 2, 1), date(2017, 3, 1))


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


def test_cli_exits_on_a_failed_build(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    def failing(*_: object, **__: object) -> AllStocks:
        raise UniverseHistoryError("no bars")

    monkeypatch.setattr(build, "ensure_all_stocks", failing)

    with pytest.raises(SystemExit):
        _run_cli(monkeypatch, "--all-stocks", "--history", "--start", "2024-01", "--output-dir", str(tmp_path))
