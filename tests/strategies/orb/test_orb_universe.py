"""ORB's monthly lists: ranked on the last session before the month, dead companies included."""

from __future__ import annotations

from datetime import date
from pathlib import Path

import pytest
from tests.strategies.common.all_stocks.all_stocks_helpers import daily_bars, stocks_with_bars, weekdays

from trading_agent_framework.utils.errors import UniverseHistoryError
from trading_agent_strategies.common.all_stocks.build import AllStocks
from trading_agent_strategies.common.all_stocks.listings import Listing
from trading_agent_strategies.common.opening import universe
from trading_agent_strategies.common.opening.universe import backtest_lists, opening_stocks
from trading_agent_strategies.orb.parameters import OrbParameters

DAYS = weekdays(date(2016, 1, 4), date(2016, 3, 31))
EVE = date(2016, 2, 29)  # last session before March
MARCH = date(2016, 3, 1)
PARAMS = OrbParameters()


def _listing(key: str, first: date = DAYS[0], last: date = DAYS[-1]) -> Listing:
    return Listing(key, key, key.partition("@")[0], None, key, first, last)


def _march(stocks: AllStocks, params: OrbParameters = PARAMS) -> tuple[str, ...]:
    return backtest_lists(stocks, DAYS, MARCH, date(2016, 3, 31), params)["2016-03"]


def test_only_the_session_before_the_month_ranks(tmp_path: Path) -> None:
    quiet, busy = daily_bars(DAYS, 100.0, volume=9000.0), daily_bars(DAYS, 100.0, volume=1000.0)
    quiet.loc["2016-02-29", "traded_volume"], busy.loc["2016-02-29", "traded_volume"] = 10.0, 20.0

    assert _march(stocks_with_bars(tmp_path, {_listing("QUIET"): quiet, _listing("BUSY"): busy})) == ("BUSY", "QUIET")


def test_the_price_must_be_above_five_dollars_on_the_prices_paid(tmp_path: Path) -> None:
    stocks = stocks_with_bars(tmp_path, {_listing("AT"): daily_bars(DAYS, 5.0, split=0.1), _listing("ABOVE"): daily_bars(DAYS, 5.01, split=10.0)})

    assert _march(stocks) == ("ABOVE",)


def test_the_list_is_cut_to_the_universe_size(tmp_path: Path) -> None:
    stocks = stocks_with_bars(tmp_path, {_listing(ticker): daily_bars(DAYS, 100.0, volume=volume) for ticker, volume in (("A", 1.0), ("B", 3.0), ("C", 2.0))})

    assert _march(stocks, OrbParameters(universe_size=2)) == ("B", "C")


def test_a_company_is_ranked_only_inside_its_own_period(tmp_path: Path) -> None:
    bars = daily_bars(DAYS, 100.0)  # Alpaca joins every company of a ticker in one series
    listings = [_listing("LAST@2016-03-15", last=EVE), _listing("GONE@2016-02-26", last=date(2016, 2, 26)), _listing("NEW", first=MARCH), _listing("OLD")]

    assert _march(stocks_with_bars(tmp_path, dict.fromkeys(listings, bars))) == ("LAST", "OLD")


def test_every_month_of_the_window_has_its_list(tmp_path: Path) -> None:
    stocks = stocks_with_bars(tmp_path, {_listing("OLD"): daily_bars(DAYS, 100.0), _listing("NEW", first=date(2016, 2, 10)): daily_bars(DAYS, 90.0)})

    assert backtest_lists(stocks, DAYS, date(2016, 2, 1), date(2016, 3, 31), PARAMS) == {"2016-02": ("OLD",), "2016-03": ("OLD", "NEW")}


def test_a_start_before_the_first_possible_day_is_refused(tmp_path: Path) -> None:
    with pytest.raises(UniverseHistoryError, match="2016-02-01"):
        backtest_lists(stocks_with_bars(tmp_path, {}), DAYS, date(2016, 1, 29), date(2016, 3, 31), PARAMS)


@pytest.mark.parametrize(
    ("start", "end", "asked"),
    [
        (date(2016, 2, 1), date(2016, 3, 31), (date(2017, 3, 1), date(2017, 3, 1))),
        (date(2016, 2, 1), date(2018, 5, 4), (date(2017, 3, 1), date(2018, 5, 4))),
        (date(2018, 1, 2), date(2018, 5, 4), (date(2018, 1, 2), date(2018, 5, 4))),
    ],
)
def test_the_universe_is_never_asked_for_months_it_cannot_build(monkeypatch: pytest.MonkeyPatch, tmp_path: Path, start: date, end: date, asked: tuple[date, date]) -> None:
    built = stocks_with_bars(tmp_path, {})
    calls: list[tuple[date, date]] = []

    def ensure(first: date, last: date) -> AllStocks:
        calls.append((first, last))
        return built

    monkeypatch.setattr(universe, "ensure_all_stocks", ensure)

    assert opening_stocks(start, end) is built
    assert calls == [asked]
