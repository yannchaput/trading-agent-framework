from __future__ import annotations

from datetime import date
from pathlib import Path

import pandas as pd
import pytest
from tests.strategies.common.all_stocks.all_stocks_helpers import Company, FakeBarsClient, market_sessions, weekdays

from trading_agent_framework.brokers.alpaca import market_data
from trading_agent_strategies.common.all_stocks.bars import ensure_bars, read_bars, split_lives
from trading_agent_strategies.common.all_stocks.listings import Candidate

START = date(2024, 1, 2)
END = date(2024, 3, 29)
BIG = Candidate("BIG", "1", "Big Lots", date(2024, 1, 17))
AAPL = Candidate("AAPL", None, "AAPL", None)


def _ensure(cache_dir: Path, client: FakeBarsClient, candidates: list[Candidate], start: date = START, end: date = END) -> list[str]:
    return ensure_bars(candidates, start, end, cache_dir=cache_dir, client=client, sessions=market_sessions(weekdays(date(2023, 1, 2), END)))


def test_both_prices_are_stored(tmp_path: Path) -> None:
    client = FakeBarsClient(END, [Company("AAPL", START, END, adjusted=170.8, traded=4.88, volume=50.0)])

    assert _ensure(tmp_path, client, [AAPL]) == []

    frame = read_bars(tmp_path, "AAPL")
    assert list(frame.columns) == ["open", "high", "low", "close", "volume", "traded_close", "traded_volume"]
    assert (frame["close"].iloc[0], frame["traded_close"].iloc[0], frame["traded_volume"].iloc[0]) == (170.8, 4.88, 50.0)
    assert frame.index[0] == market_sessions([START])[0].close


def test_dead_tickers_are_requested_as_of_a_date_they_were_used_and_live_ones_are_not(tmp_path: Path) -> None:
    tup = Candidate("TUP", "2", "Tupperware", date(2024, 1, 9))
    save = Candidate("SAVE", "3", "Spirit", date(2024, 2, 8))
    client = FakeBarsClient(END, [Company(ticker, START, date(2024, 2, 20)) for ticker in ("BIG", "TUP", "SAVE")])

    _ensure(tmp_path, client, [AAPL, BIG, save, tup])

    assert client.requested() == [(["AAPL"], None), (["BIG", "TUP"], "2024-01-09"), (["SAVE"], "2024-02-08")]


def test_one_ticker_with_two_companies_gives_two_files(tmp_path: Path) -> None:
    old, new = Candidate("BBBY", "1", "Bed Bath", date(2024, 1, 17)), Candidate("BBBY", "2", "Beyond", None)
    client = FakeBarsClient(END, [Company("BBBY", START, date(2024, 1, 31), adjusted=5.0), Company("BBBY", date(2024, 2, 15), END, adjusted=9.0)])

    _ensure(tmp_path, client, [old, new])

    first, second = read_bars(tmp_path, old.key), read_bars(tmp_path, new.key)
    assert (set(first["close"]), first.index[-1].date()) == ({5.0}, date(2024, 1, 31))
    assert (set(second["close"]), second.index[0].date()) == ({9.0}, date(2024, 2, 15))


def test_trailing_sessions_without_volume_are_removed(tmp_path: Path) -> None:
    client = FakeBarsClient(END, [Company("BIG", START, date(2024, 1, 31), idle=5)])

    _ensure(tmp_path, client, [BIG])

    assert read_bars(tmp_path, BIG.key).index[-1].date() == date(2024, 1, 31)


def test_cached_window_is_not_downloaded_again(tmp_path: Path) -> None:
    client = FakeBarsClient(END, [Company("AAPL", START, END)])
    _ensure(tmp_path, client, [AAPL])
    asked = len(client.requests)

    assert _ensure(tmp_path, client, [AAPL], start=date(2024, 2, 1)) == []

    assert len(client.requests) == asked


@pytest.mark.parametrize(
    ("silent", "candidate", "start", "asked_again"),
    [
        (91, BIG, date(2023, 1, 2), False),
        (90, BIG, date(2023, 1, 2), True),  # may still be a halt
        (91, AAPL, date(2023, 1, 2), True),  # listed today: it can trade again
        (91, BIG, date(2022, 12, 1), True),  # a wider window needs older bars
    ],
)
def test_a_stock_dead_for_long_is_not_downloaded_again_on_a_later_day(tmp_path: Path, silent: int, candidate: Candidate, start: date, asked_again: bool) -> None:
    days = weekdays(date(2023, 1, 2), END)
    client = FakeBarsClient(days[19], [Company(candidate.ticker, days[0], days[19])])
    _ensure(tmp_path, client, [candidate], start=days[0], end=days[19 + silent])
    client.requests = []

    assert _ensure(tmp_path, client, [candidate], start=start) == []

    assert bool(client.requests) == asked_again
    assert read_bars(tmp_path, candidate.key).index[-1].date() == days[19]


def test_wider_window_replaces_the_file(tmp_path: Path) -> None:
    client = FakeBarsClient(END, [Company("AAPL", date(2023, 1, 2), END)])
    _ensure(tmp_path, client, [AAPL])
    client.companies[0].adjusted = 50.0  # a split since the first download

    _ensure(tmp_path, client, [AAPL], start=date(2023, 6, 1))

    frame = read_bars(tmp_path, "AAPL")
    assert (frame.index[0].date(), set(frame["close"])) == (date(2023, 6, 1), {50.0})


def test_a_killed_download_resumes(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(market_data, "MAX_SYMBOLS_PER_REQUEST", 1)
    msft = Candidate("MSFT", None, "MSFT", None)
    client = FakeBarsClient(END, [Company("AAPL", START, END), Company("MSFT", START, END)])
    client.fail_after = 3  # AAPL adjusted and raw, MSFT adjusted, then the connection drops
    with pytest.raises(RuntimeError):
        _ensure(tmp_path, client, [AAPL, msft])
    client.fail_after, client.requests = None, []

    assert _ensure(tmp_path, client, [AAPL, msft]) == []

    assert client.requested() == [(["MSFT"], None)]


def test_a_price_file_that_was_removed_is_downloaded_again(tmp_path: Path) -> None:
    client = FakeBarsClient(END, [Company("AAPL", START, END)])
    _ensure(tmp_path, client, [AAPL])
    (tmp_path / "bars" / "AAPL.parquet").unlink()

    assert _ensure(tmp_path, client, [AAPL]) == []

    assert not read_bars(tmp_path, "AAPL").empty


def test_a_crash_while_a_file_is_replaced_does_not_leave_the_older_prices_in_use(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    client = FakeBarsClient(END, [Company("AAPL", date(2023, 1, 2), END)])
    _ensure(tmp_path, client, [AAPL])

    def disk_full(self: pd.DataFrame, *args: object, **kwargs: object) -> None:
        raise OSError("disk full")

    with monkeypatch.context() as patch:
        patch.setattr(pd.DataFrame, "to_parquet", disk_full)
        with pytest.raises(OSError, match="disk full"):
            _ensure(tmp_path, client, [AAPL], start=date(2023, 6, 1))
    client.companies[0].adjusted = 50.0

    _ensure(tmp_path, client, [AAPL])  # the window the older file covered

    assert set(read_bars(tmp_path, "AAPL")["close"]) == {50.0}


def test_a_stock_hidden_by_another_one_of_its_batch_is_asked_for_again(tmp_path: Path) -> None:
    """Alpaca leaves DOW out of an answer that holds DD, whose old bars it shares."""
    client = FakeBarsClient(END, [Company("DD", START, END), Company("DOW", START, END)])
    client.hidden_by = {"DOW": "DD"}

    assert _ensure(tmp_path, client, [Candidate(ticker, None, ticker, None) for ticker in ("DD", "DOW", "NONE")]) == ["NONE"]

    assert len(read_bars(tmp_path, "DOW")) == len(weekdays(START, END))
    assert client.requested() == [(["DD", "DOW", "NONE"], None), (["DOW", "NONE"], None)]


def test_no_bars_is_reported_and_leaves_no_older_file(tmp_path: Path) -> None:
    client = FakeBarsClient(END, [Company("AAPL", START, END)])
    _ensure(tmp_path, client, [AAPL])
    client.companies = []

    assert _ensure(tmp_path, client, [AAPL], start=date(2023, 6, 1)) == ["AAPL"]

    assert not (tmp_path / "bars" / "AAPL.parquet").exists()


def test_sessions_whose_adjusted_price_is_not_positive_are_removed(tmp_path: Path) -> None:
    """Alpaca adjusts a few stocks down to 0 or below (JTAI, PRSR): nobody can trade at that price."""
    client = FakeBarsClient(END, [Company("BIG", START, date(2024, 1, 31), adjusted=-5386.64, traded=9.82), Company("TUP", START, date(2024, 1, 31), adjusted=0.0)])

    assert _ensure(tmp_path, client, [BIG, Candidate("TUP", "2", "Tupperware", date(2024, 1, 9))]) == ["BIG@2024-01-17", "TUP@2024-01-09"]


@pytest.mark.parametrize(
    ("missing", "restart", "lives"),
    [
        (90, 1.0, 1),  # BIO-B can go months without a trade
        (91, 1.0, 2),
        (52, 80.0, 2),  # DBD came out of bankruptcy with new shares: $0.25, then $20.57
        (52, 3.0, 1),
        (10, 80.0, 1),  # a halt
        (11, 80.0, 2),
    ],
)
def test_a_series_is_split_where_another_stock_starts(missing: int, restart: float, lives: int) -> None:
    days = weekdays(date(2023, 1, 2), date(2023, 12, 29))
    traded = [*range(20), *range(20 + missing, 20 + missing + 5)]
    index = pd.DatetimeIndex([session.close for session in market_sessions(days)])
    frame = pd.DataFrame({"close": 1.0, "traded_volume": 0.0}, index=index[: traded[-1] + 1])
    frame.iloc[traded, 1] = 100.0  # the days between are served without volume, as Alpaca does for some stocks
    frame.iloc[20 + missing :, 0] = restart

    found = split_lives(frame, days)

    assert len(found) == lives
    assert (found[0].index[0], found[-1].index[-1]) == (index[0], index[traded[-1]])
    if lives == 2:
        assert (found[0].index[-1], found[1].index[0]) == (index[19], index[20 + missing])
