from __future__ import annotations

import io
import logging
import threading
from datetime import date
from pathlib import Path

import pytest
from rich.console import Console
from yfinance.exceptions import YFRateLimitError

from trading_agent_framework.utils.errors import UniverseHistoryError
from trading_agent_strategies.common import batch_us_stock_universe as batch
from trading_agent_strategies.common.batch_us_stock_universe import (
    RateLimitGate,
    _filter_common_stocks,
    build_history_pool,
    get_extra_universe_symbols,
    is_rate_limit_error,
    merge_ticker_candidates,
    normalize_symbol,
    parse_ishares_csv,
    parse_nasdaq_rows,
    parse_nasdaq_symbols,
    parse_vanguard_holdings,
)
from trading_agent_strategies.common.universe_history import UniverseHistory


class FakeClock:
    """Deterministic now()/sleep() pair: sleep() advances the fake clock instead of blocking."""

    def __init__(self, start: float = 0.0) -> None:
        self.t = start
        self.sleep_calls: list[float] = []

    def now(self) -> float:
        return self.t

    def sleep(self, seconds: float) -> None:
        self.sleep_calls.append(seconds)
        self.t += seconds


_ISHARES_CSV = (
    "iShares Russell 1000 ETF\n"
    'Fund Holdings as of,"Sep 23, 2026"\n'
    'Inception Date,"May 15, 2000"\n'
    'Shares Outstanding,"116,750,000.00"\n'
    "\n"
    "Ticker,Name,Sector,Asset Class,Market Value,Weight (%),Notional Value,Quantity,Price,Location,"
    "Exchange,Currency,FX Rate,Market Currency,Accrual Date\n"
    '"NVDA","NVIDIA","Information Technology","Equity","3,628,087,416.66","7.41","3,628,087,416.66",'
    '"16,088,366.00","225.51","United States","NASDAQ","USD","1.00","USD","-"\n'
    '"MOG A","MOOG INC CLASS A","Industrials","Equity","273,002,314.10","0.36","273,002,314.10",'
    '"728,045.00","374.98","United States","NYSE","USD","1.00","USD","-"\n'
    '"XTSLA","BLK CSH FND TREASURY SL AGENCY","Cash and/or Derivatives","Money Market","26,009,026.49",'
    '"0.05","26,009,026.49","26,009,026.00","1.00","United States","-","USD","1.00","USD","-"\n'
    '"ESZ6","S&P500 EMINI DEC 26","Cash and/or Derivatives","Futures","0.00","0.00","62,568,625.00",'
    '"161.00","7,772.50","-","Index And Options Market","USD","1.00","USD","-"\n'
)


def test_normalize_symbol_uppercases_and_strips() -> None:
    assert normalize_symbol("  aapl  ") == "AAPL"


def test_normalize_symbol_converts_share_class_separators() -> None:
    assert normalize_symbol("BRK B") == "BRK-B"  # iShares
    assert normalize_symbol("BRK.B") == "BRK-B"  # Vanguard
    assert normalize_symbol("BRK/B") == "BRK-B"  # NASDAQ


def test_normalize_symbol_rejects_non_letter_content() -> None:
    assert normalize_symbol("-") is None
    assert normalize_symbol("USD") is not None  # letters-only still passes here
    assert normalize_symbol("") is None
    assert normalize_symbol("S&P500") is None


def test_normalize_symbol_rejects_units_and_warrants() -> None:
    # SPAC units and warrants are not common stocks, and Yahoo answers nothing for these spellings
    assert normalize_symbol("AAC.U") is None
    assert normalize_symbol("AAC.WS") is None
    assert normalize_symbol("RAC/WS") is None
    assert normalize_symbol("U") == "U"  # Unity: the ticker itself, not a suffix


def test_parse_ishares_csv_keeps_only_equity_rows() -> None:
    assert parse_ishares_csv(_ISHARES_CSV) == {"NVDA", "MOG-A"}


_VANGUARD_PAYLOAD = {
    "fund": {
        "entity": [
            {"ticker": "NVDA", "longName": "NVIDIA Corp."},
            {"ticker": "BRK.B", "longName": "Berkshire Hathaway Class B"},
            {"ticker": "", "longName": "BOWL AMERICA INC ESCOW LINE - NOV 2025"},
        ]
    }
}


def test_parse_vanguard_holdings_extracts_and_normalizes_tickers() -> None:
    assert parse_vanguard_holdings(_VANGUARD_PAYLOAD) == {"NVDA", "BRK-B"}


def _nasdaq_row(symbol: str, market_cap: str, price: str) -> dict:
    return {"symbol": symbol, "marketCap": market_cap, "lastsale": price}


def test_parse_nasdaq_rows_normalizes_slash_share_classes() -> None:
    rows = [_nasdaq_row("BRK/B", "$1.05T", "$450.00")]

    candidates = parse_nasdaq_rows(rows)

    assert candidates == [("BRK-B", 1.05e12)]


def test_parse_nasdaq_rows_drops_rows_below_market_cap_threshold() -> None:
    rows = [_nasdaq_row("TINY", "$500M", "$50.00")]

    assert parse_nasdaq_rows(rows) == []


def test_parse_nasdaq_rows_keeps_rows_with_unparseable_market_cap() -> None:
    rows = [_nasdaq_row("NEWCO", "$0.00", "$50.00")]

    assert parse_nasdaq_rows(rows) == [("NEWCO", 0.0)]


def test_merge_ticker_candidates_keeps_nasdaq_market_cap_for_overlapping_symbols() -> None:
    nasdaq_candidates = [("AAPL", 3.5e12)]

    merged = merge_ticker_candidates(nasdaq_candidates, {"AAPL", "IWM-ONLY"})

    assert set(merged) == {("AAPL", 3.5e12), ("IWM-ONLY", 0.0)}


def test_merge_ticker_candidates_with_no_extra_symbols_returns_nasdaq_candidates() -> None:
    nasdaq_candidates = [("AAPL", 3.5e12)]

    assert merge_ticker_candidates(nasdaq_candidates, set()) == [("AAPL", 3.5e12)]


def test_rate_limit_gate_wait_returns_immediately_with_no_active_cooldown() -> None:
    clock = FakeClock()
    gate = RateLimitGate(initial_backoff=30.0, max_backoff=300.0, now=clock.now, sleep=clock.sleep)

    gate.wait()

    assert clock.sleep_calls == []


def test_rate_limit_gate_wait_sleeps_out_the_full_cooldown_after_a_hit() -> None:
    clock = FakeClock()
    gate = RateLimitGate(initial_backoff=30.0, max_backoff=300.0, now=clock.now, sleep=clock.sleep)

    gate.on_rate_limited()
    gate.wait()

    assert clock.sleep_calls == [30.0]
    assert clock.t == 30.0


def test_rate_limit_gate_backoff_doubles_on_consecutive_hits_without_success() -> None:
    clock = FakeClock()
    gate = RateLimitGate(initial_backoff=30.0, max_backoff=300.0, now=clock.now, sleep=clock.sleep)

    gate.on_rate_limited()
    gate.wait()
    gate.on_rate_limited()
    gate.wait()

    assert clock.sleep_calls == [30.0, 60.0]


def test_rate_limit_gate_backoff_caps_at_max() -> None:
    clock = FakeClock()
    gate = RateLimitGate(initial_backoff=30.0, max_backoff=90.0, now=clock.now, sleep=clock.sleep)

    for _ in range(5):
        gate.on_rate_limited()
        gate.wait()

    assert clock.sleep_calls == [30.0, 60.0, 90.0, 90.0, 90.0]


def test_rate_limit_gate_on_success_resets_backoff_to_initial() -> None:
    clock = FakeClock()
    gate = RateLimitGate(initial_backoff=30.0, max_backoff=300.0, now=clock.now, sleep=clock.sleep)

    gate.on_rate_limited()
    gate.wait()
    gate.on_success()
    gate.on_rate_limited()
    gate.wait()

    assert clock.sleep_calls == [30.0, 30.0]


def test_is_rate_limit_error_detects_yfinance_rate_limit_error() -> None:
    assert is_rate_limit_error(YFRateLimitError()) is True


def test_is_rate_limit_error_detects_generic_429_message() -> None:
    assert is_rate_limit_error(Exception("HTTPError: 429 Client Error: Too Many Requests")) is True


def test_is_rate_limit_error_returns_false_for_unrelated_errors() -> None:
    assert is_rate_limit_error(ValueError("bad ticker")) is False


def test_get_extra_universe_symbols_unions_sources_and_tolerates_one_failure() -> None:
    def fetch_ishares_csv(url: str) -> str:
        if "russell-1000" in url:
            return _ISHARES_CSV
        raise RuntimeError("IWM endpoint down")

    def fetch_vanguard_holdings() -> dict:
        return _VANGUARD_PAYLOAD

    symbols = get_extra_universe_symbols(
        fetch_ishares_csv=fetch_ishares_csv,
        fetch_vanguard_holdings=fetch_vanguard_holdings,
    )

    assert symbols == {"NVDA", "MOG-A", "BRK-B"}


def test_the_live_batch_still_skips_a_failing_etf_source() -> None:
    def fetch_ishares_csv(url: str) -> str:
        return _ISHARES_CSV

    def fetch_vanguard_holdings() -> dict:
        raise RuntimeError("VTI endpoint down")

    symbols = get_extra_universe_symbols(
        fetch_ishares_csv=fetch_ishares_csv,
        fetch_vanguard_holdings=fetch_vanguard_holdings,
    )

    assert symbols == {"NVDA", "MOG-A"}


def _vti_fetchers(fetch_vanguard_holdings):
    return {"fetch_ishares_csv": lambda url: _ISHARES_CSV, "fetch_vanguard_holdings": fetch_vanguard_holdings}


def test_the_vti_texts_are_pinned(capsys: pytest.CaptureFixture[str]) -> None:
    def boom() -> dict:
        raise RuntimeError("down")

    batch._etf_symbols(**_vti_fetchers(boom), strict=False)
    out = " ".join(capsys.readouterr().out.split())
    assert "Failed to fetch VTI holdings: down" in out

    with pytest.raises(UniverseHistoryError) as failed:
        batch._etf_symbols(**_vti_fetchers(boom), strict=True)
    assert str(failed.value) == "VTI holdings failed: down"

    with pytest.raises(UniverseHistoryError) as empty:
        batch._etf_symbols(**_vti_fetchers(lambda: {"data": []}), strict=True)
    assert str(empty.value) == "VTI holdings returned no equity symbols"

    batch._etf_symbols(**_vti_fetchers(lambda: _VANGUARD_PAYLOAD), strict=True)
    assert "VTI (total market): 2 equity holdings" in " ".join(capsys.readouterr().out.split())


# ── history pool ────────────────────────────────────────────────────────────


def _ishares_csv(*tickers: str) -> str:
    rows = "".join(f'"{t}","{t} INC","Industrials","Equity","1.00","1.00","1.00","1.00","1.00","United States","NYSE","USD","1.00","USD","-"\n' for t in tickers)
    return (
        'Fund Holdings as of,"Sep 23, 2026"\n\n'
        "Ticker,Name,Sector,Asset Class,Market Value,Weight (%),Notional Value,Quantity,Price,Location,"
        "Exchange,Currency,FX Rate,Market Currency,Accrual Date\n" + rows
    )


def _vanguard_payload(*tickers: str) -> dict:
    return {"fund": {"entity": [{"ticker": t} for t in tickers]}}


def _pool_fetchers(
    nasdaq: list[str] = ("A", "B"),
    ishares: dict[str, tuple[str, ...]] | None = None,
    vanguard: tuple[str, ...] = ("D",),
) -> dict:
    by_name = ishares if ishares is not None else {"russell-1000": ("B", "C"), "russell-2000": ("B",)}

    def fetch_nasdaq_rows() -> list[dict]:
        return [_nasdaq_row(symbol, "$1.00B", "$50.00") for symbol in nasdaq]

    def fetch_ishares_csv(url: str) -> str:
        for key, tickers in by_name.items():
            if key in url:
                return _ishares_csv(*tickers)
        raise AssertionError(url)

    def fetch_vanguard_holdings() -> dict:
        return _vanguard_payload(*vanguard)

    return {
        "fetch_nasdaq_rows": fetch_nasdaq_rows,
        "fetch_ishares_csv": fetch_ishares_csv,
        "fetch_vanguard_holdings": fetch_vanguard_holdings,
    }


def test_parse_nasdaq_symbols_has_no_cap_or_price_filter_and_dedups() -> None:
    rows = [
        _nasdaq_row("TINY", "$500M", "$4.00"),
        _nasdaq_row("brk/b", "$1.05T", "$450.00"),
        _nasdaq_row("BRK.B", "", ""),
        _nasdaq_row("12345", "$1B", "$5.00"),
    ]

    assert parse_nasdaq_symbols(rows) == ["BRK-B", "TINY"]


def test_history_pool_logs_an_unknown_symbol_as_a_harmless_warning(caplog: pytest.LogCaptureFixture, monkeypatch: pytest.MonkeyPatch) -> None:
    yf_logger = logging.getLogger("yfinance")
    monkeypatch.setattr(yf_logger, "propagate", True)  # `yfinance_download()` switches it off for the whole process

    def lookup(symbol: str) -> bool:
        yf_logger.error('HTTP Error 404: {"description":"Quote not found for symbol: %s"}', symbol)
        yf_logger.error("HTTP Error 500: server error")
        return True

    _filter_common_stocks(["INH"], lookup)
    yf_logger.error("Quote not found for symbol: AFTER")  # outside the symbol check: untouched

    assert [r.levelname for r in caplog.records] == ["WARNING", "ERROR", "ERROR"]
    assert "Harmless" in caplog.records[0].getMessage()
    assert "Quote not found for symbol: INH" in caplog.records[0].getMessage()


def test_history_pool_keeps_small_and_cheap_listings() -> None:
    rows = [_nasdaq_row("TINY", "$500M", "$4.00")]
    fetchers = _pool_fetchers()
    fetchers["fetch_nasdaq_rows"] = lambda: rows

    pool = build_history_pool(**fetchers, is_common_stock=lambda symbol: True).symbols

    assert "TINY" in pool
    assert parse_nasdaq_rows(rows) == []


def test_history_pool_unions_the_sources_and_keeps_common_stocks_only() -> None:
    pool = build_history_pool(**_pool_fetchers(), is_common_stock=lambda symbol: symbol != "C").symbols

    assert pool == ["A", "B", "D"]


def _names(count: int) -> list[str]:
    """`count` letters-only symbols: AA, AB, ..."""
    return [chr(65 + index // 26) + chr(65 + index % 26) for index in range(count)]


def _two_hundred_candidates() -> dict:
    only_aa = {"russell-1000": ("AA",), "russell-2000": ("AA",)}
    return _pool_fetchers(nasdaq=_names(200), ishares=only_aa, vanguard=("AA",))


@pytest.mark.usefixtures("no_sleep")
def test_history_pool_stops_when_over_1_percent_of_the_info_fetches_fail() -> None:
    failed = set(_names(3))  # 3 of 200 candidates = 1.5%

    with pytest.raises(UniverseHistoryError, match="3 of 200"):
        build_history_pool(**_two_hundred_candidates(), is_common_stock=lambda symbol: None if symbol in failed else True)


@pytest.mark.usefixtures("no_sleep")
def test_history_pool_tolerates_exactly_the_limit_of_failed_info_fetches() -> None:
    failed = set(_names(2))  # 2 of 200 candidates = 1%, not above the limit

    pool = build_history_pool(**_two_hundred_candidates(), is_common_stock=lambda symbol: None if symbol in failed else True).symbols

    assert pool == sorted(set(_names(200)) - failed)


@pytest.mark.usefixtures("no_sleep")
def test_history_pool_counts_a_genuine_non_equity_answer_apart_from_a_failure() -> None:
    not_equity = set(_names(50))  # 25% answered "not common": legitimate, never an error

    pool = build_history_pool(**_two_hundred_candidates(), is_common_stock=lambda symbol: symbol not in not_equity).symbols

    assert len(pool) == 150


def test_unanswered_candidates_are_asked_once_more_after_a_pause(no_sleep: FakeClock) -> None:
    asked: list[str] = []

    def is_common_stock(symbol: str) -> bool | None:
        asked.append(symbol)
        return None if symbol in {"AA", "AB", "AC"} and asked.count(symbol) == 1 else True  # 1.5% fail the first time only

    details = build_history_pool(**_two_hundred_candidates(), is_common_stock=is_common_stock)

    assert details.symbols == sorted(_names(200))  # all three recovered on the second pass
    assert details.unanswered == []
    assert sorted(asked[-3:]) == ["AA", "AB", "AC"] and len(asked) == 203  # only the three, only once more
    assert no_sleep.sleep_calls == [30.0]  # after a pause through the shared rate-limit gate


def test_no_pause_when_every_candidate_answered(no_sleep: FakeClock) -> None:
    build_history_pool(**_pool_fetchers(), is_common_stock=lambda symbol: True)

    assert no_sleep.sleep_calls == []


@pytest.mark.usefixtures("no_sleep")
def test_the_candidates_still_unanswered_after_the_retry_are_returned_sorted() -> None:
    failed = set(_names(2))

    details = build_history_pool(**_two_hundred_candidates(), is_common_stock=lambda symbol: None if symbol in failed else True)

    assert details.unanswered == ["AA", "AB"]
    assert len(details.symbols) == 198


@pytest.mark.usefixtures("no_sleep")
def test_the_retry_pass_counts_only_the_still_unanswered_against_the_limit() -> None:
    asked: list[str] = []

    def is_common_stock(symbol: str) -> bool | None:
        asked.append(symbol)
        # 10 of 200 (5%) fail the first time; four of them keep failing: 4 > 2 still raises, and not 10.
        return None if symbol in set(_names(10)) and (asked.count(symbol) == 1 or symbol in set(_names(4))) else True

    with pytest.raises(UniverseHistoryError, match="4 of 200"):
        build_history_pool(**_two_hundred_candidates(), is_common_stock=is_common_stock)


@pytest.mark.parametrize(
    ("failing", "named"),
    [
        ("nasdaq", "NASDAQ"),
        ("iwb", "IWB"),
        ("iwm", "IWM"),
        ("vti", "VTI"),
    ],
)
def test_a_failing_source_stops_the_history_pool(failing: str, named: str) -> None:
    fetchers = _pool_fetchers()
    good_ishares = fetchers["fetch_ishares_csv"]

    def boom(*args: object) -> None:
        raise RuntimeError("source down")

    if failing == "nasdaq":
        fetchers["fetch_nasdaq_rows"] = boom
    elif failing == "vti":
        fetchers["fetch_vanguard_holdings"] = boom
    else:
        marker = "russell-1000" if failing == "iwb" else "russell-2000"

        def fetch_ishares_csv(url: str) -> str:
            if marker in url:
                raise RuntimeError("source down")
            return good_ishares(url)

        fetchers["fetch_ishares_csv"] = fetch_ishares_csv

    with pytest.raises(UniverseHistoryError, match=named):
        build_history_pool(**fetchers, is_common_stock=lambda symbol: True)


@pytest.mark.parametrize(
    ("kwargs", "named"),
    [
        ({"nasdaq": []}, "NASDAQ"),
        ({"ishares": {"russell-1000": (), "russell-2000": ("B",)}}, "IWB"),
        ({"ishares": {"russell-1000": ("B",), "russell-2000": ()}}, "IWM"),
        ({"vanguard": ()}, "VTI"),
    ],
)
def test_a_source_returning_nothing_stops_the_history_pool(kwargs: dict, named: str) -> None:
    with pytest.raises(UniverseHistoryError, match=named):
        build_history_pool(**_pool_fetchers(**kwargs), is_common_stock=lambda symbol: True)


def test_an_empty_history_pool_raises() -> None:
    with pytest.raises(UniverseHistoryError, match="empty"):
        build_history_pool(**_pool_fetchers(), is_common_stock=lambda symbol: False)


class _FakeTicker:
    """yf.Ticker stand-in: `infos[symbol]` is the info dict, or an exception to raise."""

    infos: dict[str, object] = {}
    calls: list[str] = []

    def __init__(self, symbol: str) -> None:
        self.symbol = symbol

    @property
    def info(self) -> dict:
        _FakeTicker.calls.append(self.symbol)
        result = _FakeTicker.infos[self.symbol]
        if isinstance(result, Exception):
            raise result
        return result


@pytest.fixture
def fake_yf(monkeypatch: pytest.MonkeyPatch) -> type[_FakeTicker]:
    _FakeTicker.infos = {}
    _FakeTicker.calls = []
    monkeypatch.setattr(batch.yf, "Ticker", _FakeTicker)
    monkeypatch.setattr(batch.time, "sleep", lambda seconds: None)
    return _FakeTicker


def test_the_real_common_stock_check_reads_the_quote_type(fake_yf: type[_FakeTicker]) -> None:
    fake_yf.infos = {
        "AAPL": {"quoteType": "EQUITY"},
        "SPY": {"quoteType": "ETF"},
        "ODD": {"marketCap": 5},
    }

    assert batch._is_common_stock("AAPL") is True
    assert batch._is_common_stock("SPY") is False
    assert batch._is_common_stock("ODD") is None  # an info with no quoteType is no answer, like a failed fetch


def test_the_real_common_stock_check_reports_an_empty_or_quote_type_less_info_as_unknown(fake_yf: type[_FakeTicker], caplog: pytest.LogCaptureFixture) -> None:
    fake_yf.infos = {"EMPTY": {}, "BLANK": {"quoteType": ""}, "NONE": {"quoteType": None}}

    with caplog.at_level(logging.WARNING):
        answers = [batch._is_common_stock(symbol) for symbol in ("EMPTY", "BLANK", "NONE")]

    assert answers == [None, None, None]
    assert "EMPTY" in caplog.text


def test_the_real_common_stock_check_reports_a_failed_fetch_as_unknown(fake_yf: type[_FakeTicker], caplog: pytest.LogCaptureFixture) -> None:
    fake_yf.infos = {"BAD": RuntimeError("yahoo down")}

    with caplog.at_level(logging.WARNING):
        assert batch._is_common_stock("BAD") is None  # not False: a failed fetch is no answer

    assert fake_yf.calls == ["BAD", "BAD", "BAD"]
    assert "BAD" in caplog.text


def test_the_history_pool_default_check_runs_the_real_filter(fake_yf: type[_FakeTicker]) -> None:
    fake_yf.infos = {"A": {"quoteType": "EQUITY"}, "B": {"quoteType": "ETF"}, "D": {"quoteType": "EQUITY"}, "C": {"quoteType": "EQUITY"}}

    assert build_history_pool(**_pool_fetchers()).symbols == ["A", "C", "D"]


@pytest.fixture
def no_sleep(monkeypatch: pytest.MonkeyPatch) -> FakeClock:
    """No real waiting: time.sleep does nothing and the shared rate-limit gate runs on a fake clock."""
    clock = FakeClock()
    monkeypatch.setattr(batch.time, "sleep", lambda seconds: None)
    monkeypatch.setattr(batch, "rate_limit_gate", RateLimitGate(30.0, 300.0, now=clock.now, sleep=clock.sleep))
    return clock


def _saved_history(months: dict[str, tuple[str, ...]], **overrides: object) -> UniverseHistory:
    fields = {
        "built": date(2024, 3, 1),
        "pool_date": date(2024, 3, 1),
        "top_n": 1200,
        "min_price": 10.0,
        "min_dollar_volume": 20_000_000.0,
        "lookback": 63,
        "months": months,
    }
    return UniverseHistory(**{**fields, **overrides})


# ── concurrent builds ───────────────────────────────────────────────────────


def test_a_build_that_has_to_wait_for_the_lock_says_so(tmp_path: Path, caplog: pytest.LogCaptureFixture, capsys: pytest.CaptureFixture[str]) -> None:
    cache = tmp_path / "cache"
    locked = threading.Event()
    release = threading.Event()

    def other_process() -> None:
        with batch._build_lock(cache):
            locked.set()
            release.wait(5)

    thread = threading.Thread(target=other_process)
    thread.start()
    assert locked.wait(5)
    waited: list[bool] = []

    def waiter() -> None:
        with batch._build_lock(cache):
            waited.append(True)

    with caplog.at_level(logging.WARNING, logger=batch.logger.name):
        second = threading.Thread(target=waiter)
        second.start()
        for _ in range(100):  # the waiter says so before it blocks; give it a moment, then release the first build
            if "waiting" in caplog.text:
                break
            threading.Event().wait(0.05)
        release.set()
        second.join(5)
        thread.join(5)

    assert waited == [True]  # it did get the lock once the first build ended
    assert "another universe-history build holds" in caplog.text
    assert "another universe-history build holds" in capsys.readouterr().out


def test_an_uncontended_build_lock_prints_nothing(tmp_path: Path, caplog: pytest.LogCaptureFixture, capsys: pytest.CaptureFixture[str]) -> None:
    with caplog.at_level(logging.WARNING, logger=batch.logger.name):
        with batch._build_lock(tmp_path / "cache"):
            pass

    assert caplog.text == ""
    assert capsys.readouterr().out == ""


_GOOD_INFO = {"quoteType": "EQUITY", "marketCap": 5e9, "currentPrice": 50.0, "averageVolume": 1_000_000}


@pytest.mark.parametrize(
    ("info", "reason"),
    [
        (None, "fetch failed"),
        ({"quoteType": "EQUITY"}, "no market cap"),
        ({**_GOOD_INFO, "quoteType": "ETF"}, "not a stock"),
        ({**_GOOD_INFO, "marketCap": 1e9}, "market cap below threshold"),
        ({**_GOOD_INFO, "currentPrice": 5.0}, "price below threshold"),
        ({**_GOOD_INFO, "averageVolume": 0}, "no volume"),
        ({**_GOOD_INFO, "averageVolume": 100}, "dollar volume below threshold"),
    ],
)
def test_screen_single_ticker_names_the_rejection_reason(monkeypatch, info, reason):
    monkeypatch.setattr(batch, "_fetch_yf_info", lambda ticker: info)

    assert batch._screen_single_ticker("XYZ") == (None, reason)


def test_screen_single_ticker_pass_has_no_reason(monkeypatch):
    monkeypatch.setattr(batch, "_fetch_yf_info", lambda ticker: _GOOD_INFO)

    row, reason = batch._screen_single_ticker("XYZ")

    assert row is not None
    assert row["symbol"] == "XYZ"
    assert reason == ""


def test_screen_tickers_reports_rejected_with_reason_split(monkeypatch):
    infos = {"A": _GOOD_INFO, "B": {**_GOOD_INFO, "marketCap": 1e9}, "C": {**_GOOD_INFO, "marketCap": 1e9}, "D": None}
    monkeypatch.setattr(batch, "_fetch_yf_info", lambda ticker: infos[ticker])
    out = io.StringIO()
    monkeypatch.setattr(batch, "console", Console(file=out, width=200))

    passed, rejected = batch.screen_tickers(list(infos), max_workers=1)

    text = out.getvalue()
    assert [row["symbol"] for row in passed] == ["A"]
    assert {reason: sorted(tickers) for reason, tickers in rejected.items()} == {"market cap below threshold": ["B", "C"], "fetch failed": ["D"]}
    assert "1 passed, 3 rejected" in text
    assert "2 market cap below threshold" in text
    assert "1 fetch failed" in text
    assert "failed," not in text.replace("fetch failed", "")


def _live_file() -> dict:
    rows = [{"symbol": "SMALL", "market_cap": 3e9}, {"symbol": "LARGE", "market_cap": 9e9}]
    rejected = {"fetch failed": ["B", "A"], "no volume": ["C"], "price below threshold": ["D"]}
    return batch.build_universe_json(rows, rejected, source="nasdaq")


def test_the_live_and_history_files_have_the_same_header() -> None:
    live, history = _live_file(), _saved_history({"2024-02": ("AAA",)}).to_json()

    assert list(live)[:-1] == list(history)[:-1]
    assert (list(live)[-1], list(history)[-1]) == ("symbols", "months")


def test_the_live_header_describes_the_screen() -> None:
    today = date.today().isoformat()

    assert _live_file() == {
        "built": today,
        "source": "nasdaq",
        "pool_date": today,
        "top_n": 1200,
        "min_market_cap": 2_000_000_000,
        "min_price": 10.0,
        "min_dollar_volume": 20_000_000,
        "lookback": 63,
        "pool_size": 6,
        "unanswered": ["A", "B"],
        "bars_absent": ["C"],
        "symbols": ["LARGE", "SMALL"],
    }


def test_the_live_file_is_saved_with_a_dated_copy(tmp_path: Path) -> None:
    batch.save_universe(_live_file(), tmp_path)

    dated = tmp_path / f"us_stock_universe_{date.today().isoformat()}.json"
    assert dated.read_text() == (tmp_path / "us_stock_universe.json").read_text()
