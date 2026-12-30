"""`run_backtest` orchestration: builds the simulated clock/broker, runs the real
`StrategyExecutor` unmodified, writes the full report, and returns a `BacktestResult`.
"""

from __future__ import annotations

import json
from datetime import UTC, date, datetime, time, timedelta
from decimal import Decimal
from pathlib import Path
from zoneinfo import ZoneInfo

import pandas as pd
import pytest
from tests.backtesting.fakes import FakeBacktestDataSource
from tests.fakes import FakeBroker, FakeClock

from trading_agent_framework.backtesting.delistings import BANKRUPTCY, EndingLookup
from trading_agent_framework.backtesting.ledger import EquitySample, FillRecord
from trading_agent_framework.backtesting.runner import BacktestResult, _fee_totals, _session_equity_samples, run_backtest
from trading_agent_framework.backtesting.warmup import warmup_calendar_days
from trading_agent_framework.brokers.fees import TradingFeeFactory
from trading_agent_framework.config.env import BrokerKind
from trading_agent_framework.core.strategy import Strategy
from trading_agent_framework.entities.asset import Asset
from trading_agent_framework.entities.enums import OrderSide, OrderType
from trading_agent_framework.utils.clock import MarketSession
from trading_agent_framework.utils.errors import BacktestError

ET = ZoneInfo("America/New_York")
AAPL = Asset("AAPL")
SPY = Asset("SPY")


def _sessions(first_day: date, count: int) -> list[MarketSession]:
    sessions: list[MarketSession] = []
    day = first_day
    while len(sessions) < count:
        if day.weekday() < 5:
            sessions.append(
                MarketSession(
                    open=datetime.combine(day, time(9, 30), tzinfo=ET),
                    close=datetime.combine(day, time(16, 0), tzinfo=ET),
                )
            )
        day += timedelta(days=1)
    return sessions


def _bars(sessions: list[MarketSession], closes: list[float]) -> pd.DataFrame:
    return pd.DataFrame(
        {"open": closes, "high": [c + 1 for c in closes], "low": [c - 1 for c in closes], "close": closes, "volume": [1000.0] * len(closes)},
        index=pd.DatetimeIndex([s.close for s in sessions], name="timestamp"),
    )


def _placeholder_strategy(strategy_cls: type[Strategy], tmp_path: Path, start: datetime) -> Strategy:
    """A `Strategy` built against a throwaway `FakeBroker`/`FakeClock` pair purely to
    satisfy `Strategy.__init__`'s required `broker` argument (it reads `broker.clock`
    when no `clock=` is given). `run_backtest` overwrites both before `executor.run()`
    is ever called, so neither the fake broker nor its clock is ever actually used to
    trade -- mirrors `tests/core/test_runners.py`'s use of `FakeBroker` as a placeholder.
    """
    return strategy_cls(FakeBroker(FakeClock(start), "buyonce"), project_root=tmp_path)


class BuyOnceStrategy(Strategy):
    sleeptime = "1D"

    def on_trading_iteration(self) -> None:
        if self.first_iteration:
            self.submit_order(self.create_order(AAPL, 5, "buy"))


class IdleStrategy(Strategy):
    sleeptime = "1D"

    def on_trading_iteration(self) -> None:
        pass


def test_run_backtest_writes_every_expected_file(tmp_path: Path) -> None:
    sessions = _sessions(date(2026, 1, 5), 4)
    source = FakeBacktestDataSource()
    source.set_sessions(sessions)
    source.set_bars(AAPL, _bars(sessions, [150.0, 151.0, 152.0, 153.0]))
    source.set_bars(SPY, _bars(sessions, [400.0, 402.0, 401.0, 405.0]))

    start = sessions[0].open - timedelta(hours=1)
    strategy = _placeholder_strategy(BuyOnceStrategy, tmp_path, start)

    result = run_backtest(
        strategy,
        start=start,
        end=sessions[-1].close,
        budget=Decimal(10000),
        data_source=source,
        benchmark="SPY",
        timestep="day",
        slippage=Decimal(0),
        risk_free_rate=0.0,
    )

    assert isinstance(result, BacktestResult)
    for filename in ("settings.json", "metrics.json", "equity.parquet", "trades.parquet", "indicators.parquet"):
        assert (result.run_dir / filename).is_file()

    settings = json.loads((result.run_dir / "settings.json").read_text())
    assert settings["mode"] == "backtesting"
    assert settings["benchmark_symbol"] == "SPY"
    assert settings["backtesting_data_sources"] == "fake"

    equity = pd.read_parquet(result.run_dir / "equity.parquet")
    assert "benchmark_close" in equity.columns
    # Not `.notna().any()`: that passed at 6 non-null rows out of 23 while the column
    # was almost entirely broken (see the dedicated tests below).
    assert equity["benchmark_close"].notna().sum() == len(sessions)

    trades = pd.read_parquet(result.run_dir / "trades.parquet")
    assert len(trades) == 1  # the one order fills once

    assert "sharpe_strategy" in result.metrics


@pytest.mark.parametrize(
    ("naive_start", "naive_end", "expected"),
    [(True, True, "start, end"), (True, False, "start"), (False, True, "end")],
)
def test_run_backtest_rejects_naive_datetimes_with_a_clear_error(tmp_path: Path, naive_start: bool, naive_end: bool, expected: str) -> None:
    """Important whole-branch review finding: the README's own quickstart used
    `datetime.now()`, and the only symptom was `BacktestError: backtest run failed:
    can't compare offset-naive and offset-aware datetimes` raised from deep inside
    `BacktestClock.next_session()` -- nothing naming `start`/`end` or saying what to do.
    `MarketSession` requires tz-aware datetimes, so this is validated up front.
    """
    sessions = _sessions(date(2026, 1, 5), 2)
    source = FakeBacktestDataSource()
    source.set_sessions(sessions)
    source.set_bars(AAPL, _bars(sessions, [150.0, 151.0]))
    source.set_bars(SPY, _bars(sessions, [400.0, 401.0]))

    aware_start = sessions[0].open - timedelta(hours=1)
    aware_end = sessions[-1].close
    strategy = _placeholder_strategy(BuyOnceStrategy, tmp_path, aware_start)

    with pytest.raises(BacktestError, match="timezone-aware") as excinfo:
        run_backtest(
            strategy,
            start=aware_start.replace(tzinfo=None) if naive_start else aware_start,
            end=aware_end.replace(tzinfo=None) if naive_end else aware_end,
            budget=Decimal(10000),
            data_source=source,
            benchmark="SPY",
            timestep="day",
            slippage=Decimal(0),
            risk_free_rate=0.0,
        )

    # The message names the offending argument(s) -- the whole point of validating here.
    assert expected in str(excinfo.value)
    # ...and it is the up-front check, not the old obscure downstream comparison.
    assert "offset-naive" not in str(excinfo.value)
    assert not source.load_calls  # rejected before any data was even requested


def test_run_backtest_accepts_aware_datetimes_in_any_timezone(tmp_path: Path) -> None:
    """The validation is "aware", not "in the market's timezone" -- a UTC bound (what
    `smoke_backtest.py`-style code and most callers produce) must still work.
    """
    sessions = _sessions(date(2026, 1, 5), 2)
    source = FakeBacktestDataSource()
    source.set_sessions(sessions)
    source.set_bars(AAPL, _bars(sessions, [150.0, 151.0]))
    source.set_bars(SPY, _bars(sessions, [400.0, 401.0]))

    start = (sessions[0].open - timedelta(hours=1)).astimezone(UTC)
    strategy = _placeholder_strategy(BuyOnceStrategy, tmp_path, start)

    result = run_backtest(
        strategy,
        start=start,
        end=sessions[-1].close.astimezone(UTC),
        budget=Decimal(10000),
        data_source=source,
        benchmark="SPY",
        timestep="day",
        slippage=Decimal(0),
        risk_free_rate=0.0,
    )
    assert (result.run_dir / "metrics.json").is_file()


def test_run_backtest_rebinds_the_strategys_broker_and_clock(tmp_path: Path) -> None:
    from trading_agent_framework.backtesting.broker import BacktestBroker
    from trading_agent_framework.backtesting.clock import BacktestClock

    sessions = _sessions(date(2026, 1, 5), 2)
    source = FakeBacktestDataSource()
    source.set_sessions(sessions)
    source.set_bars(AAPL, _bars(sessions, [150.0, 151.0]))
    source.set_bars(SPY, _bars(sessions, [400.0, 401.0]))

    start = sessions[0].open - timedelta(hours=1)
    strategy = _placeholder_strategy(BuyOnceStrategy, tmp_path, start)

    run_backtest(
        strategy,
        start=start,
        end=sessions[-1].close,
        budget=Decimal(10000),
        data_source=source,
        benchmark="SPY",
        timestep="day",
        slippage=Decimal(0),
        risk_free_rate=0.0,
    )

    assert isinstance(strategy.broker, BacktestBroker)
    assert isinstance(strategy.clock, BacktestClock)


class RecordingStrategy(Strategy):
    """Mirrors `test_no_look_ahead.py`'s guardian strategy: records what it observed
    on every iteration so the test can assert no future bar ever leaked through. Also
    buys once (like `test_no_look_ahead.py`'s `OrderPlacingStrategy`) purely so the
    portfolio's equity curve isn't perfectly flat -- a flat curve has zero variance,
    which makes `compute_metrics`'s benchmark-correlation math divide by zero (a
    pre-existing, harmless-but-noisy edge case in `metrics.py`'s `_relative_stats`,
    unrelated to what this test is checking) and is not representative of a real run.
    """

    sleeptime = "1D"

    def initialize(self) -> None:
        self.vars.observations = []

    def on_trading_iteration(self) -> None:
        now = self.clock.now()
        bars = self.get_historical_prices(AAPL, 10, "day")
        latest_bar_close = bars.df.index[-1].to_pydatetime() if bars is not None and not bars.df.empty else None
        self.vars.observations.append({"now": now, "latest_bar_close": latest_bar_close})
        if self.first_iteration:
            self.submit_order(self.create_order(AAPL, 5, "buy"))


def test_run_backtest_never_lets_the_strategy_observe_an_unclosed_bar(tmp_path: Path) -> None:
    """The exact no-look-ahead guarantee from Task 9's guardian test, exercised through
    `run_backtest`'s own clock/broker wiring rather than by hand -- this is what proves
    `run_backtest` reproduces that wiring correctly instead of trusting it by inspection.
    """
    sessions = _sessions(date(2026, 1, 5), 5)
    closes = [150.0, 151.0, 149.0, 152.0, 153.0]
    source = FakeBacktestDataSource()
    source.set_sessions(sessions)
    source.set_bars(AAPL, _bars(sessions, closes))
    source.set_bars(SPY, _bars(sessions, closes))

    start = sessions[0].open - timedelta(hours=1)
    strategy = _placeholder_strategy(RecordingStrategy, tmp_path, start)

    run_backtest(
        strategy,
        start=start,
        end=sessions[-1].close,
        budget=Decimal(10000),
        data_source=source,
        benchmark="SPY",
        timestep="day",
        slippage=Decimal(0),
        risk_free_rate=0.0,
    )

    observations = strategy.vars.observations
    assert len(observations) == 5  # one iteration per session (sleeptime="1D")
    for i, obs in enumerate(observations):
        if obs["latest_bar_close"] is None:
            assert i == 0  # only the very first session has no prior closed bar at all
            continue
        assert obs["latest_bar_close"] <= obs["now"]
        assert obs["latest_bar_close"] < sessions[i].close  # never its own, still-forming bar


def test_run_backtest_computes_returns_at_session_cadence_not_raw_sample_cadence(tmp_path: Path) -> None:
    """Critical review finding on Task 15: `_run()` used to build `portfolio_returns`
    from every raw `EquitySample` in `broker.ledger.equity` -- one sample per clock
    advance (pre-open/open/pre-close/close under `Strategy`'s DEFAULT timing), not one
    per trading session. `benchmark_returns` has always been one row per session (built
    from `data_source.bars`), so the mismatch diluted every annualised strategy metric
    (`cagr_strategy` understated ~3.5x in the reviewer's repro over 4 sessions/15
    samples) and misaligned every strategy-vs-benchmark stat.

    This test does NOT override `minutes_before_opening`/`minutes_before_closing`/
    `minutes_after_closing` -- `BuyOnceStrategy` uses `Strategy`'s defaults (60/1/0),
    which is what actually produces the oversampling; overriding them to 0 would hide
    the bug rather than exercise it.
    """
    sessions = _sessions(date(2026, 3, 2), 4)  # Mon-Thu, 4 consecutive trading days
    aapl_closes = [150.0, 151.0, 152.0, 154.0]
    source = FakeBacktestDataSource()
    source.set_sessions(sessions)
    source.set_bars(AAPL, _bars(sessions, aapl_closes))
    source.set_bars(SPY, _bars(sessions, [400.0, 401.0, 399.0, 403.0]))

    start = sessions[0].open - timedelta(hours=1)
    strategy = _placeholder_strategy(BuyOnceStrategy, tmp_path, start)

    result = run_backtest(
        strategy,
        start=start,
        end=sessions[-1].close,
        budget=Decimal(10000),
        data_source=source,
        benchmark="SPY",
        timestep="day",
        slippage=Decimal(0),
        risk_free_rate=0.0,
    )

    broker = strategy.broker
    raw_samples = broker.ledger.equity
    # The bug's premise, verified rather than assumed: default timing genuinely
    # produces more raw equity samples than trading sessions (>= 1 per session for
    # pre-open/open/pre-close/close, vs. exactly `len(sessions)` sessions).
    assert len(raw_samples) > len(sessions)

    fills = broker.ledger.fills
    assert len(fills) == 1  # the one order fills once
    fill_time, fill_price = fills[0].time, fills[0].price
    cash_after_fill = Decimal(10000) - 5 * fill_price

    # Ground truth built from the broker's *actual recorded fill* (not by re-deriving
    # runner.py's own dedup algorithm): before the fill, equity is just the untouched
    # budget; from the fill's session onward, it's settled cash plus the 5-share
    # position revalued at that session's own closing price.
    expected_equity = [10000.0 if session.close < fill_time else float(cash_after_fill + 5 * Decimal(str(close))) for session, close in zip(sessions, aapl_closes, strict=True)]
    expected_values = pd.Series(expected_equity, index=pd.DatetimeIndex([s.close for s in sessions]))
    expected_returns = expected_values / expected_values.shift(fill_value=10000.0) - 1  # the first one from the budget
    assert len(expected_returns) == len(sessions)  # one return per session

    expected_total_return = float((1 + expected_returns).prod() - 1)
    expected_cagr = (1 + expected_total_return) ** (252 / len(expected_returns)) - 1

    assert result.metrics["total_return_strategy"] == pytest.approx(expected_total_return, rel=1e-9)
    assert result.metrics["cagr_strategy"] == pytest.approx(expected_cagr, rel=1e-6)

    # And explicitly not what the pre-fix code would have computed straight from the
    # raw, oversampled ledger samples -- proves this isn't accidentally the same number.
    old_index = [s.time for s in raw_samples]
    old_values = [float(s.portfolio_value) for s in raw_samples]
    old_returns = pd.Series(old_values, index=old_index).pct_change().dropna()
    old_total_return = float((1 + old_returns).prod() - 1)
    old_cagr = (1 + old_total_return) ** (252 / len(old_returns)) - 1
    assert result.metrics["cagr_strategy"] != pytest.approx(old_cagr, rel=1e-3)


def test_run_backtest_annualizes_metrics_at_session_cadence_even_with_a_minute_timestep(tmp_path: Path) -> None:
    """Bug found reviewing a real `news_binary` minute-timestep run: `_run` forwards the
    strategy's raw bar `timestep` straight into `compute_metrics` (`timestep=timestep`),
    but `portfolio_returns` is always the session-reduced series from
    `_session_equity_samples` -- one row per trading day, regardless of bar timestep. For
    `timestep="minute"` that mismatch makes `compute_metrics` annualize a DAILY series
    with `periods=98280` (minutes/year) instead of `252`, turning a sane ~13% CAGR into
    something like `1e20` (and the benchmark's small negative drift compounds toward
    -100%) -- exactly the "several metrics are negative"/nonsensical values reported
    against that run's `metrics.json`. Annualization must stay pinned to session (daily)
    cadence no matter what bar timestep the strategy trades on.
    """
    sessions = _sessions(date(2026, 3, 2), 4)  # Mon-Thu, 4 consecutive trading days
    aapl_closes = [150.0, 151.0, 152.0, 154.0]
    source = FakeBacktestDataSource()
    source.set_sessions(sessions)
    source.set_bars(AAPL, _bars(sessions, aapl_closes))
    source.set_bars(SPY, _bars(sessions, [400.0, 401.0, 399.0, 403.0]))

    start = sessions[0].open - timedelta(hours=1)
    strategy = _placeholder_strategy(BuyOnceStrategy, tmp_path, start)

    result = run_backtest(
        strategy,
        start=start,
        end=sessions[-1].close,
        budget=Decimal(10000),
        data_source=source,
        benchmark="SPY",
        timestep="minute",
        slippage=Decimal(0),
        risk_free_rate=0.0,
    )

    total_return = result.metrics["total_return_strategy"]
    n = len(sessions)  # one return per session
    expected_cagr = (1 + total_return) ** (252 / n) - 1  # day-cadence annualization, NOT 98280/n

    assert result.metrics["cagr_strategy"] == pytest.approx(expected_cagr, rel=1e-6)


def test_run_backtest_fetches_the_benchmark_at_daily_cadence_even_with_a_minute_timestep(tmp_path: Path) -> None:
    """Second bug found alongside the CAGR/periods one, reviewing the same `news_binary`
    minute-timestep run: `_run` fetches the benchmark with the strategy's raw bar
    `timestep` (`data_source.bars(benchmark_asset, cutoff, FULL_HISTORY, timestep)`),
    then computes `benchmark_returns` as `benchmark_series.pct_change()` straight off
    that fetch. For `timestep="minute"` that's a MINUTE-over-minute return series --
    once aligned by timestamp to the daily `portfolio_returns`, each kept row is SPY's
    move over its LAST ONE-MINUTE bar of the session, not the day's actual move. That
    silently wrecked every benchmark-relative stat in the real run (`total_return_benchmark`,
    `beta`, `alpha`, `correlation`, `r_squared`, `information_ratio`, `treynor_ratio`,
    and every `*_benchmark` ratio) without looking obviously wrong on its own (e.g. an
    implausibly low `correlation=0.07` against SPY for an SPY-adjacent strategy). The
    benchmark must always be fetched at daily cadence, matching the session-reduced
    `portfolio_returns` it's compared against.
    """
    sessions = _sessions(date(2026, 3, 2), 4)  # Mon-Thu, 4 consecutive trading days
    source = FakeBacktestDataSource()
    source.set_sessions(sessions)
    source.set_bars(AAPL, _bars(sessions, [150.0, 151.0, 152.0, 154.0]))
    # The real daily benchmark series -- served for ANY timestep with no more specific
    # override (see FakeBacktestDataSource.set_bars) -- vs. a deliberately different
    # series that only a `timestep="minute"` request would see, standing in for "the
    # last one-minute bar's close" rather than the day's real move.
    source.set_bars(SPY, _bars(sessions, [400.0, 404.0, 396.0, 412.0]))
    source.set_bars(SPY, _bars(sessions, [400.0, 400.4, 400.2, 400.6]), timestep="minute")

    start = sessions[0].open - timedelta(hours=1)
    strategy = _placeholder_strategy(BuyOnceStrategy, tmp_path, start)

    result = run_backtest(
        strategy,
        start=start,
        end=sessions[-1].close,
        budget=Decimal(10000),
        data_source=source,
        benchmark="SPY",
        timestep="minute",
        slippage=Decimal(0),
        risk_free_rate=0.0,
    )

    expected_benchmark_returns = pd.Series([400.0, 404.0, 396.0, 412.0], index=pd.DatetimeIndex([s.close for s in sessions])).pct_change().dropna()
    expected_total_return_benchmark = float((1 + expected_benchmark_returns).prod() - 1)

    assert result.metrics["total_return_benchmark"] == pytest.approx(expected_total_return_benchmark, rel=1e-9)


def test_run_backtest_total_returns_include_the_first_session(tmp_path: Path) -> None:
    """The first session was dropped: returns started at its close, not at the budget (benchmark: not at the previous close)."""
    history = _sessions(date(2026, 3, 2), 5)  # the first one is before the window
    sessions = history[1:]
    source = FakeBacktestDataSource()
    source.set_sessions(history)
    # Minute bars: the order sent at day 1's open skips the forming 9:31 bar and fills on the next one.
    minutes = [sessions[0].open + timedelta(minutes=1), sessions[0].open + timedelta(minutes=2), *(s.close for s in sessions)]
    aapl = pd.DataFrame({"open": 150.0, "high": 160.0, "low": 140.0, "close": [150.0, 150.0, 156.0, 152.0, 154.0, 155.0], "volume": 1000.0}, index=pd.DatetimeIndex(minutes, name="timestamp"))
    source.set_bars(AAPL, aapl)
    source.set_bars(SPY, _bars(history, [400.0, 410.0, 412.0, 411.0, 415.0]))

    start = sessions[0].open - timedelta(hours=1)
    strategy = _placeholder_strategy(BuyOnceStrategy, tmp_path, start)
    result = run_backtest(
        strategy,
        start=start,
        end=sessions[-1].close,
        budget=Decimal(8000),
        data_source=source,
        benchmark="SPY",
        timestep="minute",
        slippage=Decimal(0),
        risk_free_rate=0.0,
    )

    equity = pd.read_parquet(result.run_dir / "equity.parquet")
    values = equity["portfolio_value"]
    assert values.iloc[0] > 8000  # premise: something happened on day 1
    assert equity["return"].iloc[0] == pytest.approx(values.iloc[0] / 8000 - 1)
    assert result.metrics["total_return_strategy"] == pytest.approx(values.iloc[-1] / 8000 - 1)
    assert equity["benchmark_return"].iloc[0] == pytest.approx(410.0 / 400.0 - 1)
    assert result.metrics["total_return_benchmark"] == pytest.approx(415.0 / 400.0 - 1)


def _equity_parquet_for(tmp_path: Path, strategy_cls: type[Strategy], session_count: int = 6):
    """Run a real `run_backtest` over `session_count` sessions and return
    `(equity_dataframe, sessions)`.
    """
    sessions = _sessions(date(2026, 3, 2), session_count)
    closes = [150.0 + i for i in range(session_count)]
    source = FakeBacktestDataSource()
    source.set_sessions(sessions)
    source.set_bars(AAPL, _bars(sessions, closes))
    source.set_bars(SPY, _bars(sessions, [400.0 + (i % 3) for i in range(session_count)]))

    start = sessions[0].open - timedelta(hours=1)
    strategy = _placeholder_strategy(strategy_cls, tmp_path, start)
    result = run_backtest(
        strategy,
        start=start,
        end=sessions[-1].close,
        budget=Decimal(10000),
        data_source=source,
        benchmark="SPY",
        timestep="day",
        slippage=Decimal(0),
        risk_free_rate=0.0,
    )
    # Premise of the whole finding, verified rather than assumed: the raw ledger really
    # is oversampled relative to sessions, so a session-cadence parquet is a real
    # reduction and not an accident of this fixture.
    assert len(strategy.broker.ledger.equity) > len(sessions)
    return pd.read_parquet(result.run_dir / "equity.parquet"), sessions


def _assert_session_cadence_equity(equity: pd.DataFrame, sessions: list[MarketSession]) -> None:
    # One row per trading session -- NOT one per clock advance.
    assert len(equity) == len(sessions)
    assert list(equity.index) == [pd.Timestamp(s.close) for s in sessions]
    # Every session has a return (the first from the budget) and a benchmark close. These fixtures have no benchmark
    # close before the window, so only the first benchmark return is legitimately NaN.
    assert equity["benchmark_close"].notna().sum() == len(sessions)
    assert equity["benchmark_return"].notna().sum() == len(sessions) - 1
    assert equity["return"].notna().sum() == len(sessions)


def test_run_backtest_writes_a_session_cadence_equity_parquet_with_a_fully_joined_benchmark(
    tmp_path: Path,
) -> None:
    """Critical whole-branch review finding. `equity.parquet` never received the
    session-cadence fix `metrics.json`'s `portfolio_returns` got: `write_equity` was
    handed the RAW ledger (every clock advance) and joined the benchmark by exact
    timestamp equality against those raw instants. Reviewer's repro over 6 sessions,
    default timing: 23 rows, `benchmark_close` non-null on 6 of them (the ones that
    happened to land exactly on 16:00), `benchmark_return` non-null on NONE (isolated
    non-null values separated by holes -> pct_change is NaN everywhere).

    Uses `Strategy`'s DEFAULT timing deliberately -- that is what produces the
    oversampling; zeroing the minutes_* knobs would hide the bug.
    """
    equity, sessions = _equity_parquet_for(tmp_path, BuyOnceStrategy)
    _assert_session_cadence_equity(equity, sessions)


def test_run_backtest_reaches_the_last_session_when_end_is_a_bare_midnight(tmp_path: Path) -> None:
    """A bare-midnight `end` (how `Strategy.backtesting_end` is conventionally spelled) means "through
    the end of that day": both real data sources include that date's session. The benchmark series
    was read with `bars(benchmark, end, ...)`, an exact-instant cutoff, so it stopped BEFORE the last
    session's own 16:00 bar: `benchmark_close` was NaN on the last row of equity.parquet, and
    `metrics.json` silently dropped that session (benchmark return through the day before).
    """
    sessions = _sessions(date(2026, 3, 2), 6)
    spy_closes = [400.0, 402.0, 401.0, 405.0, 407.0, 410.0]
    source = FakeBacktestDataSource()
    source.set_sessions(sessions)
    source.set_bars(AAPL, _bars(sessions, [150.0 + i for i in range(6)]))
    source.set_bars(SPY, _bars(sessions, spy_closes))

    start = sessions[0].open - timedelta(hours=1)
    end = datetime.combine(sessions[-1].close.date(), time(0), tzinfo=ET)  # midnight BEFORE the last session opens
    strategy = _placeholder_strategy(BuyOnceStrategy, tmp_path, start)
    result = run_backtest(
        strategy,
        start=start,
        end=end,
        budget=Decimal(10000),
        data_source=source,
        benchmark="SPY",
        timestep="day",
        slippage=Decimal(0),
        risk_free_rate=0.0,
    )

    equity = pd.read_parquet(result.run_dir / "equity.parquet")
    _assert_session_cadence_equity(equity, sessions)  # 6 rows, every benchmark_close present
    assert equity["benchmark_close"].iloc[-1] == spy_closes[-1]
    metrics = json.loads((result.run_dir / "metrics.json").read_text())
    assert metrics["total_return_benchmark"] == pytest.approx(spy_closes[-1] / spy_closes[0] - 1)


class LateCloseBuyOnceStrategy(BuyOnceStrategy):
    """Same as `BuyOnceStrategy`, but with a non-default, publicly-overridable
    `minutes_after_closing` -- the exact knob round 2 of this review finding is about.
    """

    minutes_after_closing = 5


def test_run_backtest_session_cadence_survives_nonzero_minutes_after_closing(tmp_path: Path) -> None:
    """Round 2 of the Critical review finding on Task 15. Round 1's fix
    (`_session_equity_series`) bucketed equity samples with a `sample.time <=
    session.close` cutoff. `StrategyExecutor._run_session` makes a final
    `wait_until(session.close + minutes_after_closing)` call per session -- the one
    that produces that session's TRUE, fully-settled post-close equity sample -- and
    when `minutes_after_closing > 0` that sample's `time` is `> session.close`, so the
    old cutoff wrongly bucketed it into the *next* session instead: every session's
    recorded value lagged by one, and the last session's post-close sample was dropped
    off the end entirely (no session exists after the last one to catch it).

    This reuses the exact same 4-session/1-fill fixture as
    `test_run_backtest_computes_returns_at_session_cadence_not_raw_sample_cadence`,
    with `minutes_after_closing=5` instead of the default 0. The state at each
    session's close (cash + position revalued at that session's own closing price)
    does not depend on `minutes_after_closing` -- nothing trades between `close` and
    `close + minutes_after_closing` -- so the CORRECT expected equity/returns are
    identical to that default-timing test's. Only a buggy, shifted bucketing rule
    would produce a different number here, which is exactly what round 1's fix did.
    """
    sessions = _sessions(date(2026, 3, 2), 4)  # Mon-Thu, 4 consecutive trading days
    aapl_closes = [150.0, 151.0, 152.0, 154.0]
    source = FakeBacktestDataSource()
    source.set_sessions(sessions)
    source.set_bars(AAPL, _bars(sessions, aapl_closes))
    source.set_bars(SPY, _bars(sessions, [400.0, 401.0, 399.0, 403.0]))

    start = sessions[0].open - timedelta(hours=1)
    strategy = _placeholder_strategy(LateCloseBuyOnceStrategy, tmp_path, start)

    result = run_backtest(
        strategy,
        start=start,
        end=sessions[-1].close,
        budget=Decimal(10000),
        data_source=source,
        benchmark="SPY",
        timestep="day",
        slippage=Decimal(0),
        risk_free_rate=0.0,
    )

    broker = strategy.broker
    raw_samples = broker.ledger.equity
    assert len(raw_samples) > len(sessions)  # oversampling still occurs, as before

    fills = broker.ledger.fills
    assert len(fills) == 1
    fill_time, fill_price = fills[0].time, fills[0].price
    cash_after_fill = Decimal(10000) - 5 * fill_price

    # Same ground-truth formula as the default-timing test: correct per-session
    # equity, built from the broker's actual recorded fill, does not depend on
    # `minutes_after_closing`.
    expected_equity = [10000.0 if session.close < fill_time else float(cash_after_fill + 5 * Decimal(str(close))) for session, close in zip(sessions, aapl_closes, strict=True)]
    assert expected_equity == [10000.0, 10000.0, pytest.approx(10005.0), pytest.approx(10015.0)]

    expected_values = pd.Series(expected_equity, index=pd.DatetimeIndex([s.close for s in sessions]))
    expected_returns = expected_values / expected_values.shift(fill_value=10000.0) - 1  # the first one from the budget
    expected_total_return = float((1 + expected_returns).prod() - 1)
    expected_cagr = (1 + expected_total_return) ** (252 / len(expected_returns)) - 1

    assert result.metrics["total_return_strategy"] == pytest.approx(expected_total_return, rel=1e-9)
    assert result.metrics["cagr_strategy"] == pytest.approx(expected_cagr, rel=1e-6)

    # And explicitly not what the round-1-only fix (cutoff at `session.close`, not
    # `session[i+1].open`) would have computed -- proves the round-2 fix actually
    # changed the number for this configuration, not that a plausible number happened
    # to come out.
    round1_index: list[datetime] = []
    round1_values: list[float] = []
    sample_index = 0
    last_value: float | None = None
    for session in sessions:
        while sample_index < len(raw_samples) and raw_samples[sample_index].time <= session.close:
            last_value = float(raw_samples[sample_index].portfolio_value)
            sample_index += 1
        if last_value is not None:
            round1_index.append(session.close)
            round1_values.append(last_value)
    round1_returns = pd.Series(round1_values, index=pd.DatetimeIndex(round1_index)).pct_change().dropna()
    round1_total_return = float((1 + round1_returns).prod() - 1)
    round1_cagr = (1 + round1_total_return) ** (252 / len(round1_returns)) - 1
    assert result.metrics["cagr_strategy"] != pytest.approx(round1_cagr, rel=1e-3)


def test_equity_parquet_session_cadence_survives_nonzero_minutes_after_closing(
    tmp_path: Path,
) -> None:
    """`equity.parquet`'s half of the round-2 `minutes_after_closing` failure mode,
    mirroring `test_run_backtest_session_cadence_survives_nonzero_minutes_after_closing`
    for `metrics.json`. With `minutes_after_closing=5` no clock advance lands exactly on
    16:00 any more, so the old raw-ledger exact-timestamp benchmark join matched
    *nothing*: `benchmark_close` was null on ALL 23 rows in the reviewer's repro (down
    from a lucky 6 under default timing). The session-close re-stamping makes the join
    independent of that knob entirely.
    """
    equity, sessions = _equity_parquet_for(tmp_path, LateCloseBuyOnceStrategy)
    _assert_session_cadence_equity(equity, sessions)


def test_run_backtest_widens_only_the_eager_benchmark_load_by_warmup(tmp_path: Path) -> None:
    """`warmup_trading_days` widens the eager benchmark `load()` call's start bound by
    exactly `warmup_calendar_days`'s output, so warm-up history reaches the benchmark
    asset even though it is only lazily fetched (via `get_historical_prices`) for other
    tickers. The end bound and the exact call count are untouched.
    """
    sessions = _sessions(date(2026, 1, 5), 4)
    source = FakeBacktestDataSource()
    source.set_sessions(sessions)
    source.set_bars(AAPL, _bars(sessions, [150.0, 151.0, 152.0, 153.0]))
    source.set_bars(SPY, _bars(sessions, [400.0, 402.0, 401.0, 405.0]))

    start = sessions[0].open - timedelta(hours=1)
    end = sessions[-1].close
    strategy = _placeholder_strategy(BuyOnceStrategy, tmp_path, start)

    run_backtest(
        strategy,
        start=start,
        end=end,
        budget=Decimal(10000),
        data_source=source,
        benchmark="SPY",
        timestep="day",
        slippage=Decimal(0),
        risk_free_rate=0.0,
        warmup_trading_days=10,
    )

    expected_start = start - timedelta(days=warmup_calendar_days(10))
    assert source.load_windows == [(expected_start, end)]


def test_run_backtest_warmup_never_becomes_an_extra_simulated_session(tmp_path: Path) -> None:
    """Widening the eager benchmark load must never widen `sessions()`/the clock: the
    number of simulated session rows in `equity.parquet` is identical whether or not
    `warmup_trading_days` is passed.
    """

    def _run(warmup_trading_days: int, subdir: str) -> int:
        sessions = _sessions(date(2026, 1, 5), 4)
        source = FakeBacktestDataSource()
        source.set_sessions(sessions)
        source.set_bars(AAPL, _bars(sessions, [150.0, 151.0, 152.0, 153.0]))
        source.set_bars(SPY, _bars(sessions, [400.0, 402.0, 401.0, 405.0]))

        start = sessions[0].open - timedelta(hours=1)
        strategy = _placeholder_strategy(BuyOnceStrategy, tmp_path / subdir, start)

        result = run_backtest(
            strategy,
            start=start,
            end=sessions[-1].close,
            budget=Decimal(10000),
            data_source=source,
            benchmark="SPY",
            timestep="day",
            slippage=Decimal(0),
            risk_free_rate=0.0,
            warmup_trading_days=warmup_trading_days,
        )
        return len(pd.read_parquet(result.run_dir / "equity.parquet"))

    assert _run(0, "no_warmup") == _run(10, "with_warmup")


def test_run_backtest_records_warmup_trading_days_in_settings(tmp_path: Path) -> None:
    sessions = _sessions(date(2026, 1, 5), 2)
    source = FakeBacktestDataSource()
    source.set_sessions(sessions)
    source.set_bars(AAPL, _bars(sessions, [150.0, 151.0]))
    source.set_bars(SPY, _bars(sessions, [400.0, 401.0]))

    start = sessions[0].open - timedelta(hours=1)
    strategy = _placeholder_strategy(BuyOnceStrategy, tmp_path / "explicit", start)

    result = run_backtest(
        strategy,
        start=start,
        end=sessions[-1].close,
        budget=Decimal(10000),
        data_source=source,
        benchmark="SPY",
        timestep="day",
        slippage=Decimal(0),
        risk_free_rate=0.0,
        warmup_trading_days=10,
    )
    settings = json.loads((result.run_dir / "settings.json").read_text())
    assert settings["warmup_trading_days"] == 10


def test_run_backtest_defaults_warmup_trading_days_to_zero_in_settings(tmp_path: Path) -> None:
    sessions = _sessions(date(2026, 1, 5), 2)
    source = FakeBacktestDataSource()
    source.set_sessions(sessions)
    source.set_bars(AAPL, _bars(sessions, [150.0, 151.0]))
    source.set_bars(SPY, _bars(sessions, [400.0, 401.0]))

    start = sessions[0].open - timedelta(hours=1)
    strategy = _placeholder_strategy(BuyOnceStrategy, tmp_path / "default", start)

    result = run_backtest(
        strategy,
        start=start,
        end=sessions[-1].close,
        budget=Decimal(10000),
        data_source=source,
        benchmark="SPY",
        timestep="day",
        slippage=Decimal(0),
        risk_free_rate=0.0,
    )
    settings = json.loads((result.run_dir / "settings.json").read_text())
    assert settings["warmup_trading_days"] == 0


class ShortingIdleStrategy(IdleStrategy):
    allow_short = True


@pytest.mark.parametrize(("strategy_cls", "expected"), [(IdleStrategy, False), (ShortingIdleStrategy, True)])
def test_run_backtest_passes_allow_short_to_the_broker_and_the_settings(tmp_path: Path, strategy_cls: type[Strategy], expected: bool) -> None:
    source, sessions = _four_session_source()
    start = sessions[0].open - timedelta(hours=1)
    strategy = _placeholder_strategy(strategy_cls, tmp_path, start)

    result = run_backtest(
        strategy,
        start=start,
        end=sessions[-1].close,
        budget=Decimal(10000),
        data_source=source,
        benchmark="SPY",
        timestep="day",
        slippage=Decimal(0),
        risk_free_rate=0.0,
    )

    assert strategy.broker.allow_short is expected
    assert json.loads((result.run_dir / "settings.json").read_text())["allow_short"] is expected


def test_run_backtest_rejects_negative_warmup_trading_days_with_value_error(tmp_path: Path) -> None:
    """A negative `warmup_trading_days` must raise `ValueError` (from
    `warmup_calendar_days`'s own validation), not get wrapped into a `BacktestError`
    by `run_backtest`'s catch-all -- and that must hold regardless of which
    `data_source` is passed, since prior to this fix a caller reaching this through
    `Strategy.run_backtesting()`'s default data source saw a raw `ValueError` while a
    caller passing an explicit `data_source` saw the exact same bad input wrapped into
    a `BacktestError` instead.
    """
    sessions = _sessions(date(2026, 1, 5), 2)
    source = FakeBacktestDataSource()
    source.set_sessions(sessions)
    source.set_bars(AAPL, _bars(sessions, [150.0, 151.0]))
    source.set_bars(SPY, _bars(sessions, [400.0, 401.0]))

    start = sessions[0].open - timedelta(hours=1)
    strategy = _placeholder_strategy(BuyOnceStrategy, tmp_path / "negative_warmup", start)

    with pytest.raises(ValueError, match="trading_days must be >= 0"):
        run_backtest(
            strategy,
            start=start,
            end=sessions[-1].close,
            budget=Decimal(10000),
            data_source=source,
            benchmark="SPY",
            timestep="day",
            slippage=Decimal(0),
            risk_free_rate=0.0,
            warmup_trading_days=-1,
        )
    assert not source.load_calls  # rejected before any data was even requested


def test_run_backtest_captures_warnings_logged_during_the_eager_data_load(tmp_path: Path) -> None:
    """A `data_source.load(...)` that logs a WARNING (e.g. `YahooBacktestData` logging
    "no data for ticker") must have that warning land in the run's log file, not be
    lost to `logging.lastResort`'s raw stderr dump -- which is what happens if logging
    is configured (`setup_strategy_logging`) only after this eager, pre-executor load
    call, since `run_backtest`'s `data_source.load(...)` happens before the strategy's
    `on_trading_iteration` ever runs.
    """
    import logging

    class WarningOnLoadDataSource(FakeBacktestDataSource):
        def load(self, assets, start, end, timestep) -> None:
            super().load(assets, start, end, timestep)
            logging.getLogger("trading_agent_framework.backtesting.data.yahoo").warning("No Yahoo data for %s in range %s to %s", "GONE", start.date(), end.date())

    sessions = _sessions(date(2026, 1, 5), 2)
    source = WarningOnLoadDataSource()
    source.set_sessions(sessions)
    source.set_bars(AAPL, _bars(sessions, [150.0, 151.0]))
    source.set_bars(SPY, _bars(sessions, [400.0, 401.0]))

    start = sessions[0].open - timedelta(hours=1)
    strategy = _placeholder_strategy(BuyOnceStrategy, tmp_path / "warn_on_load", start)

    result = run_backtest(
        strategy,
        start=start,
        end=sessions[-1].close,
        budget=Decimal(10000),
        data_source=source,
        benchmark="SPY",
        timestep="day",
        slippage=Decimal(0),
        risk_free_rate=0.0,
    )

    log_content = (result.run_dir / "backtest.log").read_text(encoding="utf-8")
    assert "No Yahoo data for GONE" in log_content


def _four_session_source() -> tuple[FakeBacktestDataSource, list[MarketSession]]:
    sessions = _sessions(date(2026, 1, 5), 4)
    source = FakeBacktestDataSource()
    source.set_sessions(sessions)
    source.set_bars(AAPL, _bars(sessions, [150.0, 151.0, 152.0, 153.0]))
    source.set_bars(SPY, _bars(sessions, [400.0, 402.0, 401.0, 405.0]))
    return source, sessions


def test_run_backtest_records_fee_totals_in_settings(tmp_path: Path) -> None:
    source, sessions = _four_session_source()
    start = sessions[0].open - timedelta(hours=1)
    result = run_backtest(
        _placeholder_strategy(BuyOnceStrategy, tmp_path, start),
        start=start,
        end=sessions[-1].close,
        budget=Decimal(10000),
        data_source=source,
        benchmark="SPY",
        timestep="day",
        fees=TradingFeeFactory(BrokerKind.IBKR),
        slippage=Decimal(0),
        risk_free_rate=0.0,
    )

    [fill] = pd.read_parquet(result.run_dir / "trades.parquet").to_dict("records")
    expected = {
        "broker": "ibkr",
        "buy_orders": 1,
        "sell_orders": 0,
        "buy_shares": 5.0,
        "sell_shares": 0.0,
        "buy_value": pytest.approx(fill["price"] * 5),
        "sell_value": 0.0,
        "buy_fees": 1.01,
        "sell_fees": 0.0,  # IBKR: max(1, 5 * 0.005) + CAT 0.000015
    }
    assert result.settings["fees"] == expected
    assert json.loads((result.run_dir / "settings.json").read_text())["fees"] == expected
    assert "commission" not in result.settings


def test_run_backtest_records_zero_fee_totals_without_trades(tmp_path: Path) -> None:
    source, sessions = _four_session_source()
    start = sessions[0].open - timedelta(hours=1)
    result = run_backtest(
        _placeholder_strategy(IdleStrategy, tmp_path, start),
        start=start,
        end=sessions[-1].close,
        budget=Decimal(10000),
        data_source=source,
        benchmark="SPY",
        timestep="day",
        slippage=Decimal(0),
        risk_free_rate=0.0,
    )

    assert result.settings["fees"] == {
        "broker": None,
        "buy_orders": 0,
        "sell_orders": 0,
        "buy_shares": 0.0,
        "sell_shares": 0.0,
        "buy_value": 0.0,
        "sell_value": 0.0,
        "buy_fees": 0.0,
        "sell_fees": 0.0,
    }


def _fill(side: OrderSide, quantity: str, price: str, fee: str) -> FillRecord:
    return FillRecord(
        time=datetime(2026, 1, 5, 16, tzinfo=UTC),
        identifier="x",
        symbol="AAPL",
        side=side,
        order_type=OrderType.MARKET,
        quantity=Decimal(quantity),
        filled_quantity=Decimal(quantity),
        price=Decimal(price),
        trade_cost=Decimal(fee),
        trade_slippage=Decimal(0),
    )


def test_fee_totals_sum_each_side_separately() -> None:
    fills = [
        _fill(OrderSide.BUY, "10", "100", "1.01"),
        _fill(OrderSide.BUY, "5", "102", "1.01"),
        _fill(OrderSide.SELL, "15", "110", "2.05"),
    ]

    assert _fee_totals(fills, TradingFeeFactory(BrokerKind.ALPACA)) == {
        "broker": "alpaca",
        "buy_orders": 2,
        "buy_shares": 15.0,
        "buy_value": 1510.0,
        "buy_fees": 2.02,
        "sell_orders": 1,
        "sell_shares": 15.0,
        "sell_value": 1650.0,
        "sell_fees": 2.05,
    }


def test_session_equity_ignores_the_next_sessions_pre_open_sample() -> None:
    """A session's equity is its own post-close sample, not the next morning's pre-open one.

    The executor samples equity before the next session opens (08:30 under the default
    `minutes_before_opening=60`); with minute bars that include extended hours, that
    sample is priced at pre-market trades of the NEXT day (2026-12-05 run of
    fallout_defensive_swing_leveraged: daily returns correlated 0.22 with the next day's SPY).
    """

    def at(day: int, hour: int, minute: int = 0) -> datetime:
        return datetime(2026, 12, day, hour, minute, tzinfo=ET)

    def sample(when: datetime, value: str) -> EquitySample:
        return EquitySample(time=when, portfolio_value=Decimal(value), cash=Decimal(0), positions_value=Decimal(value))

    sessions = [MarketSession(open=at(2, 9, 30), close=at(2, 16)), MarketSession(open=at(3, 9, 30), close=at(3, 16))]
    samples = [
        sample(at(2, 8, 30), "100"),
        sample(at(2, 16), "110"),  # session 1 at its close
        sample(at(3, 8, 30), "95"),  # session 2's pre-open, priced at pre-market
        sample(at(3, 16), "120"),
    ]

    reduced = _session_equity_samples(samples, sessions)

    assert [(s.time, s.portfolio_value) for s in reduced] == [(at(2, 16), Decimal(110)), (at(3, 16), Decimal(120))]


def test_run_backtest_closes_a_delisted_holding(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(EndingLookup, "__call__", lambda self, symbol, last_session, cik: BANKRUPTCY)
    sessions = _sessions(date(2026, 1, 5), 20)
    source = FakeBacktestDataSource()
    source.set_sessions(sessions)
    source.set_bars(AAPL, _bars(sessions[:5], [150.0] * 5))
    source.set_bars(SPY, _bars(sessions, [400.0] * 20))
    start = sessions[0].open - timedelta(hours=1)

    result = run_backtest(
        _placeholder_strategy(BuyOnceStrategy, tmp_path, start),
        start=start,
        end=sessions[-1].close,
        budget=Decimal(10000),
        data_source=source,
        benchmark="SPY",
        timestep="day",
        slippage=Decimal(0),
        risk_free_rate=0.0,
    )

    trades = pd.read_parquet(result.run_dir / "trades.parquet")
    assert list(trades["event_kind"]) == ["trade", "delisting: bankruptcy"]
    assert pd.read_parquet(result.run_dir / "equity.parquet")["portfolio_value"].iloc[-1] == 9250
