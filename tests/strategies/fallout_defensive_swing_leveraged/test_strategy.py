"""The fdsl tick: two indices' volatility into four fund weights, traded by the shared Rebalancer."""

from __future__ import annotations

from collections.abc import Sequence
from datetime import UTC, date, datetime, time
from decimal import Decimal as D
from functools import partial
from pathlib import Path
from typing import Any
from unittest.mock import patch

import pandas as pd
import pytest
from alpaca.data.timeframe import TimeFrameUnit
from tests.fakes import FakeBroker, FakeClock, FakeRegimeSource, bar_payload, et, make_alpaca_barset, make_alpaca_calendar, make_bars_frame

from trading_agent_framework.backtesting.data.alpaca import AlpacaBacktestData
from trading_agent_framework.backtesting.data.spliced import SplicedDailyData
from trading_agent_framework.brokers.fees import TradingFeeFactory
from trading_agent_framework.config.env import BrokerKind, TradingMode
from trading_agent_framework.entities import Asset, Position, PositionSide
from trading_agent_framework.utils.errors import ConfigurationError
from trading_agent_framework.utils.strategy_factory import build_strategy
from trading_agent_strategies.common.portfolio import TargetPortfolio
from trading_agent_strategies.fallout_defensive_swing_leveraged import FalloutDefensiveSwingLeveragedStrategy
from trading_agent_strategies.fallout_defensive_swing_leveraged.agent_fallout_defensive_swing_leveraged import _alpaca_with_yahoo_history

NAME = "fallout_defensive_swing_leveraged"
CALM = [0.005, -0.005] * 20  # about 8% a year: 2x
WILD = [0.05, -0.05] * 20  # about 80% a year: 0.5x
MID = [0.01508, -0.01508] * 20  # about 24.6% a year: 1.14x
PRICE = D(100)  # of every fund, on a book of 25000: a weight w is 250 * w shares


def _daily(returns: Sequence[float]) -> pd.DataFrame:
    """Daily bars ending on Friday 2026-11-27, the last completed session before the test clock's Monday."""
    closes = [100.0]
    for move in returns:
        closes.append(closes[-1] * (1 + move))
    frame = make_bars_frame(closes)
    frame.index = pd.bdate_range(end=et(2026, 11, 27), periods=len(closes), name="timestamp")
    return frame


def _setup(
    tmp_path: Path,
    spy: Sequence[float] = CALM,
    qqq: Sequence[float] = WILD,
    *,
    real_rebalancer: bool = False,
) -> tuple[FakeBroker, FalloutDefensiveSwingLeveragedStrategy, list[dict[str, Any]]]:
    broker = FakeBroker(FakeClock(et(2026, 11, 30, 10, 0)), strategy_name=NAME)
    broker.bar_frames = {"SPY": _daily(spy), "QQQ": _daily(qqq)}
    strategy = FalloutDefensiveSwingLeveragedStrategy(broker, mode=TradingMode.PAPER, project_root=tmp_path, fees=TradingFeeFactory(BrokerKind.ALPACA))
    strategy.initialize()
    calls: list[dict[str, Any]] = []

    def record(target: TargetPortfolio, forced_exits: Any = (), *, keep: Any = ()) -> list[Any]:
        calls.append({"target": target, "keep": set(keep)})
        return []

    if not real_rebalancer:
        patch.object(strategy._rebalancer, "rebalance", record).start()  # never stopped: the strategy dies with the test
    return broker, strategy, calls


def _book(broker: FakeBroker, weights: dict[str, float]) -> None:
    """Hold `weights` of the book, every fund at `PRICE`."""
    broker.last_prices = dict.fromkeys(("SPY", "SSO", "QQQ", "QLD", "SHV"), PRICE)
    broker.positions = [Position(strategy_name=NAME, asset=Asset(s), quantity=D(str(round(w * 250, 4))), side=PositionSide.LONG) for s, w in weights.items()]


def test_factory_builds_the_strategy() -> None:
    strategy = build_strategy(NAME, FakeBroker(FakeClock(et(2026, 11, 30, 10)), strategy_name=NAME), TradingMode.PAPER)

    assert isinstance(strategy, FalloutDefensiveSwingLeveragedStrategy)


@pytest.mark.parametrize(("mode", "kind"), [(TradingMode.PAPER, BrokerKind.TASTYTRADE), (TradingMode.LIVE, BrokerKind.IBKR), (TradingMode.BACKTESTING, BrokerKind.TASTYTRADE)])
def test_initialize_refuses_a_broker_other_than_alpaca(tmp_path: Path, mode: TradingMode, kind: BrokerKind) -> None:
    broker = FakeBroker(FakeClock(et(2026, 11, 30, 10)), strategy_name=NAME)
    strategy = FalloutDefensiveSwingLeveragedStrategy(broker, mode=mode, project_root=tmp_path, fees=TradingFeeFactory(kind))

    with pytest.raises(ConfigurationError, match="does not support"):
        strategy.initialize()


def test_initialize_ticks_once_a_day_at_ten(tmp_path: Path) -> None:
    _, strategy, _ = _setup(tmp_path)

    assert strategy.sleeptime == "1D"
    assert strategy.iteration_start_time == time(10, 0)


def test_tick_sends_the_four_fund_target(tmp_path: Path) -> None:
    _, strategy, calls = _setup(tmp_path)

    strategy.on_trading_iteration()

    (call,) = calls
    assert call["target"].weights == pytest.approx({"SPY": 0.0, "SSO": 0.49, "QQQ": 0.245, "QLD": 0.0})
    assert call["target"].parking_weight == pytest.approx(1 - 0.02 - 0.735)
    assert call["keep"] == set()


def test_holdings_that_are_not_the_strategys_are_kept(tmp_path: Path) -> None:
    broker, strategy, calls = _setup(tmp_path)
    _book(broker, {"AAPL": 0.04, "SSO": 0.04, "SHV": 0.04})

    strategy.on_trading_iteration()

    assert calls[0]["keep"] == {"AAPL"}


@pytest.mark.parametrize(
    ("spy", "held", "kept"),
    [
        (CALM, {"SSO": 0.46}, {"SPY", "SSO"}),  # 1.88x for 2x
        (MID, {"SPY": 0.49}, {"SPY", "SSO"}),  # 1x for 1.14x: neither leg moves alone
    ],
)
def test_a_sleeve_within_the_band_of_its_leverage_is_not_traded(tmp_path: Path, spy: list[float], held: dict[str, float], kept: set[str]) -> None:
    broker, strategy, calls = _setup(tmp_path, spy=spy)
    _book(broker, held)

    strategy.on_trading_iteration()

    assert calls[0]["keep"] == kept
    assert set(calls[0]["target"].weights) == {"QQQ", "QLD"}


def test_the_leverage_line_names_both_funds_of_the_sleeve(tmp_path: Path, caplog: pytest.LogCaptureFixture) -> None:
    broker, strategy, _ = _setup(tmp_path)
    _book(broker, {"SSO": 0.46})  # SPY sleeve in its band, QQQ sleeve traded
    caplog.set_level("INFO")

    strategy.on_trading_iteration()

    assert "[spy: SPY+SSO] vol " in caplog.text
    assert "[qqq: QQQ+QLD] vol " in caplog.text


def test_a_sleeve_outside_the_band_sells_even_a_small_leftover(tmp_path: Path) -> None:
    broker, strategy, _ = _setup(tmp_path, real_rebalancer=True)  # QQQ is wild: 0.5x
    _book(broker, {"SSO": 0.49, "QQQ": 0.245, "QLD": 0.049})  # SPY at target (no buy to fund), QQQ at 0.7x

    strategy.on_trading_iteration()

    traded = {order.asset.symbol: (order.side.value, order.quantity) for order in broker.submitted}
    assert traded["QLD"] == ("sell", D("12.25"))
    assert "QQQ" not in traded


def test_no_rebalance_when_an_index_has_no_reading(tmp_path: Path, caplog: pytest.LogCaptureFixture) -> None:
    _, strategy, calls = _setup(tmp_path, qqq=CALM[:9])  # 10 closes

    strategy.on_trading_iteration()

    assert calls == []
    assert [record.message for record in caplog.records if record.levelname == "WARNING" and "QQQ" in record.message]


def test_a_session_without_a_reading_does_not_read_the_holdings(tmp_path: Path) -> None:
    _, strategy, _ = _setup(tmp_path, qqq=CALM[:9])
    reads: list[None] = []
    patch.object(strategy._rebalancer, "current_weights", lambda: reads.append(None) or {}).start()

    strategy.on_trading_iteration()

    assert reads == []


def test_todays_partial_bar_is_left_out(tmp_path: Path) -> None:
    broker, strategy, calls = _setup(tmp_path, spy=CALM, qqq=CALM)
    partial_bar = broker.bar_frames["SPY"].iloc[[-1]].copy()
    partial_bar.index = pd.DatetimeIndex([et(2026, 11, 30)], name="timestamp")
    partial_bar["close"] *= 0.8
    broker.bar_frames["SPY"] = pd.concat([broker.bar_frames["SPY"], partial_bar])

    strategy.on_trading_iteration()

    assert calls[0]["target"].weights["SSO"] == pytest.approx(0.49)


def test_rebalancer_settings_come_from_parameters(tmp_path: Path) -> None:
    _, strategy, _ = _setup(tmp_path)

    settings = strategy._rebalancer._params
    assert (settings.parking_symbol, settings.rebalance_band, settings.min_trade_pct) == ("SHV", 0.0, 0.005)


def test_run_backtesting_uses_daily_bars(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    seen: dict[str, Any] = {}
    monkeypatch.setattr("trading_agent_framework.core.strategy.Strategy.run_backtesting", lambda self, **kwargs: seen.update(kwargs))
    _, strategy, _ = _setup(tmp_path)

    strategy.run_backtesting()

    assert seen["timestep"] == "day" and seen["agent_telemetry"] is False
    assert seen["data_source"] is _alpaca_with_yahoo_history
    assert isinstance(seen["data_source"](datetime(2016, 1, 4, tzinfo=UTC), datetime(2016, 2, 1, tzinfo=UTC)), SplicedDailyData)
    assert seen["fees"] is strategy.fees
    assert {asset.symbol for asset in seen["daily_assets"]} == {"SPY", "SSO", "QQQ", "QLD", "SHV"}
    assert strategy.resolved_window() == (et(2025, 1, 6), et(2026, 12, 4))


@pytest.mark.parametrize(("symbol", "tag"), [("SSO", "spy"), ("QQQ", "qqq"), ("SHV", "parking")])
@pytest.mark.parametrize(("hook", "word"), [("on_filled_order", "filled"), ("on_partially_filled_order", "partially filled")])
def test_a_fill_is_logged_with_its_sleeve(tmp_path: Path, caplog: pytest.LogCaptureFixture, symbol: str, tag: str, hook: str, word: str) -> None:
    _, strategy, _ = _setup(tmp_path)
    order = strategy.create_order(symbol, D("1.5"), "buy")
    caplog.set_level("INFO")

    getattr(strategy, hook)(None, order, D("100.010000"), D("1.5"), 1)

    assert f"[{tag}] {word}: buy 1.50 {symbol} at 100.01" in caplog.text


class _AlpacaHistory:
    """Both Alpaca clients a backtest data source uses: weekday sessions and slowly rising daily bars within the requested range."""

    def get_calendar(self, filters: Any) -> list[object]:
        return [make_alpaca_calendar(f"{day:%Y-%m-%d}") for day in pd.bdate_range(filters.start, filters.end)]

    def get_stock_bars(self, request_params: Any) -> Any:
        assert request_params.timeframe.unit == TimeFrameUnit.Day
        eastern = et(2026, 1, 1).tzinfo
        first, last = (stamp.replace(tzinfo=UTC).astimezone(eastern).date() for stamp in (request_params.start, request_params.end))  # naive UTC
        payload = [bar_payload(et(d.year, d.month, d.day).isoformat(), 100 + (d.date() - date(2025, 1, 1)).days * 0.1) for d in pd.bdate_range(first, last)]
        return make_alpaca_barset({symbol: payload for symbol in request_params.symbol_or_symbols})


def test_a_daily_backtest_buys_both_two_x_funds_in_a_calm_market(tmp_path: Path) -> None:
    """Against the real `BacktestBroker`: the daily preload warms up the volatility and the Rebalancer's market orders fill."""
    placeholder = FakeBroker(FakeClock(et(2026, 11, 30, 9, 0)), strategy_name=NAME)
    strategy = FalloutDefensiveSwingLeveragedStrategy(placeholder, mode=TradingMode.BACKTESTING, project_root=tmp_path, fees=TradingFeeFactory(BrokerKind.ALPACA))
    strategy.regime_source = FakeRegimeSource()
    history: Any = _AlpacaHistory()

    strategy.run_backtesting(start=et(2026, 11, 30), end=et(2026, 12, 4, 23, 59), data_source=partial(AlpacaBacktestData, client=history, trading_client=history))

    held = {position.asset.symbol: position.quantity for position in strategy.get_positions()}
    assert set(held) == {"SSO", "QLD"}
    assert all(quantity > 0 for quantity in held.values())
