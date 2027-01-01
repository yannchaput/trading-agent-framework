"""The ORB strategy through `run_backtesting`: whole days, from the opening bars to the exit."""

from __future__ import annotations

import json
from collections.abc import Callable, Mapping
from datetime import UTC, date, datetime, time, timedelta
from pathlib import Path
from typing import Any

import alpaca.data.models as alpaca_data_models
import pandas as pd
import pytest
from alpaca.data.enums import DataFeed
from alpaca.data.requests import StockBarsRequest
from tests.fakes import ET, FakeBroker, FakeClock, FakeTradingClient, et, make_alpaca_calendar, make_session
from tests.strategies.common.all_stocks.all_stocks_helpers import daily_bars, stocks_with_bars, weekdays

from trading_agent_framework.backtesting.broker import BacktestBroker
from trading_agent_framework.backtesting.runner import BacktestResult
from trading_agent_framework.config.env import TradingMode
from trading_agent_framework.entities.enums import OrderSide
from trading_agent_framework.utils.errors import BacktestError, FatalStrategyError
from trading_agent_strategies.common.all_stocks.build import AllStocks
from trading_agent_strategies.common.all_stocks.listings import Listing
from trading_agent_strategies.common.opening import strategy as opening_strategy
from trading_agent_strategies.common.opening.bars import Candidate
from trading_agent_strategies.common.opening.desk import Desk
from trading_agent_strategies.common.opening.strategy import OpeningStrategy
from trading_agent_strategies.orb import OrbStrategy, agent_orb
from trading_agent_strategies.orb.parameters import OrbParameters

DAYS = weekdays(date(2016, 1, 4), date(2016, 4, 29))
DAY = date(2016, 3, 15)
Bar = tuple[float, float, float, float, float]  # open, high, low, close, volume

UP: Bar = (100.0, 101.0, 99.5, 100.8, 3000.0)  # opening bars: a long entry at 101
DOWN: Bar = (50.0, 50.2, 49.0, 49.2, 2000.0)  # a short entry at 49
# Minute bars by the time they CLOSE. A breaks its high at 09:37 and rises until the close.
A_MINUTES: dict[str, Bar] = {
    "09:35": (100.5, 100.9, 100.4, 100.8, 500.0),
    "09:36": (100.8, 100.9, 100.7, 100.9, 500.0),
    "09:37": (100.9, 101.3, 100.9, 101.2, 500.0),
    "09:38": (101.2, 101.6, 100.9, 101.5, 500.0),
    "15:54": (102.0, 102.5, 101.9, 102.4, 500.0),
    "15:55": (103.0, 103.6, 102.9, 103.5, 500.0),  # with it, an order sent one minute early would fill here
    "15:56": (104.0, 104.5, 103.8, 104.2, 500.0),  # the exit, sent at 15:55
    "16:00": (105.0, 105.5, 104.8, 105.2, 500.0),
}
# B breaks its low in the first minute, then rises through its stop at 49.80.
B_MINUTES: dict[str, Bar] = {
    "09:35": (49.4, 49.5, 49.1, 49.2, 500.0),
    "09:36": (49.1, 49.2, 48.9, 49.0, 500.0),
    "09:37": (49.0, 49.3, 48.9, 49.3, 500.0),
    "09:40": (49.3, 50.0, 49.2, 49.9, 500.0),
    "16:00": (49.0, 49.0, 49.0, 49.0, 500.0),
}


class Market:
    """Alpaca's bars. A stock without its own has a flat opening bar of 1,000 shares at 100, never traded, and no minute bar."""

    def __init__(self) -> None:
        self.opening: dict[tuple[str, date], Bar] = {}
        self.minutes: dict[tuple[str, date], Mapping[str, Bar]] = {}
        self.without_opening: set[tuple[str, date]] = set()
        self.fails: Callable[[str, date], bool] = lambda timeframe, day: False
        self.requests: list[StockBarsRequest] = []

    def get_stock_bars(self, request_params: StockBarsRequest) -> alpaca_data_models.BarSet:
        self.requests.append(request_params)
        assert request_params.start is not None and request_params.end is not None
        start, end = (moment.replace(tzinfo=UTC).astimezone(ET) for moment in (request_params.start, request_params.end))
        timeframe = request_params.timeframe.value
        if self.fails(timeframe, start.date()):
            raise RuntimeError("connection lost")
        payload = {}
        for symbol in request_params.symbol_or_symbols:
            bars = self._bars(symbol, timeframe, start.date(), end.date())
            if bars:
                payload[symbol] = [
                    {"t": stamp.astimezone(UTC).isoformat(), "o": o, "h": h, "l": low, "c": c, "v": volume, "n": 10, "vw": c} for stamp, (o, h, low, c, volume) in bars.items() if start <= stamp <= end
                ]
        return alpaca_data_models.BarSet(payload)

    def _bars(self, symbol: str, timeframe: str, first: date, last: date) -> dict[datetime, Bar]:
        """Bars by the time they open."""
        if timeframe == "1Day":  # the benchmark only: the stocks' daily bars come from the universe
            return {_at(day, "00:00"): (200.0, 201.0, 199.0, 200.0, 1e6) for day in DAYS if first <= day <= last}
        if timeframe == "5Min":
            return {} if (symbol, first) in self.without_opening else {_at(first, "09:30"): self.opening.get((symbol, first), (100.0, 101.0, 99.0, 100.0, 1000.0))}
        return {_at(first, closes) - timedelta(minutes=1): bar for closes, bar in self.minutes.get((symbol, first), {}).items()}

    def get_stock_latest_trade(self, request_params: object) -> dict[str, alpaca_data_models.Trade]:
        raise AssertionError("a backtest reads bars only")

    def get_stock_latest_quote(self, request_params: object) -> dict[str, alpaca_data_models.Quote]:
        raise AssertionError("a backtest reads bars only")


class WatchedOrb(OrbStrategy):
    """Notes how many positions are held after each close."""

    def initialize(self) -> None:
        super().initialize()
        self.held_after_close: list[int] = []

    def after_market_closes(self) -> None:
        self.held_after_close.append(len(self.get_positions()))


class CarelessOrb(OrbStrategy):
    """Never closes its positions."""

    def before_market_closes(self) -> None:
        pass


class Rig:
    """Everything a run needs around the strategy: the market, the calendar and the universe."""

    def __init__(self, folder: Path, monkeypatch: pytest.MonkeyPatch) -> None:
        self.folder = folder
        self.market = Market()
        self.closes: dict[date, str] = {}  # early closes
        self.stocks: AllStocks | None = None
        self.candidates: list[dict[str, Candidate]] = []  # what each day's selection was given
        self.strategy: OpeningStrategy | None = None
        self._trading = FakeTradingClient()
        select = agent_orb.select

        def spy(candidates: Mapping[str, Candidate], *args: Any) -> Any:
            self.candidates.append(dict(candidates))
            return select(candidates, *args)

        monkeypatch.setattr("trading_agent_framework.brokers.alpaca.client.build_trading_client", lambda credentials: self._trading)
        monkeypatch.setattr(opening_strategy, "build_stock_data_client", lambda credentials: self.market)
        monkeypatch.setattr(opening_strategy, "opening_stocks", lambda start, end: self.stocks)
        monkeypatch.setattr(agent_orb, "select", spy)
        monkeypatch.setenv("ALPACA_DATA_API_KEY", "key")
        monkeypatch.setenv("ALPACA_DATA_API_SECRET", "secret")
        monkeypatch.setenv("BROKER", "alpaca")

    def list_stocks(self, frames: Mapping[str, pd.DataFrame]) -> None:
        """The universe: these tickers with these daily bars."""
        self.stocks = stocks_with_bars(self.folder / "universe", {Listing(t, t, t, None, t, bars.index[0].date(), bars.index[-1].date()): bars for t, bars in frames.items()})

    def trade_a_and_b(self, *days: date) -> None:
        """AAA breaks out upwards and BBB downwards on each of these days."""
        for day in days:
            self.market.opening |= {("AAA", day): UP, ("BBB", day): DOWN}
            self.market.minutes |= {("AAA", day): A_MINUTES, ("BBB", day): B_MINUTES}

    def run(self, first: date = DAY, last: date = DAY, *, strategy: type[OpeningStrategy] = OrbStrategy, settings: OrbParameters | None = None) -> BacktestResult:
        if self.stocks is None:
            self.list_stocks(_a_and_b())
        self._trading.calendar_response = [make_alpaca_calendar(day.isoformat(), close_at=self.closes.get(day, "16:00")) for day in DAYS]
        broker = FakeBroker(FakeClock(_at(first, "00:00")), "orb")
        self.strategy = strategy(broker, mode=TradingMode.BACKTESTING, project_root=self.folder, settings=settings)
        return self.strategy.run_backtesting(start=_at(first, "00:00"), end=_at(last, "00:00"))


def _at(day: date, clock: str) -> datetime:
    return datetime.combine(day, time.fromisoformat(clock), ET)


def _wide(bars: pd.DataFrame, half_range: float) -> pd.DataFrame:
    """The same bars with this distance between the close and the high and low."""
    return bars.assign(high=bars["close"] + half_range, low=bars["close"] - half_range)


def _a_and_b() -> dict[str, pd.DataFrame]:
    """Quiet daily bars: every true range is 2 dollars for AAA and 8 for BBB, so these are their ATRs."""
    return {"AAA": daily_bars(DAYS, 100.0), "BBB": _wide(daily_bars(DAYS, 50.0), 4.0)}


def _trades(result: BacktestResult) -> list[tuple[str, str, str, float, float]]:
    """Symbol, side, day and time, shares and price of each fill."""
    trades = pd.read_parquet(result.run_dir / "trades.parquet")
    return [(t.symbol, t.side, f"{t.time.astimezone(ET):%m-%d %H:%M}", t.quantity, round(t.price, 6)) for t in trades.itertuples()]


def _closed(result: BacktestResult) -> list[dict[str, str]]:
    return [json.loads(line) for line in (result.run_dir / "trades.jsonl").read_text().splitlines()]


def _errors(result: BacktestResult) -> list[str]:
    [log] = result.run_dir.glob("*.log")
    return [line for line in log.read_text().splitlines() if "| ERROR |" in line]


def _final_value(result: BacktestResult) -> float:
    return pd.read_parquet(result.run_dir / "equity.parquet")["portfolio_value"].iloc[-1]


@pytest.fixture
def rig(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Rig:
    return Rig(tmp_path, monkeypatch)


def test_one_day_computed_by_hand(rig: Rig) -> None:
    """The figures below, with $10,000, 5 bps of slippage and Alpaca's fees (one cent an order at these sizes).

    AAA, long: relative volume 3000 / 1000 = 3, ATR 2, entry 101, stop 101 - 0.2 = 100.80.
        Size: min(10000 x 1% / 20 / 0.2 = 25, 10000 x 4.9% / 101 = 4.85) = 4.
        Bought at 101 x 1.0005 = 101.0505; sold at the 15:56 bar's open, 104 x 0.9995 = 103.948.
        P&L = 4 x 2.8975 = 11.59.
    BBB, short: relative volume 2, ATR 8, entry 49, stop 49 + 0.8 = 49.80.
        Size: min(5 / 0.8 = 6.25, 490 / 49 = 10) = 6.
        Sold at 49 x 0.9995 = 48.9755; bought back at 49.80 x 1.0005 = 49.8249.
        P&L = 6 x -0.8494 = -5.0964.
    Cash: 10000 + 11.59 - 5.0964 - 4 x 0.01 = 10006.4536.
    """
    rig.trade_a_and_b(DAY)

    result = rig.run()

    assert _trades(result) == [
        ("BBB", "sell", "03-15 09:36", 6, 48.9755),
        ("AAA", "buy", "03-15 09:37", 4, 101.0505),
        ("BBB", "buy", "03-15 09:40", 6, 49.8249),
        ("AAA", "sell", "03-15 15:56", 4, 103.948),
    ]
    rows = [(row["symbol"], row["side"], float(row["entry_level"]), float(row["stop_price"]), row["exit_reason"], float(row["pnl"])) for row in _closed(result)]
    assert rows == [("BBB", "short", 49.0, 49.8, "stop", -5.0964), ("AAA", "long", 101.0, 100.8, "close", 11.59)]
    assert _final_value(result) == pytest.approx(10006.4536, abs=0.005)


@pytest.mark.parametrize("split_day", [date(2016, 3, 9), DAY], ids=["inside the 14 days", "today"])
def test_a_split_changes_neither_the_relative_volume_nor_the_atr(rig: Rig, split_day: date) -> None:
    before = [day for day in DAYS if day < split_day]
    old = _wide(daily_bars(before, 400.0, volume=250.0, split=4.0), 1.0)
    split = pd.concat([old, daily_bars([day for day in DAYS if day >= split_day], 100.0)])
    rig.list_stocks({"SPLIT": split, "PLAIN": daily_bars(DAYS, 100.0)})
    rig.market.opening |= {("SPLIT", day): (400.0, 404.0, 396.0, 400.0, 250.0) for day in before}
    rig.market.opening |= {("SPLIT", DAY): UP, ("PLAIN", DAY): UP}

    rig.run()

    [candidates] = rig.candidates
    assert (candidates["PLAIN"].relative_volume, candidates["PLAIN"].atr) == pytest.approx((3.0, 2.0))
    assert (candidates["SPLIT"].relative_volume, candidates["SPLIT"].atr) == pytest.approx((3.0, 2.0))


def test_the_usual_volume_is_the_mean_of_the_14_previous_opening_bars(rig: Rig) -> None:
    """The 14th opening bar back has 15,000 shares, the 15th 100,000 and the 13 last ones 1,000 each.

    Mean of 14: (13 x 1000 + 15000) / 14 = 2000, so 3,000 shares today make 1.5 (with 13 bars it would be 3).
    """
    today = DAYS.index(DAY)
    rig.market.opening |= {("AAA", DAYS[today - 14]): (100.0, 101.0, 99.0, 100.0, 15_000.0), ("AAA", DAYS[today - 15]): (100.0, 101.0, 99.0, 100.0, 100_000.0)}
    rig.market.opening["AAA", DAY] = UP

    rig.run()

    assert rig.candidates[0]["AAA"].relative_volume == pytest.approx(1.5)


def test_the_atr_still_feels_the_ranges_of_two_months_ago(rig: Rig) -> None:
    """51 daily bars before the day (20 in January, 21 in February, 10 in March), so 50 true ranges: 14 of 16 dollars, then 36 of 2.

    Wilder starts at 16, their mean, and each later day keeps 13/14 of the distance to 2: 2 + 14 x (13/14)^36 = 2.9716.
    """
    bars = daily_bars(DAYS, 100.0)
    rig.list_stocks({"AAA": pd.concat([_wide(bars.iloc[:15], 8.0), bars.iloc[15:]])})  # the first bar has no true range
    rig.market.opening["AAA", DAY] = UP  # above its usual volume: no ATR is computed for the others

    rig.run()

    assert rig.candidates[0]["AAA"].atr == pytest.approx(2.9716, abs=0.0001)


def test_a_backtest_exits_at_the_minute_of_its_settings(rig: Rig) -> None:
    rig.trade_a_and_b(DAY)

    result = rig.run(settings=OrbParameters(exit_minutes_before_close=1))

    assert _trades(result)[-1] == ("AAA", "sell", "03-15 16:00", 4, 104.9475)  # 105 less 5 bps


def test_an_early_close_is_flattened_five_minutes_before(rig: Rig) -> None:
    rig.closes[DAY] = "13:00"
    rig.trade_a_and_b(DAY)
    rig.market.minutes["AAA", DAY] = {**A_MINUTES, "12:54": (104.0, 104.0, 104.0, 104.0, 1.0), "12:55": (103.0, 103.0, 103.0, 103.0, 1.0), "12:56": (102.0, 102.0, 102.0, 102.0, 1.0)}

    result = rig.run(strategy=WatchedOrb)

    # A market order fills on the bar after it was sent: this one was sent at 12:55.
    assert _trades(result)[-1] == ("AAA", "sell", "03-15 12:56", 4, 101.949)
    assert isinstance(rig.strategy, WatchedOrb) and rig.strategy.held_after_close == [0]


def test_a_backtest_reads_sip_whatever_the_environment_says(rig: Rig, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("ALPACA_DATA_FEED", "iex")
    rig.trade_a_and_b(DAY)

    result = rig.run()

    assert {request.timeframe.value for request in rig.market.requests} == {"1Day", "5Min", "1Min"}
    assert {request.feed for request in rig.market.requests} == {DataFeed.SIP}
    assert result.settings["parameters"]["feed"] == "sip"


def test_a_stock_that_stops_trading_is_closed_the_same_day_at_its_last_price(rig: Rig) -> None:
    rig.trade_a_and_b(DAY)
    before_the_halt = {closes: bar for closes, bar in A_MINUTES.items() if closes < "15:00"}
    rig.market.minutes["AAA", DAY] = {**before_the_halt, "14:10": (101.5, 102.0, 101.5, 102.0, 500.0)}

    assert _trades(rig.run())[-1] == ("AAA", "sell", "03-15 15:56", 4, 101.949)  # 102 less 5 bps


def test_nothing_is_held_after_any_close(rig: Rig) -> None:
    days = DAYS[50:56]
    rig.closes[days[2]] = "13:00"
    rig.trade_a_and_b(*days)

    result = rig.run(days[0], days[-1], strategy=WatchedOrb)

    assert isinstance(rig.strategy, WatchedOrb) and rig.strategy.held_after_close == [0] * 6
    trades = _trades(result)
    assert len(trades) == 4 * 6
    for day in days:
        moves = [quantity if side == OrderSide.BUY else -quantity for _, side, moment, quantity, _ in trades if moment.startswith(f"{day:%m-%d}")]
        assert (len(moves), sum(moves)) == (4, 0)


def test_a_position_that_survives_the_close_ends_the_run(rig: Rig) -> None:
    rig.trade_a_and_b(DAY)

    with pytest.raises(BacktestError, match="AAA") as failure:
        rig.run(DAY, date(2016, 3, 16), strategy=CarelessOrb)

    assert isinstance(failure.value.__cause__, FatalStrategyError)


def test_a_position_that_survives_the_last_close_is_an_error_in_the_log(rig: Rig) -> None:
    rig.trade_a_and_b(DAY)

    [error] = _errors(rig.run(strategy=CarelessOrb))

    assert "held after the close of the last session: AAA" in error


@pytest.mark.parametrize(("missing", "trades", "errors"), [(11, 0, 1), (9, 4, 0)])
def test_a_day_with_too_few_opening_bars_is_not_traded(rig: Rig, missing: int, trades: int, errors: int) -> None:
    quiet = [f"Q{number:02d}" for number in range(98)]
    rig.list_stocks(_a_and_b() | dict.fromkeys(quiet, daily_bars(DAYS, 100.0)))
    rig.market.without_opening = {(symbol, DAY) for symbol in quiet[:missing]}
    rig.trade_a_and_b(DAY)

    result = rig.run()

    assert len(_trades(result)) == trades
    assert len(_errors(result)) == errors


@pytest.mark.parametrize("timeframe", ["5Min", "1Min"])
def test_a_failed_download_ends_the_run(rig: Rig, timeframe: str) -> None:
    second = date(2016, 3, 16)
    rig.trade_a_and_b(DAY, second)
    rig.market.fails = lambda asked, day: (asked, day) == (timeframe, second)

    with pytest.raises(BacktestError, match="connection lost") as failure:
        rig.run(DAY, second)

    assert isinstance(failure.value.__cause__, FatalStrategyError)


@pytest.mark.parametrize("damage", [Path.unlink, lambda path: path.write_bytes(b"not a parquet file")], ids=["missing", "corrupt"])
def test_a_price_file_that_cannot_be_read_ends_the_run(rig: Rig, monkeypatch: pytest.MonkeyPatch, damage: Callable[[Path], object]) -> None:
    rig.trade_a_and_b(DAY)
    ranked = opening_strategy.backtest_lists

    def damaged_once_ranked(*args: Any) -> Any:
        lists = ranked(*args)
        damage(rig.folder / "universe" / "bars" / "BBB.parquet")
        return lists

    monkeypatch.setattr(opening_strategy, "backtest_lists", damaged_once_ranked)

    with pytest.raises(BacktestError, match="arquet") as failure:
        rig.run()

    fatal = failure.value.__cause__
    assert isinstance(fatal, FatalStrategyError) and isinstance(fatal.__cause__, (OSError, ValueError))


def test_an_unexpected_error_while_sending_entries_ends_a_backtest(rig: Rig, monkeypatch: pytest.MonkeyPatch) -> None:
    rig.trade_a_and_b(DAY)
    steps: list[float] = []

    def fails(desk: Desk, picks: object) -> None:
        assert rig.strategy is not None
        steps.append(rig.strategy.clock.max_wait_slice)
        raise RuntimeError("boom")

    monkeypatch.setattr(Desk, "enter", fails)

    with pytest.raises(BacktestError, match="boom") as failure:
        rig.run()

    assert isinstance(failure.value.__cause__, FatalStrategyError)
    assert steps == [60.0]  # already by the minute when the first entry is sent


def test_an_unexpected_error_is_not_fatal_on_paper(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    def fails(strategy: OrbStrategy) -> None:
        raise RuntimeError("boom")

    monkeypatch.setattr(OrbStrategy, "_live_picks", fails)

    clock = FakeClock(et(2026, 9, 14, 9, 36), [make_session(date(2026, 9, 14))])
    with pytest.raises(RuntimeError, match="boom"):  # the executor logs it and goes on to the next minute
        OrbStrategy(FakeBroker(clock, "orb"), mode=TradingMode.PAPER, project_root=tmp_path).on_trading_iteration()


def test_a_new_month_uses_its_own_list_from_its_first_day(rig: Rig) -> None:
    last, first = date(2016, 3, 31), date(2016, 4, 1)
    new = daily_bars(DAYS, 100.0, volume=10.0)
    new.loc["2016-03-31", ["volume", "traded_volume"]] = 5000.0  # ranked first for April, last for March
    rig.list_stocks(_a_and_b() | {"NEW": new})
    rig.trade_a_and_b(last, first)
    for day in (last, first):
        rig.market.opening["NEW", day], rig.market.minutes["NEW", day] = UP, A_MINUTES

    result = rig.run(last, first, settings=OrbParameters(universe_size=2))

    entered = [(symbol, moment[:5]) for symbol, side, moment, _, _ in _trades(result) if side == "buy" and symbol != "BBB"]
    assert entered == [("AAA", "03-31"), ("AAA", "04-01"), ("NEW", "04-01")]
    assert result.settings["parameters"]["universe"] == {"mode": "orb_top_1000_monthly", "history_built": "2026-01-01"}


def test_a_ticker_taken_over_by_another_company_has_no_older_volumes(rig: Rig) -> None:
    taken = date(2016, 3, 3)
    old, new = [day for day in DAYS if day < taken], [day for day in DAYS if day >= taken]
    listings = {Listing("AAA@2016-03-02", "AAA@2016-03-02", "AAA", None, "OLD", old[0], old[-1]): daily_bars(old, 100.0)}
    listings[Listing("AAA", "AAA", "AAA", None, "AAA", new[0], new[-1])] = daily_bars(new, 100.0)
    rig.stocks = stocks_with_bars(rig.folder / "universe", listings | {Listing("BBB", "BBB", "BBB", None, "BBB", DAYS[0], DAYS[-1]): _a_and_b()["BBB"]})
    rig.trade_a_and_b(DAY)

    rig.run()

    assert [sorted(candidates) for candidates in rig.candidates] == [["BBB"]]  # 8 sessions: fewer than the 10 needed


def test_a_broker_that_does_not_short_is_refused(tmp_path: Path) -> None:
    broker = FakeBroker(FakeClock(et(2026, 9, 14, 9)), "orb")
    problem = broker.shorting_problem()
    assert problem is not None

    with pytest.raises(FatalStrategyError) as failure:
        OrbStrategy(broker, mode=TradingMode.PAPER, project_root=tmp_path).initialize()

    assert str(failure.value) == problem


def test_the_clock_moves_by_the_minute_only_while_trades_are_open(rig: Rig) -> None:
    """Every step of the clock leaves an equity sample in memory for the whole run, so none is spent on nights and weekends."""
    friday, monday = date(2016, 3, 18), date(2016, 3, 21)
    rig.trade_a_and_b(friday, monday)

    rig.run(friday, monday)

    assert rig.strategy is not None and isinstance(rig.strategy.broker, BacktestBroker)
    minutes = 380  # from 09:35 to 15:55
    assert 2 * minutes <= len(rig.strategy.broker.ledger.equity) < 2 * minutes + 20
