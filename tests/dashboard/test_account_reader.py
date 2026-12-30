from __future__ import annotations

import json
import os
from datetime import date, datetime
from pathlib import Path

import pandas as pd
import pytest
from alpaca.data.enums import Adjustment, DataFeed
from alpaca.data.timeframe import TimeFrame
from alpaca.trading.enums import PositionSide
from tests.fakes import FakeStockHistoricalDataClient, FakeTastytradeSession, bar_payload, make_alpaca_position, make_tt_position

from trading_agent_framework.config.env import BrokerKind, BrokerSettings
from trading_agent_framework.dashboard import account_reader, janus_reader
from trading_agent_framework.dashboard.pnl import AccountPnl, Dividend, Fee
from trading_agent_framework.entities.asset import Asset
from trading_agent_framework.entities.bars import Bars
from trading_agent_framework.utils.errors import ConfigurationError

KEYS = "ALPACA_API_KEY=trade-key\nALPACA_API_SECRET=trade-secret\nALPACA_DATA_API_KEY=data-key\nALPACA_DATA_API_SECRET=data-secret\n"
SHOWN = "DASHBOARD_DISPLAY=true\n"


def _env(env_dir: Path, name: str, body: str) -> None:
    env_dir.mkdir(exist_ok=True)
    (env_dir / name).write_text(body, encoding="utf-8")


def test_strategies_are_the_alpaca_and_tastytrade_env_files_of_the_mode(tmp_path: Path) -> None:
    _env(tmp_path, ".env.alpha.paper", "BROKER=alpaca\n" + SHOWN + KEYS)
    _env(tmp_path, ".env.beta.paper", SHOWN + KEYS)  # no BROKER: alpaca
    _env(tmp_path, ".env.gamma.paper", "BROKER=ibkr\n" + SHOWN)
    _env(tmp_path, ".env.alpha.live", "BROKER=alpaca\n" + SHOWN + KEYS)
    _env(tmp_path, ".env.alpha.backtesting", "BROKER=alpaca\n" + SHOWN + KEYS)
    _env(tmp_path, ".env.example", SHOWN + KEYS)

    _env(tmp_path, ".env.delta.paper", "BROKER= Tastytrade\n" + SHOWN)

    assert account_reader.strategies_for_mode("paper", tmp_path) == ["alpha", "beta", "delta"]
    assert account_reader.strategies_for_mode("live", tmp_path) == ["alpha"]


def test_a_strategy_without_dashboard_display_is_hidden(tmp_path: Path) -> None:
    _env(tmp_path, ".env.alpha.live", SHOWN + KEYS)
    _env(tmp_path, ".env.beta.live", KEYS)  # no DASHBOARD_DISPLAY: hidden
    _env(tmp_path, ".env.gamma.live", "DASHBOARD_DISPLAY=false\n" + KEYS)

    assert account_reader.strategies_for_mode("live", tmp_path) == ["alpha"]


@pytest.mark.parametrize(("value", "shown"), [("true", True), ("TRUE", True), ("1", True), ("Yes", True), (" yes ", True), ("no", False), ("0", False), ("", False), ("ture", False)])
def test_dashboard_display_is_on_only_for_true_1_or_yes(tmp_path: Path, value: str, shown: bool) -> None:
    _env(tmp_path, ".env.alpha.live", f"DASHBOARD_DISPLAY={value}\n" + KEYS)

    assert account_reader.strategies_for_mode("live", tmp_path) == (["alpha"] if shown else [])


def test_no_env_dir_lists_no_strategy(tmp_path: Path) -> None:
    assert account_reader.strategies_for_mode("paper", tmp_path / "missing") == []


def test_credentials_come_from_the_file_without_touching_the_environment(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    for name in ("ALPACA_API_KEY", "ALPACA_API_SECRET", "ALPACA_DATA_API_KEY", "ALPACA_DATA_API_SECRET"):
        monkeypatch.delenv(name, raising=False)
    _env(tmp_path, ".env.alpha.live", "BROKER=alpaca\nBROKER_API_IS_PAPER=false\n" + KEYS)

    trading, data = account_reader.load_account_credentials("alpha", "live", tmp_path)

    assert (trading.api_key, trading.api_secret, trading.is_paper) == ("trade-key", "trade-secret", False)
    assert (data.api_key, data.api_secret) == ("data-key", "data-secret")
    assert "ALPACA_API_KEY" not in os.environ


def test_the_endpoint_is_the_one_the_keys_file_selects_whatever_the_file_name(tmp_path: Path) -> None:
    _env(tmp_path, ".env.alpha.paper", "BROKER_API_IS_PAPER=false\n" + KEYS)
    _env(tmp_path, ".env.alpha.live", KEYS)
    _env(tmp_path, ".env.beta.paper", KEYS)

    assert account_reader.account_settings("alpha", "paper", tmp_path).is_paper is False
    assert account_reader.account_settings("alpha", "live", tmp_path).is_paper is True
    assert account_reader.account_settings("beta", "paper", tmp_path).is_paper is True


def test_blank_keys_raise_a_configuration_error_without_the_values(tmp_path: Path) -> None:
    _env(tmp_path, ".env.alpha.paper", "ALPACA_API_KEY=\nALPACA_API_SECRET=s3cret\n")

    with pytest.raises(ConfigurationError, match="ALPACA_API_KEY") as excinfo:
        account_reader.load_account_credentials("alpha", "paper", tmp_path)

    assert "s3cret" not in str(excinfo.value)


def test_a_missing_env_file_raises_a_configuration_error(tmp_path: Path) -> None:
    with pytest.raises(ConfigurationError, match=r"\.env\.alpha\.paper"):
        account_reader.load_account_credentials("alpha", "paper", tmp_path)


def test_load_strategy_pnl_builds_the_clients_from_the_strategys_keys(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    _env(tmp_path, ".env.alpha.paper", "BROKER_API_IS_PAPER=true\n" + KEYS)
    built: dict[str, object] = {}
    monkeypatch.setattr(account_reader, "build_trading_client", lambda creds: built.setdefault("trading", creds))
    monkeypatch.setattr(account_reader, "build_stock_data_client", lambda creds: built.setdefault("data", creds))
    monkeypatch.setattr(account_reader, "load_account_pnl", lambda trading, data, today: (trading, data, today))

    result = account_reader.load_strategy_pnl("alpha", "paper", tmp_path, date(2026, 10, 13))

    trading, data, today = result  # ty: ignore[not-iterable]
    assert trading is built["trading"] and data is built["data"]
    assert trading.api_key == "trade-key" and trading.is_paper is True
    assert data.api_key == "data-key"
    assert today == date(2026, 10, 13)


def _fill_activity(n: int, symbol: str = "AAA", side: str = "buy", qty: str = "10", price: str = "100", time: str = "2026-10-05T15:00:00.123456789Z") -> dict[str, str]:
    return {
        "id": f"20261005150000000::{n:08d}",
        "activity_type": "FILL",
        "transaction_time": time,
        "type": "fill",
        "price": price,
        "qty": qty,
        "side": side,
        "symbol": symbol,
        "leaves_qty": "0",
        "order_id": "b5abe576-6a8a-49f3-a353-46b72c1ccae9",
        "cum_qty": qty,
        "order_status": "filled",
    }


def _fee_activity(n: int, day: str, amount: str, status: str = "executed") -> dict[str, str]:
    return {"id": f"20261006000000000::{n:08d}", "activity_type": "FEE", "activity_sub_type": "TAF", "date": f"{day}T00:00:00Z", "net_amount": amount, "status": status, "symbol": "AAA"}


def _dividend_activity(n: int, day: str, amount: str) -> dict[str, str]:
    return {"id": f"20261006000000000::{n:08d}", "activity_type": "DIV", "date": day, "net_amount": amount, "description": "Cash DIV @ 0.22, Pos QTY: 10", "status": "executed", "symbol": "AAA"}


def _withholding_activity(n: int, day: str, amount: str) -> dict[str, str]:
    description = "DIV tax withholding on $0.43 at 15% for tax country FRA; w8w9: w8"
    return {"id": f"20261006000000000::{n:08d}", "activity_type": "DIVNRA", "date": day, "net_amount": amount, "description": description, "status": "executed"}


class FakeAccountClient:
    """Answers `GET /account/activities` from `activities` like Alpaca: `page_size` items after the `page_token` id."""

    def __init__(self, activities: list[dict[str, str]], positions: list[object] | None = None) -> None:
        self.activities = activities
        self.positions = positions or []
        self.requests: list[tuple[str, dict[str, object]]] = []

    def get(self, path: str, data: dict[str, object] | None = None) -> list[dict[str, str]]:
        params = dict(data or {})
        self.requests.append((path, params))
        start = 0
        if "page_token" in params:
            start = next(i for i, item in enumerate(self.activities) if item["id"] == params["page_token"]) + 1
        return self.activities[start : start + int(params["page_size"])]  # ty: ignore[invalid-argument-type]

    def get_all_positions(self) -> list[object]:
        return self.positions


def test_activities_are_fills_and_fees_oldest_first() -> None:
    client = FakeAccountClient([_fill_activity(1), _fill_activity(2, side="sell", price="110"), _fee_activity(3, "2026-10-06", "-0.02")])

    fills, fees, _ = account_reader.fetch_activities(client)

    assert client.requests == [("/account/activities", {"activity_types": "FILL,FEE,DIV,DIVNRA", "direction": "asc", "page_size": 100})]
    assert [(f.symbol, f.side, f.qty, f.price) for f in fills] == [("AAA", "buy", 10.0, 100.0), ("AAA", "sell", 10.0, 110.0)]
    assert fills[0].time.isoformat() == "2026-10-05T15:00:00.123456+00:00"
    assert fees == [Fee(date(2026, 10, 6), -0.02)]


def test_activities_follow_the_page_token_through_a_full_page_to_an_empty_one() -> None:
    client = FakeAccountClient([_fill_activity(n) for n in range(100)])

    fills, _, _ = account_reader.fetch_activities(client)

    assert len(fills) == 100
    assert len(client.requests) == 2
    assert client.requests[1][1]["page_token"] == "20261005150000000::00000099"


def test_activities_over_several_pages_are_all_read() -> None:
    client = FakeAccountClient([_fill_activity(n) for n in range(150)])

    fills, _, _ = account_reader.fetch_activities(client)

    assert len(fills) == 150
    assert len(client.requests) == 2


def test_a_cancelled_fee_is_left_out() -> None:
    client = FakeAccountClient([_fee_activity(1, "2026-10-06", "-0.02", status="canceled")])

    assert account_reader.fetch_activities(client) == ([], [], [])


def test_dividends_and_their_tax_withholding_are_read() -> None:
    client = FakeAccountClient([_dividend_activity(1, "2026-10-06", "0.43"), _withholding_activity(2, "2026-10-06", "-0.06")])

    _, _, dividends = account_reader.fetch_activities(client)

    assert dividends == [Dividend(date(2026, 10, 6), 0.43), Dividend(date(2026, 10, 6), -0.06)]


def test_daily_closes_are_raw_iex_day_bars_keyed_by_new_york_date() -> None:
    data = FakeStockHistoricalDataClient()
    data.bars = {"AAA": [bar_payload("2026-10-05T04:00:00Z", 101.0), bar_payload("2026-10-06T04:00:00Z", 102.0)]}

    closes = account_reader.fetch_daily_closes(data, ["AAA", "BBB"], date(2026, 10, 5), date(2026, 10, 7))

    assert closes == {"AAA": {date(2026, 10, 5): 101.0, date(2026, 10, 6): 102.0}}
    (request,) = data.bars_requests
    assert request.feed == DataFeed.IEX
    assert request.adjustment == Adjustment.RAW
    assert request.timeframe.value == TimeFrame.Day.value
    # alpaca-py stores the bounds as naive UTC: midnight in New York is 04:00 UTC in October. Ending there leaves
    # today's partial bar out.
    assert request.start == datetime(2026, 10, 5, 4, 0)
    assert request.end == datetime(2026, 10, 7, 4, 0)


def test_no_symbol_or_a_first_day_of_today_fetches_no_bars() -> None:
    data = FakeStockHistoricalDataClient()

    assert account_reader.fetch_daily_closes(data, [], date(2026, 10, 5), date(2026, 10, 7)) == {}
    assert account_reader.fetch_daily_closes(data, ["AAA"], date(2026, 10, 7), date(2026, 10, 7)) == {}
    assert data.bars_requests == []


def test_load_account_pnl_rebuilds_the_days_from_the_three_endpoints() -> None:
    trading = FakeAccountClient(
        [_fill_activity(1, time="2026-10-05T15:00:00Z")],
        positions=[make_alpaca_position(symbol="AAA", qty="10", unrealized_pl="30.00", unrealized_plpc="0.03", current_price="103.00", market_value="1030.00")],
    )
    data = FakeStockHistoricalDataClient()
    data.bars = {"AAA": [bar_payload("2026-10-05T04:00:00Z", 101.0), bar_payload("2026-10-06T04:00:00Z", 102.0)]}

    result = account_reader.load_account_pnl(trading, data, date(2026, 10, 7))

    assert result.days == [
        {"date": "2026-10-05", "realized": 0.0, "unrealized": 10.0, "change": 10.0},
        {"date": "2026-10-06", "realized": 0.0, "unrealized": 20.0, "change": 10.0},
        {"date": "2026-10-07", "realized": 0.0, "unrealized": 30.0, "change": 10.0},
    ]
    (position,) = result.positions
    assert (position.symbol, position.qty, position.current_price, position.unrealized_plpc) == ("AAA", 10.0, 103.0, 0.03)
    assert result.mismatches == []


# --- daily returns: portfolio history and benchmark closes ------------------------------------------


class FakeHistoryClient:
    """Answers `GET /account/portfolio/history` with a canned payload and records the request."""

    def __init__(self, history: dict[str, list[object]]) -> None:
        self.history = history
        self.requests: list[tuple[str, dict[str, object]]] = []

    def get(self, path: str, data: dict[str, object] | None = None) -> dict[str, list[object]]:
        self.requests.append((path, dict(data or {})))
        return self.history


def _stamp(day: str) -> int:
    return int(datetime.fromisoformat(f"{day}T00:00:00+00:00").timestamp())


def test_equity_closes_move_alpacas_next_day_labels_back_to_the_day_of_the_close() -> None:
    # Alpaca labels Monday's close Tuesday and Friday's close Saturday.
    client = FakeHistoryClient({"timestamp": [_stamp("2026-10-06"), _stamp("2026-10-10"), _stamp("2026-10-13")], "equity": [10000.0, 9957.42, None]})

    closes = account_reader.fetch_equity_closes(client, date(2026, 10, 12), date(2026, 10, 13))  # ty: ignore[invalid-argument-type]

    assert closes == {date(2026, 10, 5): 10000.0, date(2026, 10, 9): 9957.42}  # the null point is dropped
    ((path, params),) = client.requests
    assert path == "/account/portfolio/history"
    assert params == {"timeframe": "1D", "start": "2026-10-05", "end": "2026-10-14"}  # a week of base before the first day


def test_an_empty_history_gives_no_equity() -> None:
    assert account_reader.fetch_equity_closes(FakeHistoryClient({}), date(2026, 10, 12), date(2026, 10, 13)) == {}  # ty: ignore[invalid-argument-type]


class FakeBenchmarkBars:
    """Stands in for `YahooDailyBars`: daily closes per symbol, each stamped at its session's close (16:00 New York)."""

    def __init__(self, closes: dict[str, dict[str, float]]) -> None:
        self.closes = closes
        self.requests: list[tuple[list[str], date]] = []

    def bars(self, symbols: list[str], today: date) -> dict[str, Bars]:
        self.requests.append((list(symbols), today))
        frames = {}
        for symbol in symbols:
            if symbol in self.closes:
                index = pd.DatetimeIndex([datetime.fromisoformat(f"{day}T16:00:00-04:00") for day in self.closes[symbol]], name="timestamp")
                frames[symbol] = Bars(Asset(symbol), "day", pd.DataFrame({"close": list(self.closes[symbol].values())}, index=index))
        return frames


def test_benchmark_closes_are_the_yahoo_closes_by_session_day_from_a_week_before_the_first_day() -> None:
    source = FakeBenchmarkBars({"SPY": {"2026-10-01": 98.0, "2026-10-09": 100.0, "2026-10-12": 101.0, "2026-10-13": 100.5}})

    closes = account_reader.fetch_benchmark_closes(source, FakeStockHistoricalDataClient(), date(2026, 10, 12), date(2026, 10, 13))

    assert closes == {date(2026, 10, 9): 100.0, date(2026, 10, 12): 101.0, date(2026, 10, 13): 100.5}  # the 1st is before the week of base
    assert source.requests == [(["SPY"], date(2026, 10, 13))]


def test_a_day_yahoo_lacks_is_filled_with_alpacas_adjusted_close_and_yahoos_closes_win_elsewhere() -> None:
    source = FakeBenchmarkBars({"SPY": {"2026-10-09": 100.0, "2026-10-13": 100.5}})
    data = FakeStockHistoricalDataClient()
    data.bars = {"SPY": [bar_payload("2026-10-09T04:00:00Z", 99.9), bar_payload("2026-10-12T04:00:00Z", 101.0)]}

    closes = account_reader.fetch_benchmark_closes(source, data, date(2026, 10, 12), date(2026, 10, 13))

    assert closes == {date(2026, 10, 9): 100.0, date(2026, 10, 12): 101.0, date(2026, 10, 13): 100.5}
    (request,) = data.bars_requests
    assert request.adjustment == Adjustment.ALL  # like Yahoo's closes, or a later dividend would leave a step
    assert request.start == datetime(2026, 10, 5, 4, 0)  # a week before the first day, in UTC


def test_benchmark_closes_are_empty_when_neither_source_has_spy() -> None:
    assert account_reader.fetch_benchmark_closes(FakeBenchmarkBars({}), FakeStockHistoricalDataClient(), date(2026, 10, 12), date(2026, 10, 13)) == {}


def test_load_return_bases_reads_the_equity_history_and_spys_closes() -> None:
    trading = FakeHistoryClient({"timestamp": [_stamp("2026-10-13")], "equity": [1000.0]})
    source = FakeBenchmarkBars({"SPY": {"2026-10-09": 100.0, "2026-10-12": 101.0}})

    bases = account_reader.load_return_bases(trading, source, FakeStockHistoricalDataClient(), date(2026, 10, 12), date(2026, 10, 12))  # ty: ignore[invalid-argument-type]

    assert dict(bases.equity) == {date(2026, 10, 12): 1000.0}
    assert dict(bases.benchmark) == {date(2026, 10, 9): 100.0, date(2026, 10, 12): 101.0}


TASTY = (
    "BROKER=tastytrade\nBROKER_API_IS_PAPER=false\nTASTYTRADE_CLIENT_SECRET=tt-secret\nTASTYTRADE_REFRESH_TOKEN=tt-token\n"
    "TASTYTRADE_ACCOUNT_NUMBER=5WX00000\nALPACA_DATA_API_KEY=data-key\nALPACA_DATA_API_SECRET=data-secret\n"
)


def _tasty_sessions(monkeypatch: pytest.MonkeyPatch) -> list[FakeTastytradeSession]:
    """Answer the account reader with the shared fake; returns the sessions it built."""
    session = FakeTastytradeSession()
    trade = {
        "transaction-type": "Trade",
        "instrument-type": "Equity",
        "action": "Buy to Open",
        "symbol": "XLP",
        "quantity": "2",
        "price": "90",
        "value": "180.0",
        "value-effect": "Debit",
        "net-value": "180.1",
        "net-value-effect": "Debit",
        "executed-at": "2026-11-27T16:53:29.670Z",
    }
    position = {**make_tt_position(symbol="XLP", quantity="2", average_open_price="90"), "mark-price": "91"}
    session.responses = {
        ("GET", "/accounts/5WX00000/transactions"): {
            "items": [trade, {"transaction-type": "Money Movement", "transaction-sub-type": "Credit Interest", "net-value": "0.05", "net-value-effect": "Credit", "transaction-date": "2026-11-27"}]
        },
        ("GET", "/accounts/5WX00000/positions"): {"items": [position]},
        ("GET", "/accounts/5WX00000/balance-snapshots"): {"items": [{"snapshot-date": "2026-11-25", "time-of-day": "EOD", "net-liquidating-value": "100.0"}]},
    }
    built: list[FakeTastytradeSession] = []

    def build(settings: object) -> FakeTastytradeSession:
        built.append(session)
        return session

    monkeypatch.setattr(account_reader, "TastytradeSession", build)
    monkeypatch.setattr(account_reader, "build_stock_data_client", lambda creds: FakeStockHistoricalDataClient())
    return built


def test_a_tastytrade_strategys_endpoint_is_the_one_its_file_selects(tmp_path: Path) -> None:
    _env(tmp_path, ".env.alpha.live", TASTY)

    settings = account_reader.account_settings("alpha", "live", tmp_path)

    assert (settings.kind, settings.is_paper) == ("tastytrade", False)


def test_blank_tastytrade_keys_raise_without_the_values(tmp_path: Path) -> None:
    _env(tmp_path, ".env.alpha.live", "BROKER=tastytrade\nTASTYTRADE_CLIENT_SECRET=s3cret\n")

    with pytest.raises(ConfigurationError, match="TASTYTRADE_REFRESH_TOKEN") as excinfo:
        account_reader.account_settings("alpha", "live", tmp_path)

    assert "s3cret" not in str(excinfo.value)


def test_load_strategy_pnl_reads_a_tastytrade_account_with_the_files_keys(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    _env(tmp_path, ".env.alpha.live", TASTY)
    built = _tasty_sessions(monkeypatch)

    pnl = account_reader.load_strategy_pnl("alpha", "live", tmp_path, date(2026, 11, 27))

    assert pnl.days == [{"date": "2026-11-27", "realized": 0.0, "unrealized": 1.9, "change": 1.9}]  # 2 x 91 - (180 + 0.10 fee)
    assert (pnl.unrealized_now, pnl.broker_unrealized, pnl.mismatches) == (1.9, 2.0, [])
    assert pnl.ignored == ["2026-11-27 Credit Interest 0.05"]
    (session,) = built
    assert session.closed
    assert "tt-secret" not in str(os.environ)


def test_load_strategy_return_bases_reads_tastytrades_equity(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    _env(tmp_path, ".env.alpha.live", TASTY)
    built = _tasty_sessions(monkeypatch)
    monkeypatch.setattr(account_reader, "YahooDailyBars", lambda history: FakeBenchmarkBars({}))

    bases = account_reader.load_strategy_return_bases("alpha", "live", tmp_path, date(2026, 11, 27), date(2026, 11, 27), SLICE_PNL)

    assert bases.equity == {date(2026, 11, 25): 100.0}
    assert built[0].closed


# --- Janus slices ----------------------------------------------------------------------------------------

SLICE_PNL = AccountPnl(
    days=[
        {"date": "2026-10-12", "realized": 0.0, "unrealized": 20.0, "change": 20.0},
        {"date": "2026-10-13", "realized": 5.0, "unrealized": 30.0, "change": 15.0},
    ],
    realized_total=5.0,
    unrealized_now=30.0,
    broker_unrealized=30.0,
    positions=[],
    mismatches=[],
    unmatched_sales={},
    unpriced=[],
)


def _janus_config(root: Path, *names: str) -> None:
    janus = root / "data" / "janus"
    janus.mkdir(parents=True)
    (janus / "janus_config-paper.json").write_text(json.dumps({"strategies": [{"name": name, "budget": 1000} for name in names]}))


def test_load_strategy_pnl_routes_janus_strategy_to_ledger(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    _janus_config(tmp_path, "alpha")
    env_dir = tmp_path / "env"
    _env(env_dir, ".env.alpha.paper", KEYS)  # no DASHBOARD_DISPLAY: listed because Janus supervises it
    data = object()
    calls: list[tuple[object, ...]] = []

    def slice_pnl(*args: object) -> AccountPnl:
        calls.append(args)
        return SLICE_PNL

    monkeypatch.setattr(account_reader, "build_stock_data_client", lambda creds: data)
    monkeypatch.setattr(account_reader, "load_account_pnl", lambda *args: pytest.fail("a Janus slice must not read the whole account"))
    monkeypatch.setattr(janus_reader, "load_slice_pnl", slice_pnl)

    assert account_reader.strategies_for_mode("paper", env_dir) == ["alpha"]
    assert account_reader.load_strategy_pnl("alpha", "paper", env_dir, date(2026, 10, 13)) is SLICE_PNL
    assert calls == [("alpha", "paper", tmp_path, data, date(2026, 10, 13))]


def test_a_janus_strategy_needs_only_its_data_keys(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    # Under Janus the trading keys live in the Janus config: the strategy's env file may hold none.
    _janus_config(tmp_path, "alpha")
    env_dir = tmp_path / "env"
    _env(env_dir, ".env.alpha.paper", "BROKER=tastytrade\nBROKER_API_IS_PAPER=false\nALPACA_DATA_API_KEY=data-key\nALPACA_DATA_API_SECRET=data-secret\n")
    data_keys: list[str] = []
    monkeypatch.setattr(account_reader, "build_stock_data_client", lambda creds: data_keys.append(creds.api_key))
    monkeypatch.setattr(janus_reader, "load_slice_pnl", lambda *args: SLICE_PNL)

    assert account_reader.account_settings("alpha", "paper", env_dir) == BrokerSettings(kind=BrokerKind.ALPACA, is_paper=True)
    assert account_reader.load_strategy_pnl("alpha", "paper", env_dir, date(2026, 10, 13)) is SLICE_PNL
    assert data_keys == ["data-key"]


def test_janus_return_bases_are_the_slice_equity_and_spy(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    _janus_config(tmp_path, "alpha")
    env_dir = tmp_path / "env"
    _env(env_dir, ".env.alpha.paper", KEYS)
    monkeypatch.setattr(janus_reader, "load_slice_pnl", lambda *args: pytest.fail("the slice's P&L is passed in, never replayed again"))
    monkeypatch.setattr(account_reader, "fetch_benchmark_closes", lambda source, data, first_day, today: {date(2026, 10, 12): 100.0})

    bases = account_reader.load_strategy_return_bases("alpha", "paper", env_dir, date(2026, 10, 12), date(2026, 10, 13), SLICE_PNL)

    assert bases.equity == {date(2026, 10, 11): 1000.0, date(2026, 10, 12): 1020.0, date(2026, 10, 13): 1035.0}
    assert bases.benchmark == {date(2026, 10, 12): 100.0}


def test_standalone_strategy_still_reads_account(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    _janus_config(tmp_path, "beta")
    env_dir = tmp_path / "env"
    _env(env_dir, ".env.alpha.paper", SHOWN + KEYS)
    monkeypatch.setattr(account_reader, "build_trading_client", lambda creds: "trading")
    monkeypatch.setattr(account_reader, "build_stock_data_client", lambda creds: "data")
    monkeypatch.setattr(account_reader, "load_account_pnl", lambda trading, data, today: (trading, data))
    monkeypatch.setattr(janus_reader, "load_slice_pnl", lambda *args: pytest.fail("alpha is not a Janus slice"))

    assert account_reader.strategies_for_mode("paper", env_dir) == ["alpha", "beta"]
    assert account_reader.load_strategy_pnl("alpha", "paper", env_dir, date(2026, 10, 13)) == ("trading", "data")


def test_a_broken_janus_config_leaves_the_standalone_strategies_readable(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    (tmp_path / "data" / "janus").mkdir(parents=True)
    (tmp_path / "data" / "janus" / "janus_config-paper.json").write_text("{not json")
    env_dir = tmp_path / "env"
    _env(env_dir, ".env.alpha.paper", SHOWN + KEYS)
    monkeypatch.setattr(account_reader, "build_trading_client", lambda creds: "trading")
    monkeypatch.setattr(account_reader, "build_stock_data_client", lambda creds: "data")
    monkeypatch.setattr(account_reader, "load_account_pnl", lambda trading, data, today: (trading, data))

    assert account_reader.strategies_for_mode("paper", env_dir) == ["alpha"]
    assert account_reader.load_strategy_pnl("alpha", "paper", env_dir, date(2026, 10, 13)) == ("trading", "data")


# --- Account value ---------------------------------------------------------------------------------------


def test_the_account_value_is_alpacas_portfolio_value(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    _env(tmp_path, ".env.alpha.live", KEYS)
    paths: list[str] = []

    class Client:
        def get(self, path: str) -> dict[str, str]:
            paths.append(path)
            return {"portfolio_value": "835.90"}

    monkeypatch.setattr(account_reader, "build_trading_client", lambda creds: Client())

    assert account_reader.load_account_value("alpha", "live", tmp_path, SLICE_PNL) == 835.9
    assert paths == ["/account"]


def test_the_account_value_is_tastytrades_net_liquidating_value(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    _env(tmp_path, ".env.alpha.live", TASTY)
    session = FakeTastytradeSession()
    session.responses = {("GET", "/accounts/5WX00000/balances"): {"net-liquidating-value": "689.25", "cash-balance": "10.0", "equity-buying-power": "10.0"}}
    monkeypatch.setattr(account_reader, "TastytradeSession", lambda settings: session)

    assert account_reader.load_account_value("alpha", "live", tmp_path, SLICE_PNL) == 689.25
    assert session.closed


def test_a_janus_strategys_account_value_is_its_slice(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    _janus_config(tmp_path, "alpha")
    monkeypatch.setattr(account_reader, "build_trading_client", lambda creds: pytest.fail("the shared account is not the slice"))

    assert account_reader.load_account_value("alpha", "paper", tmp_path / "env", SLICE_PNL) == 1035.0  # 1000 budget + 5 + 30


def test_account_with_a_sell_short_fill_is_replayed_with_shorts() -> None:
    trading = FakeAccountClient(
        [_fill_activity(1, side="sell_short", time="2026-10-05T15:00:00Z"), _fill_activity(2, side="buy", price="90", time="2026-10-06T15:00:00Z")],
        positions=[],
    )

    result = account_reader.load_account_pnl(trading, FakeStockHistoricalDataClient(), date(2026, 10, 7))

    assert result.realized_total == 100.0
    assert result.unmatched_sales == {}
    assert result.mismatches == []


@pytest.mark.parametrize("qty", ["10", "-10"])
def test_short_broker_position_has_a_negative_quantity(qty: str) -> None:
    position = make_alpaca_position(qty=qty, side=PositionSide.SHORT)

    assert account_reader.to_broker_position(position).qty == -10.0
