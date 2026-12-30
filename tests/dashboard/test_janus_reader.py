from __future__ import annotations

import json
from datetime import UTC, date, datetime
from decimal import Decimal
from pathlib import Path

import pytest
from tests.fakes import FakeStockHistoricalDataClient, bar_payload, make_alpaca_trade

from trading_agent_framework.brokers.janus.ledger import JanusLedger
from trading_agent_framework.config.env import AlpacaCredentials
from trading_agent_framework.dashboard import janus_reader
from trading_agent_framework.dashboard.janus_reader import JanusRow
from trading_agent_framework.dashboard.pnl import AccountPnl, Dividend, Fill, ReturnBases, daily_returns_pct
from trading_agent_framework.entities.asset import Asset
from trading_agent_framework.entities.enums import OrderSide, OrderStatus
from trading_agent_framework.entities.order import Order
from trading_agent_framework.utils.errors import ConfigurationError

KEYS = "ALPACA_API_KEY=k\nALPACA_API_SECRET=s\nALPACA_DATA_API_KEY=dk\nALPACA_DATA_API_SECRET=ds\n"
MONDAY = datetime(2026, 10, 5, 15, 0, tzinfo=UTC)
TUESDAY = datetime(2026, 10, 6, 15, 0, tzinfo=UTC)
TODAY = date(2026, 10, 7)


def filled(ledger: JanusLedger, strategy: str, identifier: str, side: OrderSide, quantity: str, price: str, when: datetime) -> None:
    """Book one order filled at `when`."""
    order = Order(strategy_name=strategy, asset=Asset("AAA"), side=side, quantity=Decimal(quantity), identifier=identifier)
    ledger.record_order(strategy, order, when)
    with ledger.write_lock():
        ledger.update_order(identifier, OrderStatus.FILL, Decimal(quantity), Decimal(price), when)


JANUS_KEYS = {"ALPACA_API_KEY": "janus-key", "ALPACA_API_SECRET": "janus-secret"}


def janus_project(root: Path, budgets: dict[str, int], mode: str = "paper", credentials: dict[str, str] | None = JANUS_KEYS) -> Path:
    """A project root with a Janus config, an env file per strategy, and alpha's buy 2 @ 100 then sell 1 @ 120."""
    janus = root / "data" / "janus"
    janus.mkdir(parents=True)
    config: dict[str, object] = {"strategies": [{"name": n, "budget": b} for n, b in budgets.items()]}
    if credentials is not None:
        config["credentials"] = credentials
    (janus / f"janus_config-{mode}.json").write_text(json.dumps(config))
    (root / "env").mkdir()
    for name in budgets:
        (root / "env" / f".env.{name}.{mode}").write_text(KEYS)
    ledger = JanusLedger(janus / f"janus_ledger-{mode}.db")
    filled(ledger, "alpha", "o1", OrderSide.BUY, "2", "100", MONDAY)
    filled(ledger, "alpha", "o2", OrderSide.SELL, "1", "120", TUESDAY)
    ledger.close()
    return root


def closes(monday_close: float = 110.0) -> FakeStockHistoricalDataClient:
    """AAA's daily bars: Monday at `monday_close`, Tuesday at 130."""
    data = FakeStockHistoricalDataClient()
    data.bars = {"AAA": [bar_payload("2026-10-05T04:00:00Z", monday_close), bar_payload("2026-10-06T04:00:00Z", 130.0)]}
    return data


def test_janus_budgets_are_floats_and_empty_without_config(tmp_path: Path) -> None:
    assert janus_reader.janus_budgets("paper", tmp_path) == {}
    janus_project(tmp_path, {"alpha": 1000})
    assert janus_reader.janus_budgets("paper", tmp_path) == {"alpha": 1000.0}
    assert janus_reader.janus_budgets("live", tmp_path) == {}


def test_slice_fills_and_dividends_from_ledger(tmp_path: Path) -> None:
    ledger = JanusLedger(tmp_path / "ledger.db")
    filled(ledger, "alpha", "o1", OrderSide.BUY, "2", "100", MONDAY)
    filled(ledger, "beta", "o2", OrderSide.BUY, "5", "50", MONDAY)
    with ledger.write_lock():
        ledger.record_dividend("d1", "AAA", date(2026, 10, 6), Decimal("3"), {"alpha": Decimal(2)}, total_shares=Decimal(2))

    assert janus_reader.slice_fills(ledger, "alpha") == [Fill(time=MONDAY, symbol="AAA", side="buy", qty=2.0, price=100.0)]
    assert janus_reader.slice_dividends(ledger, "alpha") == [Dividend(day=date(2026, 10, 6), amount=3.0)]
    assert janus_reader.slice_dividends(ledger, "beta") == []
    ledger.close()


def test_load_slice_pnl_matches_hand_replay(tmp_path: Path) -> None:
    root = janus_project(tmp_path, {"alpha": 1000})

    pnl = janus_reader.load_slice_pnl("alpha", "paper", root, closes(), TODAY)

    assert pnl.realized_total == 20.0
    assert pnl.unrealized_now == 30.0
    (position,) = pnl.positions
    assert (position.symbol, position.qty, position.avg_entry_price, position.current_price, position.unrealized_pl) == ("AAA", 1.0, 100.0, 130.0, 30.0)
    assert pnl.mismatches == []


def test_load_slice_pnl_prices_today_at_the_latest_trade(tmp_path: Path) -> None:
    root = janus_project(tmp_path, {"alpha": 1000})
    data = closes()
    data.trades = {"AAA": make_alpaca_trade("AAA", price=140.0)}

    pnl = janus_reader.load_slice_pnl("alpha", "paper", root, data, TODAY)

    # Today moves with the market (1 share, cost 100, now 140); past days keep their close (Tuesday's 130).
    assert pnl.unrealized_now == 40.0
    assert pnl.positions[0].current_price == 140.0
    assert [day["unrealized"] for day in pnl.days] == [20.0, 30.0, 40.0]


def test_load_slice_pnl_bought_today_is_priced_before_its_first_close(tmp_path: Path) -> None:
    root = janus_project(tmp_path, {"beta": 1000})
    ledger = JanusLedger(root / "data" / "janus" / "janus_ledger-paper.db")
    filled(ledger, "beta", "o3", OrderSide.BUY, "2", "100", datetime(2026, 10, 7, 15, 0, tzinfo=UTC))
    ledger.close()
    data = FakeStockHistoricalDataClient()
    data.trades = {"AAA": make_alpaca_trade("AAA", price=97.0)}

    pnl = janus_reader.load_slice_pnl("beta", "paper", root, data, TODAY)

    assert pnl.unrealized_now == -6.0  # 2 shares down 3 each: no longer flat at 0 until the close


def test_load_slice_pnl_without_ledger_is_empty_and_creates_nothing(tmp_path: Path) -> None:
    pnl = janus_reader.load_slice_pnl("alpha", "paper", tmp_path, closes(), TODAY)

    assert (pnl.days, pnl.positions, pnl.realized_total) == ([], [], 0.0)
    assert not (tmp_path / "data").exists()


def test_slice_equity_closes_adds_budget() -> None:
    pnl = AccountPnl(
        days=[
            {"date": "2026-10-05", "realized": 0.0, "unrealized": -20.0, "change": -20.0},
            {"date": "2026-10-06", "realized": 20.0, "unrealized": 30.0, "change": 70.0},
            {"date": "2026-10-07", "realized": 5.0, "unrealized": 30.0, "change": 5.0},
        ],
        realized_total=25.0,
        unrealized_now=30.0,
        broker_unrealized=30.0,
        positions=[],
        mismatches=[],
        unmatched_sales={},
        unpriced=[],
    )

    # The day before the first fill is seeded with the budget, so the first day has a base.
    equity = janus_reader.slice_equity_closes(1000.0, pnl)
    assert equity == {date(2026, 10, 4): 1000.0, date(2026, 10, 5): 980.0, date(2026, 10, 6): 1050.0, date(2026, 10, 7): 1055.0}
    first = daily_returns_pct(pnl.days, ReturnBases(equity=equity, benchmark={}))[0]
    assert first["strategy"] == pytest.approx((980.0 / 1000.0 - 1) * 100)


def test_slice_equity_closes_without_days_is_empty() -> None:
    pnl = AccountPnl(days=[], realized_total=0.0, unrealized_now=0.0, broker_unrealized=0.0, positions=[], mismatches=[], unmatched_sales={}, unpriced=[])
    assert janus_reader.slice_equity_closes(1000.0, pnl) == {}


class FakeAccount:
    """Answers `GET /account` with a canned portfolio value."""

    def __init__(self, value: str) -> None:
        self.value = value
        self.paths: list[str] = []

    def get(self, path: str, data: object = None) -> dict[str, str]:
        self.paths.append(path)
        return {"portfolio_value": self.value}


def test_janus_overview_rows_and_total_pnl(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    root = janus_project(tmp_path, {"alpha": 1000, "beta": 500})
    account = FakeAccount("2000")
    keys: list[str] = []

    def trading_client(creds: AlpacaCredentials) -> FakeAccount:
        keys.append(creds.api_key)
        return account

    def data_client(creds: AlpacaCredentials) -> FakeStockHistoricalDataClient:
        keys.append(creds.api_key)
        return closes(monday_close=90.0)

    monkeypatch.setattr(janus_reader, "build_trading_client", trading_client)
    monkeypatch.setattr(janus_reader, "build_stock_data_client", data_client)

    value, total_pnl, slices = janus_reader.janus_overview("paper", root, TODAY)
    rows = [row for row, _ in slices]
    assert slices[1][1].days == []  # each row comes with its slice's P&L: beta has no fill

    # The account is read with the Janus config's trading keys, the closes with the first strategy's data keys.
    assert keys == ["janus-key", "dk"] and account.paths == ["/account"]
    assert value == 2000.0
    assert rows == [
        # alpha: 1000 - 20 on Monday's close of 90 (-2%), then 1000 + 20 realized + 30 unrealized.
        JanusRow(strategy="alpha", budget=1000.0, value=1050.0, cash=920.0, return_pct=5.0, max_drawdown_pct=-2.0),
        JanusRow(strategy="beta", budget=500.0, value=500.0, cash=500.0, return_pct=0.0, max_drawdown_pct=0.0),
    ]
    assert total_pnl == 50.0  # every slice's value minus its budget: alpha +50, beta 0


def test_janus_overview_refuses_a_config_without_credentials(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    root = janus_project(tmp_path, {"alpha": 1000}, credentials=None)
    monkeypatch.setattr(janus_reader, "build_trading_client", lambda creds: pytest.fail("the strategy's own trading keys were used"))

    with pytest.raises(ConfigurationError, match="needs a `credentials` object"):
        janus_reader.janus_overview("paper", root, TODAY)


def test_load_slice_pnl_of_a_short(tmp_path: Path) -> None:
    root = janus_project(tmp_path, {"orb": 1000})
    config = root / "data" / "janus" / "janus_config-paper.json"
    data = json.loads(config.read_text())
    data["strategies"][0]["allow_short"] = True
    config.write_text(json.dumps(data))
    ledger = JanusLedger(root / "data" / "janus" / "janus_ledger-paper.db")
    filled(ledger, "orb", "s1", OrderSide.SELL, "5", "100", MONDAY)
    ledger.close()
    market = closes()  # Monday closes at 110, Tuesday at 130
    market.trades = {"AAA": make_alpaca_trade("AAA", price=90.0)}

    pnl = janus_reader.load_slice_pnl("orb", "paper", root, market, TODAY)

    (position,) = pnl.positions
    assert (position.qty, position.avg_entry_price, position.unrealized_pl) == (-5.0, 100.0, 50.0)
    assert position.unrealized_plpc == pytest.approx(0.1)
    assert pnl.unrealized_now == 50.0
    assert janus_reader.slice_equity_closes(1000.0, pnl) == {
        date(2026, 10, 4): 1000.0,
        date(2026, 10, 5): 950.0,
        date(2026, 10, 6): 850.0,
        date(2026, 10, 7): 1050.0,
    }
    assert pnl.mismatches == []
