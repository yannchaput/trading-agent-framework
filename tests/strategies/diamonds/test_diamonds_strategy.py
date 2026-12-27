from __future__ import annotations

import contextlib
import json
from collections.abc import Callable
from datetime import date, datetime
from decimal import Decimal
from pathlib import Path
from typing import Any, cast

import pytest
from tests.fakes import FakeBroker, FakeClock, FakeNewsProvider, et, make_bars_frame

from trading_agent_framework.agents.manager import AgentManager
from trading_agent_framework.agents.results import AgentRunResult
from trading_agent_framework.brokers.tracker import OrderTracker
from trading_agent_framework.entities.account import AccountBalances
from trading_agent_framework.entities.asset import Asset
from trading_agent_framework.entities.enums import OrderSide, PositionSide
from trading_agent_framework.entities.order import Order
from trading_agent_framework.entities.position import Position
from trading_agent_framework.utils.errors import AgentError, BrokerError, ConfigurationError, FatalStrategyError, FundamentalsError, FundamentalsNotFoundError
from trading_agent_strategies.diamonds import DiamondsStrategy, agent_diamonds
from trading_agent_strategies.diamonds.companies import ListedCompanies

MONDAY = et(2026, 9, 14, 11)
FELL = [100.0] * 150 + [40.0] * 80 + [40 + i / 4 for i in range(1, 41)]  # down 50% from the high and rising
Script = Callable[[dict[str, Callable[..., Any]]], None]


class _Handle:
    def __init__(self) -> None:
        self.runs: list[dict[str, Any]] = []
        self.scripts: list[Script | Exception] = []  # one per run: what the agent does with its tools, or how it fails
        self.tools: dict[str, Callable[..., Any]] = {}

    def run(self, task_prompt: str, *, context: dict[str, Any], run_id: str | None = None, force_tool: str | None = None, max_steps: int | None = None) -> AgentRunResult:
        self.runs.append({"task": task_prompt, "context": context, "force_tool": force_tool, "run_id": run_id})
        script = self.scripts.pop(0) if self.scripts else None
        if isinstance(script, Exception):
            raise script
        if script is not None:
            script(self.tools)
        return AgentRunResult(output="my notes", tool_calls=[])


class _Agents:
    def __init__(self) -> None:
        self.handles = {"researcher": _Handle(), "trader": _Handle()}

    def create(self, *, name: str, tools: list[Callable[..., Any]], **_: Any) -> _Handle:
        self.handles[name].tools = {tool.__name__: tool for tool in tools}
        return self.handles[name]

    def __getitem__(self, name: str) -> _Handle:
        return self.handles[name]


class _Broker(FakeBroker):
    """Closes a position with a real order; `refused` stocks cannot be ordered."""

    refused: set[str] = set()

    def _submit_order(self, order: Order) -> Order:
        if order.asset.symbol in self.refused:
            raise BrokerError(f"{order.asset.symbol} is not tradable")
        return super()._submit_order(order)

    def close_position(self, asset: Asset, fraction: Decimal = Decimal(1)) -> Order | None:
        held = next(position for position in self.positions if position.asset == asset)
        return self.submit_order(Order(strategy_name="diamonds", asset=asset, side=OrderSide.SELL, quantity=held.quantity))


class _Companies:
    def symbols(self, day: date) -> list[str]:
        return ["ACME", "FLAT", "NEXT"]

    def cik(self, symbol: str, at: datetime) -> str | None:
        return "0000000001"

    def name(self, symbol: str, at: datetime) -> str | None:
        return f"{symbol} Corp"

    def still_listed(self, symbol: str, at: datetime) -> bool:
        return True


class _Edgar:
    def __init__(self) -> None:
        self.results: list[date] | None = [date(2026, 10, 30)]  # days of earnings releases; None: the SEC does not answer

    def get_submissions_payload(self, cik: str, **_: Any) -> dict[str, Any]:
        if self.results is None:
            raise FundamentalsError("the SEC is down")
        days = [day.isoformat() for day in self.results]
        accepted = [f"{day}T12:00:00.000Z" for day in days]
        return {"filings": {"recent": {"form": ["8-K"] * len(days), "items": ["2.02"] * len(days), "filingDate": days, "acceptanceDateTime": accepted, "accessionNumber": days}}}

    def get_daily_index(self, day: date) -> str:
        raise FundamentalsNotFoundError(f"no index for {day}")


class _World:
    """A paper account of 10,000 with fake agents; every stock costs 50."""

    def __init__(self, tmp_path: Path, edgar: _Edgar) -> None:
        self.clock, self.edgar = FakeClock(MONDAY), edgar
        self.broker = _Broker(self.clock, strategy_name="diamonds")
        article = {"headline": "Acme wins a big contract", "created_at": "2026-09-14T08:00:00Z", "symbols": ["ACME", "NEXT"], "source": "x", "url": "", "summary": "", "content": ""}
        self.broker.news = FakeNewsProvider({"ACME": [article]})
        self.broker.last_prices = {symbol: Decimal(50) for symbol in ("ACME", "FLAT", "NEXT", "HELD")}
        self.broker.bar_frames = {symbol: make_bars_frame(closes, start=et(2025, 12, 1)) for symbol, closes in (("ACME", FELL), ("NEXT", FELL), ("FLAT", [50.0] * 270))}
        self.broker.account = AccountBalances(cash=Decimal(10_000), portfolio_value=Decimal(10_000), buying_power=Decimal(10_000))
        self.tmp_path = tmp_path
        self.start()

    def start(self) -> None:
        """A new process on the same account, memory and state file."""
        self.strategy = DiamondsStrategy(self.broker, project_root=self.tmp_path)
        self.agents = _Agents()
        self.strategy._agents = cast(AgentManager, self.agents)
        self.strategy._companies = _Companies()
        self.strategy._yahoo_sector = lambda symbol: "Energy" if symbol == "NEXT" else "Technology"
        self.strategy.initialize()
        self.researcher, self.trader = self.agents["researcher"], self.agents["trader"]

    def hold(self, symbol: str, shares: int = 20) -> None:
        self.broker.positions.append(Position(strategy_name="diamonds", asset=Asset(symbol), quantity=Decimal(shares), side=PositionSide.LONG, avg_fill_price=Decimal(40)))

    def drop(self, symbol: str) -> None:
        self.broker.positions = [position for position in self.broker.positions if position.asset.symbol != symbol]

    def session(self, day: date, researcher: list[Script | Exception], trader: list[Script | Exception] | None = None, *, orders_end: bool = True) -> None:
        """One session; the orders of the one before are over unless `orders_end` is False."""
        if orders_end:
            self.broker.tracker = OrderTracker()
        self.clock.advance((et(day.year, day.month, day.day, 11) - self.clock.now()).total_seconds())
        self.broker.submitted.clear()
        self.researcher.scripts, self.trader.scripts = researcher, trader or []
        self.strategy.on_trading_iteration()

    def buy_acme(self, day: date = date(2026, 9, 14)) -> None:
        """The session that buys ACME, and its fill."""
        self.session(day, [_picks("ACME")], [_buys("ACME", 16)])
        self.hold("ACME", 16)

    @property
    def orders(self) -> list[tuple[str, str]]:
        return [(order.side.value, order.asset.symbol) for order in self.broker.submitted]

    def theses(self, status: str) -> list[dict[str, Any]]:
        return self.strategy.memory.search("", kind="thesis", status=status)["results"]


def _pick(symbol: str) -> dict[str, Any]:
    return {
        "symbol": symbol, "why_fell": "Lost a client.", "catalyst": "New contract.",
        "source": "Acme wins a big contract", "milestone": "Q3 results with positive cash flow", "due": "2026-10-30", "exit_trigger": "The contract is cancelled",
    }  # fmt: skip


def _review(symbol: str, verdict: str = "keep", state: str = "pending") -> dict[str, Any]:
    return {"symbol": symbol, "verdict": verdict, "reason": f"{symbol} reviewed.", "state": state, "source": "", "next_milestone": "", "next_due": ""}


def _picks(*symbols: str, reviews: tuple[dict[str, Any], ...] = ()) -> Script:
    def run(tools: dict[str, Callable[..., Any]]) -> None:
        tools["search_news"](symbols="ACME", start="2026-09-10", end="2026-09-14")
        answer = tools["submit_research"](reviews=list(reviews), picks=[_pick(symbol) for symbol in symbols])
        assert "error" not in answer, answer

    return run


def _reviews(*reviews: dict[str, Any]) -> Script:
    return _picks(reviews=reviews)


def _buys(symbol: str, shares: int, *, thesis: bool = True) -> Script:
    def run(tools: dict[str, Callable[..., Any]]) -> None:
        answer = tools["submit_order"](symbol=symbol, quantity=shares, side="buy")
        assert "error" not in answer, answer
        if thesis:
            tools["open_thesis"](text=f"{symbol} lost a client, a contract is coming", symbol=symbol)

    return run


@pytest.fixture
def world(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> _World:
    edgar = _Edgar()
    monkeypatch.setenv("SEC_EDGAR_USER_AGENT", "test test@example.com")
    monkeypatch.setattr(agent_diamonds, "default_client", lambda root: edgar)
    return _World(tmp_path, edgar)


def test_a_session_buys_a_pick_and_opens_its_thesis(world: _World) -> None:
    world.session(date(2026, 9, 14), [_picks("ACME")], [_buys("ACME", 16)])

    assert world.orders == [("buy", "ACME")]
    assert [thesis["symbol"] for thesis in world.theses("open")] == ["ACME"]
    sheet = world.trader.runs[0]["context"]["order_sheet"]
    assert [(line["symbol"], line["action"], line["shares"]) for line in sheet] == [("ACME", "buy", 19.6)]
    saved = json.loads(world.strategy.state_file("diamonds").read_text())["holdings"]["ACME"]
    assert (saved["due"], saved["thesis_id"]) == ("2026-10-30", world.theses("open")[0]["id"])
    assert len(world.trader.runs) == 1


def test_a_pick_without_the_cash_for_half_a_position_is_not_held(world: _World) -> None:
    world.broker.account = AccountBalances(cash=Decimal(300), portfolio_value=Decimal(10_000), buying_power=Decimal(300))

    world.session(date(2026, 9, 14), [_picks("ACME")], [lambda tools: tools["submit_order"](symbol="ACME", quantity=19, side="buy")])

    assert (world.orders, world.strategy._state.holdings) == ([], {})


def test_a_large_holding_pays_for_a_new_stock(world: _World) -> None:
    world.hold("HELD", 42)
    world.broker.account = AccountBalances(cash=Decimal(300), portfolio_value=Decimal(10_000), buying_power=Decimal(10_000))

    def trade(tools: dict[str, Callable[..., Any]]) -> None:
        assert "error" not in tools["submit_order"](symbol="HELD", quantity=17.600001, side="sell")
        _buys("ACME", 19)(tools)

    world.session(date(2026, 9, 14), [_picks("ACME", reviews=(_review("HELD"),))], [trade])

    assert world.orders == [("sell", "HELD"), ("buy", "ACME")]
    assert [float(order.quantity or 0) for order in world.broker.submitted] == pytest.approx([17.6, 19.6], abs=0.001)


def test_only_fallen_stocks_that_rise_again_are_offered(world: _World) -> None:
    seen: list[dict[str, Any]] = []
    world.session(date(2026, 9, 14), [lambda tools: seen.append(tools["search_fallen_stocks"]()), _picks()])

    assert [(row["symbol"], row["company"]) for row in seen[0]["stocks"]] == [("ACME", "ACME Corp"), ("NEXT", "NEXT Corp")]


def test_a_stock_outside_todays_pool_is_refused(world: _World) -> None:
    answers: list[dict[str, Any]] = []
    world.session(date(2026, 9, 14), [lambda tools: answers.append(tools["submit_research"](reviews=[], picks=[_pick("FLAT")])), _picks()])

    assert "FLAT is not in today's" in answers[0]["error"]
    assert "FLAT is not in today's" in world.researcher.runs[1]["task"]


def test_an_overdue_holding_is_sold_before_the_researcher_runs(world: _World) -> None:
    world.buy_acme()
    orders_seen: list[list[tuple[str, str]]] = []

    def research(tools: dict[str, Callable[..., Any]]) -> None:
        orders_seen.append(world.orders)
        _picks()(tools)

    world.session(date(2026, 11, 5), [research])  # due 10-30, 4 sessions ago

    assert orders_seen == [[("sell", "ACME")]]
    assert world.orders == [("sell", "ACME")]
    assert world.researcher.runs[-1]["context"]["holdings"] == []
    assert world.researcher.runs[-1]["context"]["recently_sold"] == ["ACME"]
    assert "deadline rule" in world.theses("closed")[0]["text"]


def test_a_holding_within_its_days_of_grace_is_left_to_the_researcher(world: _World) -> None:
    world.buy_acme()

    world.session(date(2026, 11, 4), [_reviews(_review("ACME"))])  # 3 sessions after 10-30

    assert world.orders == []


def test_a_holding_waits_for_late_results(world: _World) -> None:
    world.buy_acme()
    world.edgar.results = [date(2026, 9, 14)]  # the results before the milestone was set

    world.session(date(2026, 11, 5), [_reviews(_review("ACME"))])
    assert world.orders == []

    world.session(date(2026, 11, 30), [_picks()])  # 21 sessions after 10-30
    assert world.orders == [("sell", "ACME")]


@pytest.mark.parametrize("day", [date(2026, 11, 5), date(2026, 12, 1)])  # 4 and 22 sessions after 10-30
def test_a_holding_is_kept_when_the_sec_cannot_be_read(world: _World, caplog: pytest.LogCaptureFixture, day: date) -> None:
    world.buy_acme()
    world.edgar.results = None

    world.session(day, [_reviews(_review("ACME"))])

    assert world.orders == []
    assert [record.getMessage().count("the SEC is down") for record in caplog.records if "ACME" in record.getMessage() and record.levelname == "WARNING"] == [1]


def test_a_holding_unknown_to_the_sec_is_sold_after_the_wait(world: _World, monkeypatch: pytest.MonkeyPatch) -> None:
    world.buy_acme()
    monkeypatch.setattr(_Companies, "cik", lambda self, symbol, at: None)

    world.session(date(2026, 11, 27), [_reviews(_review("ACME"))])  # 20 sessions after 10-30
    assert world.orders == []

    world.session(date(2026, 11, 30), [_picks()])
    assert world.orders == [("sell", "ACME")]


def test_nothing_trades_when_the_researcher_never_submits(world: _World) -> None:
    world.hold("HELD")

    world.session(date(2026, 9, 14), [])

    assert [run["force_tool"] for run in world.researcher.runs] == [None, "submit_research"]
    assert world.researcher.runs[0]["run_id"] == world.researcher.runs[1]["run_id"]
    assert "my notes" in world.researcher.runs[1]["task"]
    assert (world.orders, world.trader.runs) == ([], [])


def test_a_sale_the_trader_skipped_is_placed_by_code(world: _World) -> None:
    world.buy_acme()

    world.session(date(2026, 9, 16), [_reviews(_review("ACME", "sell", "missed"))])

    assert world.orders == [("sell", "ACME")]


def test_the_sale_is_placed_when_the_trader_fails(world: _World) -> None:
    world.buy_acme()

    world.session(date(2026, 9, 16), [_reviews(_review("ACME", "sell", "missed"))], [AgentError("model down"), AgentError("model down")])

    assert world.orders == [("sell", "ACME")]
    assert world.theses("open") == []


def test_a_buy_without_a_thesis_is_asked_once_more_then_opened_by_code(world: _World) -> None:
    world.session(date(2026, 9, 14), [_picks("ACME")], [_buys("ACME", 16, thesis=False)])

    assert [run["force_tool"] for run in world.trader.runs] == [None, "open_thesis"]
    text = world.theses("open")[0]["text"]
    assert all(part in text for part in ("Lost a client.", "New contract.", "Q3 results", "2026-10-30", "The contract is cancelled"))


def test_a_pick_the_trader_refused_leaves_no_trace(world: _World) -> None:
    world.session(date(2026, 9, 14), [_picks("ACME")], [lambda tools: tools["open_thesis"](text="ACME", symbol="ACME")])

    assert world.orders == []
    assert world.theses("open") == []
    assert world.strategy._state.holdings == {}


def test_a_sold_holding_closes_its_thesis_and_starts_the_cooldown(world: _World) -> None:
    world.buy_acme()
    world.session(date(2026, 9, 16), [_reviews(_review("ACME", "sell", "missed"))])
    world.drop("ACME")

    answers: list[dict[str, Any]] = []
    world.session(date(2026, 9, 17), [lambda tools: answers.append(tools["submit_research"](reviews=[], picks=[_pick("ACME")]))])

    assert "ACME reviewed." in world.theses("closed")[0]["text"]
    assert "was sold on 2026-09-16" in answers[0]["error"]


def test_a_sale_that_did_not_fill_is_sent_again(world: _World, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(DiamondsStrategy, "run_file", lambda self, name: tmp_path / name)
    world.buy_acme()
    world.session(date(2026, 9, 16), [_reviews(_review("ACME", "sell", "missed"))])

    world.session(date(2026, 9, 17), [_picks()])  # ACME is still in the account

    assert world.orders == [("sell", "ACME")]
    records = [json.loads(line) for line in (tmp_path / "decisions.jsonl").read_text().splitlines()]
    assert [end for record in records for end in record["ended"]] == [{"symbol": "ACME", "how": "missed"}]  # one ending, not a forced sale too

    world.broker.refused = {"ACME"}
    world.session(date(2026, 9, 18), [_picks()])
    world.broker.refused = set()
    world.session(date(2026, 9, 21), [_picks()])
    assert world.orders == [("sell", "ACME")]


def test_a_refused_sale_keeps_the_holding_and_its_thesis(world: _World) -> None:
    world.buy_acme()
    world.broker.refused = {"ACME"}

    world.session(date(2026, 9, 16), [_reviews(_review("ACME", "sell", "missed"))])

    assert list(world.strategy._state.holdings) == ["ACME"]
    assert len(world.theses("open")) == 1


def test_a_buy_that_never_filled_closes_its_thesis_the_next_session(world: _World) -> None:
    world.session(date(2026, 9, 14), [_picks("ACME")], [_buys("ACME", 16)])

    world.session(date(2026, 9, 15), [_picks()])

    assert "nothing was bought" in world.theses("closed")[0]["text"]
    assert world.researcher.runs[-1]["context"]["recently_sold"] == []  # it can be picked again


def test_orders_still_open_count_as_done(world: _World) -> None:
    """A backtest on daily bars books a session's orders at the next close, after the next session's iteration."""
    world.session(date(2026, 9, 14), [_picks("ACME")], [_buys("ACME", 16)])
    world.session(date(2026, 9, 15), [_reviews(_review("ACME"))], orders_end=False)
    assert (world.orders, len(world.theses("open"))) == ([], 1)

    world.hold("ACME", 16)
    world.session(date(2026, 9, 16), [_reviews(_review("ACME", "sell", "missed"))])
    world.session(date(2026, 9, 17), [_picks()], orders_end=False)
    assert world.orders == []
    assert world.researcher.runs[-1]["context"]["holdings"] == []


def test_a_delisted_holding_closes_its_thesis_with_the_reason(world: _World) -> None:
    world.buy_acme()
    world.session(date(2026, 9, 15), [_reviews(_review("ACME"))])
    world.drop("ACME")
    order = Order(strategy_name="diamonds", asset=Asset("ACME"), side=OrderSide.SELL, quantity=Decimal(16))
    world.strategy.on_filled_order(None, order, Decimal("61.5"), Decimal(16), 1)

    world.session(date(2026, 9, 21), [_picks()])

    assert "stopped trading" in world.theses("closed")[0]["text"]
    assert "$61.50" in world.theses("closed")[0]["text"]


def test_a_model_failure_after_a_forced_sale_does_not_repeat_it(world: _World) -> None:
    world.buy_acme()
    with pytest.raises(AgentError):
        world.session(date(2026, 11, 5), [AgentError("model down")])
    assert world.orders == [("sell", "ACME")]
    saved = json.loads(world.strategy.state_file("diamonds").read_text())
    assert (saved["holdings"], saved["sold_on"]) == ({}, {"ACME": "2026-11-05"})
    world.drop("ACME")
    world.start()  # after a restart too

    world.session(date(2026, 11, 6), [_picks()])

    assert world.orders == []
    assert world.researcher.runs[-1]["context"]["recently_sold"] == ["ACME"]


def test_a_crash_after_the_orders_keeps_the_new_holding(world: _World) -> None:
    with pytest.raises(RuntimeError):
        world.session(date(2026, 9, 14), [_picks("ACME")], [_buys("ACME", 16, thesis=False), RuntimeError("killed")])

    assert json.loads(world.strategy.state_file("diamonds").read_text())["holdings"]["ACME"]["due"] == "2026-10-30"


def test_a_source_read_yesterday_cannot_be_cited_today(world: _World) -> None:
    world.session(date(2026, 9, 14), [_picks()])
    answers: list[dict[str, Any]] = []

    world.session(date(2026, 9, 15), [lambda tools: answers.append(tools["submit_research"](reviews=[], picks=[_pick("ACME")]))])

    assert "the source must be" in answers[0]["error"]


def test_the_researcher_sees_each_open_thesis_and_the_sessions_left(world: _World) -> None:
    world.buy_acme()

    world.session(date(2026, 10, 28), [_reviews(_review("ACME"))])

    holding = world.researcher.runs[-1]["context"]["holdings"][0]
    assert holding["thesis"] == "ACME lost a client, a contract is coming"
    assert (holding["sessions_until_due"], holding["sessions_held"], holding["gain_pct"], holding["weight"]) == (2, 32, 25.0, 0.08)
    assert holding["thesis_id"] == world.theses("open")[0]["id"]


def test_a_moved_milestone_reaches_the_trader_and_the_state(world: _World) -> None:
    world.buy_acme()
    article = {"headline": "Acme delays its results", "created_at": "2026-09-16T08:00:00Z", "symbols": ["ACME"], "source": "x", "url": "", "summary": "", "content": ""}
    world.broker.news = FakeNewsProvider({"ACME": [article]})
    moved = _review("ACME", state="moved") | {"source": "Acme delays its results", "next_due": "2026-11-10"}

    def research(tools: dict[str, Callable[..., Any]]) -> None:
        tools["search_news"](symbols="ACME")
        _reviews(moved)(tools)

    world.session(date(2026, 9, 16), [research])

    assert world.trader.runs[-1]["context"]["changed_milestones"][0]["due"] == "2026-11-10"
    assert world.strategy._state.holdings["ACME"].extended


def test_a_day_without_change_does_not_run_the_trader(world: _World) -> None:
    world.buy_acme()
    runs = len(world.trader.runs)

    world.session(date(2026, 9, 16), [_reviews(_review("ACME"))])

    assert len(world.trader.runs) == runs


def test_a_position_without_a_record_must_be_judged_within_days(world: _World) -> None:
    world.hold("HELD")

    world.session(date(2026, 9, 14), [_reviews(_review("HELD"))])
    world.session(date(2026, 9, 18), [_picks()])  # 4 sessions later

    assert "unknown" in world.researcher.runs[0]["context"]["holdings"][0]["milestone"]
    assert world.orders == [("sell", "HELD")]


def test_no_agent_gets_an_adjusted_price_tool(world: _World) -> None:
    assert set(world.researcher.tools) == {
        "search_fallen_stocks", "get_price_history", "get_earnings_release", "get_insider_trades", "search_news", "search_memory", "submit_research",
        "get_income_statement", "get_balance_sheet", "get_company_facts", "get_filings", "get_filing_document",
    }  # fmt: skip
    assert set(world.trader.tools) == {"submit_order", "close_position", "get_orders", "search_memory", "open_thesis", "update_thesis", "close_thesis", "remember_decision"}


def test_an_old_live_list_stops_purchases_but_not_reviews(world: _World, tmp_path: Path) -> None:
    class _Tickers:
        def tickers_by_cik(self) -> dict[str, list[str]]:
            return {"0000000001": ["ACME"]}

    path = tmp_path / "list.json"
    path.write_text(json.dumps({"date": "2026-08-10", "symbols": ["ACME", "ZZZ"]}))
    warnings: list[str] = []
    edgar: Any = _Tickers()
    companies = ListedCompanies(path, edgar, max_age_days=35, warn=warnings.append)
    assert companies.symbols(date(2026, 9, 14)) == ["ACME"]  # ZZZ is unknown to the SEC
    assert companies.symbols(date(2026, 9, 15)) == []
    assert "2026-08-10" in warnings[0]
    assert companies.still_listed("ACME", MONDAY)
    assert (companies.cik("ACME", MONDAY), companies.cik("ZZZ", MONDAY)) == ("0000000001", None)

    world.buy_acme()
    world.strategy._companies = companies
    world.session(date(2026, 9, 16), [_reviews(_review("ACME", "sell", "missed"))])
    assert world.orders == [("sell", "ACME")]


def test_a_backtest_stops_after_three_broken_sessions_in_a_row(world: _World, monkeypatch: pytest.MonkeyPatch) -> None:
    """Else a dead model server leaves a book that drifts to cash, and a report on it that looks right."""
    monkeypatch.setattr(DiamondsStrategy, "is_backtesting", True)
    down = AgentError("model down")
    for day, script in ((14, down), (15, down), (16, _picks()), (17, down), (18, down)):
        with contextlib.suppress(AgentError):
            world.session(date(2026, 9, day), [script])
    world.session(date(2026, 9, 21), [])  # no valid answer, without an error

    with pytest.raises(FatalStrategyError, match="3 sessions in a row"):
        world.session(date(2026, 9, 22), [_picks()])


def test_a_paper_account_never_stops_for_broken_sessions(world: _World) -> None:
    for day in (14, 15, 16, 17):
        world.session(date(2026, 9, day), [])

    world.session(date(2026, 9, 18), [_picks("ACME")], [_buys("ACME", 16)])
    assert world.orders == [("buy", "ACME")]


def test_a_session_whose_news_searches_all_fail_is_broken(world: _World, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(DiamondsStrategy, "run_file", lambda self, name: tmp_path / name)

    def research(*days: str) -> Script:
        def run(tools: dict[str, Callable[..., Any]]) -> None:
            for day in days:
                tools["search_news"](symbols="ACME", start=day)
            tools["submit_research"](reviews=[], picks=[])

        return run

    world.session(date(2026, 9, 14), [research("not a day", "nor this")])
    world.session(date(2026, 9, 15), [research("not a day", "2026-09-10")])
    world.session(date(2026, 9, 16), [research()])

    assert [json.loads(line)["healthy"] for line in (tmp_path / "decisions.jsonl").read_text().splitlines()] == [False, True, True]


def test_every_session_is_written_to_the_run_directory(world: _World, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(DiamondsStrategy, "run_file", lambda self, name: tmp_path / name)
    world.session(date(2026, 9, 14), [_picks("ACME", "NEXT")], [_buys("ACME", 10)])
    world.hold("ACME", 10)
    world.session(date(2026, 9, 16), [_reviews(_review("ACME", "sell", "missed"))])
    world.drop("ACME")
    with pytest.raises(AgentError):
        world.session(date(2026, 9, 17), [AgentError("model down")])

    first, second, third = (json.loads(line) for line in (tmp_path / "decisions.jsonl").read_text().splitlines())

    assert (first["date"], first["pool"]) == ("2026-09-14", 2)
    assert [(line["symbol"], line["action"], line["shares"], line["sent"]) for line in first["sheet"]] == [("ACME", "buy", 19.6, 19.6), ("NEXT", "buy", 19.6, 0.0)]
    assert [(pick["symbol"], pick["sector"]) for pick in first["picks"]] == [("ACME", "Technology"), ("NEXT", "Energy")]
    assert second["ended"] == [{"symbol": "ACME", "how": "missed"}]
    assert second["reviews"][0]["reason"] == "ACME reviewed."
    assert third == {"date": "2026-09-17", "ended": [], "pool": 2, "healthy": False}
    assert (first["healthy"], second["healthy"]) == (True, True)


def test_both_agents_read_the_sector_of_every_stock(world: _World) -> None:
    rows: list[dict[str, Any]] = []

    def research(tools: dict[str, Callable[..., Any]]) -> None:
        rows.extend(tools["search_fallen_stocks"]()["stocks"])
        _picks("NEXT", reviews=(_review("ACME"),))(tools)

    world.buy_acme()
    world.session(date(2026, 9, 15), [research], [_buys("NEXT", 16)])

    assert {row["symbol"]: row["sector"] for row in rows} == {"ACME": "Technology", "NEXT": "Energy"}
    assert [(holding["symbol"], holding["sector"]) for holding in world.researcher.runs[-1]["context"]["holdings"]] == [("ACME", "Technology")]
    assert [(pick["symbol"], pick["sector"]) for pick in world.trader.runs[-1]["context"]["new_picks"]] == [("NEXT", "Energy")]


def test_the_log_says_how_each_holding_ended(world: _World, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(DiamondsStrategy, "run_file", lambda self, name: tmp_path / name)
    world.session(date(2026, 9, 14), [_picks("ACME")], [_buys("ACME", 16)])
    world.session(date(2026, 9, 15), [_picks("ACME")], [_buys("ACME", 16)])  # the first one never filled
    world.hold("ACME", 16)
    world.session(date(2026, 11, 5), [_picks()])

    records = [json.loads(line) for line in (tmp_path / "decisions.jsonl").read_text().splitlines()]

    assert [end["how"] for record in records for end in record["ended"]] == ["never bought", "forced"]


def test_it_refuses_to_start_without_news(tmp_path: Path, world: _World) -> None:
    world.broker.news = None

    with pytest.raises(ConfigurationError):
        world.start()
