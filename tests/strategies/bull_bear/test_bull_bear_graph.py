from __future__ import annotations

import json
import logging
import re
import threading
from collections.abc import Callable, Collection, Mapping, Sequence
from dataclasses import dataclass, field, replace
from datetime import date, datetime
from decimal import Decimal
from pathlib import Path
from typing import Any

import pytest
from tests.fakes import FakeBroker, FakeClock, et

from trading_agent_framework.agents.results import AgentRunResult
from trading_agent_framework.config.env import TradingMode
from trading_agent_framework.core.strategy import Strategy
from trading_agent_framework.entities.account import AccountBalances
from trading_agent_framework.entities.asset import Asset
from trading_agent_framework.entities.enums import PositionSide
from trading_agent_framework.entities.position import Position
from trading_agent_framework.utils.errors import AgentError, AgentLoopError, BrokerError, ConfigurationError
from trading_agent_strategies.bull_bear.graph import BullBearReview
from trading_agent_strategies.bull_bear.handoff import HandoffRecorder, submit_tools
from trading_agent_strategies.bull_bear.parameters import BullBearParams
from trading_agent_strategies.bull_bear.prompts import UNAVAILABLE_NOTE
from trading_agent_strategies.bull_bear.state import BullBearState, StateStore
from trading_agent_strategies.common.daily_bars import DailySeries, DataUnavailable
from trading_agent_strategies.common.pipeline import RunOutcome
from trading_agent_strategies.common.rebalancer import PlacedOrder, Rebalancer
from trading_agent_strategies.common.run_log import RunLog
from trading_agent_strategies.cross_momentum.parameters import CONFIG

UNIVERSE = [f"S{i:02d}" for i in range(20)]  # S00 has the strongest momentum, S19 the weakest

Script = Callable[[dict[str, Callable[..., dict[str, Any]]], Any], None]


def _series(growth: float, sessions: int = 300, swing: float = 0.01) -> DailySeries:
    """A trend with a +-`swing` zigzag, so the volatility is above zero; 50 x 1e6 shares clears the dollar-volume filter."""
    closes = [50.0 * (1 + growth) ** i * (1 + swing if i % 2 else 1 - swing) for i in range(sessions)]
    return DailySeries(closes=closes, volumes=[1e6] * sessions)


def _default_series() -> dict[str, DailySeries]:
    return {symbol: _series(0.004 - index * 0.0001) for index, symbol in enumerate(UNIVERSE)}


# --- fakes -------------------------------------------------------------------------------------------


class FakeBars:
    def __init__(self, series: dict[str, DailySeries]) -> None:
        self.series = series
        self.error: DataUnavailable | None = None
        self.calls: list[tuple[list[str], list[str]]] = []

    def load(self, universe, held):  # noqa: ANN001, ANN201
        self.calls.append((list(universe), sorted(held)))
        if self.error is not None:
            raise self.error
        return {symbol: series for symbol, series in self.series.items() if symbol in universe}


class FakeAgent:
    """Runs `script` on every call, or the next of `overrides` first; a script calls the real submit tools."""

    def __init__(self, script: Script) -> None:
        self.script = script
        self.overrides: list[Callable[..., Any]] = []
        self.calls: list[dict[str, Any]] = []
        self.tools: dict[str, Callable[..., dict[str, Any]]] = {}
        self.stop: dict[str, Any] = {}  # how every run reports it ended: finish_reason and its token counts
        self.output = "done"  # the run's closing text; "" is what a final tool's run reports (no closing turn)

    def run(self, task_prompt: str, *, context: Any = None, run_id: str | None = None, force_tool: str | None = None, tool_budget: int | None = None, max_steps: int | None = None) -> AgentRunResult:
        self.calls.append({"task": task_prompt, "context": context, "run_id": run_id, "force_tool": force_tool, "tool_budget": tool_budget, "max_steps": max_steps})
        step = self.overrides.pop(0) if self.overrides else self.script
        step(self.tools, context)
        return AgentRunResult(output=self.output, tool_calls=[], **self.stop)


def notes(tools: dict[str, Callable[..., dict[str, Any]]], ctx: Any) -> None:
    tools["submit_note"](ctx["fact_sheet"]["symbol"], "2026-09-30: quarterly revenue up 12% y/y")


def bull_cases(tools: dict[str, Callable[..., dict[str, Any]]], ctx: Any) -> None:
    tools["submit_bull_case"]([{"symbol": s["fact_sheet"]["symbol"], "conviction": "high", "argument": "strong trend"} for s in ctx["stocks"]])


def bear_cases(tools: dict[str, Callable[..., dict[str, Any]]], ctx: Any) -> None:
    tools["submit_bear_case"]([{"symbol": s["fact_sheet"]["symbol"], "risk": "low", "concern": "none", "argument": "no red flag"} for s in ctx["stocks"]])


def verdicts(chosen: Collection[str] | None = None, strengths: Mapping[str, str] | None = None, what_changed: Mapping[str, str] | None = None) -> Script:
    """The judge puts `chosen` in (default: the first 10 stocks it is shown) and the others out.

    An `in` is standard and an `out` weak unless `strengths` says otherwise; `what_changed` gives a flip's reason.
    """

    def step(tools: dict[str, Callable[..., dict[str, Any]]], ctx: Any) -> None:
        symbols = [s["fact_sheet"]["symbol"] for s in ctx["stocks"]]
        put_in = set(symbols[:10]) if chosen is None else set(chosen)

        def verdict(s: str) -> dict[str, Any]:
            put = s in put_in
            entry = {"symbol": s, "verdict": "in" if put else "out", "reason": "bull wins" if put else "bear wins", "strength": (strengths or {}).get(s, "standard" if put else "weak")}
            return {**entry, "what_changed": what_changed[s]} if what_changed and s in what_changed else entry

        tools["submit_verdicts"]([verdict(s) for s in symbols])

    return step


def does_nothing(tools: dict[str, Callable[..., dict[str, Any]]], ctx: Any) -> None:
    return None


@dataclass
class Harness:
    review: BullBearReview
    broker: FakeBroker
    bars: FakeBars
    agents: dict[str, FakeAgent]
    rebalancer: Rebalancer
    store: StateStore
    log_path: Path
    orders: list[tuple[str, str, float]] = field(default_factory=list)

    def run(self) -> RunOutcome:
        self.broker.submitted.clear()
        outcome = self.review.run()
        self.orders = [(order.asset.symbol, order.side.value, float(order.quantity or 0)) for order in self.broker.submitted]
        return outcome

    def log_lines(self) -> list[dict[str, Any]]:
        return [json.loads(line) for line in self.log_path.read_text(encoding="utf-8").splitlines()] if self.log_path.exists() else []


def _harness(
    tmp_path: Path,
    *,
    held: dict[str, float] | None = None,
    series: dict[str, DailySeries] | None = None,
    params: BullBearParams | None = None,
    state: BullBearState | None = None,
    fundamentals_of: Callable[[str, datetime], Mapping[str, Any]] | None = None,
    universe_on: Callable[[date], Sequence[str]] | None = None,
    mode: TradingMode = TradingMode.PAPER,
    ticker_of: Callable[[str], str] = lambda symbol: symbol,
) -> Harness:
    """Tuesday 2026-10-06 12:00, portfolio value 10,000; every stock costs 50, SHV 100; `held` maps a symbol to shares."""
    params = params or BullBearParams()
    held = held or {}
    broker = FakeBroker(FakeClock(et(2026, 10, 6, 12)), strategy_name="bull_bear")
    broker.last_prices = {symbol: Decimal(50) for symbol in [*UNIVERSE, "OLD"]} | {"SHV": Decimal(100)}
    broker.positions = [Position(strategy_name="bull_bear", asset=Asset(symbol), quantity=Decimal(str(shares)), side=PositionSide.LONG) for symbol, shares in held.items()]
    invested = sum(shares * 50 for shares in held.values())
    broker.account = AccountBalances(cash=Decimal(str(10_000 - invested)), portfolio_value=Decimal(10_000), buying_power=Decimal(1_000_000))
    strategy = Strategy(broker, mode=mode, project_root=tmp_path)
    store = StateStore(tmp_path / "data" / "state.json")
    if state is not None:
        store.save(state)
    recorder = HandoffRecorder(params)
    agents = {"researcher": FakeAgent(notes), "bull": FakeAgent(bull_cases), "bear": FakeAgent(bear_cases), "judge": FakeAgent(verdicts())}
    for agent in agents.values():
        agent.tools = submit_tools(recorder, params)
    bars = FakeBars(series if series is not None else _default_series())
    rebalancer = Rebalancer(strategy, params)
    log_path = tmp_path / "logs" / "reviews.jsonl"
    review = BullBearReview(
        strategy=strategy,
        params=params,
        agents=agents,
        recorder=recorder,
        state=store,
        log=RunLog(log_path),
        rebalancer=rebalancer,
        universe_on=universe_on or (lambda day: UNIVERSE),
        bars=bars,
        sector_of=lambda symbol: "Technology",
        fundamentals_of=fundamentals_of or (lambda symbol, as_of: {}),
        momentum=CONFIG,
        ticker_of=ticker_of,
        symbol_of={},
    )
    return Harness(review, broker, bars, agents, rebalancer, store, log_path)


def assert_no_agent_is_told_what_is_held(h: Harness) -> None:
    """No context any of the four agents received, at any depth, carries a `held` or a `weight` key."""
    for name, agent in h.agents.items():
        assert agent.calls, f"the {name} agent never ran"
        seen = json.dumps([call["context"] for call in agent.calls], default=str)
        assert '"held' not in seen and '"weight' not in seen, f"the {name} agent was told what is held"


def test_no_agent_is_told_what_is_held_or_at_what_weight(tmp_path: Path) -> None:
    h = _harness(tmp_path, held={"S03": 20})  # S03 is a holding and a candidate: it is debated like any other

    assert h.run().completed

    (line,) = h.log_lines()
    assert {"symbol": "S03", "rank": 4, "held": True} in line["debate_set"]  # the review knows; the agents do not
    assert_no_agent_is_told_what_is_held(h)


# --- the happy path ---------------------------------------------------------------------------------


def test_a_review_debates_the_top_15_and_buys_what_the_judge_puts_in(tmp_path: Path) -> None:
    h = _harness(tmp_path, params=BullBearParams(research_tool_budget=3))

    outcome = h.run()

    assert outcome == RunOutcome(completed=True, abandoned_streak=0)
    research = h.agents["researcher"].calls
    assert [call["context"]["fact_sheet"]["symbol"] for call in research] == UNIVERSE[:15]
    assert all(call["tool_budget"] == 3 for call in research)
    bull_context = h.agents["bull"].calls[0]["context"]
    assert [stock["fact_sheet"]["symbol"] for stock in bull_context["stocks"]] == UNIVERSE[:15]
    assert bull_context["stocks"][0]["note"] == "2026-09-30: quarterly revenue up 12% y/y"
    assert h.agents["bear"].calls[0]["context"] == bull_context  # the same evidence, and not the bull's case
    assert [order[:2] for order in h.orders] == [(symbol, "buy") for symbol in UNIVERSE[:10]]  # in the book's order; a full book parks nothing
    state = h.store.load()
    assert state.last_completed_review == "2026-10-06" and state.abandoned_streak == 0
    assert set(state.verdicts) == set(UNIVERSE[:15])
    assert state.verdicts["S00"] == {"verdict": "in", "reason": "bull wins", "date": "2026-10-06", "strength": "standard"}
    assert state.verdicts["S14"]["verdict"] == "out"


def test_the_fact_sheet_carries_each_stocks_fundamentals_as_of_the_clock(tmp_path: Path) -> None:
    asked: list[tuple[str, datetime]] = []

    def fundamentals_of(symbol: str, as_of: datetime) -> dict[str, Any]:
        asked.append((symbol, as_of))
        return {"revenue_growth_pct": 5.0}

    h = _harness(tmp_path, fundamentals_of=fundamentals_of)

    assert h.run().completed

    assert all(call["context"]["fact_sheet"]["revenue_growth_pct"] == 5.0 for call in h.agents["researcher"].calls)
    assert [symbol for symbol, _ in asked] == UNIVERSE[:15]
    assert {as_of for _, as_of in asked} == {et(2026, 10, 6, 12)}  # the strategy clock's now, never the wall clock
    bull_context = h.agents["bull"].calls[0]["context"]
    assert all(stock["fact_sheet"]["revenue_growth_pct"] == 5.0 for stock in bull_context["stocks"])


def test_a_failing_fundamentals_source_costs_that_stock_its_figures_not_the_review(tmp_path: Path, caplog: pytest.LogCaptureFixture) -> None:
    def fundamentals_of(symbol: str, as_of: datetime) -> dict[str, Any]:
        if symbol == "S02":
            raise RuntimeError("boom")
        return {"revenue_growth_pct": 5.0}

    h = _harness(tmp_path, fundamentals_of=fundamentals_of)

    with caplog.at_level(logging.INFO):
        outcome = h.run()

    assert outcome.completed
    sheets = {call["context"]["fact_sheet"]["symbol"]: call["context"]["fact_sheet"] for call in h.agents["researcher"].calls}
    assert sheets["S02"]["fundamentals_unavailable"] == "error" and "revenue_growth_pct" not in sheets["S02"]
    assert sheets["S03"]["revenue_growth_pct"] == 5.0
    warnings = [re.sub(r"\x1b\[[0-9;]*m", "", r.getMessage()) for r in caplog.records if r.levelno == logging.WARNING]
    assert any("S02" in message and "fundamentals" in message and "RuntimeError('boom')" in message for message in warnings)


def test_the_debaters_are_told_the_character_caps_that_reject_a_submission(tmp_path: Path) -> None:
    h = _harness(tmp_path, params=BullBearParams(argument_max_chars=123, reason_max_chars=77))

    assert h.run().completed

    bull, bear, judge = (h.agents[name].calls[0] for name in ("bull", "bear", "judge"))
    assert bull["context"]["constraints"] == bear["context"]["constraints"] == {"argument_max_chars": 123}
    assert judge["context"]["constraints"] == {"max_in": 10, "reason_max_chars": 77}
    assert "123 characters" in bull["task"] and "123 characters" in bear["task"] and "77 characters" in judge["task"]


def test_the_researcher_is_asked_for_the_note_length_not_the_hard_limit(tmp_path: Path) -> None:
    h = _harness(tmp_path)

    assert h.run().completed

    assert all(f"at most {BullBearParams().note_max_chars} characters" in call["task"] for call in h.agents["researcher"].calls)


def test_the_review_log_records_the_whole_review_as_one_line(tmp_path: Path) -> None:
    h = _harness(tmp_path)

    h.run()

    (line,) = h.log_lines()
    assert line["date"] == "2026-10-06" and line["abandoned"] is False
    assert [stock["symbol"] for stock in line["debate_set"]] == UNIVERSE[:15]
    assert line["debate_set"][0] == {"symbol": "S00", "rank": 1, "held": False}
    assert line["forced_exits"] == []
    assert line["notes"] == {"written": 15, "failed": []}
    assert line["bull_conviction"] == {"high": 15} and line["bear_risk"] == {"low": 15}
    assert "picks" not in line and "drops" not in line
    assert line["verdicts"][0] == {"symbol": "S00", "verdict": "in", "reason": "bull wins", "what_changed": None, "strength": "standard", "previous_verdict": None} and len(line["verdicts"]) == 15
    assert line["verdict_counts"] == {"in": 10, "out": 5} and "veto_cap" not in line and "judge_verdicts" not in line
    assert line["strength_counts"] == {"standard": 10, "weak": 5}
    assert line["book"] == UNIVERSE[:10]
    stock_weights = {symbol: weight for symbol, weight in line["targets"].items() if symbol != "SHV"}
    assert list(stock_weights) == UNIVERSE[:10]
    assert all(weight == pytest.approx(0.098) for weight in stock_weights.values())  # ten stocks, the same weight
    assert sum(stock_weights.values()) == pytest.approx(0.98) and line["targets"].get("SHV", 0.0) == pytest.approx(0.0)  # a full book parks nothing
    assert [order["symbol"] for order in line["orders"]] == UNIVERSE[:10]


def test_holdings_in_the_retention_band_are_debated_and_the_others_are_forced_out(tmp_path: Path) -> None:
    h = _harness(tmp_path, held={"S16": 20, "S19": 20, "OLD": 20}, params=BullBearParams(retention_rank=18))
    h.agents["judge"].script = verdicts(UNIVERSE[:10])

    outcome = h.run()

    assert outcome.completed
    (line,) = h.log_lines()
    assert [stock["symbol"] for stock in line["debate_set"]] == [*UNIVERSE[:15], "S16"]
    assert line["debate_set"][-1] == {"symbol": "S16", "rank": 17, "held": True}
    assert line["forced_exits"] == [{"symbol": "OLD", "reason": "unranked"}, {"symbol": "S19", "reason": "rank 20"}]
    assert_no_agent_is_told_what_is_held(h)
    assert {"symbol": "S16", "verdict": "out", "reason": "bear wins", "what_changed": None, "strength": "weak", "previous_verdict": None} in line["verdicts"]
    assert line["book"] == UNIVERSE[:10]
    assert {("OLD", "sell", 20.0), ("S19", "sell", 20.0), ("S16", "sell", 20.0)} <= set(h.orders)  # a holding put out is sold
    assert h.bars.calls == [(UNIVERSE, ["OLD", "S16", "S19"])]


def test_a_holding_put_in_stays_whatever_its_rank_and_gets_no_preferred_slot(tmp_path: Path) -> None:
    h = _harness(tmp_path, held={"S16": 20}, params=BullBearParams(retention_rank=18))
    h.agents["judge"].script = verdicts([*UNIVERSE[:9], "S16"])

    assert h.run().completed

    (line,) = h.log_lines()
    assert line["book"] == [*UNIVERSE[:9], "S16"]  # rank order: the holding comes last
    assert not any(order[0] == "S16" for order in h.orders)  # held at 10%, target 9%: inside the band


def test_the_judges_choice_not_the_rank_decides_the_book(tmp_path: Path) -> None:
    h = _harness(tmp_path)
    h.agents["judge"].script = verdicts({"S03", "S14", "S07", "S11", "S12"})

    assert h.run().completed

    (line,) = h.log_lines()
    assert line["book"] == ["S03", "S07", "S11", "S12", "S14"]
    assert [order[:2] for order in h.orders] == [(symbol, "buy") for symbol in [*line["book"], "SHV"]]


def test_equal_weights_whatever_the_strength_leave_the_rest_parked(tmp_path: Path) -> None:
    h = _harness(tmp_path)
    h.agents["judge"].script = verdicts({"S03", "S14"}, strengths={"S03": "strong"})

    assert h.run().completed

    (line,) = h.log_lines()
    assert line["book"] == ["S03", "S14"]
    assert line["targets"] == pytest.approx({"S03": 0.098, "S14": 0.098, "SHV": 0.784})
    assert any(order[0] == "SHV" and order[1] == "buy" for order in h.orders)


def test_a_judge_putting_nothing_in_parks_everything(tmp_path: Path) -> None:
    h = _harness(tmp_path, held={"S00": 20})
    h.agents["judge"].script = verdicts(set())

    outcome = h.run()

    assert outcome.completed  # not an abandonment
    (line,) = h.log_lines()
    assert line["book"] == [] and line["verdict_counts"] == {"out": 15}
    assert line["targets"] == pytest.approx({"SHV": 0.98})
    assert ("S00", "sell", 20.0) in h.orders and any(order[0] == "SHV" and order[1] == "buy" for order in h.orders)


def test_a_judge_putting_more_than_max_book_size_in_is_refused_and_corrects_itself_on_the_retry(tmp_path: Path) -> None:
    h = _harness(tmp_path)
    h.agents["judge"].overrides = [verdicts(UNIVERSE[:11])]

    outcome = h.run()

    assert outcome.completed
    retry = h.agents["judge"].calls[1]
    assert retry["force_tool"] == "submit_verdicts" and "11 stocks in: put at most 10 in" in retry["task"]
    assert h.log_lines()[0]["book"] == UNIVERSE[:10]


def test_a_debate_smaller_than_max_book_size_still_completes(tmp_path: Path) -> None:
    h = _harness(tmp_path, series={symbol: series for symbol, series in _default_series().items() if symbol in UNIVERSE[:9]})

    assert h.run().completed
    assert h.log_lines()[0]["book"] == UNIVERSE[:9]


def test_max_volatility_filters_new_entries_but_never_forces_a_holding_out(tmp_path: Path) -> None:
    series = _default_series()
    series["S03"] = _series(0.0037, swing=0.06)  # held: annualised volatility far above max_volatility (80%)
    series["S04"] = _series(0.0036, swing=0.06)  # not held: the same volatility
    h = _harness(tmp_path, held={"S03": 20}, series=series)

    assert h.run().completed

    (line,) = h.log_lines()
    debated = {stock["symbol"]: stock for stock in line["debate_set"]}
    assert debated["S03"]["held"] is True
    assert "S04" not in debated
    assert line["forced_exits"] == []
    assert "S03" in line["book"]  # the high-volatility holding the judge put in, kept in the book...
    assert line["targets"]["S03"] == pytest.approx(0.098)  # ...and sized like every other stock, whatever its volatility


@pytest.mark.parametrize(("mode", "ranked"), [(TradingMode.BACKTESTING, {"S03"}), (TradingMode.PAPER, {"S01", "S03"})])
def test_a_backtest_does_not_rank_a_stock_that_stopped_trading_unless_held(tmp_path: Path, mode: TradingMode, ranked: set[str]) -> None:
    """A holding without a recent bar is only halted: the broker closes the dead ones. Live, Yahoo can miss a day of a stock that trades."""
    series = {symbol: replace(daily, last_session=date(2026, 10, 5)) for symbol, daily in _default_series().items()}
    for symbol in ("S01", "S03"):
        series[symbol] = replace(series[symbol], last_session=date(2026, 10, 2))
    h = _harness(tmp_path, held={"S03": 20}, series=series, mode=mode)

    assert h.run().completed

    (line,) = h.log_lines()
    assert {stock["symbol"] for stock in line["debate_set"]} & {"S01", "S03"} == ranked


def _cheap_adjusted(growth: float, *, traded: bool) -> DailySeries:
    """Adjusted closes ending near $8 (under min_price) with an adjusted dollar volume of ~$40M (over min_dollar_volume), so only
    `min_price` can drop it; the traded columns, when given, are the ~$160 and 1e6 shares it really traded at.
    """
    real = _series(growth)
    adjusted = [close / 20 for close in real.closes]
    if traded:
        return DailySeries(closes=adjusted, volumes=[5e6] * len(adjusted), traded_closes=real.closes, traded_volumes=real.volumes)
    return DailySeries(closes=adjusted, volumes=[5e6] * len(adjusted))


def test_a_stock_under_10_dollars_adjusted_is_ranked_on_its_traded_price(tmp_path: Path) -> None:
    series = _default_series()
    series["S01"] = _cheap_adjusted(0.0039, traded=True)  # a new entry
    series["S02"] = _cheap_adjusted(0.0038, traded=False)  # the same, without traded columns: min_price drops it
    h = _harness(tmp_path, series=series)

    assert h.run().completed

    (line,) = h.log_lines()
    debated = {stock["symbol"] for stock in line["debate_set"]}
    assert "S01" in debated
    assert "S02" not in debated


def test_a_holding_under_10_dollars_adjusted_stays_ranked_on_its_traded_price(tmp_path: Path) -> None:
    series = _default_series()
    series["S03"] = _cheap_adjusted(0.0037, traded=True)  # held
    h = _harness(tmp_path, held={"S03": 20}, series=series)

    assert h.run().completed

    (line,) = h.log_lines()
    debated = {stock["symbol"]: stock for stock in line["debate_set"]}
    assert debated["S03"]["held"] is True
    assert line["forced_exits"] == []


def test_a_holding_under_10_dollars_adjusted_without_traded_columns_is_forced_out(tmp_path: Path) -> None:
    series = _default_series()
    series["S03"] = _cheap_adjusted(0.0037, traded=False)  # held, but the adjusted price fails min_price: unranked
    h = _harness(tmp_path, held={"S03": 20}, series=series)

    assert h.run().completed

    (line,) = h.log_lines()
    assert [exit["symbol"] for exit in line["forced_exits"]] == ["S03"]


def test_holdings_the_judge_puts_out_are_sold(tmp_path: Path) -> None:
    h = _harness(tmp_path, held={symbol: 20 for symbol in UNIVERSE[:12]})  # 12 holdings of 20 shares at 50 = 1,000 each

    outcome = h.run()

    assert outcome.completed
    (line,) = h.log_lines()
    assert line["book"] == UNIVERSE[:10]
    assert ("S10", "sell", 20.0) in h.orders
    assert ("S11", "sell", 20.0) in h.orders


def test_a_strength_change_alone_does_not_resize_a_holding(tmp_path: Path) -> None:
    earlier = {"S00": {"verdict": "in", "reason": "strong", "date": "2026-09-29", "strength": "strong"}}
    h = _harness(tmp_path, held={"S00": 19.6}, state=BullBearState(verdicts=earlier))  # 980 = 9.8% at 50
    h.agents["judge"].script = verdicts()  # S00 stays in, now standard

    assert h.run().completed

    (line,) = h.log_lines()
    assert line["verdicts"][0]["strength"] == "standard" and line["targets"]["S00"] == pytest.approx(0.098)
    assert not any(order[0] == "S00" for order in h.orders)


def test_a_held_stock_rated_weak_is_put_out_and_sold(tmp_path: Path) -> None:
    earlier = {"S00": {"verdict": "in", "reason": "strong", "date": "2026-09-29", "strength": "strong"}}
    h = _harness(tmp_path, held={"S00": 20}, state=BullBearState(verdicts=earlier))
    h.agents["judge"].overrides = [verdicts(UNIVERSE[1:11])]  # S00 out, weak, with no what_changed: a flip from in
    h.agents["judge"].script = verdicts(UNIVERSE[1:11], what_changed={"S00": "the guidance was cut"})

    assert h.run().completed

    stocks = {s["fact_sheet"]["symbol"]: s for s in h.agents["judge"].calls[0]["context"]["stocks"]}
    assert stocks["S00"]["previous_verdict"] == earlier["S00"]
    assert len(h.agents["judge"].calls) == 2  # the first submission was refused
    assert "your previous verdict on S00 was in" in h.agents["judge"].calls[1]["task"]
    (line,) = h.log_lines()
    assert "S00" not in line["book"] and line["verdicts"][0]["strength"] == "weak" and line["verdicts"][0]["what_changed"] == "the guidance was cut"
    assert ("S00", "sell", 20.0) in h.orders
    assert h.store.load().cooldowns == {"S00": 4}


# --- research failures --------------------------------------------------------------------------------


def test_a_stock_whose_research_fails_gets_research_unavailable_and_the_review_goes_on(tmp_path: Path) -> None:
    h = _harness(tmp_path)

    def flaky(tools: dict[str, Callable[..., dict[str, Any]]], ctx: Any) -> None:
        if ctx["fact_sheet"]["symbol"] == "S03":
            raise AgentError("timeout")
        notes(tools, ctx)

    h.agents["researcher"].script = flaky

    outcome = h.run()

    assert outcome.completed
    assert len(h.agents["researcher"].calls) == 16  # S03 once more with a forced submit_note
    stock = next(s for s in h.agents["bull"].calls[0]["context"]["stocks"] if s["fact_sheet"]["symbol"] == "S03")
    assert stock["note"] == UNAVAILABLE_NOTE
    assert h.log_lines()[0]["notes"] == {"written": 14, "failed": ["S03"]}


def test_a_configuration_error_from_an_agent_propagates_and_leaves_the_state(tmp_path: Path) -> None:
    h = _harness(tmp_path)

    def misconfigured(tools: dict[str, Callable[..., dict[str, Any]]], ctx: Any) -> None:
        raise ConfigurationError("SEC_EDGAR_USER_AGENT is not set")

    h.agents["researcher"].script = misconfigured

    with pytest.raises(ConfigurationError):
        h.run()
    assert h.store.load() == BullBearState() and h.orders == []


# --- abandoned reviews --------------------------------------------------------------------------------


@pytest.mark.parametrize(("agent", "tool"), [("bull", "submit_bull_case"), ("bear", "submit_bear_case"), ("judge", "submit_verdicts")])
def test_a_debater_without_a_valid_submission_abandons_the_review_with_no_order(tmp_path: Path, agent: str, tool: str) -> None:
    h = _harness(tmp_path, held={"OLD": 20})
    h.agents[agent].script = does_nothing

    outcome = h.run()

    assert outcome == RunOutcome(completed=False, abandoned_streak=1)
    assert h.orders == []  # not even the forced exit of OLD
    assert len(h.agents[agent].calls) == 2 and h.agents[agent].calls[1]["force_tool"] == tool
    state = h.store.load()
    assert (state.last_completed_review, state.abandoned_streak) == (None, 1)
    (line,) = h.log_lines()
    assert line["abandoned"] is True and line["stage"] == agent and tool in line["error"]
    assert line["forced_exits"] == [{"symbol": "OLD", "reason": "unranked"}]  # what was known before the stage failed


def _loops(tools: dict[str, Callable[..., dict[str, Any]]], ctx: Any) -> None:
    raise AgentLoopError("agent 'x' failed: stopped after 60 steps")


@pytest.mark.parametrize("agent", ["bull", "bear", "judge"])
def test_an_agent_that_loops_abandons_the_review_at_once_with_an_error_log_and_no_order(tmp_path: Path, caplog: pytest.LogCaptureFixture, agent: str) -> None:
    h = _harness(tmp_path, held={"OLD": 20})
    h.agents[agent].script = _loops

    with caplog.at_level(logging.INFO):
        outcome = h.run()

    assert outcome == RunOutcome(completed=False, abandoned_streak=1)
    assert h.orders == []
    assert len(h.agents[agent].calls) == 1  # no forced retry: a run that looped once would only loop again
    errors = [re.sub(r"\x1b\[[0-9;]*m", "", record.getMessage()) for record in caplog.records if record.levelno == logging.ERROR]
    assert any(f"[{agent}]" in message and "60 steps" in message for message in errors)
    (line,) = h.log_lines()
    assert line["abandoned"] is True and line["stage"] == agent and "60 steps" in line["error"]
    assert h.store.load().abandoned_streak == 1


def test_a_researcher_that_loops_gets_a_forced_retry_that_keeps_the_note(tmp_path: Path, caplog: pytest.LogCaptureFixture) -> None:
    h = _harness(tmp_path)
    researcher = h.agents["researcher"]
    researcher.overrides = [_loops]  # the first stock's first run loops (2026-11-26 run: count_characters re-sent until the step limit)

    with caplog.at_level(logging.INFO):
        outcome = h.run()

    assert outcome.completed
    stocks = h.agents["bull"].calls[0]["context"]["stocks"]
    assert len(researcher.calls) == len(stocks) + 1  # the looping run, then its forced retry
    retry = researcher.calls[1]
    assert retry["force_tool"] == "submit_note" and "60 steps" in retry["task"] and retry["run_id"] == researcher.calls[0]["run_id"]
    assert stocks[0]["note"] != UNAVAILABLE_NOTE
    (line,) = h.log_lines()
    assert line["notes"]["failed"] == []
    errors = [re.sub(r"\x1b\[[0-9;]*m", "", record.getMessage()) for record in caplog.records if record.levelno == logging.ERROR]
    assert any("[researcher]" in message and "60 steps" in message for message in errors)  # the loop is still logged


def test_a_researcher_whose_forced_retry_loops_too_costs_that_stock_its_note_not_the_review(tmp_path: Path, caplog: pytest.LogCaptureFixture) -> None:
    h = _harness(tmp_path)
    researcher = h.agents["researcher"]
    researcher.overrides = [_loops, _loops]  # the first stock's run and its forced retry both loop, the others work

    with caplog.at_level(logging.INFO):
        outcome = h.run()

    assert outcome.completed
    stocks = h.agents["bull"].calls[0]["context"]["stocks"]
    assert len(researcher.calls) == len(stocks) + 1  # one retry, no third run
    assert stocks[0]["note"] == UNAVAILABLE_NOTE
    (line,) = h.log_lines()
    assert line["abandoned"] is False and line["notes"]["failed"] == ["S00"]
    messages = [re.sub(r"\x1b\[[0-9;]*m", "", record.getMessage()) for record in caplog.records]
    assert any("[researcher]" in message and "60 steps" in message for message in messages)


def _notes_seen_by_the_bull(h: Harness) -> dict[str, str]:
    return {s["fact_sheet"]["symbol"]: s["note"] for s in h.agents["bull"].calls[0]["context"]["stocks"]}


def test_every_agent_run_gets_the_step_limit_of_the_settings(tmp_path: Path) -> None:
    h = _harness(tmp_path, params=BullBearParams(max_agent_steps=45))

    assert h.run().completed

    assert {call["max_steps"] for agent in h.agents.values() for call in agent.calls} == {45}


def test_a_corrected_submission_on_the_forced_retry_completes_the_review(tmp_path: Path) -> None:
    h = _harness(tmp_path)
    h.agents["bear"].overrides = [lambda tools, ctx: tools["submit_bear_case"]([{"symbol": "S00", "risk": "high", "concern": "valuation", "argument": "too expensive"}])]

    outcome = h.run()

    assert outcome.completed
    retry = h.agents["bear"].calls[1]
    assert retry["force_tool"] == "submit_bear_case" and "no case for S01" in retry["task"]


def test_the_forced_retry_repeats_the_task_and_only_the_researcher_is_told_its_research_is_gone(tmp_path: Path) -> None:
    h = _harness(tmp_path)
    h.agents["bear"].overrides = [lambda tools, ctx: tools["submit_bear_case"]([{"symbol": "S00", "risk": "high", "concern": "valuation", "argument": "too expensive"}])]
    h.agents["researcher"].overrides = [lambda tools, ctx: None]  # the first run of the first stock submits nothing

    h.run()

    bear_retry, researcher_retry = h.agents["bear"].calls[1]["task"], h.agents["researcher"].calls[1]["task"]
    assert "Your task was: Make the bear case" in bear_retry and "fact sheet alone" not in bear_retry
    assert "Your task was: Research S00" in researcher_retry and "no news or filings were checked" in researcher_retry


def test_unusable_data_abandons_the_review_before_any_agent_runs(tmp_path: Path) -> None:
    h = _harness(tmp_path)
    h.bars.error = DataUnavailable("Yahoo covers only 3/20 symbols")

    outcome = h.run()

    assert not outcome.completed and h.agents["researcher"].calls == [] and h.orders == []
    (line,) = h.log_lines()
    assert (line["stage"], line["error"]) == ("data", "Yahoo covers only 3/20 symbols")


def test_no_stock_to_debate_abandons_the_review(tmp_path: Path) -> None:
    h = _harness(tmp_path, series={})

    outcome = h.run()

    assert not outcome.completed and h.agents["researcher"].calls == []
    (line,) = h.log_lines()
    assert line["stage"] == "data" and "no stock to debate" in line["error"]


def test_a_broker_error_before_the_rebalance_abandons_at_the_broker_stage(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    h = _harness(tmp_path)

    def broken() -> list[str]:
        raise BrokerError("positions unavailable")

    monkeypatch.setattr(h.rebalancer, "holdings", broken)

    outcome = h.run()

    assert not outcome.completed and h.log_lines()[0]["stage"] == "broker"
    state = h.store.load()
    assert (state.last_completed_review, state.abandoned_streak) == (None, 1)


def test_a_broker_error_during_the_rebalance_logs_the_orders_already_sent(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    h = _harness(tmp_path)

    def half_way(target: Any, forced_exits: Any = ()) -> list[PlacedOrder]:
        h.rebalancer.placed = [PlacedOrder("S00", "buy", 10.0)]
        raise BrokerError("connection reset")

    monkeypatch.setattr(h.rebalancer, "rebalance", half_way)

    outcome = h.run()

    assert not outcome.completed
    (line,) = h.log_lines()
    assert line["stage"] == "execution" and line["orders"] == [{"symbol": "S00", "side": "buy", "quantity": 10.0, "confirmed": True}]
    # The decision that led to those orders is in the same line.
    assert line["book"] == UNIVERSE[:10] and line["verdict_counts"] == {"in": 10, "out": 5}
    assert len(line["verdicts"]) == 15
    stock_targets = {symbol: weight for symbol, weight in line["targets"].items() if symbol != "SHV"}
    assert sorted(stock_targets) == UNIVERSE[:10] and "SHV" in line["targets"]
    assert sum(stock_targets.values()) == pytest.approx(0.98)
    state = h.store.load()
    assert (state.last_completed_review, state.abandoned_streak) == (None, 1)


def _raises_after(h: Harness, monkeypatch: pytest.MonkeyPatch, placed: list[PlacedOrder]) -> None:
    """The rebalance records `placed` as already sent, then fails: a connection lost half way."""

    def half_way(target: Any, forced_exits: Any = ()) -> list[PlacedOrder]:
        h.rebalancer.placed = list(placed)
        raise BrokerError("connection reset")

    monkeypatch.setattr(h.rebalancer, "rebalance", half_way)


def test_an_execution_abandonment_after_a_sell_stores_the_verdicts_and_the_sold_stocks_cooldown(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    h = _harness(tmp_path, held={"S03": 20}, state=BullBearState(verdicts={"S03": {"verdict": "in", "reason": "old", "date": "2026-09-29", "strength": "strong"}}))

    def sells_s03(tools: dict[str, Callable[..., dict[str, Any]]], ctx: Any) -> None:
        symbols = [s["fact_sheet"]["symbol"] for s in ctx["stocks"]]
        put_in = set(symbols[:10]) - {"S03"}
        tools["submit_verdicts"](
            [
                {
                    "symbol": s,
                    "verdict": "in" if s in put_in else "out",
                    "reason": "bull wins" if s in put_in else "bear wins",
                    "strength": "standard" if s in put_in else "weak",
                    **({"what_changed": "guidance cut"} if s == "S03" else {}),
                }
                for s in symbols
            ]
        )

    h.agents["judge"].script = sells_s03
    _raises_after(h, monkeypatch, [PlacedOrder("S03", "sell", 20.0), PlacedOrder("S00", "buy", 10.0)])

    outcome = h.run()

    assert outcome == RunOutcome(completed=False, abandoned_streak=1)
    state = h.store.load()
    assert state.verdicts["S03"] == {"verdict": "out", "reason": "bear wins", "date": "2026-10-06", "strength": "weak"}  # the stored "in" is replaced
    assert state.verdicts["S00"] == {"verdict": "in", "reason": "bull wins", "date": "2026-10-06", "strength": "standard"}
    assert set(state.verdicts) == set(UNIVERSE[:15]) | {"S03"}
    assert state.cooldowns == {"S03": 4}
    assert state.last_completed_review is None and state.abandoned_streak == 1
    (line,) = h.log_lines()
    assert line["stage"] == "execution" and line["cooldowns_started"] == ["S03"]


def test_an_execution_abandonment_before_any_order_stores_the_verdicts_but_no_cooldown(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    h = _harness(tmp_path, held={"S03": 20})
    h.agents["judge"].script = verdicts(set(UNIVERSE[:10]) - {"S03"})
    _raises_after(h, monkeypatch, [])  # no order was sent: S03 is still held

    assert not h.run().completed

    state = h.store.load()
    assert state.verdicts["S03"]["verdict"] == "out" and state.verdicts["S00"]["verdict"] == "in"
    assert state.cooldowns == {}
    assert state.last_completed_review is None and state.abandoned_streak == 1
    assert h.log_lines()[0]["cooldowns_started"] == []


def test_an_execution_abandonment_starts_cooldowns_only_for_the_judges_sells_that_were_placed(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    # S03 was sold (placed), S04 is put out and held but its sell never went out, S05 was sold by a trim of a stock put in
    h = _harness(tmp_path, held={"S03": 20, "S04": 20, "S05": 20})
    h.agents["judge"].script = verdicts(set(UNIVERSE[:10]) - {"S03", "S04"})
    _raises_after(h, monkeypatch, [PlacedOrder("S03", "sell", 20.0), PlacedOrder("S04", "buy", 1.0), PlacedOrder("S05", "sell", 5.0)])

    assert not h.run().completed

    assert h.store.load().cooldowns == {"S03": 4}
    assert h.log_lines()[0]["cooldowns_started"] == ["S03"]


def test_an_execution_abandonment_does_not_count_the_running_cooldowns_down(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    h = _harness(tmp_path, held={"S03": 20}, state=BullBearState(cooldowns={"S05": 2, "S06": 1}))
    h.agents["judge"].script = verdicts(set(UNIVERSE[:10]) - {"S03"})
    _raises_after(h, monkeypatch, [PlacedOrder("S03", "sell", 20.0)])

    assert not h.run().completed

    assert h.store.load().cooldowns == {"S05": 2, "S06": 1, "S03": 4}


@pytest.mark.parametrize("stage", ["broker", "judge"])
def test_an_abandonment_before_the_execution_stage_stores_nothing_but_the_streak(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, stage: str) -> None:
    earlier = {"S03": {"verdict": "in", "reason": "old", "date": "2026-09-29", "strength": "standard"}}
    h = _harness(tmp_path, held={"S03": 20}, state=BullBearState(verdicts=earlier, cooldowns={"S05": 2}))
    if stage == "judge":
        h.agents["judge"].script = does_nothing
    else:
        monkeypatch.setattr(h.rebalancer, "holdings", lambda: (_ for _ in ()).throw(BrokerError("positions unavailable")))

    assert not h.run().completed

    state = h.store.load()
    assert state == BullBearState(abandoned_streak=1, verdicts=earlier, cooldowns={"S05": 2})


# --- the streak and the same-day rule -------------------------------------------------------------------


def test_a_completed_review_resets_the_streak_and_marks_the_day_done(tmp_path: Path) -> None:
    h = _harness(tmp_path, state=BullBearState(abandoned_streak=2))

    assert not h.review.completed_today()
    h.run()

    assert h.store.load().abandoned_streak == 0 and h.review.completed_today()


def test_an_abandoned_review_leaves_the_day_open_so_a_restart_reviews_again(tmp_path: Path) -> None:
    h = _harness(tmp_path)
    h.agents["judge"].overrides = [does_nothing, does_nothing]

    assert not h.run().completed
    assert not h.review.completed_today()

    assert h.run() == RunOutcome(completed=True, abandoned_streak=0)
    assert len(h.agents["judge"].calls) == 3


def _no_submit_warnings(caplog: pytest.LogCaptureFixture) -> list[str]:
    """The warnings with their ANSI colour codes stripped (the log keeps them on purpose)."""
    messages = [re.sub(r"\x1b\[[0-9;]*m", "", record.getMessage()) for record in caplog.records if record.levelno == logging.WARNING]
    return [message for message in messages if "ended without calling" in message]


def test_the_no_submit_warning_says_how_the_run_ended_and_what_it_cost(tmp_path: Path, caplog: pytest.LogCaptureFixture) -> None:
    h = _harness(tmp_path)
    judge = h.agents["judge"]
    judge.overrides = [does_nothing]  # the first run ends with no verdicts, the retry submits
    judge.stop = {"finish_reason": "length", "input_tokens": 10069, "output_tokens": 22699, "reasoning_tokens": 22699, "total_tokens": 32768}

    with caplog.at_level(logging.INFO):
        assert h.run().completed

    (message,) = _no_submit_warnings(caplog)
    assert "[judge] the agent ended without calling submit_verdicts" in message
    assert message.endswith("[judge] the agent ended without calling submit_verdicts (finish_reason=length, 10069 input, 22699 output, 22699 reasoning, 32768 total tokens)")


def test_the_no_submit_warning_is_unchanged_when_the_run_reports_nothing(tmp_path: Path, caplog: pytest.LogCaptureFixture) -> None:
    h = _harness(tmp_path)
    h.agents["judge"].overrides = [does_nothing]

    with caplog.at_level(logging.INFO):
        assert h.run().completed

    (message,) = _no_submit_warnings(caplog)
    assert message.endswith("[judge] the agent ended without calling submit_verdicts")


def _empty_output_warnings(caplog: pytest.LogCaptureFixture) -> list[str]:
    return [message for message in (re.sub(r"\x1b\[[0-9;]*m", "", record.getMessage()) for record in caplog.records if record.levelno == logging.WARNING) if "provided no output" in message]


def test_a_run_a_final_tool_ended_after_a_valid_submission_logs_no_empty_output_warning(tmp_path: Path, caplog: pytest.LogCaptureFixture) -> None:
    h = _harness(tmp_path)
    for agent in h.agents.values():
        agent.output = ""  # a final tool ends the run with no closing turn: no text, no finish_reason

    with caplog.at_level(logging.INFO):
        assert h.run().completed

    assert _empty_output_warnings(caplog) == []


def test_a_run_with_no_output_and_no_submission_is_warned_about_once_with_how_it_ended(tmp_path: Path, caplog: pytest.LogCaptureFixture) -> None:
    h = _harness(tmp_path)
    judge = h.agents["judge"]
    judge.overrides = [does_nothing]
    judge.output = ""
    judge.stop = {"finish_reason": "length", "input_tokens": 10069, "output_tokens": 22699, "reasoning_tokens": 22699, "total_tokens": 32768}

    with caplog.at_level(logging.INFO):
        assert h.run().completed

    assert _empty_output_warnings(caplog) == []  # the one warning is the no-submit one, which already carries the detail
    (message,) = _no_submit_warnings(caplog)  # the first run's: the retry submitted
    assert message.endswith("(finish_reason=length, 10069 input, 22699 output, 22699 reasoning, 32768 total tokens)")


def _info_messages(caplog: pytest.LogCaptureFixture) -> list[str]:
    return [re.sub(r"\x1b\[[0-9;]*m", "", record.getMessage()) for record in caplog.records if record.levelno == logging.INFO]


def test_a_forced_retry_that_submits_is_logged_at_info_with_its_outcome(tmp_path: Path, caplog: pytest.LogCaptureFixture) -> None:
    h = _harness(tmp_path)
    h.agents["judge"].overrides = [does_nothing]  # the first run ends with no verdicts, the forced retry submits

    with caplog.at_level(logging.INFO):
        assert h.run().completed

    records = [re.sub(r"\x1b\[[0-9;]*m", "", record.getMessage()) for record in caplog.records]
    warned = next(i for i, message in enumerate(records) if "[judge] the agent ended without calling submit_verdicts" in message)
    retried = next(i for i, message in enumerate(records) if "[judge] retrying with submit_verdicts forced" in message)
    recorded = next(i for i, message in enumerate(records) if "[judge] forced retry recorded submit_verdicts" in message)
    assert warned < retried < recorded
    assert sum("forced retry recorded" in message for message in records) == 1
    assert h.agents["judge"].calls[1]["force_tool"] == "submit_verdicts"


def test_a_first_attempt_that_submits_logs_no_retry(tmp_path: Path, caplog: pytest.LogCaptureFixture) -> None:
    h = _harness(tmp_path)

    with caplog.at_level(logging.INFO):
        assert h.run().completed

    assert not [message for message in _info_messages(caplog) if "retrying with" in message or "forced retry" in message]


def test_a_forced_retry_that_fails_too_logs_the_retry_and_no_success(tmp_path: Path, caplog: pytest.LogCaptureFixture) -> None:
    h = _harness(tmp_path)
    h.agents["judge"].script = does_nothing  # neither the run nor its forced retry submits: the review is abandoned

    with caplog.at_level(logging.INFO):
        assert not h.run().completed

    messages = _info_messages(caplog)
    assert any("[judge] retrying with submit_verdicts forced" in message for message in messages)
    assert not [message for message in messages if "forced retry recorded" in message]
    assert len(_no_submit_warnings(caplog)) == 2  # the first run's and the retry's own


def test_a_hand_edited_review_date_never_stops_a_review(tmp_path: Path) -> None:
    h = _harness(tmp_path, state=BullBearState(last_completed_review="next tuesday-ish"))

    assert not h.review.completed_today()
    outcome = h.run()

    assert outcome.completed and h.review.completed_today()
    assert h.store.load().last_completed_review == "2026-10-06"


# --- holdings the debate does not cover -------------------------------------------------------------------


def test_the_parking_instrument_is_never_forced_out_and_a_position_outside_the_universe_is(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    h = _harness(tmp_path, held={"SHV": 10, "OLD": 20})
    seen: list[list[str]] = []
    real_rebalance = h.rebalancer.rebalance

    def spy(target: Any, forced_exits: Any = ()) -> list[PlacedOrder]:
        seen.append(list(forced_exits))
        return real_rebalance(target, forced_exits)

    monkeypatch.setattr(h.rebalancer, "rebalance", spy)

    outcome = h.run()

    assert outcome.completed
    assert h.bars.calls == [(UNIVERSE, ["OLD"])]  # SHV is not a holding of the ranking
    (line,) = h.log_lines()
    assert line["forced_exits"] == [{"symbol": "OLD", "reason": "unranked"}]
    assert "forced_exits" not in h.agents["judge"].calls[0]["context"]  # forced exits never reach the agents
    assert_no_agent_is_told_what_is_held(h)
    assert seen == [["OLD"]]
    assert ("OLD", "sell", 20.0) in h.orders


# --- the universe is read per review ------------------------------------------------------------------------


def test_a_backtest_review_ranks_the_month_list_of_its_date(tmp_path: Path) -> None:
    october, november = UNIVERSE[:12], UNIVERSE[6:]
    month_lists = {(2026, 10): october, (2026, 11): november}
    h = _harness(tmp_path, universe_on=lambda day: month_lists[(day.year, day.month)])
    h.agents["judge"].script = verdicts({"S06", "S07", "S08"})  # in both months' lists, and no flip between the reviews

    assert h.run().completed
    h.broker.clock.advance(28 * 24 * 3600)  # Tuesday 2026-11-03, 12:00
    assert h.run().completed

    assert [universe for universe, _ in h.bars.calls] == [october, november]
    first, second = h.log_lines()
    assert (first["date"], second["date"]) == ("2026-10-06", "2026-11-03")
    assert first["ranked"] == 12 and second["ranked"] == 14


def test_a_holding_outside_the_month_list_is_dropped_and_sold(tmp_path: Path) -> None:
    h = _harness(tmp_path, held={"S00": 20, "S10": 20}, universe_on=lambda day: UNIVERSE[1:])  # S00 left the list; S10 stays in it

    assert h.run().completed

    assert h.bars.calls == [(UNIVERSE[1:], ["S00", "S10"])]
    (line,) = h.log_lines()
    assert [stock["symbol"] for stock in line["debate_set"] if stock["held"]] == ["S10"]  # S10 is ranked and debated
    assert "S00" not in {stock["symbol"] for stock in line["debate_set"]}  # S00 is not ranked
    assert line["forced_exits"] == [{"symbol": "S00", "reason": "unranked"}]
    assert ("S00", "sell", 20.0) in h.orders


def _forced_exit_warnings(caplog: pytest.LogCaptureFixture) -> list[str]:
    return [record.getMessage() for record in caplog.records if record.levelno == logging.WARNING and "forced exit" in record.getMessage()]


def test_each_forced_exit_is_logged_as_a_warning_before_its_sell(tmp_path: Path, caplog: pytest.LogCaptureFixture) -> None:
    # OLD is outside the universe (unranked), so code sells it; SHV is the parking instrument and is never forced out
    h = _harness(tmp_path, held={"OLD": 20, "SHV": 10})
    with caplog.at_level(logging.INFO):
        outcome = h.run()

    assert outcome.completed
    (message,) = _forced_exit_warnings(caplog)
    assert "OLD" in message and "unranked" in message
    assert ("OLD", "sell", 20.0) in h.orders


def test_a_review_without_forced_exits_logs_no_forced_exit_warning(tmp_path: Path, caplog: pytest.LogCaptureFixture) -> None:
    h = _harness(tmp_path, held={"SHV": 10})
    with caplog.at_level(logging.INFO):
        outcome = h.run()

    assert outcome.completed
    assert _forced_exit_warnings(caplog) == []


def test_an_abandoned_review_does_not_log_a_forced_exit_warning(tmp_path: Path, caplog: pytest.LogCaptureFixture) -> None:
    # nothing is sold when a review is abandoned, so no forced exit "occurred"
    h = _harness(tmp_path, held={"OLD": 20})
    h.agents["judge"].script = does_nothing  # the judge never submits: the review is abandoned at the judge stage
    with caplog.at_level(logging.INFO):
        outcome = h.run()

    assert not outcome.completed
    assert h.orders == []
    assert _forced_exit_warnings(caplog) == []


# --- the log carries what each agent submitted -------------------------------------------------------------


def test_each_researcher_note_is_logged_with_its_text(tmp_path: Path, caplog: pytest.LogCaptureFixture) -> None:
    h = _harness(tmp_path)
    with caplog.at_level(logging.INFO):
        h.run()

    assert "[researcher] S00: 2026-09-30: quarterly revenue up 12% y/y" in caplog.text
    assert "[researcher] S14: 2026-09-30: quarterly revenue up 12% y/y" in caplog.text


def test_each_bull_case_is_logged_with_its_conviction_and_argument(tmp_path: Path, caplog: pytest.LogCaptureFixture) -> None:
    h = _harness(tmp_path)
    with caplog.at_level(logging.INFO):
        h.run()

    assert "[bull] S00: high conviction: strong trend" in caplog.text
    assert "[bull] S14: high conviction: strong trend" in caplog.text


def test_each_bear_case_is_logged_with_its_risk_concern_and_argument(tmp_path: Path, caplog: pytest.LogCaptureFixture) -> None:
    h = _harness(tmp_path)
    with caplog.at_level(logging.INFO):
        h.run()

    assert "[bear] S00: low risk (none): no red flag" in caplog.text
    assert "[bear] S14: low risk (none): no red flag" in caplog.text


def test_every_judge_verdict_is_logged_ins_and_outs_alike(tmp_path: Path, caplog: pytest.LogCaptureFixture) -> None:
    h = _harness(tmp_path)
    h.agents["judge"].script = verdicts({"S00", "S14"})
    with caplog.at_level(logging.INFO):
        h.run()

    assert "[judge] S00: in: bull wins" in caplog.text
    assert "[judge] S01: out: bear wins" in caplog.text
    assert "[judge] S14: in: bull wins" in caplog.text


def test_a_rejected_submission_is_logged_as_a_warning_with_the_reason_and_not_as_recorded(tmp_path: Path, caplog: pytest.LogCaptureFixture) -> None:
    h = _harness(tmp_path)
    h.agents["judge"].overrides = [verdicts(UNIVERSE[:11])]  # 11 in against a cap of 10: refused, then the retry puts the first 10 in
    with caplog.at_level(logging.INFO):
        assert h.run().completed

    (rejection,) = [record for record in caplog.records if "rejected" in record.getMessage()]
    assert rejection.levelno == logging.WARNING
    assert "[judge]" in rejection.getMessage() and "11 stocks in: put at most 10 in" in rejection.getMessage()
    # only the accepted retry is logged as recorded: none of the refused submission's verdicts
    assert "[judge] S10: in: bull wins" not in caplog.text
    assert "[judge] S10: out: bear wins" in caplog.text


def test_an_agent_that_ends_without_calling_its_submit_tool_is_warned_about_on_each_attempt(tmp_path: Path, caplog: pytest.LogCaptureFixture) -> None:
    h = _harness(tmp_path)
    h.agents["judge"].script = does_nothing  # no verdict ever lands: the review is abandoned
    with caplog.at_level(logging.INFO):
        assert not h.run().completed

    warnings = [record.getMessage() for record in caplog.records if record.levelno == logging.WARNING and "[judge]" in record.getMessage()]
    assert len(warnings) == 2  # the first attempt and the forced retry
    assert all("without calling submit_verdicts" in message for message in warnings)
    assert not any("rejected" in message for message in warnings)  # nothing was submitted, so nothing was rejected
    assert "[judge] S00:" not in caplog.text  # and no verdict is logged as recorded


def test_the_judge_sees_its_previous_verdict_on_a_stock_it_judged_before(tmp_path: Path) -> None:
    earlier = {"S00": {"verdict": "out", "reason": "lawsuit", "date": "2026-09-29", "strength": "weak"}, "ZZZ": {"verdict": "in", "reason": "x", "date": "2026-09-29", "strength": "standard"}}
    h = _harness(tmp_path, state=BullBearState(verdicts=earlier))
    h.agents["judge"].script = verdicts(UNIVERSE[1:11])  # S00 stays out: no what_changed needed

    assert h.run().completed

    stocks = {s["fact_sheet"]["symbol"]: s for s in h.agents["judge"].calls[0]["context"]["stocks"]}
    assert stocks["S00"]["previous_verdict"] == earlier["S00"]
    assert "previous_verdict" not in stocks["S01"]
    (line,) = h.log_lines()
    assert line["verdicts"][0]["previous_verdict"] == "out"
    assert h.store.load().verdicts["ZZZ"] == earlier["ZZZ"]  # a stock not judged this time keeps its last verdict


def test_a_verdict_older_than_a_quarter_is_not_shown_and_needs_no_what_changed(tmp_path: Path) -> None:
    """The review is on 2026-10-06: 91 days before is 2026-07-07."""
    earlier = {
        "S00": {"verdict": "out", "reason": "lawsuit", "date": "2026-07-06", "strength": "weak"},
        "S01": {"verdict": "in", "reason": "x", "date": "2026-07-07", "strength": "standard"},
    }
    h = _harness(tmp_path, state=BullBearState(verdicts=earlier))
    h.agents["judge"].script = verdicts(UNIVERSE[:10])  # S00 goes from out to in without what_changed

    assert h.run().completed

    stocks = {s["fact_sheet"]["symbol"]: s for s in h.agents["judge"].calls[0]["context"]["stocks"]}
    assert "previous_verdict" not in stocks["S00"] and stocks["S01"]["previous_verdict"] == earlier["S01"]
    assert len(h.agents["judge"].calls) == 1
    (line,) = h.log_lines()
    assert [verdict["previous_verdict"] for verdict in line["verdicts"][:2]] == [None, "in"]


@pytest.mark.parametrize("completed", [True, False])
def test_each_save_deletes_the_verdicts_older_than_a_quarter(tmp_path: Path, completed: bool) -> None:
    """Also those of stocks outside today's review, and also when the review is abandoned."""
    expired = {"verdict": "out", "reason": "lawsuit", "date": "2026-07-06", "strength": "weak"}
    recent = {**expired, "date": "2026-07-07"}
    h = _harness(tmp_path, state=BullBearState(verdicts={"GONE": expired, "KEPT": recent}))
    if not completed:
        h.agents["judge"].script = does_nothing

    assert h.run().completed is completed

    stored = h.store.load().verdicts
    assert "GONE" not in stored and stored["KEPT"] == recent


def test_the_judge_sees_its_previous_strength(tmp_path: Path) -> None:
    earlier = {
        "S00": {"verdict": "in", "reason": "x", "date": "2026-09-29", "strength": "strong"},
        "S01": {"verdict": "out", "reason": "y", "date": "2026-09-29", "strength": "weak"},
    }
    h = _harness(tmp_path, state=BullBearState(verdicts=earlier))
    h.agents["judge"].script = verdicts(UNIVERSE[:1] + UNIVERSE[2:11], strengths={"S00": "standard", "S01": "weak"})  # S01 stays out

    assert h.run().completed

    stocks = {s["fact_sheet"]["symbol"]: s for s in h.agents["judge"].calls[0]["context"]["stocks"]}
    assert stocks["S00"]["previous_verdict"] == earlier["S00"] and stocks["S01"]["previous_verdict"] == earlier["S01"]
    stored = h.store.load().verdicts
    assert stored["S00"] == {"verdict": "in", "reason": "bull wins", "date": "2026-10-06", "strength": "standard"}
    assert stored["S01"]["strength"] == "weak" and stored["S02"]["strength"] == "standard"


def test_a_strength_change_alone_needs_no_what_changed(tmp_path: Path) -> None:
    earlier = {"S00": {"verdict": "in", "reason": "x", "date": "2026-09-29", "strength": "strong"}}
    h = _harness(tmp_path, state=BullBearState(verdicts=earlier))
    h.agents["judge"].script = verdicts(UNIVERSE[:10], strengths={"S00": "standard"})  # strong -> standard, still in

    assert h.run().completed

    assert len(h.agents["judge"].calls) == 1  # accepted on the first run
    assert h.store.load().verdicts["S00"]["strength"] == "standard"


def test_the_judge_log_line_names_each_strength_put_in(tmp_path: Path, caplog: pytest.LogCaptureFixture) -> None:
    h = _harness(tmp_path)
    h.agents["judge"].script = verdicts({"S00", "S03"}, strengths={"S00": "standard", "S03": "strong"})
    with caplog.at_level(logging.INFO):
        h.run()

    assert "[judge] in: S00 (standard), S03 (strong); out: " in caplog.text


def test_the_judge_log_line_without_a_stock_in(tmp_path: Path, caplog: pytest.LogCaptureFixture) -> None:
    h = _harness(tmp_path)
    h.agents["judge"].script = verdicts(set())
    with caplog.at_level(logging.INFO):
        h.run()

    assert "[judge] in: none; out: " in caplog.text


def test_a_judge_flipping_a_verdict_without_what_changed_is_refused_then_corrects_itself(tmp_path: Path) -> None:
    # a verdict from months ago still counts
    h = _harness(tmp_path, state=BullBearState(verdicts={"S00": {"verdict": "out", "reason": "lawsuit", "date": "2026-07-07", "strength": "weak"}}))
    h.agents["judge"].overrides = [verdicts()]  # puts S00 in with no what_changed

    def with_what_changed(tools: dict[str, Callable[..., dict[str, Any]]], ctx: Any) -> None:
        symbols = [s["fact_sheet"]["symbol"] for s in ctx["stocks"]]
        tools["submit_verdicts"](
            [
                {
                    "symbol": s,
                    "verdict": "in" if s in symbols[:10] else "out",
                    "reason": "r",
                    "strength": "standard" if s in symbols[:10] else "weak",
                    **({"what_changed": "lawsuit dismissed"} if s == "S00" else {}),
                }
                for s in symbols
            ]
        )

    h.agents["judge"].script = with_what_changed

    assert h.run().completed

    assert "your previous verdict on S00 was out" in h.agents["judge"].calls[1]["task"]
    (line,) = h.log_lines()
    assert line["verdicts"][0]["what_changed"] == "lawsuit dismissed"


def _write_v2_state(tmp_path: Path) -> dict[str, Any]:
    """A version-2 file (verdicts without strengths) where `_harness` will look for it."""
    content = {
        "version": 2,
        "last_completed_review": "2026-09-29",
        "abandoned_streak": 1,
        "verdicts": {
            "S00": {"verdict": "in", "reason": "trend", "date": "2026-09-29"},
            "S01": {"verdict": "out", "reason": "lawsuit", "date": "2026-09-29"},
            "ZZZ": {"verdict": "in", "reason": "not debated", "date": "2026-09-22"},
        },
        "cooldowns": {"S19": 2},
        "history": [{"date": "2026-09-29", "verdicts": {"S01": {"verdict": "out", "reason": "lawsuit", "close": 50.0}}}],
    }
    (tmp_path / "data").mkdir()
    (tmp_path / "data" / "state.json").write_text(json.dumps(content))
    return content


def test_an_abandoned_first_review_after_the_upgrade_keeps_every_version_2_verdict(tmp_path: Path) -> None:
    content = _write_v2_state(tmp_path)
    h = _harness(tmp_path)
    h.agents["judge"].script = does_nothing  # the judge never submits: the review is abandoned before execution

    outcome = h.run()

    assert not outcome.completed
    saved = h.store.load()
    assert saved.verdicts == content["verdicts"]
    assert saved.cooldowns == {"S19": 2}
    assert saved.abandoned_streak == 2 and saved.last_completed_review == "2026-09-29"


def test_a_review_after_the_upgrade_shows_version_2_verdicts_and_keeps_the_undebated_ones(tmp_path: Path) -> None:
    content = _write_v2_state(tmp_path)
    h = _harness(tmp_path)
    h.agents["judge"].script = verdicts([UNIVERSE[0], *UNIVERSE[2:11]], strengths={"S00": "strong"})  # S00 stays in, S01 stays out

    assert h.run().completed

    stocks = {s["fact_sheet"]["symbol"]: s for s in h.agents["judge"].calls[0]["context"]["stocks"]}
    assert stocks["S00"]["previous_verdict"] == content["verdicts"]["S00"] and "strength" not in stocks["S00"]["previous_verdict"]
    assert "S19" not in stocks  # in its cooldown
    saved = h.store.load()
    assert saved.verdicts["S00"] == {"verdict": "in", "reason": "bull wins", "date": "2026-10-06", "strength": "strong"}
    assert saved.verdicts["ZZZ"] == content["verdicts"]["ZZZ"]  # undebated: its version-2 verdict survives the save
    assert saved.cooldowns == {"S19": 1}
    assert saved.last_completed_review == "2026-10-06" and saved.abandoned_streak == 0


# --- the re-entry cooldown ---------------------------------------------------------------------------------


def test_a_holding_the_judge_puts_out_starts_its_cooldown(tmp_path: Path) -> None:
    h = _harness(tmp_path, held={"S03": 20})
    h.agents["judge"].script = verdicts(set(UNIVERSE[:10]) - {"S03"})

    assert h.run().completed

    assert h.store.load().cooldowns == {"S03": 4}
    (line,) = h.log_lines()
    assert line["cooldowns_started"] == ["S03"] and line["cooldowns_active"] == {}
    assert ("S03", "sell", 20.0) in h.orders


def test_a_stock_put_out_that_was_not_held_starts_no_cooldown(tmp_path: Path) -> None:
    h = _harness(tmp_path)  # the default judge puts S10-S14 out; none is held

    assert h.run().completed
    assert h.store.load().cooldowns == {}


def test_a_stock_in_cooldown_is_not_debated_and_its_count_goes_down(tmp_path: Path) -> None:
    h = _harness(tmp_path, state=BullBearState(cooldowns={"S03": 2, "S05": 1}))

    assert h.run().completed

    (line,) = h.log_lines()
    debated = [stock["symbol"] for stock in line["debate_set"]]
    assert "S03" not in debated and "S05" not in debated and len(debated) == 13
    assert line["cooldowns_active"] == {"S03": 2, "S05": 1}
    assert h.store.load().cooldowns == {"S03": 1}


def test_an_abandoned_review_leaves_the_cooldowns_as_they_were(tmp_path: Path) -> None:
    h = _harness(tmp_path, held={"S03": 20}, state=BullBearState(cooldowns={"S05": 2}))
    h.agents["judge"].script = does_nothing

    assert not h.run().completed
    assert h.store.load().cooldowns == {"S05": 2}


def test_a_holding_still_in_cooldown_is_sold_as_a_forced_exit(tmp_path: Path) -> None:
    h = _harness(tmp_path, held={"S03": 20}, state=BullBearState(cooldowns={"S03": 3}))

    assert h.run().completed

    (line,) = h.log_lines()
    assert line["forced_exits"] == [{"symbol": "S03", "reason": "cooldown"}]
    assert ("S03", "sell", 20.0) in h.orders


# --- outcome feedback ----------------------------------------------------------------------------------------


def test_the_judge_and_the_log_carry_no_recent_verdicts(tmp_path: Path) -> None:
    h = _harness(tmp_path)

    assert h.run().completed

    assert "recent_verdicts" not in h.agents["judge"].calls[0]["context"] and "recent_verdicts" not in h.log_lines()[0]


def test_the_judge_runs_with_no_tool_budget_and_the_log_carries_no_memory_record(tmp_path: Path) -> None:
    h = _harness(tmp_path)

    assert h.run().completed

    assert h.agents["judge"].calls[0]["tool_budget"] is None  # its only tool is submit_verdicts
    assert "memory" not in h.log_lines()[0]


def test_a_rejected_submission_warning_says_how_the_run_ended(tmp_path: Path, caplog: pytest.LogCaptureFixture) -> None:
    h = _harness(tmp_path)
    judge = h.agents["judge"]
    judge.overrides = [verdicts(UNIVERSE[:11])]  # 11 in against a cap of 10: rejected, then the forced retry puts the first 10 in
    judge.stop = {"finish_reason": "length", "input_tokens": 10069, "output_tokens": 22699, "reasoning_tokens": 22699, "total_tokens": 32768}

    with caplog.at_level(logging.INFO):
        assert h.run().completed

    rejected = [re.sub(r"\x1b\[[0-9;]*m", "", r.getMessage()) for r in caplog.records if r.levelno == logging.WARNING and "submission rejected" in r.getMessage()]
    assert len(rejected) == 1
    assert rejected[0].endswith("(finish_reason=length, 10069 input, 22699 output, 22699 reasoning, 32768 total tokens)")


# --- the abandoned record, pinned across the pipeline refactor -------------------------------------------------------


def _sells_s03(tools: dict[str, Callable[..., dict[str, Any]]], ctx: Any) -> None:
    symbols = [s["fact_sheet"]["symbol"] for s in ctx["stocks"]]
    put_in = set(symbols[:10]) - {"S03"}
    tools["submit_verdicts"](
        [
            {
                "symbol": s,
                "verdict": "in" if s in put_in else "out",
                "reason": "bull wins" if s in put_in else "bear wins",
                "strength": "standard" if s in put_in else "weak",
                **({"what_changed": "guidance cut"} if s == "S03" else {}),
            }
            for s in symbols
        ]
    )


def _bull_bear_abandon(name: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Harness:
    earlier = {"S03": {"verdict": "in", "reason": "old", "date": "2026-09-29", "strength": "standard"}}
    h = _harness(tmp_path, held={"S03": 20}, state=BullBearState(verdicts=earlier, cooldowns={"S05": 2}, abandoned_streak=1))
    if name == "stage":
        h.agents["judge"].script = does_nothing
    elif name == "broker":
        monkeypatch.setattr(h.rebalancer, "holdings", lambda: (_ for _ in ()).throw(BrokerError("positions unavailable")))
    else:
        h.agents["judge"].script = _sells_s03
        _raises_after(h, monkeypatch, [PlacedOrder("S03", "sell", 20.0), PlacedOrder("S00", "buy", 10.0)])
    return h


@pytest.mark.parametrize("name", ["stage", "broker", "execution"])
def test_abandoned_record_unchanged(name: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture) -> None:
    h = _bull_bear_abandon(name, tmp_path, monkeypatch)

    with caplog.at_level(logging.ERROR):
        h.run()

    (message,) = [record.getMessage() for record in caplog.records if "abandoned" in record.getMessage()]
    (line,) = [json.loads(text, object_pairs_hook=lambda pairs: pairs) for text in h.log_path.read_text(encoding="utf-8").splitlines()]
    head = ["date", "run_id", "abandoned"]
    review = ["ranked", "debate_set", "forced_exits", "cooldowns_active", "notes", "bull_conviction", "bear_risk"]
    tail = ["stage", "error", "abandoned_streak"]
    prefix = "[bull_bear] \x1b[31m[bull_bear] review abandoned at the "
    verdicts_state = {"S03": {"verdict": "in", "reason": "old", "date": "2026-09-29", "strength": "standard"}}
    if name == "execution":
        decided = {s: {"verdict": "in", "reason": "bull wins", "date": "2026-10-06", "strength": "standard"} for s in ["S00", "S01", "S02", "S04", "S06", "S07", "S08", "S09", "S10"]}
        decided |= {s: {"verdict": "out", "reason": "bear wins", "date": "2026-10-06", "strength": "weak"} for s in ["S03", "S11", "S12", "S13", "S14"]}
        assert message == prefix + "execution stage (streak 2): connection reset\x1b[0m"
        assert [key for key, _ in line] == [*head, *review, "verdicts", "verdict_counts", "strength_counts", "book", "cooldowns_started", "targets", *tail, "orders"]
        assert list(line)[:3] + [line[-4], line[-3], line[-2], line[-1]] == [
            ("date", "2026-10-06"),
            ("run_id", None),
            ("abandoned", True),
            ("stage", "execution"),
            ("error", "connection reset"),
            ("abandoned_streak", 2),
            ("orders", [[("symbol", "S03"), ("side", "sell"), ("quantity", 20.0), ("confirmed", True)], [("symbol", "S00"), ("side", "buy"), ("quantity", 10.0), ("confirmed", True)]]),
        ]
        assert dict(line)["cooldowns_started"] == ["S03"] and dict(line)["verdict_counts"] == [("in", 9), ("out", 5)]
        assert h.store.load() == BullBearState(abandoned_streak=2, verdicts={**verdicts_state, **decided}, cooldowns={"S05": 2, "S03": 4})
    elif name == "stage":
        assert message == prefix + "judge stage (streak 2): the agent ended without calling submit_verdicts\x1b[0m"
        assert [key for key, _ in line] == [*head, *review, *tail]
        assert list(line)[:3] + list(line)[-3:] == [
            ("date", "2026-10-06"),
            ("run_id", None),
            ("abandoned", True),
            ("stage", "judge"),
            ("error", "the agent ended without calling submit_verdicts"),
            ("abandoned_streak", 2),
        ]
        assert h.store.load() == BullBearState(abandoned_streak=2, verdicts=verdicts_state, cooldowns={"S05": 2})
    else:
        assert message == prefix + "broker stage (streak 2): positions unavailable\x1b[0m"
        assert line == [
            ("date", "2026-10-06"),
            ("run_id", None),
            ("abandoned", True),
            ("stage", "broker"),
            ("error", "positions unavailable"),
            ("abandoned_streak", 2),
        ]
        assert h.store.load() == BullBearState(abandoned_streak=2, verdicts=verdicts_state, cooldowns={"S05": 2})


def test_a_researcher_run_ending_after_its_length_refusals_gets_the_forced_retry_whose_long_note_is_recorded_trimmed(tmp_path: Path) -> None:
    h = _harness(tmp_path)
    hard = BullBearParams().note_hard_max_chars
    long_note = "x" * (hard + 100)

    def long_twice(tools: dict[str, Callable[..., dict[str, Any]]], ctx: Any) -> None:
        symbol = ctx["fact_sheet"]["symbol"]
        tools["submit_note"](symbol, long_note)
        tools["submit_note"](symbol, long_note)  # then the run stops

    def long_again(tools: dict[str, Callable[..., dict[str, Any]]], ctx: Any) -> None:
        tools["submit_note"](ctx["fact_sheet"]["symbol"], long_note)

    h.agents["researcher"].overrides = [long_twice, long_again]

    assert h.run().completed

    _, retry = h.agents["researcher"].calls[:2]
    assert retry["force_tool"] == "submit_note" and f"note for S00 has {hard + 100} characters" in retry["task"]
    seen = _notes_seen_by_the_bull(h)["S00"]
    assert len(seen) <= hard and seen.startswith("xxx")
    assert h.log_lines()[0]["notes"] == {"written": 15, "failed": []}


# --- the review graph ---------------------------------------------------------------------------------------------


def test_the_review_graph_is_a_straight_line(tmp_path: Path) -> None:
    graph = _harness(tmp_path).review._graph.get_graph()
    steps = ["__start__", "rank", "fact_sheets", "research", "bull_case", "bear_case", "judge", "execute", "__end__"]
    assert sorted((edge.source, edge.target) for edge in graph.edges) == sorted(zip(steps, steps[1:], strict=False))


def test_a_review_after_an_execution_abandonment_starts_clean(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    h = _harness(tmp_path)

    def half_way(target: Any, forced_exits: Any = ()) -> list[PlacedOrder]:
        h.rebalancer.placed = [PlacedOrder("S00", "buy", 10.0)]
        raise BrokerError("connection reset")

    def broken() -> list[str]:
        raise BrokerError("positions unavailable")

    monkeypatch.setattr(h.rebalancer, "rebalance", half_way)
    h.run()
    monkeypatch.undo()
    monkeypatch.setattr(h.rebalancer, "holdings", broken)
    h.run()
    first, second = h.log_lines()
    assert first["stage"] == "execution"
    # A stale `_stage` would call this "execution"; a stale record would carry the first review's verdicts and orders.
    assert second["stage"] == "broker" and "verdicts" not in second and "orders" not in second


def test_the_orders_are_placed_on_the_calling_thread(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    h = _harness(tmp_path)
    rebalance, threads = h.rebalancer.rebalance, []

    def spy(target: Any, forced_exits: Any = ()) -> list[PlacedOrder]:
        threads.append(threading.get_ident())
        return rebalance(target, forced_exits)

    monkeypatch.setattr(h.rebalancer, "rebalance", spy)
    assert h.run().completed
    assert threads == [threading.get_ident()]


def test_the_agents_see_the_tickers_of_the_time_and_everything_else_keeps_todays(tmp_path: Path) -> None:
    earlier = {"verdict": "in", "reason": "bull wins", "date": "2026-09-29", "strength": "standard"}
    h = _harness(tmp_path, ticker_of=lambda symbol: {"S00": "OLD0"}.get(symbol, symbol), state=BullBearState(verdicts={"S00": earlier}))

    assert h.run().completed

    seen = json.dumps([[call["task"], call["context"]] for agent in h.agents.values() for call in agent.calls], default=str)
    assert "OLD0" in seen and "S00" not in seen
    assert h.agents["judge"].calls[0]["context"]["stocks"][0]["previous_verdict"] == earlier
    assert h.orders[0][:2] == ("S00", "buy")
    assert "S00" in h.store.load().verdicts and "OLD0" not in h.store.load().verdicts
    (line,) = h.log_lines()
    assert line["book"][0] == line["verdicts"][0]["symbol"] == line["bull"][0]["symbol"] == line["bear"][0]["symbol"] == "S00"


def test_an_old_ticker_another_candidate_has_is_not_shown(tmp_path: Path) -> None:
    """Two stocks under one name could not be told apart in the answers."""
    h = _harness(tmp_path, ticker_of=lambda symbol: {"S00": "S01", "S02": "OLD", "S03": "OLD"}.get(symbol, symbol))

    assert h.run().completed

    shown = [call["context"]["fact_sheet"]["symbol"] for call in h.agents["researcher"].calls]
    assert shown[:4] == ["S00", "S01", "OLD", "S03"]
