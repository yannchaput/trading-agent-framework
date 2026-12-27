"""One weekly review: rank, find the releases, score them, trade the best. Real rebalancer and stores, fake prices and agents."""

from __future__ import annotations

import contextlib
import json
from dataclasses import dataclass, field
from datetime import datetime
from decimal import Decimal
from pathlib import Path
from typing import Any

from tests.fakes import FakeBroker, FakeClock, et

from trading_agent_framework.config.env import TradingMode
from trading_agent_framework.core.strategy import Strategy
from trading_agent_framework.entities.account import AccountBalances
from trading_agent_framework.entities.asset import Asset
from trading_agent_framework.entities.enums import PositionSide
from trading_agent_framework.entities.position import Position
from trading_agent_framework.utils.errors import BrokerError, FundamentalsError
from trading_agent_strategies.common.daily_bars import DailySeries, DataUnavailable
from trading_agent_strategies.common.rebalancer import Rebalancer
from trading_agent_strategies.common.run_log import RunLog
from trading_agent_strategies.cross_momentum.parameters import CONFIG
from trading_agent_strategies.release_rank.parameters import ReleaseRankParams
from trading_agent_strategies.release_rank.releases import Release
from trading_agent_strategies.release_rank.review_graph import ReleaseRankReview
from trading_agent_strategies.release_rank.store import StateStore

UNIVERSE = [f"S{number}" for number in range(8)]  # S0 has the strongest momentum
PARAMS = ReleaseRankParams(shortlist_size=6, book_size=2)
BEST, GOOD, POOR = "excellent", "good", "poor"


def _bars(growth: float) -> DailySeries:
    closes = [50.0 * (1 + growth) ** day * (1.01 if day % 2 else 0.99) for day in range(300)]
    return DailySeries(closes=closes, volumes=[1e6] * 300)


class FakeBars:
    def __init__(self) -> None:
        self.error: Exception | None = None

    def load(self, universe: Any, held: Any) -> dict[str, DailySeries]:
        if self.error:
            raise self.error
        return {symbol: _bars(0.004 - 0.0002 * UNIVERSE.index(symbol)) for symbol in universe}


@dataclass
class Harness:
    """`quality` gives the label of a symbol's release; None: the agents fail; an exception: the SEC fails; absent: no release."""

    review: ReleaseRankReview
    broker: FakeBroker
    bars: FakeBars
    state: StateStore
    log: Path
    quality: dict[str, Any]
    universe: list[str]
    accessions: dict[str, str]
    scored: list[str] = field(default_factory=list)

    def orders(self) -> list[tuple[str, str]]:
        return [(order.side.value, order.asset.symbol) for order in self.broker.submitted]

    def record(self) -> dict[str, Any]:
        return json.loads(self.log.read_text().splitlines()[-1])


def _harness(tmp_path: Path, quality: dict[str, Any], held: tuple[str, ...] = ()) -> Harness:
    broker = FakeBroker(FakeClock(et(2026, 10, 6, 12)), strategy_name="release_rank")
    broker.last_prices = {symbol: Decimal(50) for symbol in UNIVERSE} | {"SHV": Decimal(100)}
    broker.positions = [Position(strategy_name="release_rank", asset=Asset(symbol), quantity=Decimal("19.6"), side=PositionSide.LONG) for symbol in held]
    broker.account = AccountBalances(cash=Decimal(10_000 - 980 * len(held)), portfolio_value=Decimal(10_000), buying_power=Decimal(10_000))
    strategy = Strategy(broker, mode=TradingMode.PAPER, project_root=tmp_path)
    universe, accessions = list(UNIVERSE), {symbol: f"acc-{symbol}" for symbol in UNIVERSE}
    bars, state, log, scored = FakeBars(), StateStore(tmp_path / "state.json"), tmp_path / "reviews.jsonl", []

    def release_of(symbol: str, now: datetime) -> Release | None:
        answer = quality.get(symbol, "no release")
        if isinstance(answer, Exception):
            raise answer
        return None if answer == "no release" else Release(accessions[symbol], "2026-10-01", symbol)

    def score(text: str, filed: str) -> dict[str, Any] | None:
        scored.append(text)
        label = quality[text]
        return None if label is None else {"labels": dict.fromkeys(("demand", "cash", "edge"), label)}

    review = ReleaseRankReview(
        strategy=strategy,
        params=PARAMS,
        state=state,
        log=RunLog(log),
        rebalancer=Rebalancer(strategy, PARAMS),
        universe_on=lambda day: universe,
        bars=bars,
        momentum=CONFIG,
        release_of=release_of,
        score=score,
    )
    return Harness(review, broker, bars, state, log, quality, universe, accessions, scored)


def test_the_best_scored_stocks_of_the_shortlist_are_bought(tmp_path: Path) -> None:
    h = _harness(tmp_path, {"S0": POOR, "S3": GOOD, "S5": BEST, "S7": BEST})  # S7 is outside the momentum top 6

    outcome = h.review.run()

    assert outcome.completed
    assert h.orders()[:2] == [("buy", "S5"), ("buy", "S3")]
    assert h.scored == ["S0", "S3", "S5"]
    assert (h.state.load().last_completed, h.state.load().abandoned_streak) == ("2026-10-06", 0)
    record = h.record()
    assert record["scores"] == {"S0": 3, "S3": 12, "S5": 15} and record["book"] == ["S5", "S3"]
    assert record["no_release"] == ["S1", "S2", "S4"] and record["unscored"] == []


def _saved(h: Harness) -> dict[str, str]:
    """The release of each stock whose labels the state keeps."""
    return {symbol: rating["accession"] for symbol, rating in h.state.load().ratings.items()}


def test_a_release_is_rated_once_and_its_labels_survive_a_restart(tmp_path: Path) -> None:
    before = _harness(tmp_path, {"S0": GOOD, "S1": BEST})
    before.review.run()
    assert before.record()["new_ratings"]["S1"] == {"labels": dict.fromkeys(("demand", "cash", "edge"), BEST)}

    after = _harness(tmp_path, {"S0": POOR, "S1": POOR})  # the agents would now answer something else
    after.review.run()

    assert after.scored == [] and after.record()["new_ratings"] == {}
    assert after.record()["scores"] == {"S0": 12, "S1": 15}


def test_a_new_release_is_rated_although_the_stock_stayed_on_the_shortlist(tmp_path: Path) -> None:
    h = _harness(tmp_path, {"S0": GOOD})
    h.review.run()
    h.quality["S0"] = POOR
    h.accessions["S0"] = "acc-next-quarter"

    h.review.run()

    assert h.record()["scores"] == {"S0": 3} and _saved(h) == {"S0": "acc-next-quarter"}


def test_the_labels_of_a_stock_that_left_the_shortlist_are_forgotten(tmp_path: Path) -> None:
    h = _harness(tmp_path, {"S0": GOOD, "S1": GOOD, "S6": GOOD})
    h.review.run()
    assert set(_saved(h)) == {"S0", "S1"}
    h.universe.remove("S0")  # S6 takes the free place of the top 6

    h.review.run()

    assert set(_saved(h)) == {"S1", "S6"} and h.scored == ["S0", "S1", "S6"]


def test_an_abandoned_review_keeps_the_labels_it_already_has(tmp_path: Path) -> None:
    h = _harness(tmp_path, {"S0": BEST, "S1": None, "S2": None, "S3": None})

    assert not h.review.run().completed

    assert set(_saved(h)) == {"S0"}


def test_the_labels_are_saved_before_the_orders_go_out(tmp_path: Path, monkeypatch: Any) -> None:
    h = _harness(tmp_path, {"S0": BEST})

    def killed(*_: Any) -> None:
        raise KeyboardInterrupt

    monkeypatch.setattr(Rebalancer, "rebalance", killed)
    with contextlib.suppress(KeyboardInterrupt):
        h.review.run()

    assert set(_saved(h)) == {"S0"} and h.state.load().last_completed is None


def test_a_holding_is_sold_when_better_scores_push_it_out_or_it_leaves_the_shortlist(tmp_path: Path) -> None:
    h = _harness(tmp_path, {"S0": BEST, "S1": BEST, "S2": BEST, "S3": POOR, "S7": BEST}, held=("S3", "S7"))

    h.review.run()

    assert {("sell", "S3"), ("sell", "S7")} <= set(h.orders())


def test_a_holding_whose_release_cannot_be_read_or_scored_is_not_sold(tmp_path: Path) -> None:
    for answer in (None, FundamentalsError("SEC down")):
        folder = tmp_path / str(answer)
        h = _harness(folder, {"S0": BEST, "S1": BEST, "S2": answer}, held=("S2",))

        assert h.review.run().completed
        assert ("sell", "S2") not in h.orders()
        assert h.record()["book"] == ["S2", "S0"] and h.record()["unscored"] == ["S2"]


def test_a_failed_release_is_tried_again_the_next_week(tmp_path: Path) -> None:
    h = _harness(tmp_path, {"S0": BEST, "S1": None})
    h.review.run()
    h.quality["S1"] = BEST

    h.review.run()

    assert h.scored == ["S0", "S1", "S1"] and h.record()["unscored"] == []


def test_too_many_failures_abandon_the_review_without_an_order(tmp_path: Path) -> None:
    h = _harness(tmp_path, {"S0": BEST, "S1": None, "S2": None, "S3": None, "S4": None}, held=("S0",))

    outcome = h.review.run()

    assert not outcome.completed and outcome.abandoned_streak == 1
    assert h.orders() == [] and h.record()["abandoned"] is True
    assert h.scored == ["S0", "S1", "S2", "S3"]  # it stops at the third failure instead of trying them all


def test_unusable_bars_or_no_scored_stock_abandon_the_review(tmp_path: Path) -> None:
    h = _harness(tmp_path / "a", {"S0": BEST})
    h.bars.error = DataUnavailable("no bars")
    assert not h.review.run().completed and h.record()["stage"] == "data"

    h = _harness(tmp_path / "b", {}, held=("S0",))
    assert not h.review.run().completed and h.orders() == []


def test_a_completed_review_is_not_due_again_that_day(tmp_path: Path) -> None:
    h = _harness(tmp_path, {"S0": BEST})
    assert not h.review.completed_today()

    h.review.run()

    assert h.review.completed_today()


def test_a_broker_failure_while_trading_leaves_the_day_open(tmp_path: Path, monkeypatch: Any) -> None:
    h = _harness(tmp_path, {"S0": BEST})

    def fail(*_: Any) -> None:
        raise BrokerError("connection lost")

    monkeypatch.setattr(Rebalancer, "rebalance", fail)

    assert not h.review.run().completed
    assert h.record()["stage"] == "execution"
    assert (h.state.load().last_completed, h.state.load().abandoned_streak) == (None, 1)
