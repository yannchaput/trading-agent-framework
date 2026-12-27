"""One weekly review, as a LangGraph graph.

    rank -> find_releases -> score_releases -> trade

Code ranks the universe by momentum and keeps the 30 strongest stocks. For each one it finds the newest earnings release, and
the five agents (`release_graph.py`) label the releases not rated yet. Code then holds the 10 best scores.
The state keeps the labels of the shortlist from one review to the next: a stock that leaves it is forgotten.

`ReviewPipeline.run` handles a review that cannot finish: a node raises, no order goes out (unless trading had begun), the
abandoned review is logged and counted. The nodes run one after the other on the strategy thread.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from dataclasses import asdict, replace
from datetime import date, datetime
from typing import TYPE_CHECKING, Any, TypedDict

from trading_agent_framework.utils.clock import MARKET_TZ
from trading_agent_framework.utils.errors import FundamentalsError
from trading_agent_strategies.common.daily_bars import DailyBars, DataUnavailable
from trading_agent_strategies.common.momentum_ranking import rank_universe
from trading_agent_strategies.common.pipeline import ReviewPipeline, RunOutcome, StageAbandoned
from trading_agent_strategies.common.portfolio import target_portfolio
from trading_agent_strategies.common.rebalancer import Rebalancer
from trading_agent_strategies.common.run_log import RunLog
from trading_agent_strategies.release_rank.parameters import ReleaseRankParams
from trading_agent_strategies.release_rank.releases import Release
from trading_agent_strategies.release_rank.scoring import build_book, total
from trading_agent_strategies.release_rank.store import ReleaseRankState, StateStore

if TYPE_CHECKING:
    from trading_agent_framework.core.strategy import Strategy


class ReviewState(TypedDict):
    """What one step of the review hands to the next."""

    now: datetime
    held: list[str]
    shortlist: list[str]  # the strongest momentum stocks, best first
    releases: dict[str, Release]  # stock -> its newest release
    scores: dict[str, int]  # stock -> 3 to 15
    unscored: list[str]  # stocks whose release could not be read or scored


class ReleaseRankReview(ReviewPipeline[ReleaseRankState]):
    """The weekly review, run by `run`."""

    def __init__(
        self,
        *,
        strategy: Strategy,
        params: ReleaseRankParams,
        state: StateStore,
        log: RunLog,
        rebalancer: Rebalancer,
        universe_on: Callable[[date], Sequence[str]],
        bars: DailyBars,
        momentum: Mapping[str, Any],
        release_of: Callable[[str, datetime], Release | None],
        score: Callable[[str, str], dict[str, Any] | None],
    ) -> None:
        """Wire the review and compile its graph.

        Args:
            strategy: Gives the clock and the log.
            params: The settings.
            state: Keeps the last completed review and the abandoned ones.
            log: Gets one line per review.
            rebalancer: Reads the holdings and places the orders.
            universe_on: The stocks to rank on a market date.
            bars: Source of the daily bars.
            momentum: cross_momentum's `CONFIG`.
            release_of: The newest release of a stock at a time (`ReleaseSource.newest`).
            score: Runs the agents on a release's text and filing day (`ReleaseGraph.score`).
        """
        super().__init__(strategy=strategy, agents={}, recorder=None, state=state, log=log)  # the agents live in `ReleaseGraph`
        self._params = params
        self._rebalancer = rebalancer
        self._universe_on = universe_on
        self._bars = bars
        self._momentum = momentum
        self._release_of = release_of
        self._score = score
        self._ratings: dict[str, dict[str, Any]] = {}  # the state's `ratings`, brought up to date by the review
        self._record: dict[str, Any] = {}  # this review's log line; kept here because a node that raises loses the graph state
        self._trading = False
        self._graph = self._build_graph()

    def completed_today(self) -> bool:
        """Whether today's review already completed, so a restart does not run it again."""
        today = self._strategy.clock.now().astimezone(MARKET_TZ).date()
        return self._state.load().last_completed == today.isoformat()

    def _build_graph(self) -> Any:
        from langgraph.graph import START, StateGraph

        graph = StateGraph(ReviewState)
        graph.add_sequence([("rank", self._rank), ("find_releases", self._find_releases), ("score_releases", self._score_releases), ("trade", self._trade)])
        graph.add_edge(START, "rank")
        return graph.compile()

    # --- what `ReviewPipeline.run` calls ---------------------------------------------------------

    def _run(self, now: datetime, state: ReleaseRankState, record: dict[str, Any]) -> RunOutcome:
        self._record, self._trading, self._ratings = record, False, dict(state.ratings)
        self._graph.invoke({"now": now})
        self._state.save(ReleaseRankState(last_completed=now.date().isoformat(), ratings=self._ratings))
        self._log.append(record)
        return RunOutcome(completed=True, abandoned_streak=0)

    def _executing(self) -> bool:
        return self._trading

    def _on_abandoned(self, state: ReleaseRankState, streak: int, stage: str) -> tuple[ReleaseRankState, dict[str, Any]]:
        orders = [asdict(order) for order in self._rebalancer.placed] if self._trading else []
        return replace(state, abandoned_streak=streak, ratings=self._ratings), {"orders": orders}

    # --- the nodes -------------------------------------------------------------------------------

    def _rank(self, state: ReviewState) -> dict[str, Any]:
        """The strongest momentum stocks."""
        held = list(self._rebalancer.holdings())
        universe = self._universe_on(state["now"].date())
        try:
            ranked = rank_universe(self._strategy, self._bars, universe, held, self._momentum)
        except DataUnavailable as exc:
            raise StageAbandoned("data", str(exc)) from exc
        shortlist = [entry.row.symbol for entry in ranked[: self._params.shortlist_size]]
        self._ratings = {symbol: rating for symbol, rating in self._ratings.items() if symbol in shortlist}
        self._record.update(held=held, shortlist=shortlist)
        return {"held": held, "shortlist": shortlist}

    def _find_releases(self, state: ReviewState) -> dict[str, Any]:
        """The newest release of each stock of the shortlist."""
        releases: dict[str, Release] = {}
        no_release: list[str] = []
        unscored: list[str] = []
        for symbol in state["shortlist"]:
            try:
                release = self._release_of(symbol, state["now"])
            except FundamentalsError as exc:
                self._strategy.log_warning(f"the release of {symbol} could not be read: {exc}")
                self._add_failure(unscored, symbol)
                continue
            if release is None:
                no_release.append(symbol)
            else:
                releases[symbol] = release
        self._record.update(releases={symbol: release.accession for symbol, release in releases.items()}, no_release=no_release)
        return {"releases": releases, "unscored": unscored}

    def _score_releases(self, state: ReviewState) -> dict[str, Any]:
        """The score of each release; the agents only read those not rated yet."""
        scores: dict[str, int] = {}
        unscored = list(state["unscored"])
        self._record["new_ratings"] = {}
        for symbol, release in state["releases"].items():
            labels = self._labels(symbol, release)
            if labels is None:
                self._add_failure(unscored, symbol)
            else:
                scores[symbol] = total(labels)
        self._record.update(scores=scores, unscored=unscored)
        if not scores:
            raise StageAbandoned("scores", "no stock of the shortlist has a scored release")
        self._state.save(replace(self._state.load(), ratings=self._ratings))  # now: a crash while trading must not lose them
        return {"scores": scores, "unscored": unscored}

    def _trade(self, state: ReviewState) -> dict[str, Any]:
        """Hold the best scores with equal weights, and park the rest."""
        params = self._params
        book = build_book(state["scores"], state["shortlist"], state["held"], state["unscored"], params.book_size, params.min_score_gain)
        target = target_portfolio(dict.fromkeys(book, params.stock_weight), cash_buffer=params.cash_buffer)
        self._strategy.log_info(f"book: {', '.join(f'{symbol} ({state["scores"].get(symbol, "not scored")})' for symbol in book)}")
        self._record.update(book=book, targets={**target.weights, params.parking_symbol: target.parking_weight})
        self._trading = True
        orders = self._rebalancer.rebalance(target)
        self._record["orders"] = [asdict(order) for order in orders]
        return {}

    # --- helpers ---------------------------------------------------------------------------------

    def _labels(self, symbol: str, release: Release) -> dict[str, str] | None:
        """The labels of a release: the saved ones, else the agents'. None when the agents failed (tried again next week)."""
        saved = self._ratings.get(symbol)
        if saved is not None and saved["accession"] == release.accession:  # else the company published a new one
            return saved["labels"]
        result = self._score(release.text, release.filed)
        if result is None:
            return None
        self._ratings[symbol] = {"accession": release.accession, "labels": result["labels"]}
        self._record["new_ratings"][symbol] = result  # with the facts, reasons and cuts, to compare runs
        self._strategy.log_info(f"{symbol}, release of {release.filed}: {result['labels']}")
        return result["labels"]

    def _add_failure(self, failed: list[str], symbol: str) -> None:
        """Note one more failure; too many mean that the SEC or the LLM server is down, not that the releases are bad."""
        failed.append(symbol)
        if len(failed) > self._params.max_failed_releases:
            raise StageAbandoned("releases", f"{len(failed)} releases could not be read or scored: {', '.join(failed)}")
