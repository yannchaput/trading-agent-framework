"""The researcher's answer: `submit_research` and the rules it must follow.

A broken rule comes back as an error that says what is allowed, so the model corrects itself in the same run.
This module deliberately has NO `from __future__ import annotations`: the tool schema is built from the real annotations.
"""

from collections.abc import Callable, Collection, Mapping
from dataclasses import dataclass, field
from datetime import date
from typing import Any, TypedDict

from trading_agent_framework.agents.submit import HandoffError, SubmitRecorder
from trading_agent_strategies.common.handoff import covering, items, key, required_text, weight
from trading_agent_strategies.diamonds.milestones import BookState, Holding, apply_review, due_date, in_cooldown, source_day
from trading_agent_strategies.diamonds.parameters import DiamondsParams

SUBMIT_RESEARCH = "submit_research"
_MAX_CHARS = 600


class Review(TypedDict):
    """The verdict on one holding. `next_milestone` and `next_due` are empty unless the milestone is met or moved."""

    symbol: str
    verdict: str
    target_weight: float
    reason: str
    state: str
    source: str
    next_milestone: str
    next_due: str


class Pick(TypedDict):
    """One stock to buy. `target_weight` is a fraction of the portfolio, `due` the milestone's date as YYYY-MM-DD."""

    symbol: str
    target_weight: float
    sector: str
    why_fell: str
    catalyst: str
    source: str
    milestone: str
    due: str
    exit_trigger: str


@dataclass(frozen=True, slots=True)
class Research:
    """A valid answer.

    Attributes:
        weights: Target weight of every stock to hold.
        holdings: The kept holdings with their milestones brought up to date, and the new ones.
        reviews: The review of each holding as submitted.
        picks: The new picks as submitted.
    """

    weights: dict[str, float] = field(default_factory=dict)
    holdings: dict[str, Holding] = field(default_factory=dict)
    reviews: dict[str, Mapping[str, Any]] = field(default_factory=dict)
    picks: dict[str, Mapping[str, Any]] = field(default_factory=dict)


class ResearchRecorder(SubmitRecorder):
    """Checks the researcher's answer against the book, the pool and the sources its tools returned."""

    TOOL_NAMES = {SUBMIT_RESEARCH: SUBMIT_RESEARCH}

    def __init__(self, params: DiamondsParams) -> None:
        """Create the recorder for the given settings."""
        super().__init__()
        self._params = params

    def arm(self, *, state: BookState, pool: Collection[str], sources: Mapping[str, Mapping[str, date]], today: date) -> None:
        """Expect one answer.

        Args:
            state: The holdings to review and the recent sales.
            pool: Tickers that may be bought today.
            sources: Day by ticker, then by `source_key`, filled by the tools while the researcher works.
            today: The session.
        """
        self._arm(SUBMIT_RESEARCH, {"state": state, "pool": pool, "sources": sources, "today": today})

    def _validate(self, stage: str, *args: Any) -> Research:
        reviews, picks = args
        state, sources, today = self._context["state"], self._context["sources"], self._context["today"]
        research = Research()
        reviewed = covering(
            reviews,
            list(state.holdings),
            what="reviews",
            unknown=lambda symbol: f"{symbol} is not held, so it cannot be reviewed; a new stock goes in picks",
            missing=lambda symbols: f"every holding needs a review, missing: {', '.join(symbols)}",
        )
        for symbol, review in reviewed:
            if review.get("verdict") not in ("keep", "sell"):
                raise HandoffError(f"{symbol}: verdict must be keep or sell, got {review.get('verdict')!r}")
            holding = apply_review(state.holdings[symbol], review, sources, today, self._params)
            required_text(review, "reason", symbol, _MAX_CHARS)
            research.reviews[symbol] = review
            if review["verdict"] == "keep":
                research.weights[symbol] = self._target_weight(symbol, review)
                research.holdings[symbol] = holding
        for index, pick in enumerate(items(picks, "picks"), start=1):
            symbol = key(pick, "symbol", index)
            self._check_buyable(symbol, state, today, research.picks)
            texts = {name: required_text(pick, name, symbol, _MAX_CHARS) for name in ("sector", "why_fell", "catalyst", "source", "milestone", "exit_trigger")}
            source_day(texts["source"], sources, symbol)
            due = due_date(pick.get("due"), today, self._params.milestone_sessions, symbol)
            research.weights[symbol] = self._target_weight(symbol, pick)
            research.holdings[symbol] = Holding(symbol, today, texts["milestone"], due, today, texts["source"], texts["exit_trigger"])
            research.picks[symbol] = pick
        if len(research.weights) > self._params.max_positions:
            raise HandoffError(f"{len(research.weights)} positions, at most {self._params.max_positions} are allowed: sell a holding or drop a pick")
        if (total := sum(research.weights.values())) > self._params.invested + 1e-9:
            raise HandoffError(f"the target weights add up to {total:.1%}, at most {self._params.invested:.0%} is allowed")
        return research

    def _check_buyable(self, symbol: str, state: BookState, today: date, picks: Mapping[str, Any]) -> None:
        if symbol in state.holdings:
            raise HandoffError(f"{symbol} is already held: change its target_weight in its review")
        if symbol in picks:
            raise HandoffError(f"{symbol} appears twice in picks")
        if in_cooldown(state, symbol, today, self._params):
            raise HandoffError(f"{symbol} was sold on {state.sold_on[symbol]}: it cannot be bought again for {self._params.cooldown_sessions} sessions")
        if symbol not in self._context["pool"]:
            raise HandoffError(f"{symbol} is not in today's search_fallen_stocks list, the only stocks that can be bought")

    def _target_weight(self, symbol: str, item: Mapping[str, Any]) -> float:
        value = weight({"weight": item.get("target_weight")}, symbol)
        if not 0 < value <= self._params.max_weight:
            raise HandoffError(f"the target_weight for {symbol} must be above 0 and at most {self._params.max_weight:.0%}, got {value:g}")
        return value


def research_tool(recorder: ResearchRecorder) -> Callable[..., dict[str, Any]]:
    """The researcher's `submit_research` tool, bound to `recorder`."""

    def submit_research(reviews: list[Review], picks: list[Pick]) -> dict[str, Any]:
        """Submit your research: one review per current holding (verdict keep or sell; state pending, met, missed or moved) and the new picks, which may be an empty list."""
        return recorder.submit(SUBMIT_RESEARCH, reviews, picks)

    return submit_research
