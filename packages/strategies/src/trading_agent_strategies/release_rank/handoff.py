"""The submit tools of the five agents and the checks on what they send.

A refused submission goes back to the agent as `{"error": ...}`, so it can correct itself.

This module deliberately has NO `from __future__ import annotations`: the agent layer builds each tool's schema from the
function's real annotations.
"""

from collections.abc import Callable, Mapping
from typing import Any

from trading_agent_framework.agents.submit import HandoffError, NodeRecorder
from trading_agent_strategies.release_rank.scoring import LABELS, RATERS

SubmitTool = Callable[..., dict[str, Any]]


def normal(word: str) -> str:
    """A label or a rater as the code writes it: the check accepts " Good "."""
    return word.strip().lower()


def _require_choice(value: Any, what: str, allowed: tuple[str, ...]) -> None:
    if not isinstance(value, str) or normal(value) not in allowed:
        raise HandoffError(f"{what} must be one of {', '.join(allowed)}")


def _require_text(value: Any, what: str) -> None:
    if not isinstance(value, str) or not value.strip():
        raise HandoffError(f"{what} must be a non-empty text")


def check_facts(facts: Any, _state: Mapping[str, Any]) -> None:
    """At least one fact, each a text."""
    if not isinstance(facts, list) or not facts:
        raise HandoffError("give a list of at least one fact")
    for fact in facts:
        _require_text(fact, "each fact")


def check_rating(rating: Any, _state: Mapping[str, Any]) -> None:
    """One label of the scale and a reason."""
    _require_choice(rating["label"], "label", LABELS)
    _require_text(rating["reason"], "reason")


def check_cuts(cuts: Any, _state: Mapping[str, Any]) -> None:
    """At most one cut per rater.

    A quote the release lacks is not refused here: code ignores that cut later (`after_skeptic`), so the model is not
    pushed into making up a better quote.
    """
    if not isinstance(cuts, list) or not all(isinstance(cut, dict) for cut in cuts):
        raise HandoffError("give a list of objects with rater, label and quote")
    for cut in cuts:
        _require_choice(cut.get("rater"), "rater", RATERS)
        _require_choice(cut.get("label"), "label", LABELS)
        _require_text(cut.get("quote"), "quote")
    raters = [normal(cut["rater"]) for cut in cuts]
    if len(raters) != len(set(raters)):
        raise HandoffError("give one cut per rater")


def facts_tool(recorder: NodeRecorder) -> SubmitTool:
    """The reader's submit tool."""

    def submit_facts(facts: list[str]) -> dict[str, Any]:
        """Submit the facts of the release, one sentence each."""
        return recorder.submit(recorder.tool, facts)

    return submit_facts


def rating_tool(recorder: NodeRecorder) -> SubmitTool:
    """A rater's submit tool."""

    def submit_rating(label: str, reason: str) -> dict[str, Any]:
        """Submit your label (poor, weak, mixed, good or excellent) and one sentence of reason."""
        return recorder.submit(recorder.tool, {"label": label, "reason": reason})

    return submit_rating


def cuts_tool(recorder: NodeRecorder) -> SubmitTool:
    """The skeptic's submit tool."""

    def submit_cuts(cuts: list[dict[str, str]]) -> dict[str, Any]:
        """Submit the labels you lower: objects with rater (demand, cash or edge), label and quote. An empty list lowers none."""
        return recorder.submit(recorder.tool, cuts)

    return submit_cuts
