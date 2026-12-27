"""One release through the reader, the three raters and the skeptic: the real graph and submit tools, scripted agents."""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

import pytest

from trading_agent_framework.agents.results import AgentRunResult
from trading_agent_framework.utils.errors import AgentError
from trading_agent_strategies.release_rank.parameters import ReleaseRankParams
from trading_agent_strategies.release_rank.release_graph import ReleaseGraph

RELEASE = "Revenue grew 30% to $2 billion. Free cash flow was negative for the third quarter in a row."
QUOTE = "Free cash flow was negative for the third quarter in a row"


class ScriptedAgents:
    """Stands in for `AgentManager`: each agent calls its real submit tool with the scripted arguments."""

    def __init__(self, **answers: Any) -> None:
        self.answers = {
            "reader": (["Revenue grew 30%."],),
            "demand": ("Good ", "revenue grew"),
            "cash": ("good", "no figure"),
            "edge": ("mixed", "nothing said"),
            "skeptic": ([{"rater": "cash", "label": "weak", "quote": QUOTE}],),
            **answers,
        }
        self.calls: dict[str, list[dict[str, Any]]] = {}

    def create(self, *, name: str, tools: list[Callable[..., Any]], **_: Any) -> Any:
        manager = self

        class Agent:
            def run(self, task_prompt: str, *, context: Any = None, **options: Any) -> AgentRunResult:
                manager.calls.setdefault(name, []).append({"task": task_prompt, "context": context, **options})
                answer = manager.answers[name]
                if isinstance(answer, Exception):
                    raise answer
                if answer is not None:
                    tools[0](*answer)
                return AgentRunResult(output="", tool_calls=[])

        return Agent()


def _score(agents: ScriptedAgents) -> dict[str, Any] | None:
    return ReleaseGraph(agents, ReleaseRankParams()).score(RELEASE, "2026-10-01")


def test_a_release_gets_three_labels_and_the_skeptic_lowers_one() -> None:
    result = _score(ScriptedAgents())

    assert result is not None
    assert result["labels"] == {"demand": "good", "cash": "weak", "edge": "mixed"}
    assert result["ratings"]["cash"] == {"label": "good", "reason": "no figure"}
    assert result["facts"] == ["Revenue grew 30%."]


def test_only_the_reader_and_the_skeptic_see_the_release_and_the_raters_see_the_facts() -> None:
    agents = ScriptedAgents()

    _score(agents)

    assert RELEASE in agents.calls["reader"][0]["task"] and RELEASE in agents.calls["skeptic"][0]["task"]
    for rater in ("demand", "cash", "edge"):
        (call,) = agents.calls[rater]
        assert RELEASE not in call["task"]
        assert call["context"] == {"filed": "2026-10-01", "facts": ["Revenue grew 30%."]}
    assert agents.calls["skeptic"][0]["context"]["labels"] == {"demand": "good", "cash": "good", "edge": "mixed"}


def test_no_skeptic_cut_leaves_the_labels() -> None:
    result = _score(ScriptedAgents(skeptic=([],)))

    assert result is not None and result["labels"] == {"demand": "good", "cash": "good", "edge": "mixed"}


def test_the_log_says_in_words_that_the_skeptic_lowered_no_label(caplog: pytest.LogCaptureFixture) -> None:
    with caplog.at_level("INFO"):
        _score(ScriptedAgents(skeptic=([],)))

    assert "[skeptic] The skeptical agent lowered no label" in caplog.text
    assert "submitted: []" not in caplog.text


def test_the_log_shows_the_cuts_of_the_skeptic(caplog: pytest.LogCaptureFixture) -> None:
    with caplog.at_level("INFO"):
        _score(ScriptedAgents())

    assert "[skeptic] submitted: [{'rater': 'cash', 'label': 'weak'" in caplog.text
    assert "lowered no label" not in caplog.text


def test_a_failed_reader_stops_the_release_before_the_raters() -> None:
    agents = ScriptedAgents(reader=AgentError("server down"))

    assert _score(agents) is None
    assert set(agents.calls) == {"reader"}


def test_a_failed_rater_leaves_the_release_unscored_and_skips_the_skeptic() -> None:
    agents = ScriptedAgents(edge=("superb", "not a label of the scale"))

    assert _score(agents) is None
    assert len(agents.calls["edge"]) == 2 and agents.calls["edge"][1]["force_tool"] == "submit_rating"
    assert "skeptic" not in agents.calls


def test_a_failed_skeptic_leaves_the_release_unscored() -> None:
    assert _score(ScriptedAgents(skeptic=None)) is None


def test_a_malformed_cut_is_refused() -> None:
    twice = {"rater": "cash", "label": "weak", "quote": QUOTE}

    for bad in ("not a list", [twice, twice], [{"rater": "price", "label": "weak", "quote": QUOTE}], ["cash"]):
        assert _score(ScriptedAgents(skeptic=(bad,))) is None
