"""One earnings release through five agents, as a LangGraph graph.

    reader -> demand, cash, edge (in parallel) -> skeptic

The reader turns the release into facts. Three raters each give one label from those facts, without seeing the others. The
skeptic sees the release and the labels, and may only lower one. An agent that gives no valid answer, even when its submit
tool is forced (`AgentNode`), leaves the release unscored.

The raters run on worker threads: they hold a submit tool only, and each agent has its own recorder.
"""

from __future__ import annotations

import operator
from collections.abc import Callable, Mapping
from dataclasses import replace
from functools import partial
from typing import Annotated, Any, TypedDict

from trading_agent_framework.agents import ToolBudget
from trading_agent_framework.agents.graph import AgentNode, merge_dicts
from trading_agent_framework.agents.submit import NodeRecorder
from trading_agent_strategies.release_rank.handoff import check_cuts, check_facts, check_rating, cuts_tool, facts_tool, rating_tool
from trading_agent_strategies.release_rank.parameters import ReleaseRankParams
from trading_agent_strategies.release_rank.prompts import RELEASE_BLOCK, SYSTEMS, TASKS, TOOLS
from trading_agent_strategies.release_rank.scoring import RATERS, after_skeptic, clean

MAX_RELEASE_CHARS = 60_000
MAX_FACTS = 40  # the reader is asked for 20
MAX_TEXT_CHARS = 500  # a fact is asked for in 250; a longer text is cut, never refused


class ReleaseState(TypedDict):
    """What the five agents share about one release."""

    filed: str
    release: str
    facts: list[str]
    ratings: Annotated[dict[str, dict[str, str]], merge_dicts]  # rater -> {label, reason}; written by three parallel nodes
    cuts: list[dict[str, str]]
    errors: Annotated[list[dict[str, str]], operator.add]  # written by `AgentNode` when an agent gave no valid answer


# --- what each agent sees ------------------------------------------------------------------------


def _reader_sees(state: Mapping[str, Any]) -> dict[str, Any]:
    return {"filed": state["filed"]}


def _rater_sees(state: Mapping[str, Any]) -> dict[str, Any]:
    return {"filed": state["filed"], "facts": state["facts"]}


def _skeptic_sees(state: Mapping[str, Any]) -> dict[str, Any]:
    return {"filed": state["filed"], "facts": state["facts"], "labels": _labels(state)}


def _labels(state: Mapping[str, Any]) -> dict[str, str]:
    return {rater: state["ratings"][rater]["label"] for rater in RATERS}


# --- what each agent writes (None: it gave no valid answer) ----------------------------------------


def _write_facts(facts: list[str] | None) -> dict[str, Any]:
    return {"facts": [fact.strip()[:MAX_TEXT_CHARS] for fact in facts or []][:MAX_FACTS]}


def _write_rating(rater: str) -> Callable[[dict[str, str] | None], dict[str, Any]]:
    def write(rating: dict[str, str] | None) -> dict[str, Any]:
        if rating is None:
            return {}
        return {"ratings": {rater: {"label": rating["label"].strip().lower(), "reason": rating["reason"].strip()[:MAX_TEXT_CHARS]}}}

    return write


def _write_cuts(cuts: list[dict[str, str]] | None) -> dict[str, Any]:
    return {"cuts": [{"rater": cut["rater"].strip().lower(), "label": cut["label"].strip().lower(), "quote": cut["quote"]} for cut in cuts or []]}


# --- the graph -----------------------------------------------------------------------------------


class ReleaseGraph:
    """The five agents, built once, and the graph that runs them on a release."""

    def __init__(self, agents: Any, params: ReleaseRankParams) -> None:
        """Create the agents and compile the graph.

        Args:
            agents: Builds the agents (`strategy.agents`).
            params: Token limits and temperature.
        """
        self._agents = agents
        self._params = params
        self._reader = self._node("reader", facts_tool, check_facts, _reader_sees, _write_facts)
        self._raters = {rater: self._node(rater, rating_tool, check_rating, _rater_sees, _write_rating(rater)) for rater in RATERS}
        self._skeptic = self._node("skeptic", cuts_tool, check_cuts, _skeptic_sees, _write_cuts)
        self._graph = self._build_graph()

    def score(self, text: str, filed: str) -> dict[str, Any] | None:
        """Run the agents on a release.

        Args:
            text: The press release.
            filed: Day it was filed.

        Returns:
            Its final `labels`, with the `facts`, `ratings` and `cuts` behind them; None when an agent failed.
        """
        release = clean(text)[:MAX_RELEASE_CHARS]
        state = self._graph.invoke({"filed": filed, "release": release})
        if state["errors"]:
            return None
        labels = after_skeptic(_labels(state), state["cuts"], release)
        return {"labels": labels, "facts": state["facts"], "ratings": state["ratings"], "cuts": state["cuts"]}

    def _node(self, name: str, make_tool: Callable[..., Any], check: Callable[..., None], reads: Callable[..., Any], write: Callable[..., Any]) -> AgentNode:
        """Create one agent, whose only tool is its submit tool, and the node that runs it."""
        params, submit = self._params, TOOLS[name]
        recorder = NodeRecorder(submit, check)
        agent = self._agents.create(
            name=name,
            system_prompt=SYSTEMS[name],
            tools=[make_tool(recorder)],
            temperature=params.agent_temperature,
            budget=ToolBudget(exempt=(submit,)),
            final_tools=[submit],
            max_output_tokens=params.max_output_tokens,
            thinking_token_budget=params.thinking_token_budget,
        )
        return AgentNode(name=name, agent=agent, recorder=recorder, submit_tool=submit, task=TASKS[name], reads=reads, write=write, max_steps=params.max_agent_steps)

    def _build_graph(self) -> Any:
        from langgraph.graph import END, START, StateGraph

        graph = StateGraph(ReleaseState)
        graph.add_node("reader", self._read)
        for rater in RATERS:
            graph.add_node(rater, partial(self._rate, rater))
        graph.add_node("skeptic", self._doubt)

        graph.add_edge(START, "reader")
        graph.add_conditional_edges("reader", self._after_reader, [*RATERS, END])
        graph.add_edge(list(RATERS), "skeptic")  # waits for the three raters
        graph.add_edge("skeptic", END)
        return graph.compile()

    def _read(self, state: ReleaseState) -> dict[str, Any]:
        return _with_release(self._reader, state)

    def _rate(self, rater: str, state: ReleaseState) -> dict[str, Any]:
        return self._raters[rater](state)

    def _after_reader(self, state: ReleaseState) -> list[str]:
        """The three raters at once, or the end when the reader failed."""
        from langgraph.graph import END

        return [END] if state["errors"] else list(RATERS)

    def _doubt(self, state: ReleaseState) -> dict[str, Any]:
        """Run the skeptic, unless a rater failed: the release is then unscored whatever it says."""
        return {} if state["errors"] else _with_release(self._skeptic, state)


def _with_release(node: AgentNode, state: ReleaseState) -> dict[str, Any]:
    """Run an agent with the release written in its prompt."""
    return replace(node, task=RELEASE_BLOCK.format(task=node.task, release=state["release"]))(state)
