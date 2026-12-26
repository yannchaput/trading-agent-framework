"""The five agents of the release_rank replay: their prompts, their submit tools and one release through all of them.

This module deliberately has NO `from __future__ import annotations`: the agent layer builds each tool's schema from the
function's real annotations.
"""

import hashlib
import importlib.util
import sys
import time
import uuid
from collections.abc import Callable
from pathlib import Path
from typing import Any

from trading_agent_framework.agents.submit import HandoffError, SubmitRecorder


def _script(name: str) -> Any:
    """A sibling replay script as a module, loaded once."""
    if name in sys.modules:
        return sys.modules[name]
    spec = importlib.util.spec_from_file_location(name, Path(__file__).with_name(f"{name}.py"))
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


rr = _script("release_rank")
server = _script("bull_bear_bear_balance")  # the one `ServerDown` and server check of the replays

MAX_FACTS = 40  # asked for: 20
MAX_TEXT = 500  # asked for: 250 (a longer text is cut, never refused)
MAX_RELEASE_CHARS = 60_000

_ENGLISH = "Write everything in English, including every tool argument."
_SUBMIT = "If the tool returns an error, correct the argument and call it again. Once it returns status recorded, reply with one line."

READER_SYSTEM = f"""You read a company's earnings press release and write down the facts an investor needs. You give no opinion.
Each fact is one sentence with its figure, its period and the figure of the same period a year earlier when the release has it.
Cover, when the release says it: revenue and demand, orders, margins and profit, guidance (raised, kept, lowered or not given),
customers, market share and pricing, cash flow, cash, debt, and share sales or buybacks. Never add anything the release does not say.
Submit at most 20 facts of at most 250 characters each with submit_facts, once. {_SUBMIT} {_ENGLISH}"""

_SCALES = {
    "demand": (
        "demand and guidance",
        ("demand falling, or guidance cut", "slowing, or guidance soft", "growing, guidance kept or raised slightly", "speeding up, guidance clearly raised"),
    ),
    "cash": (
        "cash and financing",
        ("cash need in sight, or heavy dilution or debt", "burning cash, or debt rising", "funds itself, sound balance sheet", "strong and rising cash generation"),
    ),
    "edge": (
        "competitive edge",
        ("losing customers, share or pricing", "margins, pricing or retention slipping", "margins, pricing, retention or share improving", "several of these clearly improving together"),
    ),
}
_HINTS = {  # without it, the edge label repeats the demand one
    "edge": """
Look at gross margin, pricing, customer retention and market share against a year earlier. Growth in revenue, guidance and cash
are judged by others: fast growth alone is not an edge, and growth with flat margins and nothing on customers is mixed.""",
}


def _rater_system(rater: str) -> str:
    topic, (poor, weak, good, excellent) = _SCALES[rater]
    return f"""You judge one thing about a company, its {topic}, from dated facts taken from its latest earnings release.
Choose the label that best describes the balance of the facts:
- poor: {poor}
- weak: {weak}
- mixed: good and bad balance out, or the facts do not say
- good: {good}
- excellent: {excellent}
Judge only {topic}, and only from the facts given. Weigh them as a whole: one bad or good line does not decide.{_HINTS.get(rater, "")}
Submit the label and one sentence of reason with submit_rating, once. {_SUBMIT} {_ENGLISH}"""


SKEPTIC_SYSTEM = f"""You check three labels given to a company's earnings release: demand, cash and edge. The labels are, from
worst to best: poor, weak, mixed, good, excellent. Look in the release for what the labels miss: a fall, a cut, a one-off gain,
a dilution, a soft outlook. You may lower a label or leave it; you can never raise one.
For each label you lower, give the rater (demand, cash or edge), the new label and a quote copied exactly from the release, a
whole clause or sentence, that shows why. Do not reword the quote. The quote must be about the topic of the label it lowers
(cash: cash flow, debt, dilution; edge: margins, pricing, customers), and weigh enough to change the picture of the whole company.
A small segment, a routine caution or a single weaker line beside strong figures does not. Most labels are usually right: when
nothing clearly outweighs a label, leave it, and submit an empty list if that holds for all three. Submit with submit_cuts, once. {_SUBMIT} {_ENGLISH}"""

SYSTEMS = {"reader": READER_SYSTEM, **{rater: _rater_system(rater) for rater in rr.RATERS}, "skeptic": SKEPTIC_SYSTEM}
TOOLS = {"reader": "submit_facts", **dict.fromkeys(rr.RATERS, "submit_rating"), "skeptic": "submit_cuts"}
TASKS = {
    "reader": "Read the release below and submit its facts.",
    **dict.fromkeys(rr.RATERS, "Label the company from the facts in the context."),
    "skeptic": "Check the labels in the context against the release below.",
}
RELEASE_BLOCK = "{task}\n\n<release>\n{release}\n</release>"  # in the prompt: in the context dict it would arrive escaped
RETRY = "Your previous run ended without a valid {tool} call. The last problem was: {error}\nYour task was: {task}\nCall {tool} now, once, with a valid argument, then stop."
ALL_PROMPTS = (*SYSTEMS.values(), *TASKS.values(), RETRY)


# --- the submit tools ----------------------------------------------------------------------------


def _text(value: Any, what: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise HandoffError(f"{what} must be a non-empty text")
    return value.strip()[:MAX_TEXT]


def _choice(value: Any, what: str, allowed: tuple[str, ...]) -> str:
    choice = value.strip().lower() if isinstance(value, str) else None
    if choice is None or choice not in allowed:
        raise HandoffError(f"{what} must be one of {', '.join(allowed)}")
    return choice


class ReleaseRecorder(SubmitRecorder):
    """Records the one valid submission of the armed stage.

    A cut that raises a label or quotes something the release lacks is recorded as sent: code settles it afterwards
    (`after_skeptic`), so the model is not pushed into making up a better quote.
    """

    TOOL_NAMES = {"facts": "submit_facts", "rating": "submit_rating", "cuts": "submit_cuts"}

    def expect_facts(self) -> None:
        """Arm the reader's stage."""
        self._arm("facts", {})

    def expect_rating(self) -> None:
        """Arm a rater's stage."""
        self._arm("rating", {})

    def expect_cuts(self) -> None:
        """Arm the skeptic's stage."""
        self._arm("cuts", {})

    def _validate(self, stage: str, *args: Any) -> Any:
        if stage == "rating":
            return {"label": _choice(args[0], "label", rr.LABELS), "reason": _text(args[1], "reason")}
        entries = args[0]
        if not isinstance(entries, list):
            raise HandoffError("give a list")
        if stage == "facts":
            if not entries:
                raise HandoffError("give at least one fact")
            return [_text(entry, "each fact") for entry in entries[:MAX_FACTS]]
        cuts: list[dict[str, str]] = []
        for entry in entries:
            if not isinstance(entry, dict):
                raise HandoffError("each cut must be an object with rater, label and quote")
            rater = _choice(entry.get("rater"), "rater", rr.RATERS)
            if any(cut["rater"] == rater for cut in cuts):
                raise HandoffError(f"{rater} is cut twice: give one cut per rater")
            quote = entry.get("quote")
            cuts.append({"rater": rater, "label": _choice(entry.get("label"), "label", rr.LABELS), "quote": quote if isinstance(quote, str) else ""})
        return cuts


def submit_tools(recorder: ReleaseRecorder) -> dict[str, Callable[..., dict[str, Any]]]:
    """The three submit tools, closures over `recorder`, keyed by name."""

    def submit_facts(facts: list[str]) -> dict[str, Any]:
        """Submit the facts of the release, one sentence each."""
        return recorder.submit("facts", facts)

    def submit_rating(label: str, reason: str) -> dict[str, Any]:
        """Submit your label (poor, weak, mixed, good or excellent) and one sentence of reason."""
        return recorder.submit("rating", label, reason)

    def submit_cuts(cuts: list[dict[str, str]]) -> dict[str, Any]:
        """Submit the labels you lower: objects with rater (demand, cash or edge), label and quote. An empty list lowers none."""
        return recorder.submit("cuts", cuts)

    return {"submit_facts": submit_facts, "submit_rating": submit_rating, "submit_cuts": submit_cuts}


_TOOL_DOCS = tuple(str(tool.__doc__) for tool in submit_tools(ReleaseRecorder()).values())
VERSIONED = "\n".join((*ALL_PROMPTS, *_TOOL_DOCS, RELEASE_BLOCK, f"facts {MAX_FACTS}, text {MAX_TEXT}, release {MAX_RELEASE_CHARS}"))
PROMPT_VERSION = hashlib.sha256(VERSIONED.encode()).hexdigest()[:12]  # all the model sees: a result of another version is not reused


# --- one release through the five agents ---------------------------------------------------------


class Panel:
    """The reader, the three raters and the skeptic, built once and reused for every release."""

    def __init__(self, *, manager: Any = None, base_url: str | None = None) -> None:
        """Create the five agents.

        Args:
            manager: Builds and serves the agents; an `AgentManager` on the `LLM_*` settings when omitted.
            base_url: The LLM server checked when a run fails; the one of the settings when omitted.
        """
        from trading_agent_framework.agents import ToolBudget
        from trading_agent_framework.agents.config import LLMCredentials
        from trading_agent_framework.agents.manager import AgentManager
        from trading_agent_strategies.bull_bear.parameters import BullBearParams

        self.params = BullBearParams()  # temperature, budgets and step limit as bull_bear's
        self.base_url = base_url or LLMCredentials.from_env().base_url
        self.manager = manager or AgentManager(LLMCredentials.from_env)
        self.recorder = ReleaseRecorder()
        tools = submit_tools(self.recorder)
        for name, system in SYSTEMS.items():
            self.manager.create(
                name=name,
                system_prompt=system,
                tools=[tools[TOOLS[name]]],
                temperature=self.params.agent_temperature,
                budget=ToolBudget(exempt=(TOOLS[name],)),
                final_tools=[TOOLS[name]],
                max_output_tokens=self.params.max_output_tokens,
                thinking_token_budget=self.params.thinking_token_budget,
            )

    def _stage(self, name: str, context: dict[str, Any], release: str | None = None) -> Any:
        """One run of `name`, then one with its submit tool forced; its submission, or None.

        `self.fault` then says whether the last run raised: a server or client fault, not an answer of the model.
        """
        from trading_agent_framework.utils.errors import AgentError, AgentLoopError

        {"reader": self.recorder.expect_facts, "skeptic": self.recorder.expect_cuts}.get(name, self.recorder.expect_rating)()
        tool, task = TOOLS[name], TASKS[name] if release is None else RELEASE_BLOCK.format(task=TASKS[name], release=release)
        self.fault = None
        run_id, prompt, force = uuid.uuid4().hex, task, None
        for _ in range(2):
            self.recorder.last_error, error = None, ""
            try:
                self.manager[name].run(prompt, context=context, run_id=run_id, force_tool=force, max_steps=self.params.max_agent_steps)
            except AgentLoopError:
                self.fault = None
                return None
            except AgentError as exc:
                if not server._server_up(self.base_url):
                    raise server.ServerDown(str(exc)) from exc
                error = str(exc)
            self.fault = error or None
            if self.recorder.submitted:
                return self.recorder.submission
            error = self.recorder.last_error or error or f"the agent ended without calling {tool}"
            prompt, force = RETRY.format(tool=tool, error=error, task=task), tool
        return None

    def rate(self, release: str, filed: str) -> dict[str, Any]:
        """One release through the five agents; `failed_stage` names the one that gave no valid submission."""
        line: dict[str, Any] = {"ok": False, "fault": False, "error": None, "failed_stage": None, "facts": [], "ratings": {}, "reasons": {}, "cuts": []}
        text, started = rr.clean(release)[:MAX_RELEASE_CHARS], time.monotonic()
        self.fault = None
        try:
            facts = self._stage("reader", {"filed": filed}, text)
            if facts is None:
                line["failed_stage"] = "reader"
                return line
            line["facts"] = facts
            for rater in rr.RATERS:  # one after the other: one recorder
                rating = self._stage(rater, {"filed": filed, "facts": facts})
                if rating is None:
                    line["failed_stage"] = rater
                    return line
                line["ratings"][rater], line["reasons"][rater] = rating["label"], rating["reason"]
            cuts = self._stage("skeptic", {"filed": filed, "facts": facts, "labels": line["ratings"]}, text)
            if cuts is None:
                line["failed_stage"] = "skeptic"
                return line
            line["cuts"], line["ok"] = cuts, True
            return line
        finally:
            if not line["ok"] and self.fault:
                line["fault"], line["error"] = True, self.fault[:500]
            line["seconds"] = round(time.monotonic() - started, 1)
