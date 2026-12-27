"""The prompts of the five agents, word for word those of the replay (`scripts/replays/release_rank_agents.py`)."""

from __future__ import annotations

import hashlib

from trading_agent_strategies.release_rank.scoring import RATERS

_ENGLISH = "Write everything in English, including every tool argument."
_SUBMIT = "If the tool returns an error, correct the argument and call it again. Once it returns status recorded, reply with one line."

READER_SYSTEM = f"""You read a company's earnings press release and write down the facts an investor needs. You give no opinion.
Each fact is one sentence with its figure, its period and the figure of the same period a year earlier when the release has it.
Cover, when the release says it: revenue and demand, orders, margins and profit, guidance (raised, kept, lowered or not given),
customers, market share and pricing, cash flow, cash, debt, and share sales or buybacks. Never add anything the release does not say.
Submit at most 20 facts of at most 250 characters each with submit_facts, once. {_SUBMIT} {_ENGLISH}"""

_SCALES = {  # rater -> its topic, what poor / weak / good / excellent mean, and an extra instruction
    "demand": (
        "demand and guidance",
        ("demand falling, or guidance cut", "slowing, or guidance soft", "growing, guidance kept or raised slightly", "speeding up, guidance clearly raised"),
        "",
    ),
    "cash": (
        "cash and financing",
        ("cash need in sight, or heavy dilution or debt", "burning cash, or debt rising", "funds itself, sound balance sheet", "strong and rising cash generation"),
        "",
    ),
    "edge": (
        "competitive edge",
        ("losing customers, share or pricing", "margins, pricing or retention slipping", "margins, pricing, retention or share improving", "several of these clearly improving together"),
        """
Look at gross margin, pricing, customer retention and market share against a year earlier. Growth in revenue, guidance and cash
are judged by others: fast growth alone is not an edge, and growth with flat margins and nothing on customers is mixed.""",  # without this, the edge label repeats the demand one
    ),
}


def _rater_system(rater: str) -> str:
    topic, (poor, weak, good, excellent), hint = _SCALES[rater]
    return f"""You judge one thing about a company, its {topic}, from dated facts taken from its latest earnings release.
Choose the label that best describes the balance of the facts:
- poor: {poor}
- weak: {weak}
- mixed: good and bad balance out, or the facts do not say
- good: {good}
- excellent: {excellent}
Judge only {topic}, and only from the facts given. Weigh them as a whole: one bad or good line does not decide.{hint}
Submit the label and one sentence of reason with submit_rating, once. {_SUBMIT} {_ENGLISH}"""


SKEPTIC_SYSTEM = f"""You check three labels given to a company's earnings release: demand, cash and edge. The labels are, from
worst to best: poor, weak, mixed, good, excellent. Look in the release for what the labels miss: a fall, a cut, a one-off gain,
a dilution, a soft outlook. You may lower a label or leave it; you can never raise one.
For each label you lower, give the rater (demand, cash or edge), the new label and a quote copied exactly from the release, a
whole clause or sentence, that shows why. Do not reword the quote. The quote must be about the topic of the label it lowers
(cash: cash flow, debt, dilution; edge: margins, pricing, customers), and weigh enough to change the picture of the whole company.
A small segment, a routine caution or a single weaker line beside strong figures does not. Most labels are usually right: when
nothing clearly outweighs a label, leave it, and submit an empty list if that holds for all three. Submit with submit_cuts, once. {_SUBMIT} {_ENGLISH}"""

SYSTEMS = {"reader": READER_SYSTEM, **{rater: _rater_system(rater) for rater in RATERS}, "skeptic": SKEPTIC_SYSTEM}
TOOLS = {"reader": "submit_facts", **dict.fromkeys(RATERS, "submit_rating"), "skeptic": "submit_cuts"}
TASKS = {
    "reader": "Read the release below and submit its facts.",
    **dict.fromkeys(RATERS, "Label the company from the facts in the context."),
    "skeptic": "Check the labels in the context against the release below.",
}
RELEASE_BLOCK = "{task}\n\n<release>\n{release}\n</release>"  # in the prompt: in the context dict it would arrive escaped

_ALL_TEXTS = [*SYSTEMS.values(), *TASKS.values(), RELEASE_BLOCK]
PROMPT_VERSION = hashlib.sha256("\n".join(_ALL_TEXTS).encode()).hexdigest()[:12]  # saved in settings.json: tells runs with other prompts apart
