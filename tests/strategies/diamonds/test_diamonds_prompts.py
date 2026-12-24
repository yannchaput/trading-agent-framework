from __future__ import annotations

import re

from trading_agent_strategies.diamonds.parameters import DiamondsParams
from trading_agent_strategies.diamonds.prompts import RESEARCH_TASK, TRADER_TASK, researcher_prompt, trader_prompt

OTHER = DiamondsParams(
    max_positions=7,
    max_weight=0.15,
    invested=0.91,
    milestone_sessions=47,
    extension_sessions=13,
    grace_sessions=6,
    results_wait_sessions=23,
    cooldown_sessions=17,
    rebalance_band=0.04,
    min_fall=0.55,
    filing_sessions=8,
)


def test_every_number_in_a_prompt_is_a_setting() -> None:
    texts = [researcher_prompt(OTHER), trader_prompt(OTHER), RESEARCH_TASK, TRADER_TASK]
    numbers = {number for text in texts for number in re.findall(r"(?<![\w-])\d+(?:\.\d+)?", text.replace("13D", "").replace("13G", "").replace("8-K", "").replace("10-Q", ""))}

    assert numbers <= {"7", "15", "91", "47", "13", "6", "17", "55", "8", "13.0", "23"}
    assert {"7", "15", "47", "6", "23"} <= numbers


def test_the_prompts_do_not_offer_what_does_not_exist() -> None:
    text = (researcher_prompt(DiamondsParams()) + trader_prompt(DiamondsParams())).lower()

    for word in ("notes", "politician", "congress", "13f"):
        assert word not in text


def test_the_researcher_does_not_trade_and_picking_nothing_is_allowed() -> None:
    text = researcher_prompt(DiamondsParams())

    assert "Do not trade" in text and "empty list" in text and "submit_research" in text


def test_the_agents_are_not_asked_for_sizes() -> None:
    text = researcher_prompt(DiamondsParams()) + trader_prompt(DiamondsParams())

    assert "target_weight" not in text and "0.08" not in text
    assert "9.8%" in text


def test_both_agents_know_that_the_largest_holdings_pay() -> None:
    assert "code trims the largest holdings to pay" in researcher_prompt(DiamondsParams())
    assert "pays for a new stock" in trader_prompt(DiamondsParams())
