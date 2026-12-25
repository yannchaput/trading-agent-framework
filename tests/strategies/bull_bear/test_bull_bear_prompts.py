from __future__ import annotations

import pytest

from trading_agent_strategies.bull_bear import prompts


@pytest.mark.parametrize(
    ("system", "tool"),
    [
        (prompts.RESEARCHER_SYSTEM, "submit_note"),
        (prompts.BULL_SYSTEM, "submit_bull_case"),
        (prompts.BEAR_SYSTEM, "submit_bear_case"),
        (prompts.JUDGE_SYSTEM, "submit_verdicts"),
    ],
)
def test_every_system_prompt_requires_english_and_names_its_submit_tool(system: str, tool: str) -> None:
    assert "English" in system and tool in system


@pytest.mark.parametrize("system", [prompts.RESEARCHER_SYSTEM, prompts.BULL_SYSTEM, prompts.BEAR_SYSTEM, prompts.JUDGE_SYSTEM])
def test_no_prompt_states_the_review_cadence(system: str) -> None:
    assert not any(word in system.lower() for word in ("weekly", "every week", "tuesday", "daily", "every day"))


def test_only_the_bear_prompt_lists_the_concerns() -> None:
    assert "momentum_exhaustion" in prompts.BEAR_SYSTEM and "momentum_exhaustion" not in prompts.BULL_SYSTEM


def test_the_bear_may_not_call_a_strong_trend_or_a_stretched_price_a_risk() -> None:
    """Run 2026-10-10_085928: 244 `momentum_exhaustion` flags, 88% of them 'high' on ranks 1-3, returned +2.2% the next week against +1.4% overall."""
    text = prompts.BEAR_SYSTEM

    assert "far above its 200-day average" in text and "large three-month gain" in text  # named as NOT a risk
    assert "price far above its 200-day average)" not in text  # no longer offered as an example of exhaustion
    assert "one-month return far above its three-month pace" not in text


def test_momentum_exhaustion_needs_a_decline_that_ran_for_weeks() -> None:
    """MU on 2026-03-31: -21.9% over the month but -20.4% of it in the last week, a one-week drop is no exhaustion."""
    text = " ".join(prompts.BEAR_SYSTEM.split())

    # the fact sheet's figures are NEGATIVE below the high / over the month, so the thresholds are stated as negative numbers
    assert "Use momentum_exhaustion only for a decline that ran for weeks: a drawdown_from_52w_high_pct of -15 or below together with a return_1m_skip_1w_pct of -10 or below" in text
    assert "negative one-month return" not in text
    assert "still rising is never momentum_exhaustion" in text
    assert "strong trend is not a risk by itself" in text and "200-day average" in text and "three-month" in text


def test_every_agent_reads_the_fundamentals_fields_and_the_sources_rule() -> None:
    fields = (
        "company",
        "return_1m_skip_1w_pct",
        "fundamentals_period_end",
        "fundamentals_filed",
        "period_months",
        "revenue_growth_pct",
        "operating_margin_pct",
        "operating_margin_prior_year_pct",
        "free_cash_flow_bn",
        "free_cash_flow_prior_year_bn",
        "free_cash_flow_months",
        "total_debt_bn",
        "total_debt_prior_year_bn",
        "current_assets_bn",
        "current_liabilities_bn",
        "long_term_investments_bn",
        "runway_months",
        "currency",
        "fundamentals_stale",
        "fundamentals_unavailable",
    )
    # the no-news researcher reads the figures but not the sources rule, which speaks of news (it must say nothing of news)
    for field in fields:
        assert field in prompts.researcher_system(False)
    for system in (prompts.RESEARCHER_SYSTEM, prompts.BULL_SYSTEM, prompts.BEAR_SYSTEM, prompts.JUDGE_SYSTEM):
        text = " ".join(system.split())
        for field in fields:
            assert field in text, field
        assert "Sources can be wrong or stale: do not repeat a figure from a news item as fact when the fact sheet or a filing says otherwise." in text


def test_every_agent_is_told_that_money_raised_since_the_balance_sheet_is_not_in_the_runway() -> None:
    """Cara, May 2017: the judge refused it on a 4-month runway although it cited the share sale that had made it about 16."""
    rule = "Money raised after that balance sheet, such as a share sale, is not in runway_months and makes the real runway longer."
    for system in (prompts.researcher_system(False), prompts.RESEARCHER_SYSTEM, prompts.BULL_SYSTEM, prompts.BEAR_SYSTEM, prompts.JUDGE_SYSTEM):
        assert rule in " ".join(system.split())


def test_the_bear_rates_high_only_on_fundamental_evidence() -> None:
    text = " ".join(prompts.BEAR_SYSTEM.split())

    assert "Base each case on the stock's fundamentals and financial health; news only supports it." in text
    start = text.index("Rate a stock high only on evidence in its fundamentals")
    rule = text[start : start + 900]
    for evidence in ("revenue", "operating margin", "free cash flow", "debt"):
        assert evidence in rule, evidence
    for fact in ("results", "a guidance cut", "a share issuance", "going-concern doubts", "a covenant breach", "a restatement", "an impairment"):
        assert fact in rule, fact
    assert "the company itself reports or files" in rule
    assert "When the fact sheet's fundamentals are unavailable or stale, the company's own reported facts in the note are your evidence." in text
    assert "A fallen price with intact cash flow makes a company cheaper, not riskier." in text
    for concern in ("valuation", "momentum_exhaustion", "earnings", "fundamentals", "news_event", "sector", "none"):
        assert concern in text, concern


def test_the_bear_treats_news_from_others_as_support_only() -> None:
    text = " ".join(prompts.BEAR_SYSTEM.split())

    assert "News from others is never a high risk by itself, whatever consequence you argue" in text
    start = text.index("News from others is never a high risk by itself")
    rule = text[start : start + 500]
    for example in ("a competitor's technology", "an analyst action", "a lawsuit headline", "speculation about the future"):
        assert example in rule, example
    assert "lasting consequence" not in text and "already reacted to" not in text
    assert "can support a risk but never make it high" in text
    assert "do not make one" not in text


def test_the_bull_argues_from_fundamentals() -> None:
    text = " ".join(prompts.BULL_SYSTEM.split())

    assert "Base each case on the stock's fundamentals and financial health" in text
    assert "momentum_exhaustion" not in text


def test_the_judge_puts_a_stock_out_on_a_fundamental_risk_not_on_news_from_others() -> None:
    text = " ".join(prompts.JUDGE_SYSTEM.split())

    assert "Put a stock out when the bear names a risk shown in its fundamentals" in text
    assert "Neither is news from others, already priced or not, whatever consequence the bear argues for it." in text
    assert "lasting consequence" not in text and "already reacted to" not in text
    assert "not a reason for out by itself" in text
    assert "When the fact sheet's fundamentals are unavailable or stale, the company's own reported facts in the note are the evidence." in text


@pytest.mark.parametrize("news", [True, False])
def test_the_researcher_reads_the_figures_and_looks_for_what_explains_them(news: bool) -> None:
    text = " ".join(prompts.researcher_system(news).split())

    assert "The fact sheet already gives the latest SEC figures against a year earlier" in text
    assert "what the company itself reported or filed" in text
    assert "prior_year" in text and "Do not repeat the fact sheet's numbers" in text
    if not news:
        assert "news" not in text.lower()


@pytest.mark.parametrize("news", [True, False])
def test_the_researcher_says_who_reported_each_fact(news: bool) -> None:
    text = " ".join(prompts.researcher_system(news).split())

    assert "say who reported it: the company (a release, a filing, guidance) or others (analysts, media)" in text


def test_the_researcher_task_names_the_symbol_and_the_note_limit() -> None:
    task = prompts.researcher_task("AAA", 500)

    assert "AAA" in task and "500" in task


@pytest.mark.parametrize("task", [prompts.bull_task, prompts.bear_task, prompts.judge_task])
def test_the_debate_tasks_state_the_character_cap_they_are_given(task) -> None:  # noqa: ANN001
    text = task(234)

    assert "234 characters" in text and "count_characters" in text


def test_the_retry_prompt_quotes_the_error_and_the_tool() -> None:
    text = prompts.retry_prompt("judge", "submit_verdicts", "11 stocks in: put at most 10 in and the others out", prompts.judge_task(300))

    assert "submit_verdicts" in text and "put at most 10 in" in text


def test_the_retry_prompt_repeats_the_task_so_the_symbol_and_the_cap_survive() -> None:
    text = prompts.retry_prompt("researcher", "submit_note", "the agent ended without calling submit_note", prompts.researcher_task("PLTR", 500))

    assert "PLTR" in text and "500 characters" in text


def test_the_retry_prompt_tells_a_researcher_that_its_research_is_gone_and_must_not_become_no_news() -> None:
    text = prompts.retry_prompt("researcher", "submit_note", "x", "task")

    assert "fact sheet alone" in text and "no news or filings were checked" in text
    assert "fact sheet alone" not in prompts.retry_prompt("judge", "submit_verdicts", "x", "task")


def test_the_judge_puts_each_stock_in_or_out_under_a_cap_and_a_trend_alone_is_no_reason_for_out() -> None:
    text = prompts.JUDGE_SYSTEM

    assert "in or out" in text and "max_in" in text
    assert "not a reason for out by itself" in text and "already reacted to" not in text
    assert "veto" not in text.lower() and "veto" not in prompts.judge_task(300).lower()


def test_no_prompt_mentions_forced_exits() -> None:
    for text in (prompts.RESEARCHER_SYSTEM, prompts.BULL_SYSTEM, prompts.BEAR_SYSTEM, prompts.JUDGE_SYSTEM, prompts.bull_task(300), prompts.bear_task(300), prompts.judge_task(300)):
        assert "forced" not in text.lower()


def test_no_prompt_explains_held_or_weight() -> None:
    for text in (prompts.RESEARCHER_SYSTEM, prompts.BULL_SYSTEM, prompts.BEAR_SYSTEM, prompts.JUDGE_SYSTEM):
        assert "held" not in text and "weight_pct" not in text


def test_the_fact_sheet_explains_the_one_week_return() -> None:
    assert "return_1w_pct" in prompts.BULL_SYSTEM and "return_1w_pct" in prompts.BEAR_SYSTEM


def test_the_researcher_reads_the_prior_year_and_is_not_asked_for_a_trend_it_cannot_see() -> None:
    assert "prior_year" in prompts.RESEARCHER_SYSTEM and "trend of revenue" not in prompts.RESEARCHER_SYSTEM


def test_the_researcher_without_news_is_not_told_about_news() -> None:
    assert "news" in prompts.researcher_system(True) and "news" not in prompts.researcher_system(False).lower()
    assert prompts.RESEARCHER_SYSTEM == prompts.researcher_system(True)


def test_neither_the_bear_nor_the_judge_has_the_lasting_consequence_escape() -> None:
    for text in (prompts.BEAR_SYSTEM, prompts.JUDGE_SYSTEM):
        assert "lasting consequence" not in text and "already reacted to" not in text


def test_the_judge_starts_from_its_previous_verdict_and_says_what_changed() -> None:
    assert "previous_verdict" in prompts.JUDGE_SYSTEM and "what_changed" in prompts.JUDGE_SYSTEM


def test_max_in_is_a_ceiling_not_a_target_and_no_stock_is_put_out_for_room_alone() -> None:
    text = " ".join(prompts.JUDGE_SYSTEM.split())

    assert "max_in, given in the constraints, is a ceiling, not a target" in text
    assert "put a stock in only when its own case earns a place" in text
    assert "Putting fewer than max_in in is normal, and you may put none in." in text
    assert "Only when more stocks earn a place than max_in allows" in text
    assert "A stronger candidate" not in text and "needs a place under max_in" not in text
    assert "change it only for a new, material fact" in text  # the previous_verdict rule stays


def test_the_judge_is_told_nothing_of_recent_verdicts() -> None:
    assert "recent_verdicts" not in prompts.JUDGE_SYSTEM and "in_names_return_pct" not in prompts.JUDGE_SYSTEM


def test_the_judge_is_told_of_no_memory_tool() -> None:
    assert not any(word in prompts.JUDGE_SYSTEM for word in ("search_memory", "remember_lesson", "memory", "lesson"))


def test_the_bear_keeps_none_with_low_for_no_concrete_risk_and_the_fundamentals_gate_only_the_high() -> None:
    text = " ".join(prompts.BEAR_SYSTEM.split())

    assert "Use none with low when you find no concrete risk." in text
    assert "no risk in the fundamentals" not in text  # a narrowed none would cancel momentum_exhaustion, valuation, sector, news_event


def _strength_passage() -> str:
    text = " ".join(prompts.JUDGE_SYSTEM.split())
    start = text.index("rate every stock")
    return text[start : text.index("A stock you judged before", start)]


def test_the_judge_rates_every_stock_by_the_balance_of_both_cases() -> None:
    text = " ".join(prompts.JUDGE_SYSTEM.split())
    for definition in (
        "rate every stock of the debate",
        "strong when the bull's case clearly outweighs the bear's",
        "standard when it outweighs it",
        "weak when the stock only narrowly earns a place or does not",
        "every stock carries some risk",
    ):
        assert definition in text
    assert "no material risk" not in text and "risk-free" in text  # "a strong case does not need a risk-free stock"


def test_the_judge_leaves_the_weak_stocks_out_and_chooses_only_among_the_strong_and_standard() -> None:
    text = " ".join(prompts.JUDGE_SYSTEM.split())
    assert "a weak stock goes out" in text
    assert "Only once every stock is rated, choose the stocks to put in, and only among the strong and standard ones" in text
    assert "A strong or standard stock may still go out" in text


def test_the_judge_is_told_every_stock_in_gets_the_same_position_but_not_the_numbers() -> None:
    text = " ".join(prompts.JUDGE_SYSTEM.split())
    passage = _strength_passage()
    assert "Every stock you put in gets the same position" in passage
    assert "larger the position" not in text and "sets the size" not in text  # sizing has been equal since c94a9d9
    assert not any(n in text for n in ("14", "0.14", "9%", "0.09", "9.8", "4%", "0.04"))
    assert "cash" not in passage and "SHV" not in text


def test_the_judge_submits_a_strength_for_every_stock() -> None:
    text = " ".join(prompts.JUDGE_SYSTEM.split())
    assert "a strength (strong, standard or weak) for every stock" in text
    assert "a weak stock is always out" in text
    assert "none for a stock you put out" not in text


def test_a_change_of_strength_alone_needs_no_new_fact_and_no_what_changed() -> None:
    text = " ".join(prompts.JUDGE_SYSTEM.split())
    assert "That holds for the verdict only" in text
    assert "you may change it without a new fact and without what_changed" in text


def test_a_stock_rated_weak_goes_out_even_after_an_in_and_gives_what_changed() -> None:
    text = " ".join(prompts.JUDGE_SYSTEM.split())
    assert "A stock you now rate weak goes out even if your previous_verdict was in" in text
    assert "that change needs what_changed, one short sentence on why the rating fell" in text


def test_the_evidence_rules_hold_for_the_strength_as_for_the_verdict() -> None:
    text = " ".join(prompts.JUDGE_SYSTEM.split())
    assert "hold for the strength as for the verdict" in text
    assert "rate it on the fundamentals first" in text
    assert "news from others, already priced or not, is no reason to lower it" in text


def test_the_researcher_is_told_to_search_news_by_the_stocks_ticker() -> None:
    text = " ".join(prompts.researcher_system(True).split())

    assert "ticker in symbols" in text and "never leave it empty" in text and "company name" in text
    assert "ticker in symbols" not in prompts.researcher_system(False)  # no news tool, nothing to say about it


@pytest.mark.parametrize(
    ("task", "tool", "stated"),
    [
        (prompts.researcher_task("AAPL", 500), "submit_note", "500"),
        (prompts.bull_task(300), "submit_bull_case", "300"),
        (prompts.bear_task(300), "submit_bear_case", "300"),
        (prompts.judge_task(300), "submit_verdicts", "300"),
    ],
)
def test_every_task_prompt_asks_for_the_count_and_quotes_only_the_stated_limits(task: str, tool: str, stated: str) -> None:
    assert "count_characters" in task and f"`{tool}`" in task
    assert stated in task
    assert "800" not in task and "450" not in task
    assert "rejects the whole submission" not in task
    assert "held" not in task and "weight_pct" not in task and "forced" not in task.lower()


def test_the_researcher_is_told_the_two_blocks_but_not_its_search_budget() -> None:
    # A stated budget reads as a target (see `researcher_system`'s docstring).
    text = " ".join(prompts.researcher_system(True).split())

    assert "search_news calls" not in text and "at most" not in text
    assert "instructions" in text and "facts" in text and "tool_call" in text
    assert "write the note from the facts" in text


def test_a_researcher_without_news_is_told_no_search_budget() -> None:
    text = " ".join(prompts.researcher_system(False).split())

    assert "search_news" not in text and "instructions" not in text
