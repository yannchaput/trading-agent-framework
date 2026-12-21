"""`BullBearParams`: every threshold of the bull_bear strategy in one frozen dataclass.

The momentum parameters (score weights, skip, filters) are NOT here: they are cross_momentum's `CONFIG`, so the
debated ranking is cross_momentum's by construction.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

from trading_agent_framework.agents.tools.text import TextLimit
from trading_agent_framework.utils.errors import ConfigurationError
from trading_agent_framework.utils.helpers import BUY_BUFFER
from trading_agent_strategies.common.sessions import parse_rebalance_time

_EPS = 1e-9  # 10 x 0.098 is a hair above 0.98 in floating point


@dataclass(frozen=True, slots=True)
class BullBearParams:
    """Parameters of the bull_bear strategy.

    Attributes:
        retention_rank: A holding ranked worse (or unranked) is a forced exit; above `candidate_count`.
        candidate_count: The top ranks the judge rules on every review (plus the holdings ranked up to `retention_rank`).
        max_book_size: Most stocks the judge may put in.
        stock_weight: Weight of every stock in the book, whatever its strength (fraction of portfolio value): a full book
            of 10 makes 98%, a shorter one parks the rest.
        cash_buffer: Share of the portfolio held back from the target weights; the framework keeps 2% in cash anyway (`BUY_BUFFER`), so it must be >= 0.02.
        rebalance_band: Drift that triggers a trade.
        min_trade_pct: Smallest order.
        parking_symbol: Where unspent money goes.
        research_tool_budget: Counted tool calls per researcher run, which means `search_news` calls: `get_income_statement`, `get_balance_sheet` and `submit_note` are exempt.
        research_news: Give the researcher its news tool; False for the news-off comparison run.
        max_agent_steps: LangGraph steps one agent run may take before it counts as a loop and abandons the review.
        note_max_chars: The length the researcher is asked for in a submitted note.
        note_hard_max_chars: The length the length gate refuses above (not the ask); the last attempt is cut there.
        argument_max_chars: The bull's and the bear's submitted argument.
        argument_hard_max_chars: The argument's hard cap.
        reason_max_chars: The judge's submitted reason per verdict, and its what_changed.
        reason_hard_max_chars: The reason's hard cap.
        max_submit_attempts: Submissions the length gate refuses before it cuts and records the last one.
        reentry_cooldown_reviews: Completed reviews a stock the judge sold stays out of the candidates.
        max_consecutive_abandoned: Abandoned reviews in a row that abort a backtest.
        agent_temperature: Sampling temperature of all four agents; None leaves the LLM server's default.
        thinking_token_budget: Reasoning tokens per model call for the researcher, bull and bear; None for no budget.
        judge_thinking_token_budget: The judge's own budget; None means no budget for the judge.
        max_output_tokens: Output tokens per model call, reasoning included (researcher, bull and bear); None for no cap.
        judge_max_output_tokens: The judge's own cap; None means no cap for the judge.
        rebalance_time: Market time (ET) of the weekly review.
        rebalance_weekday: 0 is Monday ... 4 is Friday.
        yahoo_retry_delays: Seconds before each new attempt at an unusable Yahoo batch.
        min_yahoo_coverage: Share of the universe a Yahoo batch must cover.
    """

    retention_rank: int = 35  # a holding ranked worse (or unranked) is a forced exit; above candidate_count
    candidate_count: int = 15  # the top ranks the judge rules on every review (plus the holdings ranked up to retention_rank)
    max_book_size: int = 10  # most stocks the judge may put in
    stock_weight: float = 0.098  # every stock in the book, whatever its strength (fraction of portfolio value): a full book of 10 makes 98%, a shorter one parks the rest
    cash_buffer: float = 0.02  # held back from the target weights; must be >= 0.02 (the framework's own 2% cash)
    rebalance_band: float = 0.03  # drift that triggers a trade
    min_trade_pct: float = 0.005  # smallest order
    parking_symbol: str = "SHV"  # where unspent money goes
    research_tool_budget: int = 7  # search_news calls per researcher run; the statement tools and submit_note are exempt
    research_news: bool = True  # the researcher's news tool; False for the news-off comparison run
    # LangGraph steps one agent run may take before it counts as a loop and abandons the review: a model resubmitting a rejected
    # call for ever. LangGraph supersteps: a tool call is a round trip of 3, a run takes 3 x calls + 5 at worst, so a normal run
    # needs a limit of at most 35 (the researcher using its 7 searches, both statements and its submit, 10 calls); a rejected resubmission adds 3.
    max_agent_steps: int = 60
    note_max_chars: int = 600  # the length the researcher is asked for in a submitted note
    # the length the recorder refuses above: a model cannot count characters (10-31 run on vLLM: 11.8% of drafts over 600, 1.9% over 700;
    # 2026-11-13 on HyperQwen, whose notes run longer: 14% of researcher runs refused at 700, the refused drafts a median of 741, 6 of 61 still over 800)
    note_hard_max_chars: int = 900
    argument_max_chars: int = 400  # the bull's and the bear's submitted argument
    argument_hard_max_chars: int = 550  # the length the validator refuses above, and where the last attempt is cut
    reason_max_chars: int = 400  # the judge's submitted reason per verdict, and its what_changed
    reason_hard_max_chars: int = 550
    max_submit_attempts: int = 3  # submissions refused for length before the last one is cut and recorded
    reentry_cooldown_reviews: int = 4  # completed reviews a stock the judge sold stays out of the candidates
    max_consecutive_abandoned: int = 3  # abandoned reviews in a row that abort a backtest
    # All four agents. None sends no sampling settings, so the server applies the model's own generation_config: Qwen4's
    # recommended thinking-mode sampling (temperature 1.0, top_p 0.95, top_k 20), the same for Qwen3.8 on HyperQwen.
    agent_temperature: float | None = None
    # Reasoning tokens per model call for the researcher, bull and bear (None: no budget), sent to the server, which cuts the
    # reasoning there and lets the model write its answer. A safety net set high on purpose: a healthy turn never reaches it
    # (the 10-25 run, Qwen 3.8 at effort medium, peaked at 11.6k output tokens), and a budget below normal use would cut good
    # reasoning. A turn that reaches it is logged as a warning.
    thinking_token_budget: int | None = 28672
    # The judge's own budget (it reasons over every candidate at once); None: NO budget for the judge, not thinking_token_budget.
    judge_thinking_token_budget: int | None = 36864
    # Output tokens per model call, reasoning included (the researcher, bull and bear; None: no cap). Each cap is its budget plus
    # 8,192: the room left after a cut for the submission. One run per review covers every stock (up to about 25): the judge's
    # reason (up to 400 characters per stock) plus what_changed (up to 400 on each flip) come to about 20,000 characters, 5-6k
    # tokens, at most; the bull's and the bear's argument is up to 400 per stock; the rest is margin for text written after the cut.
    # The cap is the backstop for an answer that runs on and for a server that ignores the budget: it counts every output token,
    # and a call that spends it all on reasoning stops with finish_reason=length.
    max_output_tokens: int | None = 36864
    # The judge's own cap (researcher, bull and bear keep max_output_tokens); None: NO cap for the judge, not max_output_tokens.
    # Window check: the judge's prompt peaked at 17.4k tokens in the 10-25 run and 20.5k in the 10-23 run, so 20k + 45,056 is
    # about 65k of Qwen4's 98,304 window, leaving ~33k for the past turns' reasoning sent back on /v1/responses (a prompt plus
    # the cap above the window makes output_cap's fallback send the call uncapped).
    judge_max_output_tokens: int | None = 45056
    rebalance_time: str = "12:00"  # market time (ET) of the weekly review
    rebalance_weekday: int = 1  # 0 = Monday ... 4 = Friday; 1 = Tuesday, as cross_momentum
    yahoo_retry_delays: tuple[float, ...] = (60.0, 180.0)  # seconds before each new attempt at an unusable Yahoo batch
    min_yahoo_coverage: float = 0.5  # share of the universe a Yahoo batch must cover

    def __post_init__(self) -> None:
        """Validate the parameters.

        Raises:
            ValueError: Naming every parameter that is out of range.
        """
        floats = (self.stock_weight, self.cash_buffer, self.rebalance_band, self.min_trade_pct, self.min_yahoo_coverage)
        investable = 1 - self.cash_buffer
        try:
            parse_rebalance_time(self.rebalance_time)
            time_problem = ""
        except ConfigurationError as exc:
            time_problem = str(exc)
        problems = {
            "stock_weight, cash_buffer, rebalance_band, min_trade_pct and min_yahoo_coverage must be finite": not all(math.isfinite(value) for value in floats),
            "candidate_count and max_book_size must be at least 1": self.candidate_count < 1 or self.max_book_size < 1,
            "retention_rank must be above candidate_count": self.retention_rank <= self.candidate_count,
            "stock_weight must be in (0, 1]": not 0 < self.stock_weight <= 1,
            "max_book_size x stock_weight must fit in 1 - cash_buffer": self.max_book_size * self.stock_weight > investable + _EPS,
            "stock_weight must be above rebalance_band (a new stock would never be bought)": self.stock_weight <= self.rebalance_band,
            f"cash_buffer must be in [{BUY_BUFFER}, 1)": not float(BUY_BUFFER) <= self.cash_buffer < 1,  # at least the buy buffer `Strategy.spendable_cash` keeps back
            "rebalance_band must be in (0, 1)": not 0 < self.rebalance_band < 1,
            "min_trade_pct must be in [0, 1)": not 0 <= self.min_trade_pct < 1,
            "parking_symbol must not be blank": not self.parking_symbol.strip(),
            "research_tool_budget must be at least 1": self.research_tool_budget < 1,
            "max_agent_steps must be at least 1": self.max_agent_steps < 1,
            "note_max_chars, argument_max_chars and reason_max_chars must be at least 1": min(self.note_max_chars, self.argument_max_chars, self.reason_max_chars) < 1,
            "note_hard_max_chars must be at least note_max_chars": self.note_hard_max_chars < self.note_max_chars,
            "argument_hard_max_chars must be at least argument_max_chars": self.argument_hard_max_chars < self.argument_max_chars,
            "reason_hard_max_chars must be at least reason_max_chars": self.reason_hard_max_chars < self.reason_max_chars,
            "max_submit_attempts must be at least 1": self.max_submit_attempts < 1,
            "reentry_cooldown_reviews must be at least 0": self.reentry_cooldown_reviews < 0,
            "max_consecutive_abandoned must be at least 1": self.max_consecutive_abandoned < 1,
            "agent_temperature must be None or in [0, 2]": self.agent_temperature is not None and not (math.isfinite(self.agent_temperature) and 0 <= self.agent_temperature <= 2),
            "max_output_tokens must be None or at least 1": self.max_output_tokens is not None and self.max_output_tokens < 1,
            "judge_max_output_tokens must be None or at least 1": self.judge_max_output_tokens is not None and self.judge_max_output_tokens < 1,
            "thinking_token_budget must be None or at least 1": self.thinking_token_budget is not None and self.thinking_token_budget < 1,
            "judge_thinking_token_budget must be None or at least 1": self.judge_thinking_token_budget is not None and self.judge_thinking_token_budget < 1,
            f"rebalance_time: {time_problem}": bool(time_problem),
            "rebalance_weekday must be a weekday (0 = Monday ... 4 = Friday)": not 0 <= self.rebalance_weekday <= 4,
            "yahoo_retry_delays must be finite and at least 0": not all(math.isfinite(delay) and delay >= 0 for delay in self.yahoo_retry_delays),
            "min_yahoo_coverage must be in (0, 1]": not 0 < self.min_yahoo_coverage <= 1,
        }
        failed = [message for message, bad in problems.items() if bad]
        if failed:
            raise ValueError("BullBearParams: " + "; ".join(failed))

    @property
    def note_limit(self) -> TextLimit:
        """The note's gate limit: refused and cut at `note_hard_max_chars`, while the prompt asks for `note_max_chars`.

        The model aims at the ask and overshoots it (2Y run: median first draft 528 for 500, 1.2% over 800), so a gate
        refusing above the ask refused 66% of first drafts (2026-11-16 backtest); above 800 it refuses as main did.
        """
        return TextLimit(self.note_hard_max_chars, self.note_hard_max_chars)

    @property
    def argument_limit(self) -> TextLimit:
        """The stated and hard lengths of a bull or bear argument."""
        return TextLimit(self.argument_max_chars, self.argument_hard_max_chars)

    @property
    def reason_limit(self) -> TextLimit:
        """The stated and hard lengths of a verdict's reason and what_changed."""
        return TextLimit(self.reason_max_chars, self.reason_hard_max_chars)

    @property
    def investable(self) -> float:
        """The share of portfolio value the stock weights sum to: everything but the cash buffer."""
        return 1 - self.cash_buffer
