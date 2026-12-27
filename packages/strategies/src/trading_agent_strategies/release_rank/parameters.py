"""`ReleaseRankParams`: every setting of release_rank. The momentum settings are cross_momentum's `CONFIG`."""

from __future__ import annotations

from dataclasses import dataclass

from trading_agent_framework.utils.helpers import BUY_BUFFER
from trading_agent_strategies.common.sessions import parse_rebalance_time


@dataclass(frozen=True, slots=True)
class ReleaseRankParams:
    """Settings of the release_rank strategy; the book rules are those of the replay.

    Attributes:
        shortlist_size: The strongest momentum stocks whose releases are scored.
        book_size: Most stocks held.
        keep_rank: A holding is sold once its score ranks below this.
        stock_weight: Weight of every stock held; a book that is not full parks the rest.
        max_release_age_days: A stock whose newest release is older is left out.
        max_failed_releases: More releases that cannot be read or scored than this abandon the review: the server or the SEC is down.
        max_consecutive_abandoned: Abandoned reviews in a row that stop a backtest.
        cash_buffer: Share of the portfolio kept out of the target weights, at least the framework's own 2%.
        rebalance_band: Drift that triggers a trade.
        min_trade_pct: Smallest order.
        parking_symbol: Where unspent money goes.
        agent_temperature: None leaves the server's default.
        thinking_token_budget: Reasoning tokens per model call.
        max_output_tokens: Output tokens per model call, reasoning included.
        max_agent_steps: LangGraph steps after which an agent run counts as a loop.
        rebalance_time: Market time of the weekly review.
        rebalance_weekday: 0 is Monday, 4 is Friday.
        yahoo_retry_delays: Seconds before each new attempt at an unusable Yahoo batch (paper and live).
        min_yahoo_coverage: Share of the universe a Yahoo batch must cover.
    """

    shortlist_size: int = 30
    book_size: int = 10
    keep_rank: int = 15
    stock_weight: float = 0.098
    max_release_age_days: int = 120
    max_failed_releases: int = 2
    max_consecutive_abandoned: int = 3
    cash_buffer: float = 0.02
    rebalance_band: float = 0.03
    min_trade_pct: float = 0.005
    parking_symbol: str = "SHV"
    agent_temperature: float | None = None
    thinking_token_budget: int | None = 28672
    max_output_tokens: int | None = 36864
    max_agent_steps: int = 60
    rebalance_time: str = "12:00"
    rebalance_weekday: int = 1
    yahoo_retry_delays: tuple[float, ...] = (60.0, 180.0)
    min_yahoo_coverage: float = 0.5

    def __post_init__(self) -> None:
        """Refuse settings that contradict each other.

        Raises:
            ValueError: Names every broken rule.
            ConfigurationError: `rebalance_time` is not a valid market time.
        """
        parse_rebalance_time(self.rebalance_time)
        rules = {
            "book_size <= keep_rank <= shortlist_size, all at least 1": 1 <= self.book_size <= self.keep_rank <= self.shortlist_size,
            f"cash_buffer is at least {BUY_BUFFER}": float(BUY_BUFFER) <= self.cash_buffer < 1,
            "a full book fits beside the cash buffer": self.book_size * self.stock_weight <= 1 - self.cash_buffer + 1e-9,
            "stock_weight is above rebalance_band (or no stock is ever bought)": self.stock_weight > self.rebalance_band > 0,
            "rebalance_weekday is 0 (Monday) to 4 (Friday)": 0 <= self.rebalance_weekday <= 4,
        }
        broken = [rule for rule, respected in rules.items() if not respected]
        if broken:
            raise ValueError(f"ReleaseRankParams: {'; '.join(broken)}")
