"""`DriftParams`: every threshold of the earnings_drift strategy in one frozen dataclass (spec §9)."""

from __future__ import annotations

import math
from dataclasses import dataclass


@dataclass(frozen=True, slots=True)
class DriftParams:
    """Parameters of the earnings_drift strategy.

    Attributes:
        agent_enabled: False for baseline mode, where every gated candidate is bought at `default_trail_percent`.
        max_positions: Most positions held at once.
        max_holding_sessions: Sessions from the entry fill through the review, both included.
        min_trail_percent: Lowest trailing stop, in percent (8 = 8%), as Alpaca and IBKR take them.
        default_trail_percent: Trailing stop used in baseline mode.
        max_trail_percent: Widest trailing stop.
        min_abnormal_pct: Reaction-day return minus the benchmark's, as a fraction.
        min_hold_ratio: Smallest share of the reaction-day gain held into the close.
        min_close_location: Smallest position of the close within the day's range.
        min_rel_volume: Smallest volume relative to the baseline.
        min_price: Lowest price accepted.
        min_dollar_volume: Lowest dollar volume, on consolidated (SIP) volume as backtests read it.
        live_volume_share: Paper/live bars are IEX's ~2-3% of consolidated volume: `min_dollar_volume` is scaled by this.
        volume_baseline_sessions: Sessions the relative volume is measured against.
        bars_lookback_sessions: Daily bars read per name: the 60-session run-up plus margin.
        news_limit: Articles per event symbol, read oldest first over the reaction session.
        event_lookback_days: Older SEC submission pages are read back to the cycle's date minus this.
        live_bar_delay_seconds: Paper/live wait after the close, so the daily bar is final: it is a SIP bar, read 15 minutes back.
        cancel_wait_seconds: How long a cancel is waited for.
        tool_budget_per_item: Tool calls per candidate or holding in one agent run (order tools and skip exempt).
        agent_temperature: Sampling temperature of the agent; None leaves the LLM server's default.
        max_consecutive_agent_failures: Agent failures in a row that abort a backtest.
        max_consecutive_hollow_scans: Scans in a row with mostly failed SEC loads that abort a backtest.
        sec_hollow_fraction: Share of failed SEC loads that makes a scan hollow.
        sec_hollow_min_failures: Fewest failed loads for a scan to count as hollow.
        reason_max_chars: A longer reason is cut before it is logged or kept as a thesis.
    """

    agent_enabled: bool = True  # False: baseline mode, every gated candidate is bought at default_trail_percent
    max_positions: int = 8
    max_holding_sessions: int = 10  # sessions from the entry fill through the review, both included
    min_trail_percent: float = 3.0  # trailing stop bounds, in percent (8 = 8%), as Alpaca and IBKR take them
    default_trail_percent: float = 8.0
    max_trail_percent: float = 15.0
    min_abnormal_pct: float = 0.03  # reaction-day return minus the benchmark's, as a fraction
    min_hold_ratio: float = 0.5
    min_close_location: float = 0.5
    min_rel_volume: float = 2.0
    min_price: float = 10.0
    min_dollar_volume: float = 20_000_000.0  # on consolidated (SIP) volume, as backtests read it
    live_volume_share: float = 0.03  # paper/live bars are IEX's ~2-3% of it: min_dollar_volume is scaled by this there
    volume_baseline_sessions: int = 20
    bars_lookback_sessions: int = 75  # daily bars read per name: the 60-session run-up plus margin
    news_limit: int = 50  # articles per event symbol, read oldest first over the reaction session
    event_lookback_days: int = 10  # older SEC submission pages are read back to the cycle's date minus this
    live_bar_delay_seconds: float = 1200.0  # paper/live wait after the close: the SIP daily bar is read 15 minutes back
    cancel_wait_seconds: float = 30.0
    tool_budget_per_item: int = 4  # tool calls per candidate or holding in one agent run (order tools and skip exempt)
    agent_temperature: float | None = 0.3
    max_consecutive_agent_failures: int = 3
    max_consecutive_hollow_scans: int = 3
    sec_hollow_fraction: float = 0.5
    sec_hollow_min_failures: int = 20
    reason_max_chars: int = 300  # a longer reason is cut before it is logged or kept as a thesis

    def __post_init__(self) -> None:
        """Validate the parameters.

        Raises:
            ValueError: Naming every parameter that is out of range.
        """
        floats = (
            self.min_trail_percent,
            self.default_trail_percent,
            self.max_trail_percent,
            self.min_abnormal_pct,
            self.min_hold_ratio,
            self.min_close_location,
            self.min_rel_volume,
            self.min_price,
            self.min_dollar_volume,
            self.live_volume_share,
            self.live_bar_delay_seconds,
            self.cancel_wait_seconds,
            self.sec_hollow_fraction,
        )
        problems = {
            "thresholds must be finite": not all(math.isfinite(value) for value in floats),
            "max_positions must be at least 1": self.max_positions < 1,
            "max_holding_sessions must be at least 1": self.max_holding_sessions < 1,
            "trail percents must satisfy 0 < min <= default <= max <= 100": not (0 < self.min_trail_percent <= self.default_trail_percent <= self.max_trail_percent <= 100),
            "min_hold_ratio must be in [0, 1]": not 0 <= self.min_hold_ratio <= 1,
            "min_close_location must be in [0, 1]": not 0 <= self.min_close_location <= 1,
            "min_rel_volume must be above 0": not self.min_rel_volume > 0,
            "min_price and min_dollar_volume must be at least 0": self.min_price < 0 or self.min_dollar_volume < 0,
            "live_volume_share must be in (0, 1]": not 0 < self.live_volume_share <= 1,
            "volume_baseline_sessions must be at least 2": self.volume_baseline_sessions < 2,
            "bars_lookback_sessions must exceed volume_baseline_sessions + 1": self.bars_lookback_sessions <= self.volume_baseline_sessions + 1,
            "news_limit must be at least 1": self.news_limit < 1,
            "event_lookback_days must be at least 0": self.event_lookback_days < 0,
            "live_bar_delay_seconds and cancel_wait_seconds must be at least 0": self.live_bar_delay_seconds < 0 or self.cancel_wait_seconds < 0,
            "tool_budget_per_item must be at least 1": self.tool_budget_per_item < 1,
            "agent_temperature must be None or in [0, 2]": self.agent_temperature is not None and not (math.isfinite(self.agent_temperature) and 0 <= self.agent_temperature <= 2),
            "max_consecutive_agent_failures and max_consecutive_hollow_scans must be at least 1": self.max_consecutive_agent_failures < 1 or self.max_consecutive_hollow_scans < 1,
            "sec_hollow_fraction must be in (0, 1]": not 0 < self.sec_hollow_fraction <= 1,
            "sec_hollow_min_failures must be at least 1": self.sec_hollow_min_failures < 1,
            "reason_max_chars must be at least 1": self.reason_max_chars < 1,
        }
        failed = [message for message, bad in problems.items() if bad]
        if failed:
            raise ValueError("DriftParams: " + "; ".join(failed))
