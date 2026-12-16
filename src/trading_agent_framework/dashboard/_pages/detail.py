"""Page 2: Run Detail — full metrics and charts for a single run."""

from collections.abc import Sequence
from datetime import date

import pandas as pd
import streamlit as st

from trading_agent_framework.dashboard.components.charts import (
    agent_calls_chart,
    allocation_chart,
    benchmark_equity,
    cumulative_returns_chart,
    drawdown_chart,
    equity_curve_chart,
    monthly_returns_distribution,
    monthly_returns_heatmap,
    returns_distribution,
    rolling_sharpe_chart,
    rolling_sortino_chart,
    rolling_volatility_chart,
    session_pnl_chart,
    trades_chart,
)
from trading_agent_framework.dashboard.components.metric_cards import render_header_card, render_metric_card
from trading_agent_framework.dashboard.components.tables import SHARPE_HELP, SORTINO_HELP, render_reviews_table
from trading_agent_framework.dashboard.reader import (
    load_agent_calls,
    load_allocation,
    load_cumulative_returns,
    load_indicator_lines,
    load_parameters,
    load_portfolio_breakdown,
    load_run,
    load_session_pnl,
    load_trades_curve,
    load_yearly_returns,
    yahoo_sleeve_closes,
)
from trading_agent_framework.dashboard.reviews_reader import has_reviews
from trading_agent_framework.utils.errors import YahooDataError


@st.cache_data(show_spinner="Fetching the SHV/IEF/GLD closes from Yahoo...", ttl="1h", max_entries=16)
def _sleeve_closes(symbols: Sequence[str], first: date, last: date) -> dict[str, pd.Series]:
    """Cached `reader.yahoo_sleeve_closes`: the run's sleeve prices do not change while one is being read."""
    return yahoo_sleeve_closes(symbols, first, last)


BETA_HELP = (
    "Sensitivity and volatility relative to the market:\n"
    "• Beta of 1.0: the asset moves as much as the market.\n"
    "• Beta of 1.5: the asset is 50% more volatile than the market "
    "(if the market rises 10%, the asset rises 15%).\n"
    "• Beta of 0.5: the asset is half as volatile as the market."
)
CORRELATION_HELP = "Tendency to move in the same direction:\n• +1: they always move in the same direction.\n• 0: no linear relationship.\n• -1: they move in strictly opposite directions."


def page_detail():
    """Run detail page: all metrics and charts for one run."""
    with st.container(key="detail_page_marker"):  # CSS hook for the top padding (theme.py)
        st.title("Run Detail")

    if "detail_ref" not in st.session_state:
        st.warning("No run selected. Go back to Scorecard.")
        if st.button("← Back to Scorecard"):
            st.session_state.current_page = "Scorecard"
            st.rerun()
        return

    ref = st.session_state.detail_ref
    if st.button("← Back to Scorecard"):
        st.session_state.current_page = "Scorecard"
        st.rerun()

    with st.spinner(f"Loading {ref.strategy_name} / {ref.run_ts}..."):
        run = load_run(ref)

    if run is None or run.metrics is None:
        st.error("Failed to load run data.")
        return

    m = run.metrics
    s = run.settings

    # Build an equity list for charts that derive from portfolio_value
    # (drawdown, heatmap, daily returns), sourced from equity.parquet via
    # load_portfolio_breakdown.
    breakdown = load_portfolio_breakdown(ref)
    bpv: list[dict] = []
    if breakdown:
        bpv = [{"date": d, "value": v} for d, v in zip(breakdown["dates"], breakdown["portfolio_value"], strict=False)]

    # Load cumulative returns once — used by rolling-metric charts (Charts tab)
    # and the Returns tab.
    cum_ret = load_cumulative_returns(ref)
    # The market regime rows of the Charts, Trades and Returns tabs.
    indicators = load_indicator_lines(ref)

    period_start = s.backtesting_start.strftime("%Y-%m-%d") if s and s.backtesting_start else "?"
    period_end = s.backtesting_end.strftime("%Y-%m-%d") if s and s.backtesting_end else "?"
    model = next((agent["model"] for agent in (s.agents.values() if s else []) if agent.get("model")), "")
    if not model and s and s.parameters:
        for key, val in s.parameters.items():
            if "model" in key.lower() and isinstance(val, str):
                model = val
                break

    render_header_card(
        strategy_name=ref.strategy_name,
        run_ts=ref.run_ts,
        mode=ref.mode,
        budget=s.budget if s else 0,
        period_start=period_start,
        period_end=period_end,
        model=model,
        data_source=s.backtesting_data_sources if s else "",
        backtest_time=s.backtest_time_seconds if s else 0,
        parameters=s.parameters if s else None,
    )

    # The Agents tab exists only for a run that wrote a reviews.jsonl (the agent strategies).
    labels = ["Performance Metrics", "Charts", "Trades", "Returns", "Parameters"]
    if has_reviews(ref):
        labels.insert(4, "Agents")
    tabs = st.tabs(labels)
    tab1, tab2, tab3, tab4, tab5 = tabs[:4] + tabs[-1:]  # pyright: ignore[reportOperatorIssue]

    with tab1:
        # A run without a benchmark series has no *_benchmark keys; MetricSet would fill them with 0.0, a false SPY line.
        has_spy = "total_return_benchmark" in m.model_fields_set

        def spy(value: float) -> float | None:
            return value if has_spy else None

        st.subheader("Returns")
        cols = st.columns(2)
        with cols[0]:
            render_metric_card("Total Return", m.total_return_strategy, spy=spy(m.total_return_benchmark))
        with cols[1]:
            render_metric_card("CAGR", m.cagr_strategy, spy=spy(m.cagr_benchmark))

        st.subheader("Risk-Adjusted")
        cols = st.columns(4)
        with cols[0]:
            render_metric_card("Sharpe", m.sharpe_strategy, is_pct=False, help=SHARPE_HELP, spy=spy(m.sharpe_benchmark))
        with cols[1]:
            render_metric_card("Sortino", m.sortino_strategy, is_pct=False, help=SORTINO_HELP, spy=spy(m.sortino_benchmark))
        with cols[2]:
            render_metric_card("Calmar", m.calmar_strategy, is_pct=False, spy=spy(m.calmar_benchmark))
        with cols[3]:
            render_metric_card("Omega", m.omega_strategy, is_pct=False, spy=spy(m.omega_benchmark))

        st.subheader("Risk")
        cols = st.columns(4)
        with cols[0]:
            render_metric_card("Max DD", m.max_drawdown_strategy, spy=spy(m.max_drawdown_benchmark))
        with cols[1]:
            render_metric_card("Volatility", m.volatility_strategy, spy=spy(m.volatility_benchmark))
        with cols[2]:
            render_metric_card("Avg DD", m.avg_drawdown_strategy, spy=spy(m.avg_drawdown_benchmark))
        with cols[3]:
            render_metric_card("Longest DD Days", m.longest_dd_days_strategy, fmt=".0f", is_pct=False, spy=spy(m.longest_dd_days_benchmark))

        st.subheader("Win / Loss")
        cols = st.columns(4)
        with cols[0]:
            render_metric_card("Win Days %", m.win_days_pct_strategy, spy=spy(m.win_days_pct_benchmark))
        with cols[1]:
            render_metric_card("Win Month %", m.win_month_pct_strategy, spy=spy(m.win_month_pct_benchmark))
        with cols[2]:
            render_metric_card("Skew", m.skew_strategy, fmt=".2f", is_pct=False, spy=spy(m.skew_benchmark))
        with cols[3]:
            render_metric_card("Kurtosis", m.kurtosis_strategy, fmt=".2f", is_pct=False, spy=spy(m.kurtosis_benchmark))

        st.subheader("Correlation")
        cols = st.columns(4)
        with cols[0]:
            render_metric_card("Beta", m.beta, fmt=".2f", is_pct=False, help=BETA_HELP)
        with cols[1]:
            render_metric_card("Alpha", m.alpha, fmt=".4f", is_pct=False)
        with cols[2]:
            render_metric_card("Correlation", m.correlation, fmt=".4f", is_pct=False, help=CORRELATION_HELP)
        with cols[3]:
            render_metric_card("Treynor", m.treynor_ratio, fmt=".2f", is_pct=False)

        with st.expander("All Metrics (raw JSON)"):
            st.json(m.raw)

    with tab2:
        st.subheader("Equity Curve")
        spy_equity = benchmark_equity(cum_ret, s.budget if s else 10000.0)
        st.plotly_chart(equity_curve_chart(run.equity_curve, breakdown=breakdown, indicators=indicators, benchmark=spy_equity), width="stretch")
        st.subheader("Drawdown")
        st.plotly_chart(drawdown_chart(bpv or run.equity_curve, benchmark=spy_equity, budget=s.budget if s else None), width="stretch")

        # Rolling metric charts — use daily returns from load_cumulative_returns
        if cum_ret and cum_ret.get("strategy_daily_returns"):
            sd = cum_ret["strategy_daily_returns"]
            bd = cum_ret.get("benchmark_daily_returns") or []
            dates = cum_ret["dates"]
            bm_label = cum_ret.get("benchmark_symbol", "SPY")

            st.subheader("Rolling Volatility (6M)")
            st.plotly_chart(rolling_volatility_chart(dates, sd, bd if bd else None, benchmark_label=bm_label), width="stretch")

            st.subheader("Rolling Sharpe (6M)")
            st.plotly_chart(rolling_sharpe_chart(dates, sd, bd if bd else None, benchmark_label=bm_label), width="stretch")

            st.subheader("Rolling Sortino (6M)")
            st.plotly_chart(rolling_sortino_chart(dates, sd, bd if bd else None, benchmark_label=bm_label), width="stretch")

            if cum_ret.get("benchmark_source"):
                st.caption(f"Benchmark data ({bm_label}): {cum_ret['benchmark_source']}")

    with tab3:
        st.subheader("Trade Activity")
        budget = s.budget if s else 10000.0
        trades_data = load_trades_curve(ref, budget)
        if trades_data and trades_data.get("trades"):
            st.plotly_chart(trades_chart(trades_data, indicators=indicators), width="stretch")
            n_buys = sum(1 for t in trades_data["trades"] if t["side"] == "buy")
            n_sells = sum(1 for t in trades_data["trades"] if t["side"] == "sell")
            st.caption(f"{len(trades_data['trades'])} trades — {n_buys} buys, {n_sells} sells")
            session_pnl = load_session_pnl(ref)
            if session_pnl:
                st.subheader("Realized P&L per session")
                st.plotly_chart(session_pnl_chart(session_pnl), width="stretch")
                st.caption("Each point is the P&L realized by the positions sold during that session, net of fees, against their average cost. Hover a point for the detail of each position sold.")
            try:
                allocation = load_allocation(ref, _sleeve_closes)
            except YahooDataError as exc:
                allocation = None
                st.warning(f"Allocation unavailable: Yahoo could not price the SHV/IEF/GLD sleeve ({exc}).")
            if allocation:
                st.subheader("Allocation at the close")
                st.plotly_chart(allocation_chart(allocation), width="stretch")
                st.caption(
                    "Share of equity at each session's close: stocks, the SHV/IEF/GLD sleeve and cash, always 100% together. "
                    "Positions are at market value from the ledger; the sleeve's share is priced with Yahoo's closes and capped at the ledger's positions."
                )
        else:
            st.info("No trade data available for this run.")

    with tab4:
        st.subheader("Cumulative Returns vs Benchmark")
        if cum_ret:
            st.plotly_chart(cumulative_returns_chart(cum_ret, indicators=indicators), width="stretch")
            bs = cum_ret.get("benchmark_source", "")
            bm_label = cum_ret.get("benchmark_symbol", "SPY")
            if bs:
                st.caption(f"Benchmark data ({bm_label}): {bs}")
        else:
            st.info("No cumulative return data available (missing equity.parquet).")

        st.subheader("Monthly Returns Heatmap")
        st.caption(
            "Monthly returns are computed from `portfolio_value at end of month M / portfolio_value at end of month M-1 − 1`; the first month is measured from the budget.\n\n"
            "Cash flow are accounted for, so monthly returns are not simply the sum of daily returns."
        )
        st.plotly_chart(monthly_returns_heatmap(bpv or run.equity_curve, budget=s.budget if s else None), width="stretch")

        st.subheader("Distribution of Monthly Returns")
        st.caption(
            "Monthly returns are computed from `portfolio_value at end of month M / portfolio_value at end of month M-1 − 1`, cash flow adjusted.\n\n"
            "The monthly returns are displayed as a histogram per buckets and density."
        )
        # Use pre-computed monthly returns from load_cumulative_returns —
        # these compound daily returns per month, matching quantstats exactly.
        strategy_monthly: list[float] = []
        benchmark_monthly: list[float] | None = None
        if cum_ret:
            strategy_monthly = cum_ret.get("strategy_monthly") or []
            benchmark_monthly = cum_ret.get("benchmark_monthly")
        bm_label = cum_ret.get("benchmark_symbol", "SPY") if cum_ret else "SPY"

        st.plotly_chart(
            monthly_returns_distribution(strategy_monthly, benchmark_monthly=benchmark_monthly, benchmark_label=bm_label),
            width="stretch",
        )

        st.subheader("Daily Returns")
        if cum_ret and cum_ret.get("strategy_daily_returns"):
            daily_returns_pct = [v * 100 for v in cum_ret["strategy_daily_returns"]]
            daily_dates = pd.to_datetime(cum_ret["dates"])
            st.plotly_chart(returns_distribution([], daily_returns=daily_returns_pct, daily_dates=daily_dates), width="stretch")
        else:
            st.plotly_chart(returns_distribution(bpv or run.equity_curve), width="stretch")

        st.subheader("Yearly Returns vs Benchmark")
        yearly = load_yearly_returns(ref)
        if yearly:
            yearly_df = pd.DataFrame(yearly)
            yearly_df["strategy"] = yearly_df["strategy"].apply(lambda x: f"{x * 100:.2f}%")
            yearly_df["benchmark"] = yearly_df["benchmark"].apply(lambda x: f"{x * 100:.2f}%" if x is not None else "—")
            yearly_df["won"] = yearly_df["won"].apply(lambda x: "✅" if x else "❌")
            st.dataframe(
                yearly_df.rename(
                    columns={
                        "year": "Year",
                        "strategy": "Strategy Return",
                        "benchmark": "Benchmark Return",
                        "won": "Beat Benchmark",
                    }
                ),
                width="stretch",
                hide_index=True,
            )
        else:
            st.info("No yearly return data available.")

    if len(tabs) == 6:
        with tabs[4]:
            render_reviews_table(ref)

    with tab5:
        st.subheader("Parameters Used")
        params = load_parameters(ref)
        if params:
            from itertools import groupby

            for section, group in groupby(params, key=lambda r: r[0]):
                group_rows = [(p, v) for _, p, v in group]
                group_df = pd.DataFrame(group_rows, columns=["Parameter", "Value"])
                st.caption(f"**{section}**")
                st.dataframe(
                    group_df,
                    width="stretch",
                    hide_index=True,
                    column_config={
                        "Parameter": st.column_config.TextColumn("Parameter", width="medium"),
                        "Value": st.column_config.TextColumn("Value", width="large"),
                    },
                )
        else:
            st.info("No parameters available.")

        if s and s.agents:
            st.subheader("Agent calls")
            calls = load_agent_calls(ref)
            if calls is None:
                st.caption("No per-call data: llm_stats.sqlite was deleted, a newer backtest replaced it, or no call was saved.")
            else:
                st.plotly_chart(agent_calls_chart(calls), width="stretch")
                st.dataframe(calls, width="stretch", hide_index=True)
