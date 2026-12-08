"""Page 3: Side-by-Side Comparison."""

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from trading_agent_framework.dashboard.components.charts import (
    BENCHMARK_COLOR,
    CHART_TEMPLATE,
    MODEL_COLORS,
    benchmark_equity,
)
from trading_agent_framework.dashboard.reader import load_cumulative_returns, load_portfolio_breakdown, load_run


def page_side_by_side():
    """Side-by-side comparison of selected runs."""
    st.title("Side-by-Side Comparison")

    if "compare_refs" not in st.session_state or not st.session_state.compare_refs:
        st.warning("No runs selected for comparison.")
        if st.button("← Back to Scorecard"):
            st.session_state.current_page = "Scorecard"
            st.rerun()
        return

    refs = st.session_state.compare_refs
    if st.button("← Back to Scorecard"):
        st.session_state.current_page = "Scorecard"
        st.rerun()

    runs = []
    for ref in refs:
        with st.spinner(f"Loading {ref.strategy_name}..."):
            run = load_run(ref)
            if run and run.metrics:
                runs.append(run)

    if not runs:
        st.error("Failed to load any of the selected runs.")
        return

    # Unified equity curve — uses equity.parquet (same source as Detail page)
    st.subheader("Equity Curves Overlay")
    colors = [c for c in MODEL_COLORS if c != "#f59e0b"]  # amber reads as the benchmark's yellow
    fig = go.Figure()
    benchmarks = []  # (benchmark curve, label of the run it comes from, that run)
    for i, run in enumerate(runs):
        breakdown = load_portfolio_breakdown(run.ref)
        if breakdown and breakdown.get("dates") and breakdown.get("portfolio_value"):
            dates = pd.to_datetime(breakdown["dates"])
            values = breakdown["portfolio_value"]
        elif run.equity_curve:
            df = pd.DataFrame(run.equity_curve)
            dates = df["date"]
            values = df["value"]
        else:
            continue

        label = f"{run.ref.strategy_name} ({run.ref.run_ts[:10]})"
        benchmark = benchmark_equity(load_cumulative_returns(run.ref), run.settings.budget if run.settings else 10000.0)
        if benchmark:
            benchmarks.append((benchmark, label, run))
        fig.add_trace(
            go.Scatter(
                x=dates,
                y=values,
                mode="lines",
                name=label,
                line=dict(color=colors[i % len(colors)], width=2),
            )
        )
    # One benchmark line, from the run covering the most sessions: runs may differ in window and budget.
    benchmark, benchmark_run, spy_run = max(benchmarks, key=lambda b: len(b[0]["dates"]), default=(None, "", None))
    if benchmark:
        fig.add_trace(
            go.Scatter(
                x=pd.to_datetime(benchmark["dates"]),
                y=benchmark["values"],
                mode="lines",
                name=benchmark["label"],
                line=dict(color=BENCHMARK_COLOR, width=1.5, dash="dash"),
            )
        )
    fig.update_layout(
        title="Equity Curves Overlay",
        xaxis_title="Date",
        yaxis_title="Portfolio Value ($)",
        template=CHART_TEMPLATE,
        hovermode="x unified",
        margin=dict(l=40, r=20, t=40, b=40),
        height=650,
    )
    st.plotly_chart(fig, width="stretch")
    if benchmark:
        st.caption(f"{benchmark['label']} uses the starting budget and dates of {benchmark_run}.")

    # Metric comparison
    st.subheader("Key Metrics Comparison")
    metrics_spec = [
        ("CAGR%", "cagr_strategy", True),
        ("Sharpe", "sharpe_strategy", False),
        ("Sortino", "sortino_strategy", False),
        ("Max DD%", "max_drawdown_strategy", True),
        ("Volatility%", "volatility_strategy", True),
        ("Win Days%", "win_days_pct_strategy", True),
        ("Calmar", "calmar_strategy", False),
        ("Omega", "omega_strategy", False),
    ]

    # A run without a benchmark series has no *_benchmark keys; MetricSet would fill them with 0.0, a false SPY column.
    spy_metrics = spy_run.metrics if spy_run and "total_return_benchmark" in spy_run.metrics.model_fields_set else None
    cols = st.columns(len(runs) + 1 + (spy_metrics is not None))
    with cols[0]:
        st.markdown("**Metric**")
        st.caption("Run date")
        for label, _, _ in metrics_spec:
            st.markdown(f"*{label}*")

    for i, run in enumerate(runs):
        with cols[i + 1]:
            st.markdown(f"**{run.ref.strategy_name}**")
            st.caption(run.ref.run_ts[:10])
            for _label, attr, is_pct in metrics_spec:
                val = getattr(run.metrics, attr, 0)
                if is_pct:
                    st.markdown(f"{val * 100:.2f}%")
                else:
                    st.markdown(f"{val:.2f}")

    if spy_metrics is not None and benchmark:
        with cols[-1]:
            st.markdown(f"**{benchmark['label']}**")
            st.caption(f"as in {benchmark_run}")
            for _label, attr, is_pct in metrics_spec:
                val = getattr(spy_metrics, attr.replace("_strategy", "_benchmark"), 0)
                st.markdown(f"{val * 100:.2f}%" if is_pct else f"{val:.2f}")

    # Winner summary
    st.subheader("Winner Summary")
    summaries = []
    for label, attr, _ in metrics_spec:
        best = max(runs, key=lambda r, a=attr: getattr(r.metrics, a, -999))
        best_val = getattr(best.metrics, attr, 0)
        summaries.append(f"- **{label}**: {best.ref.strategy_name} - {best.ref.run_ts[:10]} ({best_val:.3f})")
    st.markdown("\n".join(summaries))
