"""Page 3: Side-by-Side Comparison."""

from collections.abc import Sequence

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from trading_agent_framework.dashboard.components.charts import (
    BENCHMARK_COLOR,
    CHART_TEMPLATE,
    LEGEND_BELOW,
    MODEL_COLORS,
    benchmark_equity,
)
from trading_agent_framework.dashboard.components.metric_cards import format_value
from trading_agent_framework.dashboard.models import MetricSet, Run
from trading_agent_framework.dashboard.reader import load_cumulative_returns, load_portfolio_breakdown, load_run

# (label, MetricSet field, shown as a percentage)
METRICS = [
    ("CAGR%", "cagr_strategy", True),
    ("Sharpe", "sharpe_strategy", False),
    ("Sortino", "sortino_strategy", False),
    ("Max DD%", "max_drawdown_strategy", True),
    ("Volatility%", "volatility_strategy", True),
    ("Win Days%", "win_days_pct_strategy", True),
    ("Calmar", "calmar_strategy", False),
    ("Omega", "omega_strategy", False),
]


def _run_label(run: Run) -> str:
    """The strategy and the run's date and time, as the Scorecard writes them: two runs of one strategy can share a day."""
    return f"{run.ref.strategy_name} ({run.ref.run_ts.replace('_', ' ')})"


def _metrics_frame(runs: Sequence[Run], spy_metrics: MetricSet | None, benchmark_label: str, benchmark_run: str) -> pd.DataFrame:
    """One row per metric (after the run's date and time) and one column per run, then the benchmark's when `spy_metrics` is given."""

    def cells(metrics: MetricSet | None, suffix: str) -> list[str]:
        return [format_value(getattr(metrics, field.replace("_strategy", suffix), 0), ".2f", is_pct) for _, field, is_pct in METRICS]

    table = {"Metric": ["Run date", "Run time", *(label for label, _, _ in METRICS)]}
    for run in runs:
        table[_run_label(run)] = [run.ref.run_ts[:10], run.ref.run_ts[11:], *cells(run.metrics, "_strategy")]
    if spy_metrics is not None:
        table[benchmark_label] = [f"as in {benchmark_run}", "", *cells(spy_metrics, "_benchmark")]
    return pd.DataFrame(table)


def page_side_by_side():
    """Side-by-side comparison of selected runs."""
    st.title("Side-by-Side Comparison")

    if "compare_refs" not in st.session_state or not st.session_state.compare_refs:
        st.warning("No runs selected for comparison.")
        return

    refs = st.session_state.compare_refs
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

        label = _run_label(run)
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
        legend={**LEGEND_BELOW, "y": -0.15},  # closer: the offset is a share of the plot, taller here
        height=650,
    )
    st.plotly_chart(fig, width="stretch")
    if benchmark:
        st.caption(f"{benchmark['label']} uses the starting budget and dates of {benchmark_run}.")

    # Metric comparison
    st.subheader("Key Metrics Comparison")
    # A run without a benchmark series has no *_benchmark keys; MetricSet would fill them with 0.0, a false SPY column.
    spy_metrics = spy_run.metrics if spy_run and "total_return_benchmark" in spy_run.metrics.model_fields_set else None
    table = _metrics_frame(runs, spy_metrics, benchmark["label"] if benchmark else "", benchmark_run)
    names = {column: st.column_config.TextColumn(run.ref.strategy_name) for column, run in zip(table.columns[1:], runs, strict=False)}  # SPY keeps its own
    st.dataframe(table, hide_index=True, width="stretch", column_config={"Metric": st.column_config.TextColumn(pinned=True), **names})

    # Winner summary
    st.subheader("Winner Summary")
    summaries = []
    for label, attr, _ in METRICS:
        best = max(runs, key=lambda r, a=attr: getattr(r.metrics, a, -999))
        best_val = getattr(best.metrics, attr, 0)
        summaries.append(f"- **{label}**: {_run_label(best)}: {best_val:.3f}")
    st.markdown("\n".join(summaries))
