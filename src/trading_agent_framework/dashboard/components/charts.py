"""Plotly chart builders for the dashboard."""

from collections.abc import Sequence
from typing import Any, cast

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import plotly.io as pio
from plotly.subplots import make_subplots

from trading_agent_framework.dashboard.models import BenchmarkModel

# Dark template shared by every figure: plotly_dark with transparent backgrounds, so charts sit on
# the page's own background (cli.THEME_ARGS). go.layout.Template copies, plotly_dark is untouched.
GRID_COLOR = "#2a2e39"
ZERO_LINE_COLOR = "#4b5563"
CHART_TEMPLATE = go.layout.Template(pio.templates["plotly_dark"])
_template_layout: Any = CHART_TEMPLATE.layout
_template_layout.paper_bgcolor = "rgba(0,0,0,0)"
_template_layout.plot_bgcolor = "rgba(0,0,0,0)"
_template_layout.font.color = "#d1d4dc"
_template_layout.dragmode = False  # drag-to-zoom swallows a finger's swipe, so the page would not scroll; zoom stays in the toolbar
_template_layout.xaxis.gridcolor = GRID_COLOR
_template_layout.yaxis.gridcolor = GRID_COLOR

# Red -> dark neutral -> green, for signed values (a white midpoint glares on a dark page).
DIVERGING_SCALE = [[0.0, "#ef4444"], [0.5, "#1f2430"], [1.0, "#22c55e"]]
# One colour per series/model, readable on the dark background.
MODEL_COLORS = ["#22d3ee", "#f59e0b", "#a78bfa", "#22c55e", "#f472b6", "#60a5fa"]
# The market regime line every strategy charts (`core.regime.REGIME_LINE`): its own row on the Trades chart.
REGIME_PANE = "Regime"
REGIME_AXIS_LABELS = {1: "Bullish", 0: "Neutral", -1: "Bearish"}
REGIME_BAND_COLORS = {1: "#16a34a", 0: "#6b7280", -1: "#dc2626"}
_REGIME_LINE_COLOR = "#d1d4dc"
_REGIME_BAND_OPACITY = {1: 0.10, 2: 0.30}  # by row: faint behind the portfolio, stronger on the regime row
# Equity and drawdown charts are stacked: fixed (not auto-grown) left/right margins keep their plot areas, and so the
# regime row above and the drawdowns below, on the same x pixels.
_STACKED_MARGIN = dict(l=80, r=20, t=40, b=40)
_BENCHMARK_COLOR = "#f59e0b"  # the benchmark's dashed line on the equity and drawdown charts


def benchmark_equity(cumulative: dict[str, Any] | None, budget: float) -> dict[str, Any] | None:
    """The benchmark's equity curve had `budget` been invested in it on the run's first day.

    Args:
        cumulative: :func:`reader.load_cumulative_returns` output; its ``benchmark`` is the fractional cumulative return.
        budget: Starting capital in dollars.

    Returns:
        ``{"label", "dates", "values"}`` (values in dollars), or None when the run recorded no benchmark.
    """
    if not cumulative or cumulative.get("benchmark") is None:
        return None
    return {
        "label": cumulative.get("benchmark_symbol", "Benchmark"),
        "dates": list(cumulative["dates"]),
        "values": [budget * (1 + r) for r in cumulative["benchmark"]],
    }


def equity_curve_chart(
    equity: list[dict[str, Any]],
    breakdown: dict[str, Any] | None = None,
    title: str = "Equity Curve",
    indicators: dict[str, list[dict[str, Any]]] | None = None,
    benchmark: dict[str, Any] | None = None,
) -> go.Figure:
    """Build a cumulative equity curve chart.

    When *breakdown* is provided (from load_portfolio_breakdown), all data —
    portfolio value, cash, and assets — is sourced from equity.parquet for
    consistency.  Falls back to the indicator-based *equity* list otherwise.

    Args:
        equity: ``{"date", "value"}`` rows, used when there is no *breakdown*.
        breakdown: Output of load_portfolio_breakdown.
        title: Chart title.
        indicators: Optional :func:`load_indicator_lines` output; as in :func:`trades_chart` only the ``"Regime"``
            series is drawn, in its own row under the curve with one colored band per run.
        benchmark: Optional :func:`benchmark_equity` output, drawn as a dashed line on the same budget.
    """
    has_breakdown = bool(breakdown and breakdown.get("dates") and breakdown.get("portfolio_value"))

    if not has_breakdown and not equity:
        fig = go.Figure()
        fig.add_annotation(text="No equity data available", showarrow=False)
        fig.update_layout(title=title, template=CHART_TEMPLATE)
        return fig

    fig, regime, top = _figure_with_regime_row(indicators)

    if has_breakdown:
        breakdown = cast(dict[str, Any], breakdown)
        bd_dates = pd.to_datetime(breakdown["dates"])

        # Cash line (grey: red and green are kept for losses and gains)
        if breakdown.get("cash"):
            fig.add_trace(
                go.Scatter(
                    x=bd_dates,
                    y=breakdown["cash"],
                    mode="lines",
                    name="Cash",
                    line=dict(color="#6b7280", width=1.5),
                    hovertemplate="$%{y:,.0f}<extra>Cash</extra>",
                ),
                **top,
            )

        # Assets line (violet)
        if breakdown.get("assets"):
            fig.add_trace(
                go.Scatter(
                    x=bd_dates,
                    y=breakdown["assets"],
                    mode="lines",
                    name="Assets",
                    line=dict(color="#a78bfa", width=1.5),
                    hovertemplate="$%{y:,.0f}<extra>Assets</extra>",
                ),
                **top,
            )

        # Portfolio value line (sourced from equity.parquet, filled to zero)
        fig.add_trace(
            go.Scatter(
                x=bd_dates,
                y=breakdown["portfolio_value"],
                mode="lines",
                name="Portfolio Value",
                line=dict(color="#0891b2", width=2.5),
                fill="tozeroy",
                fillcolor="rgba(8, 145, 178, 0.1)",
                hovertemplate="$%{y:,.0f}<extra>Portfolio Value</extra>",
            ),
            **top,
        )
    else:
        # Fallback: load_equity_curve's own {"date", "value"} rows
        df = pd.DataFrame(equity)

        if "date" in df.columns and "value" in df.columns:
            fig.add_trace(
                go.Scatter(
                    x=df["date"],
                    y=df["value"],
                    mode="lines",
                    name="Portfolio Value",
                    line=dict(color="#0891b2", width=2.5),
                    fill="tozeroy",
                    fillcolor="rgba(8, 145, 178, 0.1)",
                    hovertemplate="$%{y:,.0f}<extra>Portfolio Value</extra>",
                ),
                **top,
            )

    # The regime may start before the run (warmup): pin the axis to the curve so the drawdown chart below can match it.
    curve_x = [pd.to_datetime(cast(Any, t).x) for t in fig.data]
    x_range = (min(x.min() for x in curve_x), max(x.max() for x in curve_x)) if curve_x else None

    if benchmark is not None:
        label = benchmark["label"]
        fig.add_trace(
            go.Scatter(
                x=pd.to_datetime(benchmark["dates"]),
                y=benchmark["values"],
                mode="lines",
                name=label,
                line=dict(color=_BENCHMARK_COLOR, width=1.5, dash="dash"),
                hovertemplate=f"$%{{y:,.0f}}<extra>{label}</extra>",
            ),
            **top,
        )

    if regime is not None:
        _add_regime_row(fig, regime, max(pd.Timestamp(regime["times"][-1]), x_range[1]) if x_range else pd.Timestamp(regime["times"][-1]))

    fig.update_layout(
        title=title,
        template=CHART_TEMPLATE,
        hovermode="x unified",
        margin=_STACKED_MARGIN,
        legend=dict(yanchor="top", y=0.99, xanchor="left", x=0.01),
    )
    _label_date_axis(fig, regime)
    if x_range:
        fig.update_xaxes(range=x_range)
    fig.update_yaxes(automargin=False)  # every row, the regime one included
    fig.update_yaxes(title_text="Portfolio Value ($)", **top)
    return fig


def _drawdown_pct(values: Any, budget: float | None) -> Any:
    """Percent below the running peak of `values` (0 at a new high, negative under it); the peak starts at `budget`."""
    running_max = np.maximum(np.maximum.accumulate(values), budget or 0)
    return (values - running_max) / running_max * 100


def drawdown_chart(equity: list[dict[str, Any]], title: str = "Drawdown", benchmark: dict[str, Any] | None = None, budget: float | None = None) -> go.Figure:
    """Build a drawdown chart from equity curve data.

    Args:
        equity: ``{"date", "value"}`` rows.
        title: Chart title.
        benchmark: Optional :func:`benchmark_equity` output; its own drawdown is overlaid as a dashed line.
        budget: Starting capital, the first peak of both lines (as in the Max Drawdown metric); omitted, each line's first value.
    """
    if not equity:
        fig = go.Figure()
        fig.add_annotation(text="No data available", showarrow=False)
        fig.update_layout(title=title, template=CHART_TEMPLATE)
        return fig

    df = pd.DataFrame(equity)

    if "value" not in df.columns:
        return go.Figure()

    values = cast(Any, df["value"].values)
    drawdown = _drawdown_pct(values, budget)

    x_vals = df["date"] if "date" in df.columns else list(range(len(drawdown)))
    fig = go.Figure()
    fig.add_trace(
        go.Scatter(
            x=x_vals,
            y=drawdown,
            mode="lines",
            name="Drawdown %",
            line=dict(color="#e74c3c", width=1),
            fill="tozeroy",
            fillcolor="rgba(231, 76, 60, 0.15)",
        )
    )
    if benchmark is not None:
        fig.add_trace(
            go.Scatter(
                x=benchmark["dates"],
                y=_drawdown_pct(np.asarray(benchmark["values"], dtype=float), budget),
                mode="lines",
                name=f"{benchmark['label']} Drawdown %",
                line=dict(color=_BENCHMARK_COLOR, width=1.5, dash="dash"),
            )
        )
    fig.update_layout(
        title=title,
        xaxis_title="Date",
        yaxis_title="Drawdown (%)",
        template=CHART_TEMPLATE,
        hovermode="x unified",
        margin=_STACKED_MARGIN,
        # Inside the plot, bottom left: the drawdown hangs from the top and is shallow early on.
        legend=dict(yanchor="bottom", y=0.01, xanchor="left", x=0.01),
    )
    fig.update_yaxes(tickformat=".1f", automargin=False)
    if "date" in df.columns:
        dates = pd.to_datetime(df["date"])
        fig.update_xaxes(range=(dates.min(), dates.max()))
    return fig


def monthly_returns_heatmap(equity: list[dict[str, Any]], title: str = "Monthly Returns", budget: float | None = None) -> go.Figure:
    """Build a monthly returns heatmap from equity curve data.

    Args:
        equity: ``{"date", "value"}`` rows.
        title: Chart title.
        budget: Starting capital, which the first month is measured from; omitted, that month is left out.
    """
    if not equity:
        fig = go.Figure()
        fig.add_annotation(text="Not enough data for heatmap", showarrow=False)
        return fig

    df = pd.DataFrame(equity)

    if "date" not in df.columns or "value" not in df.columns:
        return go.Figure()

    df["date"] = pd.to_datetime(df["date"])
    df = df.set_index("date").sort_index()
    monthly = df["value"].resample("ME").last()
    returns = (monthly / monthly.shift(fill_value=budget or None) - 1).dropna() * 100

    if returns.empty:
        fig = go.Figure()
        fig.add_annotation(text="Not enough monthly data", showarrow=False)
        return fig

    returns_df = returns.to_frame("return")
    returns_df["year"] = returns_df.index.year
    returns_df["month"] = returns_df.index.month
    pivot = returns_df.pivot_table(values="return", index="year", columns="month", aggfunc="sum")

    month_names = {1: "Jan", 2: "Feb", 3: "Mar", 4: "Apr", 5: "May", 6: "Jun", 7: "Jul", 8: "Aug", 9: "Sep", 10: "Oct", 11: "Nov", 12: "Dec"}
    pivot.columns = [month_names.get(c, str(c)) for c in pivot.columns]

    fig = go.Figure(
        data=go.Heatmap(
            z=pivot.values,
            x=list(pivot.columns),
            y=[str(y) for y in pivot.index],
            colorscale=DIVERGING_SCALE,
            zmid=0,
            text=[[f"{v:.1f}%" if not np.isnan(v) else "" for v in row] for row in pivot.values],
            texttemplate="%{text}",
            textfont={"size": 10},
            colorbar=dict(title="Return %"),
        )
    )
    fig.update_layout(
        title=title,
        template=CHART_TEMPLATE,
        xaxis_title="Month",
        yaxis_title="Year",
        margin=dict(l=40, r=20, t=40, b=40),
    )
    return fig


def returns_distribution(
    equity: list[dict[str, Any]],
    title: str = "Daily Returns",
    daily_returns: list[float] | None = None,
    daily_dates: pd.DatetimeIndex | None = None,
) -> go.Figure:
    """Build a daily returns time-series bar chart matching the tearsheet view.

    Each day's return is a bar (green if positive, red if negative) with the
    date on the X axis and percentage return on the Y axis.

    When *daily_returns* (list of percentage values) and *daily_dates* are
    provided they are used directly — this is the preferred path because the
    caller can source cash-flow-adjusted returns from equity.parquet's
    ``return`` column.  Otherwise falls back to computing ``pct_change()`` on
    the *equity* curve.
    """
    if daily_returns is not None and daily_dates is not None and len(daily_returns) > 0:
        daily_pct = pd.Series(daily_returns, index=daily_dates)
        daily_pct = daily_pct.dropna()
        if daily_pct.empty:
            fig = go.Figure()
            fig.add_annotation(text="Not enough data", showarrow=False)
            return fig
    elif not equity or len(equity) < 3:
        fig = go.Figure()
        fig.add_annotation(text="Not enough data", showarrow=False)
        return fig
    else:
        df = pd.DataFrame(equity)

        if "date" not in df.columns or "value" not in df.columns:
            return go.Figure()

        df["date"] = pd.to_datetime(df["date"])
        df = df.set_index("date").sort_index()
        daily_pct = df["value"].pct_change(fill_method=None).dropna() * 100

        if daily_pct.empty:
            return go.Figure()

    # Solid, saturated colors that pop on the dark background
    colors = ["#16a34a" if v >= 0 else "#dc2626" for v in daily_pct]

    fig = go.Figure()
    fig.add_trace(
        go.Bar(
            x=daily_pct.index,
            y=daily_pct.values,
            marker=dict(
                color=colors,
                line=dict(width=0),
            ),
            name="Daily Return",
            hovertemplate="%{x|%Y-%m-%d}<br>%{y:.2f}%<extra></extra>",
        )
    )

    # Zero reference line
    fig.add_hline(y=0, line_width=0.5, line_color=ZERO_LINE_COLOR)

    fig.update_layout(
        title=title,
        xaxis_title="Date",
        yaxis_title="Daily Return (%)",
        template=CHART_TEMPLATE,
        hovermode="x unified",
        margin=dict(l=40, r=20, t=40, b=40),
        bargap=0,
        showlegend=False,
    )
    fig.update_yaxes(tickformat=".2f")
    return fig


def monthly_returns_distribution(
    strategy_monthly: list[float],
    benchmark_monthly: list[float] | None = None,
    title: str = "Distribution of Monthly Returns",
    benchmark_label: str = "SPY",
) -> go.Figure:
    """Build a monthly returns distribution histogram matching the quantstats tearsheet.

    Uses density normalization (histnorm='probability density') and 20 bins
    to match the quantstats ``histogram()`` output.

    Args:
        strategy_monthly: Strategy monthly returns in percent (e.g. [2.5, -1.3, 3.1]).
        benchmark_monthly: Optional benchmark monthly returns in percent.
            Rendered as yellow bars + yellow KDE line.
        title: Chart title.
        benchmark_label: Ticker label for benchmark legend entries (e.g. "SPY", "QQQ").
    """
    s_series = pd.Series(strategy_monthly).dropna()
    bm_series = pd.Series(benchmark_monthly).dropna() if (benchmark_monthly and len(benchmark_monthly) > 0) else pd.Series([], dtype=float)

    if s_series.empty and bm_series.empty:
        fig = go.Figure()
        fig.add_annotation(text="Not enough monthly data", showarrow=False)
        return fig

    # Shared bin edges so strategy and benchmark bars use identical widths
    all_values = pd.concat([s_series, bm_series])
    bin_start = all_values.min()
    bin_end = all_values.max()
    # Expand range slightly so edge bars aren't flush against the axes
    pad = (bin_end - bin_start) * 0.05 if bin_end > bin_start else 1.0
    bin_start -= pad
    bin_end += pad
    bin_size = (bin_end - bin_start) / 20

    fig = go.Figure()

    # Strategy histogram — density mode, matching quantstats bins=20
    if not s_series.empty:
        fig.add_trace(
            go.Histogram(
                x=s_series,
                xbins=dict(start=bin_start, end=bin_end, size=bin_size),
                histnorm="probability density",
                name="Strategy",
                marker_color="#0891b2",
                opacity=0.7,
            )
        )
    mean = cast(float, s_series.mean()) if not s_series.empty else 0.0
    std = cast(float, s_series.std()) if not s_series.empty else 0.0

    # Benchmark — yellow bars + yellow KDE line
    if not bm_series.empty:
        fig.add_trace(
            go.Histogram(
                x=bm_series,
                xbins=dict(start=bin_start, end=bin_end, size=bin_size),
                histnorm="probability density",
                name=benchmark_label,
                marker_color="#eab308",
                opacity=0.5,
            )
        )
        # Yellow KDE line for benchmark
        bm_std = cast(float, bm_series.std())
        if bm_std > 0:
            bw = 1.06 * bm_std * len(bm_series) ** (-0.2)
            x_min = bm_series.min() - 3 * bw
            x_max = bm_series.max() + 3 * bw
            x_grid = np.linspace(x_min, x_max, 200)
            y_kde = np.zeros_like(x_grid)
            for xi in bm_series:
                y_kde += np.exp(-0.5 * ((x_grid - xi) / bw) ** 2)
            y_kde /= len(bm_series) * bw * np.sqrt(2 * np.pi)
            fig.add_trace(
                go.Scatter(
                    x=x_grid,
                    y=y_kde,
                    mode="lines",
                    name=f"{benchmark_label} KDE",
                    line=dict(color="#eab308", width=2),
                )
            )

    # Normal fit overlay on strategy (in density space)
    if std > 0:
        x_range = np.linspace(mean - 4 * std, mean + 4 * std, 200)
        y_fit = (1 / (std * np.sqrt(2 * np.pi))) * np.exp(-0.5 * ((x_range - mean) / std) ** 2)
        label = f"Normal fit (μ={mean:.2f}%, σ={std:.2f}%)"
        fig.add_trace(
            go.Scatter(
                x=x_range,
                y=y_fit,
                mode="lines",
                name=label,
                line=dict(color="#e74c3c", width=2, dash="dash"),
            )
        )

    # Zero reference line
    fig.add_vline(x=0, line_dash="dot", line_color=ZERO_LINE_COLOR, line_width=0.5)

    fig.update_layout(
        title=title,
        xaxis_title="Monthly Return (%)",
        yaxis_title="Density",
        template=CHART_TEMPLATE,
        bargap=0.05,
        barmode="overlay",
        margin=dict(l=40, r=20, t=40, b=40),
    )
    return fig


def cumulative_returns_chart(
    data: dict[str, Any],
    title: str = "Cumulative Returns vs Benchmark",
    indicators: dict[str, list[dict[str, Any]]] | None = None,
) -> go.Figure:
    """Build a cumulative returns comparison chart (strategy vs benchmark).

    Args:
        data: dict with keys 'dates' (list[str]), 'strategy' (list[float]),
              'benchmark' (list[float] or None), and optionally
              'benchmark_symbol' (str).  Values are fractional returns
              (0.10 = +10%).
        title: Chart title.
        indicators: Optional ``{plot_name: [series]}`` from :func:`load_indicator_lines`. As in :func:`trades_chart`
            only the ``"Regime"`` series is drawn, in its own row under the curves with one colored band per run.

    Returns a Plotly figure with both strategy and benchmark cumulative return lines.
    """
    if not data or not data.get("dates"):
        fig = go.Figure()
        fig.add_annotation(text="No cumulative return data available", showarrow=False)
        fig.update_layout(title=title, template=CHART_TEMPLATE)
        return fig

    dates = pd.to_datetime(data["dates"])
    strategy_pct = [v * 100 for v in data["strategy"]]
    benchmark = data.get("benchmark")

    fig, regime, top = _figure_with_regime_row(indicators)

    fig.add_trace(
        go.Scatter(
            x=dates,
            y=strategy_pct,
            mode="lines",
            name="Strategy",
            line=dict(color="#0891b2", width=2),
            hovertemplate="%{y:.1f}%<extra>Strategy</extra>",
        ),
        **top,
    )

    if benchmark is not None:
        bm_symbol = data.get("benchmark_symbol", "Benchmark")
        benchmark_pct = [v * 100 for v in benchmark]
        fig.add_trace(
            go.Scatter(
                x=dates,
                y=benchmark_pct,
                mode="lines",
                name=bm_symbol,
                line=dict(color="#eab308", width=1.5, dash="dash"),
                hovertemplate=f"%{{y:.1f}}%<extra>{bm_symbol}</extra>",
            ),
            **top,
        )

    # Zero reference line
    fig.add_hline(y=0, line_dash="dot", line_color=ZERO_LINE_COLOR, line_width=0.5, **top)

    if regime is not None:
        _add_regime_row(fig, regime, max(dates.max(), pd.Timestamp(regime["times"][-1])))

    fig.update_layout(
        title=title,
        template=CHART_TEMPLATE,
        hovermode="x unified",
        margin=dict(l=40, r=20, t=40, b=40),
        legend=dict(yanchor="top", y=0.99, xanchor="left", x=0.01),
    )
    _label_date_axis(fig, regime)
    fig.update_yaxes(title_text="Cumulative Return (%)", tickformat=".1f", **top)
    return fig


def _rolling_metric(
    dates: list[str],
    strategy_daily: list[float],
    benchmark_daily: list[float] | None,
    metric: str,
    window: int,
    title: str,
    y_label: str,
    benchmark_label: str = "SPY",
) -> go.Figure:
    """Shared helper for rolling-metric charts (volatility, Sharpe, Sortino).

    Args:
        dates: Daily date strings.
        strategy_daily: Strategy daily fractional returns (0.01 = +1%).
        benchmark_daily: Optional benchmark daily fractional returns.
        metric: One of 'volatility', 'sharpe', 'sortino'.
        window: Rolling window in trading days (126 ≈ 6 months).
        title: Chart title.
        y_label: Y-axis label.
        benchmark_label: Ticker label for benchmark legend (e.g. "SPY", "QQQ").
    """
    s = pd.Series(strategy_daily, index=pd.to_datetime(dates))
    ann = np.sqrt(252)
    b = b_ann_ret = b_rolling = cast(Any, None)  # only read under `if benchmark_daily`, where they are set

    if metric == "volatility":
        # Annualized rolling standard deviation, in percent
        s_rolling = s.rolling(window).std() * ann * 100
        if benchmark_daily:
            b = pd.Series(benchmark_daily, index=pd.to_datetime(dates))
            b_rolling = b.rolling(window).std() * ann * 100
    else:
        # Rolling annualized return
        s_ann_ret = cast(pd.Series, s.rolling(window).mean()) * 252
        if benchmark_daily:
            b = pd.Series(benchmark_daily, index=pd.to_datetime(dates))
            b_ann_ret = cast(pd.Series, b.rolling(window).mean()) * 252

        if metric == "sharpe":
            s_std = s.rolling(window).std() * ann
            s_rolling = s_ann_ret / s_std
            if benchmark_daily:
                b_std = b.rolling(window).std() * ann
                b_rolling = b_ann_ret / b_std
        else:  # sortino
            s_down = s.copy()
            s_down[s_down > 0] = 0
            s_down_std = s_down.rolling(window).std() * ann
            s_rolling = s_ann_ret / s_down_std
            if benchmark_daily:
                b_down = b.copy()
                b_down[b_down > 0] = 0
                b_down_std = b_down.rolling(window).std() * ann
                b_rolling = b_ann_ret / b_down_std

    # Trim NaN lead-in from rolling window
    s_rolling = s_rolling.dropna()
    if benchmark_daily:
        b_rolling = b_rolling.dropna()

    if s_rolling.empty:
        fig = go.Figure()
        fig.add_annotation(text="Not enough data for rolling window", showarrow=False)
        fig.update_layout(title=title, template=CHART_TEMPLATE)
        return fig

    fig = go.Figure()

    fig.add_trace(
        go.Scatter(
            x=s_rolling.index,
            y=s_rolling.values,
            mode="lines",
            name="Strategy",
            line=dict(color="#0891b2", width=2),
            hovertemplate="%{x|%Y-%m-%d}<br>%{y:.2f}<extra>Strategy</extra>",
        )
    )

    if benchmark_daily and not b_rolling.empty:
        fig.add_trace(
            go.Scatter(
                x=b_rolling.index,
                y=b_rolling.values,
                mode="lines",
                name=benchmark_label,
                line=dict(color="#eab308", width=1.5, dash="dash"),
                hovertemplate=f"%{{x|%Y-%m-%d}}<br>%{{y:.2f}}<extra>{benchmark_label}</extra>",
            )
        )

    fig.update_layout(
        title=title,
        xaxis_title="Date",
        yaxis_title=y_label,
        template=CHART_TEMPLATE,
        hovermode="x unified",
        margin=dict(l=40, r=20, t=40, b=40),
        legend=dict(yanchor="top", y=0.99, xanchor="left", x=0.01),
    )
    return fig


def rolling_volatility_chart(
    dates: list[str],
    strategy_daily: list[float],
    benchmark_daily: list[float] | None = None,
    window: int = 126,
    title: str = "Rolling Volatility (6M)",
    benchmark_label: str = "SPY",
) -> go.Figure:
    """Annualized rolling volatility over *window* trading days (6 months)."""
    return _rolling_metric(
        dates,
        strategy_daily,
        benchmark_daily,
        metric="volatility",
        window=window,
        title=title,
        y_label="Annualized Volatility (%)",
        benchmark_label=benchmark_label,
    )


def rolling_sharpe_chart(
    dates: list[str],
    strategy_daily: list[float],
    benchmark_daily: list[float] | None = None,
    window: int = 126,
    title: str = "Rolling Sharpe (6M)",
    benchmark_label: str = "SPY",
) -> go.Figure:
    """Annualized rolling Sharpe ratio over *window* trading days."""
    return _rolling_metric(
        dates,
        strategy_daily,
        benchmark_daily,
        metric="sharpe",
        window=window,
        title=title,
        y_label="Sharpe Ratio",
        benchmark_label=benchmark_label,
    )


def _figure_with_regime_row(indicators: dict[str, list[dict[str, Any]]] | None) -> tuple[go.Figure, dict[str, Any] | None, dict[str, Any]]:
    """An empty figure, the regime series to draw (naive times) and the row/col kwargs that address the curves' pane.

    With a regime the figure has two rows (curves above, regime below, shared x axis) and the kwargs are
    ``row=1, col=1``; without one it is a plain figure and the kwargs are empty (`row=None` addresses it as is).
    """
    regime = _find_regime(indicators)
    if regime is None:
        return go.Figure(), None, {}
    # The dates are naive session days; the regime times are tz-aware instants, which would not line up with them.
    regime = {**regime, "times": list(pd.to_datetime(regime["times"], utc=True).tz_localize(None))}
    fig = make_subplots(rows=2, cols=1, shared_xaxes=True, vertical_spacing=0.05, row_heights=[0.85, 0.15])
    return fig, regime, dict(row=1, col=1)


def _label_date_axis(fig: go.Figure, regime: dict[str, Any] | None) -> None:
    """Title the bottom x axis "Date" and make room for the regime row when there is one."""
    if regime is not None:
        fig.update_layout(height=450 + 140)
    fig.update_xaxes(hoverformat="%d-%m-%Y")  # else the unified hover title falls back to "Mon YYYY" on the shared axis
    fig.update_xaxes(title_text="Date", row=2 if regime is not None else None, col=1 if regime is not None else None)


def _regime_runs(times: Sequence[Any], values: Sequence[float], end: Any) -> list[tuple[Any, Any, int]]:
    """`(start, end, regime)` for each run of equal consecutive values; the last run ends at `end`."""
    runs: list[list[Any]] = []
    for time, value in zip(times, (int(round(v)) for v in values), strict=True):
        if runs and runs[-1][2] == value:
            continue
        if runs:
            runs[-1][1] = time
        runs.append([time, end, value])
    return [(start, stop, value) for start, stop, value in runs]


def _find_regime(indicators: dict[str, list[dict[str, Any]]] | None) -> dict[str, Any] | None:
    """The market regime series of :func:`load_indicator_lines`, or None; every other line is ignored."""
    return next((line for line in (indicators or {}).get(REGIME_PANE, []) if line["name"] == REGIME_PANE), None)


def _add_regime_row(fig: go.Figure, regime: dict[str, Any], chart_end: Any) -> None:
    """Draw the regime as a step line on row 2 of `fig`, and one band per run on rows 1 and 2.

    The last run is shaded up to `chart_end`, which must be comparable with the regime times.
    """
    regime_values = [int(round(v)) for v in regime["values"]]
    fig.add_trace(
        go.Scatter(
            x=regime["times"],
            y=regime_values,
            mode="lines",
            name=REGIME_PANE,
            line=dict(color=_REGIME_LINE_COLOR, width=1.5, shape="hv"),
            text=[REGIME_AXIS_LABELS.get(v, str(v)) for v in regime_values],
            hovertemplate="%{text}<extra>Regime</extra>",
            showlegend=False,
        ),
        row=2,
        col=1,
    )
    bands = [
        dict(
            type="rect",
            xref=f"x{row if row > 1 else ''}",
            yref=f"y{row if row > 1 else ''} domain",
            x0=start,
            x1=stop,
            y0=0,
            y1=1,
            fillcolor=REGIME_BAND_COLORS.get(value, REGIME_BAND_COLORS[0]),
            opacity=opacity,
            line_width=0,
            layer="below",
        )
        for start, stop, value in _regime_runs(regime["times"], regime["values"], chart_end)
        for row, opacity in _REGIME_BAND_OPACITY.items()
    ]
    # One update_layout for all bands: add_vrect re-processes the growing shapes tuple on every call (quadratic).
    # The existing shapes go first: a list given to update_layout merges element-wise over them (a zero line would be lost).
    fig.update_layout(shapes=[*fig.layout.shapes, *bands])
    fig.update_yaxes(
        range=[-1.3, 1.3],
        tickvals=[-1, 0, 1],
        ticktext=[REGIME_AXIS_LABELS[v] for v in (-1, 0, 1)],
        title_text=REGIME_PANE,
        row=2,
        col=1,
    )


def trades_chart(trades_data: dict[str, Any], title: str = "Trade Activity", indicators: dict[str, list[dict[str, Any]]] | None = None) -> go.Figure:
    """Build a trade activity chart with portfolio value curve and buy/sell markers.

    Args:
        trades_data: Dict with ``values`` (list of {time, portfolio_value})
            and ``trades`` (list of {time, side, symbol, qty, price, cost,
            portfolio_value}) from :func:`load_trades_curve`.
        title: Chart title.
        indicators: Optional ``{plot_name: [series]}`` from :func:`load_indicator_lines`. Only the ``"Regime"``
            series (market regime, -1/0/1) is drawn: right under the portfolio chart, sharing its time axis, as a
            step line with one colored band per regime run on both rows. Every other line in the file is ignored,
            so runs recorded before the regime existed (ADX / RSI / VIX panes) show no curve of theirs.
    """
    values = trades_data.get("values", [])
    trades = trades_data.get("trades", [])

    if not values and not trades:
        fig = go.Figure()
        fig.add_annotation(text="No trade data available", showarrow=False)
        fig.update_layout(title=title, template=CHART_TEMPLATE)
        return fig

    regime = _find_regime(indicators)
    row_heights = [0.85, 0.15] if regime is not None else [1.0]
    fig = make_subplots(rows=len(row_heights), cols=1, shared_xaxes=True, vertical_spacing=0.05, row_heights=row_heights)

    # ── Portfolio value line ──
    if values:
        v_times = [v["time"] for v in values]
        v_vals = [v["portfolio_value"] for v in values]
        fig.add_trace(
            go.Scatter(
                x=v_times,
                y=v_vals,
                mode="lines",
                name="Portfolio Value",
                line=dict(color="#0891b2", width=2),
                hovertemplate="$%{y:,.0f}<extra>Portfolio Value</extra>",
            ),
            row=1,
            col=1,
        )

    # ── Buy markers (green ▲) ──
    buys = [t for t in trades if t["side"] == "buy"]
    if buys:
        fig.add_trace(
            go.Scatter(
                x=[b["time"] for b in buys],
                y=[b["portfolio_value"] for b in buys],
                mode="markers",
                name="Buy",
                marker=dict(symbol="triangle-up", size=10, color="#16a34a", line=dict(width=1, color="#15803d")),
                hovertemplate=("<b>BUY</b> %{customdata[0]}<br>Qty: %{customdata[1]:.0f}<br>Price: $%{customdata[2]:,.2f}<br>Cost: $%{customdata[3]:,.2f}<br>Portfolio: $%{y:,.0f}<extra></extra>"),
                customdata=[(b["symbol"], b["qty"], b["price"], b["cost"]) for b in buys],
            ),
            row=1,
            col=1,
        )

    # ── Sell markers (red ▼) ──
    sells = [t for t in trades if t["side"] == "sell"]
    if sells:
        fig.add_trace(
            go.Scatter(
                x=[s["time"] for s in sells],
                y=[s["portfolio_value"] for s in sells],
                mode="markers",
                name="Sell",
                marker=dict(symbol="triangle-down", size=10, color="#dc2626", line=dict(width=1, color="#b91c1c")),
                hovertemplate=("<b>SELL</b> %{customdata[0]}<br>Qty: %{customdata[1]:.0f}<br>Price: $%{customdata[2]:,.2f}<br>Cost: $%{customdata[3]:,.2f}<br>Portfolio: $%{y:,.0f}<extra></extra>"),
                customdata=[(s["symbol"], s["qty"], s["price"], s["cost"]) for s in sells],
            ),
            row=1,
            col=1,
        )

    # ── Market regime: a step line on its own row, and one band per run on both rows ──
    if regime is not None:
        chart_end = max(pd.to_datetime([regime["times"][-1], *[v["time"] for v in values], *[t["time"] for t in trades]], utc=True))
        _add_regime_row(fig, regime, chart_end)

    fig.update_yaxes(title_text="Portfolio Value ($)", row=1, col=1)
    fig.update_xaxes(title_text="Date", row=len(row_heights), col=1)
    fig.update_layout(
        title=title,
        height=450 + (140 if regime is not None else 0),
        template=CHART_TEMPLATE,
        hovermode="closest",
        margin=dict(l=40, r=20, t=40, b=40),
        legend=dict(yanchor="top", y=0.99, xanchor="left", x=0.01),
    )
    return fig


_ALLOCATION_PARTS = (
    ("Stocks", "stocks_pct", "#16a34a"),
    ("SHV / IEF / GLD", "sleeve_pct", "#60a5fa"),
    ("Cash", "cash_pct", "#6b7280"),
)


def allocation_chart(rows: list[dict[str, Any]], title: str = "Allocation at the close") -> go.Figure:
    """One stacked area over the sessions: stocks, the SHV/IEF/GLD sleeve and cash as a share of equity, always 100% in all.

    Args:
        rows: :func:`reader.load_allocation` output.
        title: Chart title.
    """
    if not rows:
        fig = go.Figure()
        fig.add_annotation(text="No trade data available", showarrow=False)
        fig.update_layout(title=title, template=CHART_TEMPLATE)
        return fig
    fig = go.Figure(
        [
            go.Scatter(
                x=pd.to_datetime([row["date"] for row in rows]),
                y=[row[key] for row in rows],
                name=name,
                mode="lines",
                line=dict(color=color, width=0.5),
                stackgroup="allocation",  # one stack: the areas add up to the equity
                hovertemplate=f"%{{y:.1f}}%<extra>{name}</extra>",
            )
            for name, key, color in _ALLOCATION_PARTS
        ]
    )
    fig.update_layout(
        title=title,
        xaxis_title="Date",
        yaxis_title="Share of equity (%)",
        template=CHART_TEMPLATE,
        hovermode="x unified",
        margin=_STACKED_MARGIN,
        legend=dict(orientation="h", traceorder="normal", yanchor="bottom", y=1.02, xanchor="center", x=0.5),
    )
    fig.update_yaxes(range=[0, 100], ticksuffix="%", automargin=False)
    return fig


def signed_usd(value: float) -> str:
    """Format a signed dollar amount.

    Args:
        value: Amount in dollars.

    Returns:
        The amount with an explicit sign, thousands separators and cents, e.g. `+$1,234.50`.
    """
    return f"{'+' if value >= 0 else '-'}${abs(value):,.2f}"


def session_pnl_chart(rows: list[dict[str, Any]], title: str = "Realized P&L per session") -> go.Figure:
    """One point per session at the P&L realized by the positions sold in it (`reader.load_session_pnl`).

    The hover lists each position sold that session: its P&L in $ and %, quantity, sell price and average cost.
    """
    if not rows:
        fig = go.Figure()
        fig.add_annotation(text="No trade data available", showarrow=False)
        fig.update_layout(title=title, template=CHART_TEMPLATE)
        return fig

    hover = []
    for row in rows:
        lines = [f"<b>{row['date']}</b>", f"Session P&L: <b>{signed_usd(row['pnl'])}</b>"]
        for p in row["positions"]:
            pct = "" if p["pnl_pct"] is None else f" ({p['pnl_pct']:+.1f}%)"
            lines.append(f"{p['symbol']}: {signed_usd(p['pnl'])}{pct} — {p['qty']:g} @ ${p['sell_price']:,.2f} (cost ${p['avg_cost']:,.2f})")
        hover.append("<br>".join(lines))

    fig = go.Figure(
        go.Scatter(
            x=[row["date"] for row in rows],
            y=[row["pnl"] for row in rows],
            mode="lines+markers",
            line=dict(color="#0891b2", width=1.5),
            marker=dict(size=8, color=["#16a34a" if row["pnl"] >= 0 else "#dc2626" for row in rows]),
            hovertext=hover,
            hoverinfo="text",
        )
    )
    fig.add_hline(y=0, line_dash="dot", line_color="#6b7280")
    fig.update_layout(
        title=title,
        xaxis_title="Date",
        yaxis_title="Realized P&L ($)",
        template=CHART_TEMPLATE,
        showlegend=False,
        hovermode="closest",
        margin=dict(l=40, r=20, t=40, b=40),
    )
    return fig


def _sign_colors(values: Sequence[float]) -> list[str]:
    return ["#16a34a" if value >= 0 else "#dc2626" for value in values]


def account_pnl_chart(days: list[dict[str, Any]], title: str = "P&L per day") -> go.Figure:
    """One point per trading day (`pnl.daily_account_pnl`) joined by a line: that day's P&L, i.e. the P&L realized by its sales plus the move of the open positions' P&L since the previous close.

    Markers are green for a gain, red for
    a loss; the hover gives the realized part and the open P&L level at the close.
    A light purple area behind the line fills the open P&L level at each close.
    """
    if not days:
        fig = go.Figure()
        fig.add_annotation(text="No trade data available", showarrow=False)
        fig.update_layout(title=title, template=CHART_TEMPLATE)
        return fig

    changes = [day["change"] for day in days]
    dates = [day["date"] for day in days]
    fig = go.Figure(
        go.Scatter(
            x=dates,
            y=[day["unrealized"] for day in days],
            name="Open P&L",
            mode="lines",
            line=dict(color="#a78bfa", width=1),
            fill="tozeroy",
            fillcolor="rgba(167, 139, 250, 0.35)",
            hoverinfo="skip",  # the day line's hover already gives the open P&L
        )
    )
    fig.add_trace(
        go.Scatter(
            x=dates,
            y=changes,
            name="Day",
            mode="lines+markers",
            line=dict(color="#9ca3af", width=2),
            marker=dict(color=_sign_colors(changes), size=9),
            customdata=[[day["realized"], day["unrealized"]] for day in days],
            hovertemplate="%{x}<br>Day: %{y:$,.2f}<br>Realized: %{customdata[0]:$,.2f}<br>Open P&L at close: %{customdata[1]:$,.2f}<extra></extra>",
        )
    )
    fig.add_hline(y=0, line_dash="dot", line_color="#6b7280")
    fig.update_layout(
        title=title,
        xaxis_title="Date",
        yaxis_title="P&L ($)",
        template=CHART_TEMPLATE,
        showlegend=False,
        margin=dict(l=40, r=20, t=60, b=40),
    )
    fig.update_xaxes(type="category")  # trading days only: no empty weekend gaps
    return fig


STRATEGY_COLOR = "#0891b2"  # cyan, the strategy line of every backtest chart
BENCHMARK_COLOR = "#eab308"  # the benchmark line of every backtest chart


def account_returns_chart(rows: list[dict[str, Any]], benchmark_label: str = "SPY", title: str = "Daily return vs benchmark") -> go.Figure:
    """The strategy's and the benchmark's move against the day before, in percent (`pnl.daily_returns_pct` rows), one line each in the backtest colours.

    The last known value of each line is written at its end, in the line's colour;
    a day without a base is a gap.
    """
    if not any(row[key] is not None for row in rows for key in ("strategy", "benchmark")):
        fig = go.Figure()
        fig.add_annotation(text="No return data available", showarrow=False)
        fig.update_layout(title=title, template=CHART_TEMPLATE)
        return fig

    series = [("Strategy", "strategy", STRATEGY_COLOR, dict(width=2)), (benchmark_label, "benchmark", BENCHMARK_COLOR, dict(width=1.5, dash="dash"))]
    ends = {key: max((i for i, row in enumerate(rows) if row[key] is not None), default=None) for _, key, _, _ in series}
    last = {key: rows[i][key] if i is not None else float("-inf") for key, i in ends.items()}
    fig = go.Figure()
    for name, key, color, line in series:
        values = [row[key] for row in rows]
        # The two labels end the plot side by side: the higher value's sits above its point, the other below, so they never overlap.
        higher = last[key] >= max(last.values())
        fig.add_trace(
            go.Scatter(
                x=[row["date"] for row in rows],
                y=values,
                name=name,
                mode="lines+markers+text",
                line=dict(color=color, **line),
                marker=dict(size=6, color=color),
                text=[f"{name} {value:+.2f}%" if i == ends[key] else "" for i, value in enumerate(values)],
                textposition="top left" if higher else "bottom left",
                textfont=dict(color=color, size=13),
                cliponaxis=False,
                connectgaps=False,
                hovertemplate=f"%{{y:+.2f}}%<extra>{name}</extra>",
            )
        )
    fig.add_hline(y=0, line_dash="dot", line_color=ZERO_LINE_COLOR, line_width=0.5)
    fig.update_layout(
        title=title,
        xaxis_title="Date",
        yaxis_title="Change vs the day before (%)",
        template=CHART_TEMPLATE,
        hovermode="x unified",
        margin=dict(l=40, r=20, t=60, b=40),
        legend=dict(yanchor="top", y=0.99, xanchor="left", x=0.01),
    )
    fig.update_xaxes(type="category")  # trading days only: no empty weekend gaps
    fig.update_yaxes(ticksuffix="%", tickformat="+.1f")
    return fig


def rolling_sortino_chart(
    dates: list[str],
    strategy_daily: list[float],
    benchmark_daily: list[float] | None = None,
    window: int = 126,
    title: str = "Rolling Sortino (6M)",
    benchmark_label: str = "SPY",
) -> go.Figure:
    """Annualized rolling Sortino ratio over *window* trading days."""
    return _rolling_metric(
        dates,
        strategy_daily,
        benchmark_daily,
        metric="sortino",
        window=window,
        title=title,
        y_label="Sortino Ratio",
        benchmark_label=benchmark_label,
    )


def agent_calls_chart(calls: pd.DataFrame, title: str = "Agent calls") -> go.Figure:
    """Latency (seconds) and total tokens of every model call, over the time each call was made.

    `calls` is `reader.load_agent_calls`'s frame. A call whose server reported no token usage has a
    NaN `total_tokens`, so it shows as a gap rather than as a zero-token call.
    """
    if calls.empty:
        fig = go.Figure()
        fig.add_annotation(text="No data available", showarrow=False)
        fig.update_layout(title=title, template=CHART_TEMPLATE)
        return fig

    fig = make_subplots(rows=2, cols=1, shared_xaxes=True, vertical_spacing=0.08, subplot_titles=("Latency per call", "Total tokens per call"))
    hover = calls["agent"].tolist()
    fig.add_trace(
        go.Bar(x=calls["ts"], y=calls["latency_ms"] / 1000, text=hover, name="Latency (s)", marker_color="#0891b2"),
        row=1,
        col=1,
    )
    fig.add_trace(
        go.Bar(x=calls["ts"], y=calls["total_tokens"], text=hover, name="Total tokens", marker_color="#6366f1"),
        row=2,
        col=1,
    )
    fig.update_layout(
        title=title,
        template=CHART_TEMPLATE,
        showlegend=False,
        hovermode="x unified",
        margin=dict(l=40, r=20, t=60, b=40),
    )
    fig.update_yaxes(title_text="seconds", row=1, col=1)
    fig.update_yaxes(title_text="tokens", row=2, col=1)
    return fig


# --- vLLM benchmark (Models tab) ---------------------------------------------------------------

# Mean partial score, 0-100: red (bad) -> amber -> green (good).
SCORE_SCALE = [[0.0, "#ef4444"], [0.5, "#f59e0b"], [1.0, "#22c55e"]]


def _pct(value: float | None) -> float | None:
    return None if value is None else round(value * 100, 4)


def benchmark_category_chart(models: Sequence[BenchmarkModel], categories: Sequence[str], title: str = "Scores by category") -> go.Figure:
    """Grouped horizontal bars: one group per category, one bar (trace) per model."""
    labels = [category.capitalize() for category in categories]
    fig = go.Figure()
    for i, model in enumerate(models):
        fig.add_trace(
            go.Bar(
                y=labels,
                x=[_pct(model.categories.get(category)) for category in categories],
                name=model.display_name,
                orientation="h",
                marker_color=MODEL_COLORS[i % len(MODEL_COLORS)],
                hovertemplate="%{y}: %{x:.0f}%<extra>" + model.display_name + "</extra>",
            )
        )
    fig.update_layout(
        title=title,
        template=CHART_TEMPLATE,
        barmode="group",
        xaxis=dict(title="Score (%)", range=[0, 100]),
        yaxis=dict(autorange="reversed"),
        legend=dict(orientation="h", y=-0.35, yanchor="top"),  # under the x-axis title, one long model name per line
        height=460,
    )
    return fig


def benchmark_speed_quality_chart(models: Sequence[BenchmarkModel], title: str = "Quality vs speed") -> go.Figure:
    """One point per model, named in the legend: median run time (log x) against overall score."""
    fig = go.Figure()
    scores = []
    for i, model in enumerate(models):
        if model.median_run_s is None or model.overall is None:
            continue
        scores.append(cast(float, _pct(model.overall)))
        fig.add_trace(
            go.Scatter(
                x=[model.median_run_s],
                y=[scores[-1]],
                mode="markers",
                name=model.display_name,
                marker=dict(size=14, color=MODEL_COLORS[i % len(MODEL_COLORS)]),
                hovertemplate="median run %{x:.1f} s<br>overall %{y:.0f}%<extra>" + model.display_name + "</extra>",
            )
        )
    lowest = min(75, min(scores, default=80) - 5)  # zoomed on the usual scores, never cutting a weak model off
    fig.update_layout(
        title=title,
        template=CHART_TEMPLATE,
        xaxis=dict(title="Median run time (s, log scale)", type="log"),
        yaxis=dict(title="Overall score (%)", range=[lowest, 102]),
        showlegend=True,
        legend=dict(orientation="h", y=-0.35, yanchor="top"),  # under the x-axis title, one long model name per line
        height=460,
    )
    return fig


def benchmark_scenario_heatmap(
    models: Sequence[BenchmarkModel],
    scenarios: Sequence[str],
    title: str = "Per-scenario results (passed/runs; colour = mean partial score)",
) -> go.Figure:
    """Rows = scenarios (meta order, so grouped by category), columns = models."""
    z: list[list[float | None]] = []
    text: list[list[str]] = []
    for scenario_id in scenarios:
        scores = [model.scenarios.get(scenario_id) for model in models]
        z.append([None if s is None else _pct(s.mean_partial) for s in scores])
        text.append(["—" if s is None else f"{s.passed}/{s.runs}" for s in scores])
    fig = go.Figure(
        go.Heatmap(
            z=z,
            x=[model.display_name for model in models],
            y=list(scenarios),
            text=text,
            texttemplate="%{text}",
            colorscale=SCORE_SCALE,
            zmin=0,
            zmax=100,
            xgap=2,
            ygap=2,
            colorbar=dict(title="Mean partial %"),
            hovertemplate="%{y}<br>%{x}<br>%{text} passed, mean partial %{z:.0f}%<extra></extra>",
        )
    )
    fig.update_layout(
        title=title,
        template=CHART_TEMPLATE,
        yaxis=dict(autorange="reversed"),
        height=max(300, 28 * len(scenarios) + 120),
    )
    return fig
