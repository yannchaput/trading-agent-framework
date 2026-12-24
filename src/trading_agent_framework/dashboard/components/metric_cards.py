"""Metric KPI card components."""

from contextlib import AbstractContextManager
from html import escape

import streamlit as st


def format_value(value: float | str, fmt: str, is_pct: bool) -> str:
    """Format a card value: a percentage or a plain number, strings untouched."""
    if not isinstance(value, (int, float)):
        return str(value)
    spec = fmt or (".1f" if is_pct else ".2f")
    return f"{value * 100:{spec}}%" if is_pct else f"{value:{spec}}"


def card_grid(columns: int) -> AbstractContextManager[object]:
    """A row of `columns` metric cards on a desktop, wrapping to two per row on a phone. Use as a context manager."""
    return st.grid(columns, min_column_width=140)


def render_metric_card(
    label: str,
    value: float | str,
    fmt: str = ".2f",
    is_pct: bool = True,
    tone: str | None = None,
    help: str | None = None,
    spy: float | None = None,
    detail: str | None = None,
) -> None:
    """Render a single KPI metric card. Use inside `card_grid()`.

    `detail` adds a small plain line under the value, for text too long to sit in the value (a model name).

    `spy` adds the same metric for SPY under the value, in small italics, formatted like the value.

    `tone` ("positive"/"negative") overrides the colour, which otherwise follows the sign of a numeric value.
    `help` adds an ⓘ next to the label, which shows that text on hover and, for a touch screen, on tap.
    """
    display = format_value(value, fmt, is_pct)
    css_class = ""
    if isinstance(value, (int, float)):
        css_class = "positive" if value >= 0 else "negative"

    if tone is not None:
        css_class = tone

    # &#10; keeps the tooltip's line breaks without a real newline: a blank line would end the HTML block below.
    tip = escape(help, quote=True).replace("\n", "&#10;") if help else ""
    hint = f' <details class="help"><summary title="{tip}">ⓘ</summary>{tip}</details>' if help else ""

    spy_line = f'<div class="spy">SPY {format_value(spy, fmt, is_pct)}</div>' if spy is not None else ""

    detail_line = f'<div class="detail">{escape(detail)}</div>' if detail is not None else ""

    # One line without blank lines: Markdown ends an HTML block at a blank line.
    st.markdown(
        f'<div class="metric-card"><div class="label">{label}{hint}</div><div class="value {css_class}">{display}</div>{detail_line}{spy_line}</div>',
        unsafe_allow_html=True,
    )


def _universe_label(parameters: dict | None) -> str:
    universe = (parameters or {}).get("universe")
    if isinstance(universe, dict) and universe.get("mode") in ("point_in_time", "all_stocks_point_in_time"):
        return f"as it stood on each date (delisted stocks {'included' if 'dead' in universe else 'missing'})"
    return "today's list"


def format_duration(seconds: float) -> str:
    """A duration as `11h 49m`, or `11m 49s` under an hour (run header, scorecard, benchmark header)."""
    minutes, secs = divmod(int(seconds), 60)
    hours, minutes = divmod(minutes, 60)
    return f"{hours}h {minutes:02d}m" if hours else f"{minutes}m {secs}s"


def render_header_card(
    strategy_name: str,
    run_ts: str,
    mode: str,
    budget: float,
    period_start: str,
    period_end: str,
    model: str = "",
    data_source: str = "",
    backtest_time: float = 0.0,
    parameters: dict | None = None,
) -> None:
    """Render a run detail header card with metadata.

    `parameters` is the run's settings.json `parameters`; its `universe.mode == "point_in_time"` (cross_momentum and
    bull_bear backtests) selects the Universe line, anything else is today's list.
    """
    with card_grid(4):
        with st.container():
            st.markdown(f"**Strategy:** {strategy_name}")
            st.markdown(f"**Run:** {run_ts}")
        with st.container():
            st.markdown(f"**Period:** {period_start} → {period_end}")
            st.markdown(f"**Budget:** ${budget:,.0f}")
        with st.container():
            st.markdown(f"**Mode:** {mode}")
            st.markdown(f"**Data:** {data_source}")
        with st.container():
            if model:
                st.markdown(f"**Model:** `{model}`")
            if backtest_time > 0:
                st.markdown(f"**Time:** {format_duration(backtest_time)}")
    st.markdown(f"**Universe:** {_universe_label(parameters)}")  # full width: too long for a column
    st.divider()
