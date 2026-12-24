from __future__ import annotations

from trading_agent_framework.dashboard.components.charts import BENCHMARK_COLOR, CHART_TEMPLATE, STRATEGY_COLOR, account_returns_chart

ROWS = [
    {"date": "2026-10-12", "strategy": 2.0, "benchmark": 1.0},
    {"date": "2026-10-13", "strategy": -0.5, "benchmark": 0.25},
]


def test_one_line_per_series_in_the_backtest_colours() -> None:
    strategy, spy = account_returns_chart(ROWS).data

    assert (strategy.line.color, spy.line.color) == (STRATEGY_COLOR, BENCHMARK_COLOR) == ("#0891b2", "#eab308")
    assert list(strategy.y) == [2.0, -0.5] and list(spy.y) == [1.0, 0.25]
    assert list(strategy.x) == ["2026-10-12", "2026-10-13"]


def test_the_legend_gives_the_last_value_of_each_line() -> None:
    # Not at the end of the line: on a phone the text covers the lines, or takes a third of the width beside them.
    strategy, spy = account_returns_chart(ROWS).data

    assert (strategy.name, spy.name) == ("Strategy, last day -0.50%", "SPY, last day +0.25%")


def test_the_legend_is_above_the_plot_not_over_the_lines() -> None:
    legend = account_returns_chart(ROWS).layout.template.layout.legend
    title = account_returns_chart(ROWS).layout.template.layout.title
    assert (title.yanchor, title.y) == ("top", 0.98)  # at the very top: a two-line legend needs the rest of the margin

    assert legend.orientation == "h" and legend.y > 1


def test_the_plot_keeps_the_width_of_a_phone() -> None:
    assert account_returns_chart(ROWS).layout.margin.r <= 20


def test_a_day_without_a_value_is_a_gap_and_the_legend_gives_the_last_known_value() -> None:
    rows = [{"date": "2026-10-12", "strategy": 1.5, "benchmark": 0.5}, {"date": "2026-10-13", "strategy": None, "benchmark": 0.75}]

    strategy, spy = account_returns_chart(rows).data

    assert spy.connectgaps is False
    assert (strategy.name, spy.name) == ("Strategy, last day +1.50%", "SPY, last day +0.75%")


def test_a_series_without_any_value_keeps_its_plain_name() -> None:
    assert account_returns_chart([{"date": "2026-10-12", "strategy": 1.5, "benchmark": None}]).data[1].name == "SPY"


def test_the_benchmark_label_is_the_one_given() -> None:
    assert account_returns_chart(ROWS, "QQQ").data[1].name == "QQQ, last day +0.25%"


def test_the_chart_uses_the_dark_template() -> None:
    assert account_returns_chart(ROWS).layout.template == CHART_TEMPLATE


def test_no_row_or_no_value_shows_the_no_data_annotation() -> None:
    for rows in ([], [{"date": "2026-10-12", "strategy": None, "benchmark": None}]):
        fig = account_returns_chart(rows)

        assert fig.data == ()
        assert fig.layout.annotations[0].text == "No return data available"
