from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pandas as pd
import pytest
from streamlit.testing.v1 import AppTest

SPY_YELLOW = "#eab308"
AMBER = "#f59e0b"  # too close to it for a run line


def _page_script(run_dirs: list[str]) -> None:
    import streamlit as st

    from trading_agent_framework.dashboard._pages.side_by_side import page_side_by_side
    from trading_agent_framework.dashboard.models import RunRef

    st.session_state.compare_refs = [RunRef.from_path(d) for d in run_dirs]
    page_side_by_side()


def _write_run(root: Path, strategy: str, budget: float, benchmark_returns: list[float] | None, stamp: str = "2026-06-22_194053") -> str:
    """A run directory with one session per benchmark return (two flat sessions without a benchmark)."""
    run_dir = root / "logs" / strategy / "backtesting" / f"{stamp}_backtesting"
    run_dir.mkdir(parents=True)
    (run_dir / "metrics.json").write_text("{}", encoding="utf-8")
    (run_dir / "settings.json").write_text(json.dumps({"budget": budget}), encoding="utf-8")
    sessions = len(benchmark_returns) if benchmark_returns else 2
    columns: dict[str, Any] = {"portfolio_value": budget, "cash": budget, "positions_value": 0.0, "return": 0.0}
    if benchmark_returns:
        columns |= {"benchmark_return": benchmark_returns, "benchmark_close": 500.0}
    pd.DataFrame(columns, index=pd.date_range("2026-09-01", periods=sessions)).to_parquet(run_dir / "equity.parquet")
    return str(run_dir)


def _traces(run_dirs: list[str]) -> tuple[list[dict[str, Any]], list[str]]:
    at = AppTest.from_function(_page_script, args=(run_dirs,), default_timeout=30).run()
    assert not at.exception
    figure = json.loads(at.get("plotly_chart")[0].proto.spec)
    return figure["data"], [c.value for c in at.caption]


def test_overlays_one_dashed_spy_line_from_the_longest_run(tmp_path: Path) -> None:
    short = _write_run(tmp_path, "alpha", 5000.0, [0.0, 0.5])
    long = _write_run(tmp_path, "beta", 1000.0, [0.0, 0.10, -0.50])

    traces, captions = _traces([short, long])

    assert [t["name"] for t in traces] == ["alpha (2026-06-22 194053)", "beta (2026-06-22 194053)", "SPY"]
    spy = traces[-1]
    assert spy["line"]["dash"] == "dash" and spy["line"]["color"] == SPY_YELLOW
    # beta's budget grown by its cumulative benchmark return: 1000, 1000 * 1.1, 1000 * 1.1 * 0.5
    assert spy["y"] == pytest.approx([1000.0, 1100.0, 550.0])
    assert not {t["line"]["color"] for t in traces[:-1]} & {SPY_YELLOW, AMBER}
    assert any("beta (2026-06-22 194053)" in c and "SPY" in c for c in captions)


def _metrics_table(run_dirs: list[str]) -> pd.DataFrame:
    at = AppTest.from_function(_page_script, args=(run_dirs,), default_timeout=30).run()
    assert not at.exception
    return at.dataframe[0].value


def test_metrics_table_gets_a_spy_column_when_a_run_recorded_a_benchmark(tmp_path: Path) -> None:
    run = _write_run(tmp_path, "alpha", 1000.0, [0.0, 0.1])
    (Path(run) / "metrics.json").write_text(json.dumps({"cagr_strategy": 0.5, "cagr_benchmark": 0.25, "total_return_benchmark": 0.1}), encoding="utf-8")

    table = _metrics_table([run])

    assert table.columns[-1] == "SPY"
    assert table.iloc[0].tolist() == ["Run date", "2026-06-22", "as in alpha (2026-06-22 194053)"]
    assert table.iloc[1].tolist() == ["Run time", "194053", ""]
    assert table.loc[table["Metric"] == "CAGR%"].iloc[0, 1:].tolist() == ["50.00%", "25.00%"]
    assert table["Metric"].tolist()[2:] == ["CAGR%", "Sharpe", "Sortino", "Max DD%", "Volatility%", "Win Days%", "Calmar", "Omega"]


def test_metrics_table_has_no_spy_column_without_a_benchmark(tmp_path: Path) -> None:
    assert "SPY" not in _metrics_table([_write_run(tmp_path, "alpha", 1000.0, None)]).columns


def test_the_run_names_are_under_the_plot_not_beside_it(tmp_path: Path) -> None:
    at = AppTest.from_function(_page_script, args=([_write_run(tmp_path, "alpha", 1000.0, None)],), default_timeout=30).run()

    legend = json.loads(at.get("plotly_chart")[0].proto.spec)["layout"]["legend"]
    assert legend["orientation"] == "h" and -0.2 < legend["y"] < 0  # a share of a tall plot: more leaves a gap


def test_two_runs_of_one_strategy_on_the_same_day_can_be_told_apart(tmp_path: Path) -> None:
    runs = [_write_run(tmp_path, "alpha", 1000.0, None, stamp) for stamp in ("2026-06-22_194053", "2026-06-22_201500")]
    for run, cagr in zip(runs, (0.1, 0.2), strict=True):
        (Path(run) / "metrics.json").write_text(json.dumps({"cagr_strategy": cagr}), encoding="utf-8")

    at = AppTest.from_function(_page_script, args=(runs,), default_timeout=30).run()
    assert not at.exception
    table = at.dataframe[0].value

    assert len(table.columns) == 3
    assert table.iloc[1].tolist() == ["Run time", "194053", "201500"]  # both headers show the strategy's name only
    assert [t["name"] for t in json.loads(at.get("plotly_chart")[0].proto.spec)["data"]] == ["alpha (2026-06-22 194053)", "alpha (2026-06-22 201500)"]
    assert "- **CAGR%**: alpha (2026-06-22 201500): 0.200" in at.markdown[-1].value
    assert table.loc[table["Metric"] == "CAGR%"].iloc[0, 1:].tolist() == ["10.00%", "20.00%"]


def test_without_a_recorded_benchmark_there_is_no_spy_line(tmp_path: Path) -> None:
    traces, captions = _traces([_write_run(tmp_path, "alpha", 1000.0, None)])

    assert [t["name"] for t in traces] == ["alpha (2026-06-22 194053)"]
    assert not any("SPY" in c for c in captions)
