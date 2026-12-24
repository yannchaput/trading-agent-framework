from __future__ import annotations

import json
from datetime import date
from pathlib import Path

import pytest
import streamlit as st
from streamlit.testing.v1 import AppTest

from trading_agent_framework.dashboard import account_reader, janus_reader
from trading_agent_framework.dashboard.janus_reader import JanusRow
from trading_agent_framework.dashboard.pnl import AccountPnl, ReturnBases

PNL = AccountPnl(
    days=[
        {"date": "2026-10-12", "realized": 0.0, "unrealized": 20.0, "change": 20.0},
        {"date": "2026-10-13", "realized": 5.0, "unrealized": 30.0, "change": 15.0},
    ],
    realized_total=5.0,
    unrealized_now=30.0,
    broker_unrealized=30.0,
    positions=[],
    mismatches=[],
    unmatched_sales={},
    unpriced=[],
)
BASES = ReturnBases(
    equity={date(2026, 10, 9): 1000.0, date(2026, 10, 12): 1020.0},
    benchmark={date(2026, 10, 9): 100.0, date(2026, 10, 12): 101.0, date(2026, 10, 13): 100.5},
)
ROWS = [
    JanusRow(strategy="alpha", budget=1000.0, value=1035.0, cash=500.0, return_pct=3.5, max_drawdown_pct=-1.2),
    JanusRow(strategy="beta", budget=500.0, value=500.0, cash=500.0, return_pct=0.0, max_drawdown_pct=0.0),
]


def _janus_script() -> None:
    # Serialized by AppTest.from_function: must be self-contained.
    from trading_agent_framework.dashboard._pages.janus import page_janus

    page_janus()


@pytest.fixture
def root(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    (tmp_path / "env").mkdir()
    monkeypatch.setattr(account_reader, "default_env_dir", lambda: tmp_path / "env")
    monkeypatch.setattr(account_reader, "load_strategy_pnl", lambda *args: pytest.fail("the Janus tab draws the returns from the overview's P&L"))
    monkeypatch.setattr(account_reader, "load_strategy_return_bases", lambda strategy, mode, env_dir, first_day, today, pnl: BASES)
    st.cache_data.clear()
    return tmp_path


def test_page_janus_renders_rows(root: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    janus = root / "data" / "janus"
    janus.mkdir(parents=True)
    (janus / "janus_config-live.json").write_text(json.dumps({"strategies": [{"name": "alpha", "budget": 1000}, {"name": "beta", "budget": 500}]}))
    calls: list[tuple[str, Path]] = []

    def overview(mode: str, project_root: Path, today: date) -> tuple[float, float, list[tuple[JanusRow, AccountPnl]]]:
        calls.append((mode, project_root))
        return 2000.0, 35.0, [(row, PNL) for row in ROWS]

    monkeypatch.setattr(janus_reader, "janus_overview", overview)

    at = AppTest.from_function(_janus_script, default_timeout=30)
    at.run()

    assert not at.exception
    assert calls == [("live", root)]
    table = at.dataframe[0].value
    assert list(table.columns) == ["strategy", "return_pct", "value", "max_drawdown_pct", "budget", "cash"]
    assert table["strategy"].tolist() == ["alpha", "beta", "Unallocated cash"]
    assert table["value"].tolist() == [1035.0, 500.0, 465.0]  # the account's 2000 minus the slices' 1535, so the column adds up to the account value
    assert table.loc[2, ["budget", "cash", "return_pct", "max_drawdown_pct"]].isna().all()  # nothing but a value to a row that is not a slice
    page_text = " ".join(md.value for md in at.markdown)
    assert "$2,000.00" in page_text and "Total P&L" in page_text and "+$35.00" in page_text
    assert "width" not in json.loads(at.dataframe[0].proto.columns)["strategy"]  # sized to its longest name: a cut one looks like another
    assert [heading.value for heading in at.subheader] == ["alpha", "beta"]
    assert len(at.get("plotly_chart")) == 2  # one returns line vs SPY per slice, none for the unallocated row


def test_page_janus_unallocated_row_keeps_a_negative_difference(root: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    janus = root / "data" / "janus"
    janus.mkdir(parents=True)
    (janus / "janus_config-live.json").write_text(json.dumps({"strategies": [{"name": "alpha", "budget": 1000}, {"name": "beta", "budget": 500}]}))
    # The account and the ledger price the same shares from different sources: 0.26 of noise must show, not be hidden or clipped.
    monkeypatch.setattr(janus_reader, "janus_overview", lambda *args: (1534.74, 35.0, [(row, PNL) for row in ROWS]))

    at = AppTest.from_function(_janus_script, default_timeout=30)
    at.run()

    assert not at.exception
    assert at.dataframe[0].value["value"].tolist() == [1035.0, 500.0, -0.26]


def test_page_janus_with_a_broken_config_shows_the_error(root: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    janus = root / "data" / "janus"
    janus.mkdir(parents=True)
    (janus / "janus_config-live.json").write_text('{"strategies": [{"name": "alpha", "budget": 1000},]}')  # trailing comma
    monkeypatch.setattr(janus_reader, "janus_overview", lambda *args: pytest.fail("a broken config reads no account"))

    at = AppTest.from_function(_janus_script, default_timeout=30)
    at.run()

    assert not at.exception
    assert len(at.error) == 1 and "Janus config" in at.error[0].value


def test_page_janus_without_config(root: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(janus_reader, "janus_overview", lambda *args: pytest.fail("no config, no account read"))

    at = AppTest.from_function(_janus_script, default_timeout=30)
    at.run()

    assert not at.exception
    assert [info.value for info in at.info] == ["No Janus config for live"]


def test_page_janus_sidebar_has_refresh_and_window_over_all_slices(root: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    janus = root / "data" / "janus"
    janus.mkdir(parents=True)
    (janus / "janus_config-live.json").write_text(json.dumps({"strategies": [{"name": "alpha", "budget": 1000}, {"name": "beta", "budget": 500}]}))
    monkeypatch.setattr(janus_reader, "janus_overview", lambda *args: (2000.0, 35.0, [(row, PNL) for row in ROWS]))

    at = AppTest.from_function(_janus_script, default_timeout=30)
    at.run()

    assert not at.exception
    assert [b.label for b in at.sidebar.button] == ["Refresh"]
    assert [d.label for d in at.sidebar.date_input] == ["Start date", "End date"]
    assert at.sidebar.date_input[0].value == date(2026, 10, 12) and at.sidebar.date_input[1].value == date(2026, 10, 13)
