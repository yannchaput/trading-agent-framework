from __future__ import annotations

import json
from datetime import UTC, datetime
from decimal import Decimal
from pathlib import Path

import pytest
from streamlit.testing.v1 import AppTest
from tests.backtesting.dashboard_contract import METRIC_SET_FIELDS

from trading_agent_framework.backtesting import report
from trading_agent_framework.backtesting.ledger import EquitySample, FillRecord, IndicatorLine, Ledger
from trading_agent_framework.dashboard import account_reader
from trading_agent_framework.dashboard.models import RunRef
from trading_agent_framework.entities.enums import OrderSide, OrderType

NOW = datetime(2026, 1, 5, 21, tzinfo=UTC)
LATER = datetime(2026, 1, 6, 21, tzinfo=UTC)


def _build_full_run(base: Path) -> Path:
    run_dir = base / "momentum" / "backtesting" / "2026-01-05_210000_backtesting"
    run_dir.mkdir(parents=True)

    ledger = Ledger()
    ledger.record_equity(EquitySample(time=NOW, portfolio_value=Decimal(10000), cash=Decimal(10000), positions_value=Decimal(0)))
    ledger.record_equity(EquitySample(time=LATER, portfolio_value=Decimal(10500), cash=Decimal(500), positions_value=Decimal(10000)))
    ledger.record_fill(
        FillRecord(
            time=LATER,
            identifier="abc",
            symbol="AAPL",
            side=OrderSide.BUY,
            order_type=OrderType.MARKET,
            quantity=Decimal(10),
            filled_quantity=Decimal(10),
            price=Decimal("950"),
            trade_cost=Decimal("1.0"),
            trade_slippage=Decimal("0.0"),
        )
    )
    ledger.record_line(IndicatorLine(time=NOW, name="sma_200", value=Decimal("148.5"), color=None, style="solid", plot_name="default_plot"))

    report.write_equity(run_dir, ledger.equity, {NOW: Decimal("400.0"), LATER: Decimal("404.0")}, budget=Decimal(10000))
    report.write_trades(run_dir, ledger)
    report.write_indicators(run_dir, ledger)

    metrics = dict.fromkeys(METRIC_SET_FIELDS - {"raw"}, 0.0)
    metrics["total_return_strategy"] = 0.05
    metrics["cagr_strategy"] = 0.05
    metrics["raw"] = {
        "summary_tables": {
            "eoy_returns_vs_benchmark": [{"year": 2026, "strategy": 0.05, "benchmark": 0.01, "won": True}],
            "drawdowns": [],
        }
    }
    report.write_metrics(run_dir, metrics)

    report.write_settings(
        run_dir,
        {
            "name": "momentum",
            "mode": "backtesting",
            "run_ts": "2026-01-05_210000",
            "backtesting_start": NOW.isoformat(),
            "backtesting_end": LATER.isoformat(),
            "budget": 10000.0,
            "risk_free_rate": 0.03,
            "backtesting_data_sources": "yahoo",
            "backtest_time_seconds": 1.5,
            "timestep": "day",
            "sleeptime": "1D",
            "commission": 0.0,
            "slippage": 0.0,
            "warmup_trading_days": 0,
            "benchmark_symbol": "SPY",
            "framework_version": "0.1.0",
            "parameters": {},
        },
    )
    return run_dir


@pytest.fixture
def run_dir(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    monkeypatch.chdir(tmp_path)
    # The app opens on Live: without this, booting it would read the real accounts of the project's env files.
    monkeypatch.setattr(account_reader, "default_env_dir", lambda: tmp_path / "env")
    logs_dir = tmp_path / "logs"
    logs_dir.mkdir()
    return _build_full_run(logs_dir)


APP_PATH = Path(__file__).resolve().parents[2] / "src" / "trading_agent_framework" / "dashboard" / "app.py"


def _backtesting_script() -> None:
    # Serialized by AppTest.from_function: must be self-contained.
    from trading_agent_framework.dashboard._pages.backtesting import page_backtesting

    page_backtesting()


def test_the_app_opens_on_live(run_dir: Path) -> None:
    # An absolute path: the `run_dir` fixture changes the working directory (scan_runs("logs") needs it).
    at = AppTest.from_file(str(APP_PATH), default_timeout=30).run()

    assert not at.exception
    assert [title.value for title in at.title] == ["Live"]


def test_scorecard_shows_the_runs_slippage_right_of_the_broker_column(run_dir: Path) -> None:
    settings_path = run_dir / "settings.json"
    settings = json.loads(settings_path.read_text())
    settings["slippage"] = 0.0005
    settings_path.write_text(json.dumps(settings))

    at = AppTest.from_function(_backtesting_script, default_timeout=30)
    at.run()

    assert not at.exception
    table = at.dataframe[0].value
    columns = list(table.columns)
    assert columns[columns.index("Broker") + 1] == "Slippage fee"
    assert table["Slippage fee"].tolist() == [pytest.approx(5.0)]  # 0.0005 as a fraction, shown in bps


def test_run_detail_renders_without_exception(run_dir: Path) -> None:
    from trading_agent_framework.dashboard.discovery import scan_runs
    from trading_agent_framework.dashboard.reader import load_run

    index = scan_runs("logs")
    assert len(index.runs) == 1

    run = load_run(index.runs[0])
    assert run.metrics is not None
    assert run.metrics.total_return_strategy == 0.05
    assert len(run.equity_curve) == 2


# --- Run Detail: agent telemetry ------------------------------------------------------

_AGENTS = {
    "trader": {
        "model": "qwen3-8b",
        "calls": 2,
        "tool_calls": 1,
        "input_tokens": 230,
        "output_tokens": 30,
        "reasoning_tokens": None,
        "total_tokens": 260,
        "latency_ms_total": 4000.0,
        "latency_ms_avg": 2000.0,
    }
}


def _detail_page(run_dir: Path, *, agents: dict | None, with_calls_db: bool) -> AppTest:
    import json

    from trading_agent_framework.agents.stats_store import LLMStatsStore, llm_stats_db_path
    from trading_agent_framework.agents.telemetry import CallRecord
    from trading_agent_framework.config.env import TradingMode
    from trading_agent_framework.dashboard.discovery import scan_runs

    if agents is not None:
        settings_path = run_dir / "settings.json"
        settings_path.write_text(json.dumps({**json.loads(settings_path.read_text()), "agents": agents}))
    if with_calls_db:
        store = LLMStatsStore(llm_stats_db_path(run_dir.parents[3], "momentum", TradingMode.BACKTESTING), run_id=run_dir.name)
        for ts, tokens in ((NOW, 120), (LATER, 140)):
            store.record(CallRecord(ts=ts, agent="trader", model="qwen3-8b", input_tokens=tokens - 20, output_tokens=20, reasoning_tokens=None, total_tokens=tokens, latency_ms=2000.0, tool_calls=0))
    at = AppTest.from_function(_backtesting_script, default_timeout=30)
    at.session_state["current_page"] = "Run Detail"
    at.session_state["detail_ref"] = scan_runs("logs").runs[0]
    at.run()
    return at


def test_run_detail_shows_agent_calls_when_telemetry_was_recorded(run_dir: Path) -> None:
    at = _detail_page(run_dir, agents=_AGENTS, with_calls_db=True)

    assert not at.exception
    assert "Agent calls" in [subheader.value for subheader in at.subheader]


def test_run_detail_explains_missing_per_call_data_when_the_database_is_gone(run_dir: Path) -> None:
    at = _detail_page(run_dir, agents=_AGENTS, with_calls_db=False)

    assert not at.exception
    assert any("No per-call data" in caption.value for caption in at.caption)


def test_run_detail_has_no_agent_section_for_a_run_without_agents(run_dir: Path) -> None:
    at = _detail_page(run_dir, agents=None, with_calls_db=False)

    assert not at.exception
    assert "Agent calls" not in [subheader.value for subheader in at.subheader]
    assert not any("No per-call data" in caption.value for caption in at.caption)


def test_run_detail_header_shows_the_agents_model(run_dir: Path) -> None:
    at = _detail_page(run_dir, agents=_AGENTS, with_calls_db=False)

    assert any("qwen3-8b" in markdown.value for markdown in at.markdown)


# --- Top navigation --------------------------------------------------------------------------------


def test_nav_has_janus_tab() -> None:
    from trading_agent_framework.dashboard import app

    assert [(title, url_path) for title, url_path, _ in app.NAV_PAGES] == [
        ("Live", "live"),
        ("Paper", "paper"),
        ("Janus", "janus"),
        ("Backtesting", "backtesting"),
        ("Models", "models"),
    ]
    assert app.DEFAULT_PAGE == "Live"


def test_the_logo_files_exist_and_carry_the_name() -> None:
    from trading_agent_framework.dashboard import app

    assert "Yann's Trading Bots" in (app.ASSETS / "logo.svg").read_text(encoding="utf-8")
    assert (app.ASSETS / "logo-icon.svg").is_file()


def test_the_stacked_logo_is_as_wide_as_the_css_that_sizes_it() -> None:
    # st.logo has fixed heights only: theme.py gives the logo its own width, which must be the SVG's.
    import re

    from trading_agent_framework.dashboard import app
    from trading_agent_framework.dashboard.theme import THEME_CSS

    svg = (app.ASSETS / "logo.svg").read_text(encoding="utf-8")
    width = re.search(r'<svg[^>]* width="(\d+)"', svg)
    assert width is not None
    assert f"max-width: {width.group(1)}px" in THEME_CSS


def test_backtesting_opens_on_the_scorecard_with_its_sidebar(run_dir: Path) -> None:
    at = AppTest.from_function(_backtesting_script, default_timeout=30)
    at.run()

    assert not at.exception
    labels = [button.label for button in at.sidebar.button]
    assert at.segmented_control[0].value == "Scorecard"
    assert "🔄 Refresh Data" in labels


def test_run_detail_shows_the_allocation_of_a_run_with_fills(run_dir: Path) -> None:
    at = _detail_page(run_dir, agents=None, with_calls_db=False)

    assert not at.exception
    assert "Allocation at the close" in [subheader.value for subheader in at.subheader]


def _fill_at(time: datetime, side: OrderSide, price: str) -> FillRecord:
    return FillRecord(
        time=time,
        identifier=f"{side.value}-{time.isoformat()}",
        symbol="AAPL",
        side=side,
        order_type=OrderType.MARKET,
        quantity=Decimal(10),
        filled_quantity=Decimal(10),
        price=Decimal(price),
        trade_cost=Decimal(0),
        trade_slippage=Decimal(0),
    )


def test_run_detail_shows_the_realized_pnl_per_session_of_a_run_with_a_sale(run_dir: Path) -> None:
    ledger = Ledger()
    ledger.record_fill(_fill_at(NOW, OrderSide.BUY, "100"))
    ledger.record_fill(_fill_at(LATER, OrderSide.SELL, "110"))
    report.write_trades(run_dir, ledger)

    at = _detail_page(run_dir, agents=None, with_calls_db=False)

    assert not at.exception
    assert "Realized P&L per session" in [subheader.value for subheader in at.subheader]


def test_run_detail_has_no_pnl_plot_for_a_run_that_sold_nothing(run_dir: Path) -> None:
    at = _detail_page(run_dir, agents=None, with_calls_db=False)  # the fixture's only fill is a buy

    assert not at.exception
    assert "Realized P&L per session" not in [subheader.value for subheader in at.subheader]


# --- Run Detail: Agents tab (reviews.jsonl) --------------------------------------------------------


def _write_reviews(run_dir: Path, records: list[dict]) -> None:
    import json

    (run_dir / "reviews.jsonl").write_text("".join(json.dumps(record) + "\n" for record in records), encoding="utf-8")


def test_run_detail_tabs_put_agents_just_before_parameters(run_dir: Path) -> None:
    _write_reviews(run_dir, [{"date": "2026-01-06", "abandoned": False}])

    at = _detail_page(run_dir, agents=None, with_calls_db=False)

    assert [tab.label for tab in at.tabs] == ["Performance Metrics", "Charts", "Trades", "Returns", "Agents", "Parameters"]


def test_run_detail_hides_the_agents_tab_when_the_run_has_no_reviews_file(run_dir: Path) -> None:
    at = _detail_page(run_dir, agents=None, with_calls_db=False)

    assert not at.exception
    assert [tab.label for tab in at.tabs] == ["Performance Metrics", "Charts", "Trades", "Returns", "Parameters"]


def test_agents_tab_lists_the_runs_reviews_as_a_table(run_dir: Path) -> None:
    _write_reviews(
        run_dir,
        [
            {"date": "2026-01-06", "abandoned": False, "targets": {"AAPL": 0.5, "SHV": 0.48}, "orders": [{"symbol": "AAPL", "side": "buy", "quantity": 3}]},
            {"date": "2026-01-13", "abandoned": True, "stage": "judge", "error": "no valid submission"},
        ],
    )

    at = _detail_page(run_dir, agents=None, with_calls_db=False)

    assert not at.exception
    (table,) = list(at.tabs[4].dataframe)
    assert list(table.value["date"]) == ["2026-01-06", "2026-01-13"]
    assert list(table.value["abandoned"]) == [False, True]
    assert table.value["orders"][0] == '[{"symbol": "AAPL", "side": "buy", "quantity": 3}]'
    assert any("2 reviews" in caption.value and "1 abandoned" in caption.value for caption in at.tabs[4].caption)


def test_agents_tab_also_shows_a_runs_jsonl_with_its_own_columns(run_dir: Path) -> None:
    import json

    records = [{"date": "2026-01-06", "outcome": "nothing_new"}, {"date": "2026-01-13", "outcome": "abandoned", "stage": "filings", "error": "503"}]
    (run_dir / "runs.jsonl").write_text("".join(json.dumps(record) + "\n" for record in records), encoding="utf-8")

    at = _detail_page(run_dir, agents=None, with_calls_db=False)

    assert not at.exception
    assert [tab.label for tab in at.tabs][4] == "Agents"
    (table,) = list(at.tabs[4].dataframe)
    assert list(table.value.columns) == ["date", "outcome", "stage", "error"]
    assert any("2 reviews" in caption.value and "1 abandoned" in caption.value for caption in at.tabs[4].caption)


def test_agents_tab_has_a_review_list_left_of_the_json_and_it_starts_on_the_latest(run_dir: Path) -> None:
    _write_reviews(
        run_dir,
        [
            {"date": "2026-01-06", "abandoned": False, "verdicts": [{"symbol": "BBY", "reason": "net cash"}]},
            {"date": "2026-01-13", "abandoned": True, "error": "no valid submission"},
        ],
    )

    at = _detail_page(run_dir, agents=None, with_calls_db=False)

    left, right = at.tabs[4].columns[-2], at.tabs[4].columns[-1]
    assert [option for option in left.radio[0].options] == ["2026-01-13 · abandoned", "2026-01-06"]  # newest first
    assert any("no valid submission" in element.value for element in right.json)


def test_clicking_a_review_in_the_list_updates_the_json(run_dir: Path) -> None:
    _write_reviews(
        run_dir,
        [
            {"date": "2026-01-06", "abandoned": False, "verdicts": [{"symbol": "BBY", "reason": "net cash"}]},
            {"date": "2026-01-13", "abandoned": True, "error": "no valid submission"},
        ],
    )
    at = _detail_page(run_dir, agents=None, with_calls_db=False)

    at.tabs[4].columns[-2].radio[0].set_value(0).run()  # the oldest review: the list holds indices into the records

    right = at.tabs[4].columns[-1]
    assert any("net cash" in element.value for element in right.json)
    assert not any("no valid submission" in element.value for element in right.json)


def test_every_performance_metric_explains_itself(run_dir: Path) -> None:
    def script() -> None:
        from trading_agent_framework.dashboard._pages.detail import page_detail

        page_detail()

    at = AppTest.from_function(script, default_timeout=30)
    at.session_state["detail_ref"] = RunRef.from_path(str(run_dir))
    at.run()

    assert not at.exception
    cards = [m.value for m in at.markdown if 'class="metric-card"' in m.value]
    assert len(cards) == 18
    assert [card for card in cards if '<details class="help">' not in card] == []
