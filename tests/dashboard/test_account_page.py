from __future__ import annotations

import json
from collections.abc import Callable
from dataclasses import replace
from datetime import date
from pathlib import Path

import pytest
import streamlit as st
from streamlit.testing.v1 import AppTest
from tests.fakes import make_api_error

from trading_agent_framework.dashboard import account_reader
from trading_agent_framework.dashboard.pnl import AccountPnl, BrokerPosition, ReturnBases

KEYS = "DASHBOARD_DISPLAY=true\nALPACA_API_KEY=k\nALPACA_API_SECRET=s\nALPACA_DATA_API_KEY=dk\nALPACA_DATA_API_SECRET=ds\n"

PNL = AccountPnl(
    days=[
        {"date": "2026-10-12", "realized": 0.0, "unrealized": 20.0, "change": 20.0},
        {"date": "2026-10-13", "realized": 5.0, "unrealized": 30.0, "change": 15.0},
    ],
    realized_total=5.0,
    unrealized_now=30.0,
    broker_unrealized=30.0,
    positions=[BrokerPosition("AAA", 10.0, 100.0, 103.0, 1030.0, 30.0, 0.03)],
    mismatches=[],
    unmatched_sales={},
    unpriced=[],
)

BASES = ReturnBases(
    equity={date(2026, 10, 9): 1000.0, date(2026, 10, 12): 1020.0},
    benchmark={date(2026, 10, 9): 100.0, date(2026, 10, 12): 101.0, date(2026, 10, 13): 100.5},
)


def _paper_script() -> None:
    # Serialized by AppTest.from_function: must be self-contained.
    from trading_agent_framework.dashboard._pages.account import page_paper

    page_paper()


def _live_script() -> None:
    from trading_agent_framework.dashboard._pages.account import page_live

    page_live()


def _switching_script() -> None:
    # Stands in for the top navigation: session_state["tab"] picks the tab drawn on this run.
    import streamlit as st

    from trading_agent_framework.dashboard._pages.account import page_account

    page_account(st.session_state.get("tab", "paper"))


@pytest.fixture
def env_dir(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    env = tmp_path / "env"
    env.mkdir()
    (env / ".env.alpha.paper").write_text(KEYS, encoding="utf-8")
    (env / ".env.beta.paper").write_text(KEYS, encoding="utf-8")
    (env / ".env.alpha.live").write_text("BROKER_API_IS_PAPER=false\n" + KEYS, encoding="utf-8")
    monkeypatch.setattr(account_reader, "default_env_dir", lambda: env)
    st.cache_data.clear()
    return env


def _run(script: Callable[[], None], monkeypatch: pytest.MonkeyPatch, result: object, bases: object = BASES) -> tuple[AppTest, list[tuple[str, str]]]:
    calls: list[tuple[str, str]] = []

    def fake_bases(strategy: str, mode: str, env_dir: Path, first_day: date, today: date, pnl: AccountPnl) -> ReturnBases:
        if isinstance(bases, BaseException):
            raise bases
        return bases  # ty: ignore[invalid-return-type]

    monkeypatch.setattr(account_reader, "load_strategy_return_bases", fake_bases)

    def fake_load(strategy: str, mode: str, env_dir: Path, today: date) -> AccountPnl:
        calls.append((strategy, mode))
        if isinstance(result, BaseException):
            raise result
        return result  # ty: ignore[invalid-return-type]

    monkeypatch.setattr(account_reader, "load_strategy_pnl", fake_load)
    monkeypatch.setattr(account_reader, "load_account_value", lambda strategy, mode, env_dir, pnl: 1234.5)
    at = AppTest.from_function(script, default_timeout=30)
    at.run()
    return at, calls


def test_paper_tab_lists_the_paper_strategies_and_shows_the_first_ones_pnl(env_dir: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    at, calls = _run(_paper_script, monkeypatch, PNL)

    assert not at.exception
    assert at.sidebar.selectbox[0].options == ["alpha", "beta"]
    assert calls == [("alpha", "paper")]
    assert [title.value for title in at.title] == ["Paper"]
    assert len(at.get("plotly_chart")) == 2  # the P&L per day, then the daily return vs SPY under it
    assert at.dataframe[0].value["symbol"].tolist() == ["AAA"]
    page_text = " ".join(md.value for md in at.markdown)
    assert "+$5.00" in page_text and "+$30.00" in page_text and "+$35.00" in page_text


@pytest.mark.parametrize("script", [_live_script, _paper_script])
def test_the_account_value_is_the_first_card(env_dir: Path, monkeypatch: pytest.MonkeyPatch, script: Callable[[], None]) -> None:
    at, _ = _run(script, monkeypatch, PNL)

    cards = [md.value for md in at.markdown if 'class="metric-card"' in md.value]
    assert len(cards) == 4
    assert "Account value" in cards[0] and "$1,234.50" in cards[0] and "+$" not in cards[0]  # a level, not a gain
    assert "Realized" in cards[1] and "Unrealized now" in cards[2] and "Total" in cards[3]


def _kinds(at: AppTest) -> list[str]:
    """The page's elements, top to bottom."""
    return [element.type for element in at.main]


def test_the_positions_come_before_the_plots(env_dir: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    at, _ = _run(_live_script, monkeypatch, PNL)

    kinds = _kinds(at)
    assert kinds.index("dataframe") < kinds.index("plotly_chart")


def test_the_positions_table_starts_with_the_result(env_dir: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    at, _ = _run(_live_script, monkeypatch, PNL)

    assert list(at.dataframe[0].value.columns) == ["symbol", "unrealized_pl", "unrealized_plpc", "market_value", "qty", "avg_entry_price", "current_price"]
    assert json.loads(at.dataframe[0].proto.columns)["symbol"]["pinned"] is True


def test_a_warning_about_the_figures_comes_before_the_positions(env_dir: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    at, _ = _run(_live_script, monkeypatch, replace(PNL, unpriced=["AAA"]))

    kinds = _kinds(at)
    assert kinds.index("warning") < kinds.index("dataframe")


def test_positions_without_a_fill_history_still_show(env_dir: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    at, _ = _run(_live_script, monkeypatch, replace(PNL, days=[], realized_total=0.0))

    assert not at.exception
    assert at.dataframe[0].value["symbol"].tolist() == ["AAA"]
    assert any("No fill history" in info.value for info in at.info)


def test_a_broken_janus_config_shows_its_error_and_keeps_the_standalone_strategies(env_dir: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    janus = env_dir.parent / "data" / "janus"
    janus.mkdir(parents=True)
    (janus / "janus_config-paper.json").write_text('{"strategies": [{"name": "gamma", "budget": 1000},]}')  # trailing comma

    at, calls = _run(_paper_script, monkeypatch, PNL)

    assert not at.exception
    assert at.sidebar.selectbox[0].options == ["alpha", "beta"]
    assert calls == [("alpha", "paper")]
    assert len(at.error) == 1 and "Janus config" in at.error[0].value
    assert ". Until it is fixed" in at.error[0].value
    assert "a strategy run under Janus shows its whole account" in at.error[0].value


def test_choosing_another_strategy_fetches_its_account(env_dir: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    at, calls = _run(_paper_script, monkeypatch, PNL)

    at.sidebar.selectbox[0].select("beta").run()

    assert calls[-1] == ("beta", "paper")


def test_live_lists_the_live_strategies(env_dir: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    at, calls = _run(_live_script, monkeypatch, PNL)

    assert at.sidebar.selectbox[0].options == ["alpha"]
    assert calls == [("alpha", "live")]


def test_each_tab_remembers_its_strategy_across_tab_switches(env_dir: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    # Streamlit drops a widget's state on a run that does not draw it (another tab): the page must keep the choice.
    at, _ = _run(_switching_script, monkeypatch, PNL)
    at.sidebar.selectbox[0].select("beta").run()

    at.session_state["tab"] = "live"
    at.run()
    assert at.sidebar.selectbox[0].value == "alpha"

    at.session_state["tab"] = "paper"
    at.run()
    assert at.sidebar.selectbox[0].value == "beta"


def test_mismatches_unmatched_sales_and_unpriced_symbols_are_warned(env_dir: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    import dataclasses

    flawed = dataclasses.replace(PNL, mismatches=[("AAA", 10.0, 15.0)], unmatched_sales={"BBB": 5.0}, unpriced=["ZZZ"])
    at, _ = _run(_paper_script, monkeypatch, flawed)

    (warning,) = at.warning
    assert "AAA" in warning.value and "BBB" in warning.value and "ZZZ" in warning.value


def test_an_alpaca_error_is_shown_not_raised(env_dir: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    at, _ = _run(_paper_script, monkeypatch, make_api_error(500))

    assert not at.exception
    assert "Could not reach Alpaca" in at.error[0].value


def test_blank_keys_name_the_variable_and_never_a_value(env_dir: Path) -> None:
    (env_dir / ".env.alpha.paper").write_text("DASHBOARD_DISPLAY=true\nALPACA_API_KEY=\nALPACA_API_SECRET=t0p-s3cret\n", encoding="utf-8")
    at = AppTest.from_function(_paper_script, default_timeout=30)  # the real load_strategy_pnl: fails before any network
    at.run()

    assert not at.exception
    assert "ALPACA_API_KEY" in at.error[0].value
    assert "t0p-s3cret" not in at.error[0].value


def test_no_fill_history_shows_positions_and_says_so(env_dir: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    import dataclasses

    at, _ = _run(_paper_script, monkeypatch, dataclasses.replace(PNL, days=[], realized_total=0.0))

    assert len(at.get("plotly_chart")) == 0
    assert any("no fill history" in info.value.lower() for info in at.info)
    assert at.dataframe[0].value["symbol"].tolist() == ["AAA"]


def test_an_empty_account_says_no_trades_yet(env_dir: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    import dataclasses

    at, _ = _run(_paper_script, monkeypatch, dataclasses.replace(PNL, days=[], realized_total=0.0, unrealized_now=0.0, positions=[]))

    assert any("No trades yet" in info.value for info in at.info)


def test_a_mode_without_env_files_says_how_to_add_one(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(account_reader, "default_env_dir", lambda: tmp_path / "nothing")
    at = AppTest.from_function(_paper_script, default_timeout=30)
    at.run()

    assert not at.exception
    assert ".env.<strategy>.paper" in at.info[0].value
    assert "DASHBOARD_DISPLAY=true" in at.info[0].value


def test_env_files_without_dashboard_display_leave_the_tab_empty_and_say_why(env_dir: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    (env_dir / ".env.alpha.live").write_text("BROKER_API_IS_PAPER=false\nALPACA_API_KEY=k\nALPACA_API_SECRET=s\n", encoding="utf-8")
    at, calls = _run(_live_script, monkeypatch, PNL)

    assert not at.exception
    assert not at.sidebar.selectbox
    assert calls == []
    assert "DASHBOARD_DISPLAY=true" in at.info[0].value


def test_a_brokers_unrealized_figure_on_another_cost_basis_is_explained(env_dir: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    import dataclasses

    at, _ = _run(_paper_script, monkeypatch, dataclasses.replace(PNL, unrealized_now=0.0, broker_unrealized=-500.0))

    (caption,) = [c.value for c in at.caption if "FIFO" in c.value]
    assert "-$500.00" in caption and "average cost" in caption


def test_the_same_figure_needs_no_explanation(env_dir: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    at, _ = _run(_paper_script, monkeypatch, PNL)

    assert not [c for c in at.caption if "FIFO" in c.value]


def test_a_paper_tab_whose_keys_hit_the_live_account_says_so(env_dir: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    (env_dir / ".env.alpha.paper").write_text("BROKER_API_IS_PAPER=false\n" + KEYS, encoding="utf-8")
    at, _ = _run(_paper_script, monkeypatch, PNL)

    (warning,) = at.warning
    assert "LIVE" in warning.value and ".env.alpha.paper" in warning.value
    assert "live Alpaca account" in " ".join(c.value for c in at.caption)


def test_a_live_tab_whose_keys_hit_the_paper_account_says_so(env_dir: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    (env_dir / ".env.alpha.live").write_text(KEYS, encoding="utf-8")  # BROKER_API_IS_PAPER unset: paper
    at, _ = _run(_live_script, monkeypatch, PNL)

    (warning,) = at.warning
    assert "PAPER" in warning.value and ".env.alpha.live" in warning.value


def test_keys_that_match_their_tab_raise_no_account_warning(env_dir: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    paper, _ = _run(_paper_script, monkeypatch, PNL)
    live, _ = _run(_live_script, monkeypatch, PNL)

    assert not paper.warning and not live.warning


def test_a_janus_strategy_is_captioned_janus_whatever_its_own_keys_say(env_dir: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    # Its trades go through the Janus config's keys and mode, so its env file's BROKER_API_IS_PAPER says nothing.
    janus = env_dir.parent / "data" / "janus"
    janus.mkdir(parents=True)
    (janus / "janus_config-paper.json").write_text('{"strategies": [{"name": "alpha", "budget": 1000}]}', encoding="utf-8")
    (env_dir / ".env.alpha.paper").write_text("BROKER_API_IS_PAPER=false\n" + KEYS, encoding="utf-8")
    at, _ = _run(_paper_script, monkeypatch, PNL)

    assert not at.warning
    assert "alpha · paper Alpaca account (Janus)" in [c.value for c in at.caption]


def _plotted_days(at: AppTest, chart_index: int = 0) -> list[str]:
    """The days of a chart's first line: chart 0 is the P&L per day, chart 1 the daily return vs SPY."""
    import json

    figure = json.loads(at.get("plotly_chart")[chart_index].proto.spec)
    return list(figure["data"][0]["x"]) if figure["data"] else []


def _cards(at: AppTest) -> str:
    return " ".join(md.value for md in at.markdown)


def test_the_window_defaults_to_the_whole_history(env_dir: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    at, _ = _run(_paper_script, monkeypatch, PNL)

    start, end = at.sidebar.date_input
    assert (start.label, end.label) == ("Start date", "End date")
    assert (start.value, end.value) == (date(2026, 10, 12), date(2026, 10, 13))
    assert _plotted_days(at) == ["2026-10-12", "2026-10-13"]


def test_a_later_start_date_fits_the_plot_and_the_realized_card_to_the_window(env_dir: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    import dataclasses

    two_sales = dataclasses.replace(
        PNL,
        days=[
            {"date": "2026-10-12", "realized": 100.0, "unrealized": 20.0, "change": 120.0},
            {"date": "2026-10-13", "realized": 5.0, "unrealized": 30.0, "change": 15.0},
        ],
        realized_total=105.0,
    )
    at, _ = _run(_paper_script, monkeypatch, two_sales)
    assert "+$105.00" in _cards(at)

    at.sidebar.date_input[0].set_value(date(2026, 10, 13)).run()

    assert not at.exception
    assert _plotted_days(at) == ["2026-10-13"]
    cards = _cards(at)
    assert "+$5.00" in cards and "+$105.00" not in cards and "+$35.00" in cards  # realized in window, unrealized now, total
    assert any("2026-10-13" in c.value and "unrealized" in c.value.lower() for c in at.caption)


def test_an_earlier_end_date_drops_the_later_days(env_dir: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    at, _ = _run(_paper_script, monkeypatch, PNL)

    at.sidebar.date_input[1].set_value(date(2026, 10, 12)).run()

    assert _plotted_days(at) == ["2026-10-12"]


def test_a_start_after_the_end_is_reported_not_raised(env_dir: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    at, _ = _run(_paper_script, monkeypatch, PNL)
    at.sidebar.date_input[1].set_value(date(2026, 10, 12)).run()

    at.sidebar.date_input[0].set_value(date(2026, 10, 13)).run()

    assert not at.exception
    assert any("after" in e.value.lower() for e in at.sidebar.error)
    assert _plotted_days(at) == []


def test_each_tab_remembers_its_window_across_tab_switches(env_dir: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    at, _ = _run(_switching_script, monkeypatch, PNL)
    at.sidebar.date_input[0].set_value(date(2026, 10, 13)).run()

    at.session_state["tab"] = "live"
    at.run()
    assert at.sidebar.date_input[0].value == date(2026, 10, 12)  # the Live tab has its own window

    at.session_state["tab"] = "paper"
    at.run()
    assert at.sidebar.date_input[0].value == date(2026, 10, 13)


def test_a_failed_returns_fetch_warns_and_keeps_the_pnl_plot(env_dir: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    at, _ = _run(_paper_script, monkeypatch, PNL, bases=make_api_error(500))

    assert not at.exception
    assert len(at.get("plotly_chart")) == 1
    (warning,) = at.warning
    assert "Could not load the daily returns" in warning.value


def test_the_returns_plot_follows_the_window_and_keeps_the_first_days_base(env_dir: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    import json

    at, _ = _run(_paper_script, monkeypatch, PNL)
    start, _end = at.sidebar.date_input
    start.set_value(date(2026, 10, 13)).run()

    assert _plotted_days(at, 1) == ["2026-10-13"]
    strategy, spy = json.loads(at.get("plotly_chart")[1].proto.spec)["data"]
    assert strategy["y"] == [1.4706] and spy["y"] == [-0.495]  # 15 over the 12th's equity of 1020, built before the cut


def test_a_yahoo_outage_warns_and_keeps_the_pnl_plot(env_dir: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from trading_agent_framework.utils.errors import YahooDataError

    at, _ = _run(_paper_script, monkeypatch, PNL, bases=YahooDataError("Yahoo returned no data for 1 symbols"))

    assert not at.exception
    assert len(at.get("plotly_chart")) == 1
    (warning,) = at.warning
    assert "Could not load the daily returns" in warning.value


TASTY_KEYS = "DASHBOARD_DISPLAY=true\nBROKER=tastytrade\nBROKER_API_IS_PAPER=false\nTASTYTRADE_CLIENT_SECRET=c\nTASTYTRADE_REFRESH_TOKEN=r\nTASTYTRADE_ACCOUNT_NUMBER=5WX00000\n"


def test_a_tastytrade_strategy_is_named_as_such_and_shows_every_metric(env_dir: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    (env_dir / ".env.alpha.live").write_text(TASTY_KEYS, encoding="utf-8")
    at, calls = _run(_live_script, monkeypatch, PNL)

    assert not at.exception and not at.warning
    assert calls == [("alpha", "live")]
    assert "alpha · live Tastytrade account" in [c.value for c in at.caption]
    assert len(at.get("plotly_chart")) == 2
    assert at.dataframe[0].value["symbol"].tolist() == ["AAA"]


def test_tastytrades_own_unrealized_figure_is_explained_by_the_fees(env_dir: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    import dataclasses

    (env_dir / ".env.alpha.live").write_text(TASTY_KEYS, encoding="utf-8")
    at, _ = _run(_live_script, monkeypatch, dataclasses.replace(PNL, unrealized_now=29.8))

    (caption,) = [c.value for c in at.caption if "Tastytrade's average open price" in c.value]
    assert "+$30.00" in caption and "fees" in caption and "FIFO" not in caption


def test_a_tastytrade_error_is_shown_not_raised(env_dir: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from trading_agent_framework.utils.errors import BrokerError

    (env_dir / ".env.alpha.live").write_text(TASTY_KEYS, encoding="utf-8")
    at, _ = _run(_live_script, monkeypatch, BrokerError("Tastytrade GET /x: 500"))

    assert not at.exception
    assert "Could not reach Tastytrade" in at.error[0].value


def test_a_failed_tastytrade_equity_fetch_warns_and_keeps_the_pnl_plot(env_dir: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from trading_agent_framework.utils.errors import BrokerError

    (env_dir / ".env.alpha.live").write_text(TASTY_KEYS, encoding="utf-8")
    at, _ = _run(_live_script, monkeypatch, PNL, bases=BrokerError("Tastytrade GET /x: 500"))

    assert not at.exception
    assert len(at.get("plotly_chart")) == 1
    assert "Could not load the daily returns" in at.warning[0].value


def test_uncounted_cash_entries_are_warned(env_dir: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    import dataclasses

    at, _ = _run(_paper_script, monkeypatch, dataclasses.replace(PNL, ignored=["2026-12-01 Withholding -0.18"]))

    (warning,) = at.warning
    assert "2026-12-01 Withholding -0.18" in warning.value and "not counted" in warning.value
