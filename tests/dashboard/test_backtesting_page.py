from __future__ import annotations

from pathlib import Path

import pytest
from streamlit.testing.v1 import AppTest

from trading_agent_framework.dashboard.discovery import scan_runs


def _script() -> None:
    from trading_agent_framework.dashboard._pages.backtesting import page_backtesting

    page_backtesting()


@pytest.fixture
def logs(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    for strategy in ("alpha", "beta"):
        run_dir = tmp_path / "logs" / strategy / "backtesting" / "2026-06-22_194053_backtesting"
        run_dir.mkdir(parents=True)
        (run_dir / "metrics.json").write_text("{}", encoding="utf-8")
        (run_dir / "settings.json").write_text("{}", encoding="utf-8")
    monkeypatch.chdir(tmp_path)
    return tmp_path / "logs"


def _app() -> AppTest:
    return AppTest.from_function(_script, default_timeout=30).run()


def _choose(at: AppTest, view: str, selected: int = 0) -> AppTest:
    at.session_state["selected_refs"] = scan_runs("logs").runs[:selected]
    at.segmented_control[0].set_value(view).run()
    assert not at.exception
    return at


def test_the_views_are_a_switcher_on_the_page_and_the_sidebar_keeps_only_actions(logs: Path) -> None:
    at = _app()

    assert at.segmented_control[0].value == "Scorecard"
    assert [button.label for button in at.sidebar.button] == ["✏️ Edit Description", "🔄 Refresh Data"]


@pytest.mark.parametrize(("view", "selected"), [("Run Detail", 1), ("Side-by-Side", 2)])
def test_a_view_opens_with_the_right_selection_and_has_no_back_button(logs: Path, view: str, selected: int) -> None:
    at = _choose(_app(), view, selected)

    assert at.title[0].value.startswith(view)
    assert at.segmented_control[0].value == view
    assert not [button for button in at.button if "Back" in button.label]

    _choose(at, "Scorecard", selected)
    assert at.title[0].value == "Strategy Comparison"


@pytest.mark.parametrize(("view", "selected"), [("Run Detail", 0), ("Run Detail", 2), ("Side-by-Side", 1)])
def test_a_view_without_the_right_selection_says_why_and_stays_put(logs: Path, view: str, selected: int) -> None:
    at = _choose(_app(), view, selected)

    assert at.title[0].value == "Strategy Comparison"
    assert at.segmented_control[0].value == "Scorecard"
    assert "Select" in at.warning[0].value

    at.run()
    assert not at.warning  # shown once
