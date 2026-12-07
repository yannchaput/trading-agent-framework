from __future__ import annotations

from streamlit.testing.v1 import AppTest


def _card_html(spy: float | None) -> str:
    def script() -> None:
        import streamlit as st

        from trading_agent_framework.dashboard.components.metric_cards import render_metric_card

        render_metric_card("Sharpe", 1.64, is_pct=False, spy=st.session_state["spy"])

    at = AppTest.from_function(script, default_timeout=30)
    at.session_state["spy"] = spy
    at.run()
    assert not at.exception
    return at.markdown[0].value


def test_the_spy_value_is_shown_under_the_main_one_in_the_same_format() -> None:
    assert '<div class="spy">SPY 1.16</div>' in _card_html(1.16)


def test_a_card_with_help_shows_it_as_a_tooltip_on_the_label() -> None:
    def script() -> None:
        from trading_agent_framework.dashboard.components.metric_cards import render_metric_card

        render_metric_card("Sharpe", 1.64, is_pct=False, help="tip")

    at = AppTest.from_function(script, default_timeout=30).run()

    assert not at.exception
    assert 'title="tip"' in at.markdown[0].value


def test_a_card_without_a_spy_value_has_no_spy_line_and_no_blank_line() -> None:
    html = _card_html(None)
    assert "SPY" not in html
    assert "\n\n" not in html
