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
    html = at.markdown[0].value
    assert 'title="tip"' in html
    assert "<details" in html and "<summary" in html  # a phone has no hover: a tap opens it


def test_a_multi_line_help_keeps_the_card_one_html_block() -> None:
    # A blank line inside the tooltip would end the HTML block and spill the rest of the text onto the page.
    def script() -> None:
        from trading_agent_framework.dashboard.components.metric_cards import render_metric_card

        render_metric_card("Sharpe", 1.64, is_pct=False, help="first\n\nsecond\nthird")

    at = AppTest.from_function(script, default_timeout=30).run()

    assert not at.exception
    html = at.markdown[0].value
    assert "\n" not in html
    assert 'title="first&#10;&#10;second&#10;third"' in html
    assert html.count("first&#10;&#10;second&#10;third") == 2  # the hover title and the tapped text


def test_a_card_without_a_spy_value_has_no_spy_line_and_no_blank_line() -> None:
    html = _card_html(None)
    assert "SPY" not in html
    assert "\n\n" not in html


def test_a_detail_line_is_shown_under_the_value_and_escaped() -> None:
    def script() -> None:
        from trading_agent_framework.dashboard.components.metric_cards import render_metric_card

        render_metric_card("Fastest", "173 tok/s", detail="Qwen <27B>")

    at = AppTest.from_function(script, default_timeout=30).run()

    assert not at.exception
    assert '<div class="value ">173 tok/s</div><div class="detail">Qwen &lt;27B&gt;</div>' in at.markdown[0].value
