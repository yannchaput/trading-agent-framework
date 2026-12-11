from __future__ import annotations

from streamlit.testing.v1 import AppTest


def _script() -> None:
    # Serialized by AppTest.from_function: must be self-contained.
    import streamlit as st

    from trading_agent_framework.dashboard._pages.account import auto_refresh

    st.session_state["runs"] = st.session_state.get("runs", 0) + 1
    auto_refresh()


def test_full_run_stamps_without_rerunning() -> None:
    app = AppTest.from_function(_script).run()
    assert not app.exception
    assert app.session_state["runs"] == 1
