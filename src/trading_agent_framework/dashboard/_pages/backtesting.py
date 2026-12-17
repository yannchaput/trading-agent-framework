"""Backtesting tab: Scorecard / Run Detail / Side-by-Side, driven by a switcher at the top of the page."""

import streamlit as st

from trading_agent_framework.dashboard.reader import load_description, save_description

VIEWS = {"Scorecard": "📋", "Run Detail": "📈", "Side-by-Side": "⚖️"}


def _switch_view() -> None:
    """The switcher's callback: open the chosen view, or say why the Scorecard selection does not allow it.

    `current_page` is the view drawn; the widget is set back to it on every run, so a refused choice does not stick.
    """
    view = st.session_state.view_picker
    selected = st.session_state.get("selected_refs", [])
    if view == "Run Detail" and not selected:
        st.session_state.view_warning = "Select a run to view its details."
    elif view == "Run Detail" and len(selected) > 1:
        st.session_state.view_warning = "Select exactly one run to view details. Use Side-by-Side for comparing multiple runs."
    elif view == "Side-by-Side" and len(selected) < 2:
        st.session_state.view_warning = "Select at least two runs for side-by-side comparison."
    else:
        if view == "Run Detail":
            st.session_state.detail_ref = selected[0]
        elif view == "Side-by-Side":
            st.session_state.compare_refs = selected
        st.session_state.current_page = view


@st.dialog("Edit Description", width="large")
def edit_description_dialog():
    """Dialog for editing a run's description."""
    ref = st.session_state.get("description_editor_ref")
    if ref is None:
        st.error("No run selected.")
        if st.button("Close"):
            st.session_state.show_description_editor = False
            st.rerun()
        return

    st.caption(f"{ref.strategy_name} — {ref.run_ts}")
    current_desc = load_description(ref) or ""
    new_desc = st.text_area(
        "Description",
        value=current_desc,
        height=200,
        placeholder="Describe the purpose and parameters of this run...",
    )

    col1, col2 = st.columns(2)
    with col1:
        if st.button("Cancel", use_container_width=True):
            st.session_state.show_description_editor = False
            st.rerun()
    with col2:
        if st.button("Save", use_container_width=True, type="primary"):
            save_description(ref, new_desc)
            st.toast("Description saved.")
            st.session_state.show_description_editor = False
            st.rerun()


def page_backtesting():
    """Backtesting tab: a view switcher on the page; filters and actions in the sidebar."""
    st.sidebar.title("📊 Strategy Dashboard")
    st.sidebar.markdown("Compare backtesting runs across strategies.")
    st.sidebar.markdown("---")

    if "current_page" not in st.session_state:
        st.session_state.current_page = "Scorecard"
    st.session_state.view_picker = st.session_state.current_page
    st.segmented_control(
        "View",
        list(VIEWS),
        key="view_picker",
        format_func=lambda view: f"{VIEWS[view]} {view}",
        required=True,
        on_change=_switch_view,
        label_visibility="collapsed",
    )
    if warning := st.session_state.pop("view_warning", None):
        st.warning(warning)

    # Edit Description button — only enabled for a single backtesting run
    selected = st.session_state.get("selected_refs", [])
    if st.sidebar.button(
        "✏️ Edit Description",
        use_container_width=True,
        key="nav_edit_description",
    ):
        if len(selected) != 1:
            st.warning("Select exactly one run to edit its description.")
        elif selected[0].mode != "backtesting":
            st.warning("Description editing is only available for backtesting runs.")
        else:
            st.session_state.description_editor_ref = selected[0]
            st.session_state.show_description_editor = True
            edit_description_dialog()

    if st.sidebar.button("🔄 Refresh Data", use_container_width=True):
        if "run_index" in st.session_state:
            del st.session_state.run_index
        st.rerun()

    # Route to the selected page
    page_name = st.session_state.current_page
    if page_name == "Scorecard":
        from trading_agent_framework.dashboard._pages.scorecard import page_scorecard

        page_scorecard()
    elif page_name == "Run Detail":
        from trading_agent_framework.dashboard._pages.detail import page_detail

        page_detail()
    elif page_name == "Side-by-Side":
        from trading_agent_framework.dashboard._pages.side_by_side import page_side_by_side

        page_side_by_side()
