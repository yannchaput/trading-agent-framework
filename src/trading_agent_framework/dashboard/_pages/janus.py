"""Janus tab: every strategy's slice of the shared Alpaca account side by side, read from the Janus ledger."""

from __future__ import annotations

from dataclasses import asdict
from datetime import date, datetime

import pandas as pd
import streamlit as st
from alpaca.common.exceptions import APIError
from requests import RequestException

from trading_agent_framework.dashboard import account_reader, janus_reader
from trading_agent_framework.dashboard._pages.account import REFRESH_EVERY, _select_window, auto_refresh, return_bases
from trading_agent_framework.dashboard.components.charts import account_returns_chart, signed_usd
from trading_agent_framework.dashboard.components.metric_cards import card_grid, render_metric_card
from trading_agent_framework.dashboard.janus_reader import JanusRow
from trading_agent_framework.dashboard.pnl import AccountPnl, daily_returns_pct, days_between
from trading_agent_framework.utils.clock import MARKET_TZ
from trading_agent_framework.utils.errors import BrokerError, ConfigurationError, YahooDataError


@st.cache_data(show_spinner="Reading the Janus slices...", ttl=REFRESH_EVERY, max_entries=8)
def _overview(mode: str, today: date) -> tuple[float, float, list[tuple[JanusRow, AccountPnl]]]:
    return janus_reader.janus_overview(mode, account_reader.default_env_dir().parent, today)


def _render_returns(strategy: str, mode: str, today: date, pnl: AccountPnl, start: date, end: date) -> None:
    """The slice's daily % against SPY's from `start` to `end`, from the P&L the overview loaded; a failed fetch costs this plot only."""
    if not pnl.days:
        st.caption(f"{strategy}: no fill yet.")
        return
    try:
        bases = return_bases(strategy, mode, date.fromisoformat(pnl.days[0]["date"]), today, pnl)
    except (APIError, RequestException, BrokerError, ConfigurationError, YahooDataError) as exc:
        st.warning(f"{strategy}: could not load the daily returns: {exc}")
        return
    chart = account_returns_chart(days_between(daily_returns_pct(pnl.days, bases), start, end), account_reader.BENCHMARK_SYMBOL, title=f"Daily return vs {account_reader.BENCHMARK_SYMBOL}")
    st.subheader(strategy)  # not in the chart title, which does not wrap: a long name is cut on a phone
    st.plotly_chart(chart, width="stretch", key=f"janus_returns_{strategy}")  # two slices with the same figures need distinct ids


def page_janus() -> None:
    """The Janus tab: the account value, the slices' total P&L, one row per slice plus the account's unallocated rest, and each slice's daily % against SPY."""
    st.title("Janus")
    auto_refresh()
    mode = st.segmented_control("Account", ["live", "paper"], format_func=str.capitalize, default="live", key="janus_mode") or "live"
    if st.sidebar.button("Refresh", icon=":material/refresh:", width="stretch", key="janus_refresh"):
        _overview.clear()
        return_bases.clear()
    try:
        if not janus_reader.janus_budgets(mode, account_reader.default_env_dir().parent):
            st.info(f"No Janus config for {mode}")
            return
        today = datetime.now(MARKET_TZ).date()
        account_value, total_pnl, slices = _overview(mode, today)
    except ConfigurationError as exc:
        st.error(str(exc))
        return
    except (APIError, RequestException, BrokerError) as exc:
        st.error(f"Could not read the Janus slices: {exc}")
        return

    dates = sorted({day["date"] for _, pnl in slices for day in pnl.days})
    start, end = _select_window(f"janus_{mode}", [{"date": d} for d in dates]) if dates else (date.min, date.max)
    with card_grid(2):
        render_metric_card("Account value", f"${account_value:,.2f}")
        render_metric_card("Total P&L", signed_usd(total_pnl), tone="positive" if total_pnl >= 0 else "negative")
    rows = [asdict(row) for row, _ in slices]
    # What the account holds beyond the slices (cash no budget covers, price differences between the two sources): the value column then adds up to the account value.
    # The other columns are left out on purpose: pandas shows them empty.
    unallocated = {"strategy": "Unallocated cash", "value": round(account_value - sum(row["value"] for row in rows), 2)}
    st.dataframe(
        pd.DataFrame([*rows, unallocated])[["strategy", "value", "return_pct", "max_drawdown_pct", "budget", "cash"]],  # the result first, as on Live
        hide_index=True,
        width="stretch",
        column_config={
            "strategy": st.column_config.TextColumn("Strategy", width=130),
            "budget": st.column_config.NumberColumn("Budget", format="$%,.2f"),
            "value": st.column_config.NumberColumn("Total value (inc. cash)", width=130, format="$%,.2f"),
            "cash": st.column_config.NumberColumn("Remaining cash", format="$%,.2f"),
            "return_pct": st.column_config.NumberColumn("Return", width="small", format="%+.2f%%"),
            "max_drawdown_pct": st.column_config.NumberColumn("Max drawdown", format="%.2f%%"),
        },
    )
    for row, pnl in slices:
        _render_returns(row.strategy, mode, today, pnl, start, end)
