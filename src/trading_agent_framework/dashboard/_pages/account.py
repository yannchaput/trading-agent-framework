"""Live and Paper tabs: one strategy's realized and unrealized P&L per day, rebuilt from its Alpaca or Tastytrade account."""

from __future__ import annotations

import time
from dataclasses import asdict
from datetime import date, datetime
from typing import Any

import pandas as pd
import streamlit as st
from alpaca.common.exceptions import APIError
from requests import RequestException

from trading_agent_framework.dashboard import account_reader, janus_reader
from trading_agent_framework.dashboard.components.charts import account_pnl_chart, account_returns_chart, signed_usd
from trading_agent_framework.dashboard.components.metric_cards import card_grid, render_metric_card
from trading_agent_framework.dashboard.pnl import AccountPnl, ReturnBases, daily_returns_pct, days_between
from trading_agent_framework.utils.clock import MARKET_TZ
from trading_agent_framework.utils.errors import BrokerError, ConfigurationError, YahooDataError

# Cache lifetime and page refresh share one period, so each refresh refetches (the timer ticks after the fetch).
REFRESH_EVERY = "2m"
_REFRESH_SECONDS = 120


@st.fragment(run_every=REFRESH_EVERY)
def _tick() -> None:
    if time.monotonic() - st.session_state["refresh_stamp"] >= _REFRESH_SECONDS - 1:
        st.rerun()


def auto_refresh() -> None:
    """Rerun the whole page every 2 minutes.

    Every full run (first load, a widget) stamps the time before the fragment's first run, which then finds it fresh;
    only a timed run finds it 2 minutes old, so a user's own click never loops.
    """
    st.session_state["refresh_stamp"] = time.monotonic()
    _tick()


# Why the broker's unrealized figure differs from the replay's, which keeps the cost the realized P&L uses.
_BROKER_COST_BASIS = {
    "alpaca": "Alpaca's own unrealized figure is {figure}: it keeps a FIFO cost basis for positions held overnight, while this page keeps the average cost the realized P&L uses.",
    "tastytrade": "At Tastytrade's average open price the unrealized figure is {figure}: that price leaves out the fees, while this page's average cost, the one the realized P&L uses, counts them.",
}


@st.cache_data(show_spinner="Fetching the account from the broker...", ttl=REFRESH_EVERY, max_entries=32)
def account_pnl(strategy: str, mode: str, today: date) -> tuple[AccountPnl, float]:
    """The strategy's daily P&L and its account value, cached together for 2 minutes so the cards agree."""
    # Keyed by name, mode and day only: the keys are re-read from the env file inside, never cached or shown.
    env_dir = account_reader.default_env_dir()
    pnl = account_reader.load_strategy_pnl(strategy, mode, env_dir, today)
    return pnl, account_reader.load_account_value(strategy, mode, env_dir, pnl)


@st.cache_data(show_spinner=False, ttl=REFRESH_EVERY, max_entries=32)
def return_bases(strategy: str, mode: str, first_day: date, today: date, _pnl: AccountPnl) -> ReturnBases:
    """The strategy's equity and SPY closes behind its daily %, cached for 2 minutes (shared with the Janus tab).

    `_pnl` is the strategy's P&L already loaded (a Janus slice's equity is built from it); the leading underscore keeps
    it out of the cache key, which the strategy, mode and day already fix.
    """
    return account_reader.load_strategy_return_bases(strategy, mode, account_reader.default_env_dir(), first_day, today, _pnl)


def _problems(pnl: AccountPnl) -> list[str]:
    problems = [f"{symbol}: the fills give {replayed:g} shares, the broker holds {held:g}" for symbol, replayed, held in pnl.mismatches]
    problems += [f"{symbol}: {qty:g} shares sold with no recorded buy (their P&L is missing)" for symbol, qty in pnl.unmatched_sales.items()]
    problems += [f"{symbol}: no daily close, left out of the unrealized P&L before today" for symbol in pnl.unpriced]
    problems += [f"cash entry not counted in the P&L: {entry}" for entry in pnl.ignored]
    return problems


def _select_window(mode: str, days: list[dict[str, Any]]) -> tuple[date, date]:
    """The sidebar's Start/End date inputs, bounded by the first and last day of the history and defaulting to all of it.

    The choice is kept under a plain session key, like the strategy: another tab's run does not draw these widgets.
    """
    first, last = date.fromisoformat(days[0]["date"]), date.fromisoformat(days[-1]["date"])
    remembered = st.session_state.get(f"account_window_{mode}", (first, last))
    start, end = (min(max(day, first), last) for day in remembered)
    # The bounds are in the key: a history that grew or another strategy gets a fresh widget, never a stale out-of-range value.
    scope = f"{mode}_{first}_{last}"
    start = st.sidebar.date_input("Start date", value=start, min_value=first, max_value=last, key=f"account_start_{scope}")
    end = st.sidebar.date_input("End date", value=end, min_value=first, max_value=last, key=f"account_end_{scope}")
    st.session_state[f"account_window_{mode}"] = (start, end)
    if start > end:
        st.sidebar.error("The start date is after the end date.")
    return start, end


def _render_metrics(account_value: float, pnl: AccountPnl, realized: float) -> None:
    total = realized + pnl.unrealized_now
    cards = [("Realized", realized), ("Unrealized now", pnl.unrealized_now), ("Total", total)]
    with card_grid(len(cards) + 1):
        render_metric_card("Account value", f"${account_value:,.2f}")
        for label, value in cards:
            render_metric_card(label, signed_usd(value), tone="positive" if value >= 0 else "negative")


def _render_returns(strategy: str, mode: str, pnl: AccountPnl, start: date, end: date) -> None:
    """The strategy's and SPY's daily % under the P&L plot.

    The percentages are worked out over the whole history and
    then cut to the window, so the window's first day still has its base. A failed fetch costs this plot only.
    """
    try:
        bases = return_bases(strategy, mode, date.fromisoformat(pnl.days[0]["date"]), datetime.now(MARKET_TZ).date(), pnl)
    except (APIError, RequestException, BrokerError, YahooDataError) as exc:
        st.warning(f"Could not load the daily returns: {exc}")
        return
    st.plotly_chart(account_returns_chart(days_between(daily_returns_pct(pnl.days, bases), start, end), account_reader.BENCHMARK_SYMBOL), width="stretch")
    st.caption(
        "Each point is the day's move against the day before, in percent, so the two lines compare: the strategy's P&L of "
        f"the day over the account's equity at the previous close, and {account_reader.BENCHMARK_SYMBOL}'s close over its previous close (Yahoo's, as in the backtests). "
        "Deposits and withdrawals change the equity base, not the P&L."
    )


# The result first: a phone shows the first columns only, the others need a swipe.
_POSITION_COLUMNS = ["symbol", "unrealized_pl", "unrealized_plpc", "market_value", "qty", "avg_entry_price", "current_price"]


def _render_positions(pnl: AccountPnl) -> None:
    st.subheader("Open positions")
    if not pnl.positions:
        st.caption("No open position.")
        return
    frame = pd.DataFrame([asdict(p) for p in pnl.positions])[_POSITION_COLUMNS]
    frame["unrealized_plpc"] = frame["unrealized_plpc"] * 100
    st.dataframe(
        frame,
        hide_index=True,
        width="stretch",
        column_config={
            "symbol": st.column_config.TextColumn("Symbol", pinned=True),
            "qty": st.column_config.NumberColumn("Qty", format="%g"),
            "avg_entry_price": st.column_config.NumberColumn("Avg cost", format="$%.2f"),
            "current_price": st.column_config.NumberColumn("Price", format="$%.2f"),
            "market_value": st.column_config.NumberColumn("Value", format="$%,.2f"),
            "unrealized_pl": st.column_config.NumberColumn("Unrealized", format="$%,.2f"),
            "unrealized_plpc": st.column_config.NumberColumn("Unrealized %", format="%.2f%%"),
        },
    )


def page_account(mode: str) -> None:
    """One tab: the sidebar picks the strategy, the page shows its account's P&L per day and its open positions."""
    st.title(mode.capitalize())
    auto_refresh()
    try:
        janus_reader.janus_budgets(mode, account_reader.default_env_dir().parent)
    except ConfigurationError as exc:
        st.error(f"{str(exc).rstrip('.')}. Until it is fixed, only the DASHBOARD_DISPLAY strategies are listed, and a strategy run under Janus shows its whole account's P&L, not its slice.")
    strategies = account_reader.strategies_for_mode(mode, account_reader.default_env_dir())
    if not strategies:
        st.info(f"No strategy to show for {mode}: add DASHBOARD_DISPLAY=true to an env/.env.<strategy>.{mode} file with BROKER=alpaca or tastytrade.")
        return

    # The choice is kept under a plain session key: Streamlit drops the widget's own state on a run that does not
    # draw it, i.e. whenever another tab is open.
    remembered = f"account_strategy_{mode}"
    chosen = st.session_state.get(remembered)
    strategy = st.sidebar.selectbox(
        "Strategy",
        strategies,
        index=strategies.index(chosen) if chosen in strategies else 0,
        key=f"account_strategy_select_{mode}",
    )
    st.session_state[remembered] = strategy
    if st.sidebar.button("Refresh", icon=":material/refresh:", width="stretch", key=f"account_refresh_{mode}"):
        account_pnl.clear()
        return_bases.clear()

    try:
        # The account the keys really hit, which the env file's name may not say (BROKER_API_IS_PAPER).
        settings = account_reader.account_settings(strategy, mode, account_reader.default_env_dir())
        is_paper, name = settings.is_paper, settings.kind.value.capitalize()
        janus = " (Janus)" if account_reader.is_janus(strategy, mode, account_reader.default_env_dir()) else ""
        st.caption(f"{strategy} · {'paper' if is_paper else 'live'} {name} account{janus}")
        if is_paper != (mode == "paper"):
            st.warning(f"env/.env.{strategy}.{mode} points at the {'PAPER' if is_paper else 'LIVE'} {name} account (BROKER_API_IS_PAPER={'true' if is_paper else 'false'}), not a {mode} one.")
        pnl, account_value = account_pnl(strategy, mode, datetime.now(MARKET_TZ).date())
    except ConfigurationError as exc:
        st.error(f"env/.env.{strategy}.{mode}: {exc}")
        return
    except (APIError, RequestException) as exc:
        st.error(f"Could not reach Alpaca: {exc}")  # also a Tastytrade strategy's daily closes
        return
    except BrokerError as exc:
        st.error(f"Could not reach Tastytrade: {exc}")  # only its reader raises this
        return

    if not pnl.days and not pnl.positions:
        st.info("No trades yet.")
        return

    days, realized = pnl.days, pnl.realized_total
    start = end = date.min  # replaced by the sidebar window whenever there are days; only read then
    if pnl.days:
        start, end = _select_window(mode, pnl.days)
        days = days_between(pnl.days, start, end)
        realized = round(sum(day["realized"] for day in days), 2)
    _render_metrics(account_value, pnl, realized)
    if len(days) != len(pnl.days):
        st.caption(f"Realized covers {start} to {end}; unrealized is the open positions now, whatever the window.")
    if abs(pnl.unrealized_now - pnl.broker_unrealized) > 0.005:
        st.caption(_BROKER_COST_BASIS[settings.kind].format(figure=signed_usd(pnl.broker_unrealized)))
    problems = _problems(pnl)
    if problems:
        st.warning("The figures may not fully explain the account:\n\n" + "\n".join(f"- {p}" for p in problems))
    _render_positions(pnl)
    if pnl.days:
        st.plotly_chart(account_pnl_chart(days), width="stretch")
        st.caption(
            "Each point is that day's P&L: the day's sales (net of fees, against the average cost) plus the move of the open "
            "positions' P&L since the previous close; today, at the current price. Hover over or tap a point for the realized part and "
            "the open P&L level at the close. The purple area is that open P&L level at each close."
        )
        _render_returns(strategy, mode, pnl, start, end)
    else:
        st.info("No fill history in this account: only today's unrealized P&L is known.")


def page_live() -> None:
    page_account("live")


def page_paper() -> None:
    page_account("paper")
