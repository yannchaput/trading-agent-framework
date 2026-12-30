"""Janus slices for the dashboard: each strategy's share of the shared Alpaca account, read from the Janus ledger.

Streamlit-free and read-only: a missing ledger means no fills, never a new database. This is the ledger-to-dashboard
seam, the only place the ledger's `Decimal` money becomes float.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import date, timedelta
from pathlib import Path
from typing import Any, cast

from trading_agent_framework.brokers.alpaca.client import build_stock_data_client, build_trading_client
from trading_agent_framework.brokers.janus.config import config_path, janus_trading_env, ledger_path, load_budgets, load_short_strategies
from trading_agent_framework.brokers.janus.ledger import Holding, JanusLedger
from trading_agent_framework.config.env import AlpacaCredentials, TradingMode
from trading_agent_framework.dashboard import account_reader
from trading_agent_framework.dashboard.pnl import AccountPnl, BrokerPosition, Dividend, Fill, daily_account_pnl, market_day


def janus_budgets(mode: str, project_root: Path) -> dict[str, float]:
    """Every configured strategy's budget in dollars; `{}` when the mode has no Janus config."""
    path = config_path(project_root, TradingMode(mode))
    if not path.exists():
        return {}
    return {name: float(budget) for name, budget in load_budgets(path).items()}


def slice_fills(ledger: JanusLedger, strategy: str) -> list[Fill]:
    """One `Fill` per filled ledger order of the strategy, in send order (`daily_account_pnl` sorts them by time)."""
    return [
        Fill(
            time=order.filled_at or order.created_at,
            symbol=order.symbol,
            side=order.side,
            qty=float(order.filled_quantity),
            price=float(order.avg_fill_price or 0),  # a filled row without a price makes `ledger.holdings` raise
        )
        for order in ledger.filled_orders(strategy)
    ]


def slice_dividends(ledger: JanusLedger, strategy: str) -> list[Dividend]:
    """The strategy's share of every dividend, oldest first."""
    return [Dividend(day=day, amount=float(amount)) for day, amount in ledger.dividends(strategy)]


def _read_ledger(strategy: str, mode: str, project_root: Path, short: bool) -> tuple[list[Fill], list[Dividend], dict[str, Holding], float]:
    """The slice's fills, dividends, holdings and cash flow; all empty when the ledger file does not exist."""
    path = ledger_path(project_root, TradingMode(mode))
    if not path.exists():
        return [], [], {}, 0.0
    ledger = JanusLedger(path)
    try:
        return slice_fills(ledger, strategy), slice_dividends(ledger, strategy), ledger.holdings(strategy, short=short), float(ledger.cash_flow(strategy))
    finally:
        ledger.close()


def _position(symbol: str, holding: Holding, closes: dict[date, float], latest: float | None) -> BrokerPosition:
    """A slice's holding (negative when short) priced at its latest trade, else its latest daily close; its unrealized P&L from the average cost (unpriced without either)."""
    qty, cost = float(holding.quantity), float(holding.average_cost)
    price = latest
    if price is None and closes:
        price = closes[max(closes)]
    if price is None:
        return BrokerPosition(symbol, qty, cost, None, None, None, None)
    gain = price / cost - 1 if qty > 0 else 1 - price / cost
    return BrokerPosition(symbol, qty, cost, price, qty * price, qty * (price - cost), gain)


def _slice_pnl(strategy: str, mode: str, project_root: Path, data: account_reader.AccountDataClient, today: date) -> tuple[AccountPnl, float]:
    """The slice's P&L and its cash flow (money in minus money out since the budget)."""
    config = config_path(project_root, TradingMode(mode))
    short = config.exists() and strategy in load_short_strategies(config)
    fills, dividends, holdings, cash_flow = _read_ledger(strategy, mode, project_root, short)
    closes: dict[str, dict[date, float]] = {}
    if fills:
        first_day = min(market_day(fill.time) for fill in fills)
        closes = account_reader.fetch_daily_closes(data, sorted({fill.symbol for fill in fills}), first_day, today)
    latest = account_reader.fetch_latest_prices(data, sorted(holdings))  # today's price: the daily closes stop at yesterday
    positions = [_position(symbol, holding, closes.get(symbol, {}), latest.get(symbol)) for symbol, holding in holdings.items()]
    return daily_account_pnl(fills, [], closes, positions, today, dividends, allow_short=short), cash_flow


def load_slice_pnl(strategy: str, mode: str, project_root: Path, data: account_reader.AccountDataClient, today: date) -> AccountPnl:
    """The slice's daily P&L: its ledger fills and dividends replayed at average cost, its holdings at the latest trade (else the latest close)."""
    return _slice_pnl(strategy, mode, project_root, data, today)[0]


def slice_equity_closes(budget: float, pnl: AccountPnl) -> dict[date, float]:
    """The slice's equity at each day's close: the budget plus the realized P&L so far plus that close's unrealized P&L.

    The day before the first day holds the budget, so the first day's return has a base.
    """
    if not pnl.days:
        return {}
    equity = {date.fromisoformat(pnl.days[0]["date"]) - timedelta(days=1): budget}
    realized = 0.0
    for day in pnl.days:
        realized += day["realized"]
        equity[date.fromisoformat(day["date"])] = round(budget + realized + day["unrealized"], 2)
    return equity


def _max_drawdown_pct(budget: float, equity: list[float]) -> float:
    """The deepest fall from a running peak, in percent (0 or negative); the budget is the first peak."""
    peak, deepest = budget, 0.0
    for value in equity:
        peak = max(peak, value)
        deepest = min(deepest, (value / peak - 1) * 100)
    return round(deepest, 2)


@dataclass(frozen=True, slots=True)
class JanusRow:
    """One slice of the Janus tab, in dollars and percent."""

    strategy: str
    budget: float
    value: float  # budget + realized + unrealized now
    cash: float  # budget + the ledger's cash flow
    return_pct: float  # value over budget
    max_drawdown_pct: float  # over the daily equity closes, 0 or negative


def janus_overview(mode: str, project_root: Path, today: date) -> tuple[float, float, list[tuple[JanusRow, AccountPnl]]]:
    """The shared account's value, the slices' total P&L (each value minus its budget) and one row per configured slice with its P&L.

    The account is read with the Janus config's trading keys, the account every slice trades; the daily closes with
    the first configured strategy's market-data keys. The caller checks that the config lists a strategy. Each
    slice's P&L comes back with its row, so the page draws its daily returns without fetching its closes again.

    Raises:
        ConfigurationError: When the config's credentials are refused (`janus_trading_env`) or that env file is missing.
    """
    budgets = janus_budgets(mode, project_root)
    janus_mode = TradingMode(mode)
    trading_creds = AlpacaCredentials.for_trading(env=janus_trading_env(config_path(project_root, janus_mode), janus_mode))
    data_creds = account_reader.load_data_credentials(next(iter(budgets)), mode, project_root / "env")
    trading = cast(account_reader.AccountTradingClient, build_trading_client(trading_creds))
    data = cast(account_reader.AccountDataClient, build_stock_data_client(data_creds))
    account_value = float(cast(dict[str, Any], trading.get("/account"))["portfolio_value"])
    slices = []
    for strategy, budget in budgets.items():
        pnl, cash_flow = _slice_pnl(strategy, mode, project_root, data, today)
        value = budget + pnl.realized_total + pnl.unrealized_now
        drawdown = _max_drawdown_pct(budget, list(slice_equity_closes(budget, pnl).values()))
        row = JanusRow(strategy, budget, round(value, 2), round(budget + cash_flow, 2), round((value / budget - 1) * 100, 2), drawdown)
        slices.append((row, pnl))
    return account_value, round(sum(row.value - row.budget for row, _ in slices), 2), slices
