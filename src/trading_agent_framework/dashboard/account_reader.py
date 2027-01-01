"""A strategy's Alpaca or Tastytrade account for the Live and Paper tabs: env-file discovery, credentials and read-only fetches.

Streamlit-free. Keys are read with `dotenv_values` -- never `load_dotenv` -- so one strategy's keys never reach
`os.environ` and switching strategies cannot mix accounts.
"""

from __future__ import annotations

from collections.abc import Sequence
from contextlib import closing
from dataclasses import replace
from datetime import UTC, date, datetime, time, timedelta
from pathlib import Path
from typing import TYPE_CHECKING, Any, Protocol, cast

from alpaca.data.enums import Adjustment, DataFeed
from alpaca.data.requests import StockBarsRequest, StockLatestTradeRequest
from alpaca.data.timeframe import TimeFrame
from alpaca.trading.enums import PositionSide
from dotenv import dotenv_values

from trading_agent_framework.backtesting.data.yahoo_daily_bars import HISTORY_BARS, YahooDailyBars
from trading_agent_framework.brokers.alpaca import market_data
from trading_agent_framework.brokers.alpaca.client import build_stock_data_client, build_trading_client
from trading_agent_framework.brokers.tastytrade.client import TastytradeSession
from trading_agent_framework.config.env import AlpacaCredentials, BrokerKind, BrokerSettings, TastytradeSettings, TradingMode, find_project_root
from trading_agent_framework.dashboard import janus_reader, tastytrade_reader
from trading_agent_framework.dashboard.pnl import AccountPnl, BrokerPosition, Dividend, Fee, Fill, ReturnBases, daily_account_pnl, market_day
from trading_agent_framework.entities.asset import Asset
from trading_agent_framework.utils.clock import MARKET_TZ
from trading_agent_framework.utils.errors import ConfigurationError

if TYPE_CHECKING:
    from alpaca.data.models import BarSet, Trade
    from alpaca.trading.models import Position

    from trading_agent_framework.entities.bars import Bars


def default_env_dir() -> Path:
    """The project's `env` directory."""
    return find_project_root() / "env"


def _env_values(path: Path) -> dict[str, str]:
    """Key/value pairs of an env file, with missing values as empty strings."""
    return {key: value or "" for key, value in dotenv_values(path).items()}


def _janus_budgets(mode: str, env_dir: Path) -> dict[str, float]:
    """The mode's Janus budgets; `{}` when the config is broken, so standalone strategies stay readable (the page shows the error)."""
    try:
        return janus_reader.janus_budgets(mode, env_dir.parent)
    except ConfigurationError:
        return {}


def is_janus(strategy: str, mode: str, env_dir: Path) -> bool:
    """Whether the mode's Janus config lists the strategy: it trades a slice, with the Janus config's keys."""
    return strategy in _janus_budgets(mode, env_dir)


_DISPLAY_VALUES = frozenset({"true", "1", "yes"})
_DASHBOARD_BROKERS = frozenset({BrokerKind.ALPACA, BrokerKind.TASTYTRADE})


def strategies_for_mode(mode: str, env_dir: Path) -> list[str]:
    """The strategies trading on Alpaca or Tastytrade that the dashboard shows.

    A strategy qualifies when it has an `env_dir/.env.<strategy>.<mode>` file trading on one of them (no `BROKER` means
    alpaca) and opted in with `DASHBOARD_DISPLAY=true` (missing means hidden: a retired strategy keeps its file off the picker).
    Every strategy of the mode's Janus config is listed too.
    """
    if not env_dir.is_dir():
        return []
    janus = _janus_budgets(mode, env_dir)
    prefix, suffix = ".env.", f".{mode}"
    names = []
    for path in env_dir.glob(f"{prefix}*{suffix}"):
        values = _env_values(path)
        broker = (values.get("BROKER") or "alpaca").strip().lower()
        displayed = values.get("DASHBOARD_DISPLAY", "").strip().lower() in _DISPLAY_VALUES
        if broker in _DASHBOARD_BROKERS and displayed:
            names.append(path.name[len(prefix) : -len(suffix)])
    return sorted(set(names) | set(janus))


def _strategy_env(strategy: str, mode: str, env_dir: Path) -> dict[str, str]:
    """The values of `env_dir/.env.<strategy>.<mode>`."""
    path = env_dir / f".env.{strategy}.{mode}"
    if not path.is_file():
        raise ConfigurationError(f"{path} not found")
    return _env_values(path)


def load_account_credentials(strategy: str, mode: str, env_dir: Path) -> tuple[AlpacaCredentials, AlpacaCredentials]:
    """The Alpaca trading and market-data keys of `env_dir/.env.<strategy>.<mode>`."""
    values = _strategy_env(strategy, mode, env_dir)
    return AlpacaCredentials.for_trading(env=values), AlpacaCredentials.for_data(env=values)


def load_data_credentials(strategy: str, mode: str, env_dir: Path) -> AlpacaCredentials:
    """The Alpaca market-data keys of `env_dir/.env.<strategy>.<mode>` (a Janus strategy needs no trading keys there)."""
    return AlpacaCredentials.for_data(env=_strategy_env(strategy, mode, env_dir))


def _tastytrade_settings(values: dict[str, str]) -> TastytradeSettings:
    """The file's Tastytrade keys and account."""
    return TastytradeSettings.from_env(BrokerSettings.from_env(values).is_paper, env=values)


def account_settings(strategy: str, mode: str, env_dir: Path) -> BrokerSettings:
    """The broker the strategy trades on, and whether its keys hit that broker's paper (Tastytrade: sandbox) endpoint, whatever its mode.

    Raises `ConfigurationError`, naming the variable, when that broker's keys are missing. A Janus strategy trades
    Alpaca with the Janus config's keys, paper for the paper config: its own env file is not read.
    """
    if is_janus(strategy, mode, env_dir):
        return BrokerSettings(kind=BrokerKind.ALPACA, is_paper=mode == TradingMode.PAPER.value)
    values = _strategy_env(strategy, mode, env_dir)
    settings = BrokerSettings.from_env(values)
    if settings.kind == BrokerKind.TASTYTRADE:
        _tastytrade_settings(values)
    else:
        AlpacaCredentials.for_trading(env=values)
    return settings


PAGE_SIZE = 100  # Alpaca's maximum for /account/activities
BENCHMARK_SYMBOL = "SPY"  # what the daily % is compared with, as in the backtests
_BASE_DAYS = 7  # calendar days read before the first day, so that day has a base even over a long weekend


class AccountTradingClient(Protocol):
    """The only `TradingClient` calls the dashboard makes: GETs. No order method, so the reader cannot trade."""

    def get(self, path: str, data: dict[str, Any] | str | None = None, **kwargs: Any) -> Any:
        """GET an Alpaca trading API path."""
        ...

    def get_all_positions(self) -> list[Position]:
        """List every open position."""
        ...


class BenchmarkBars(Protocol):
    """`strategies.common.yahoo_daily_bars.YahooDailyBars`: the backtests' own daily bars, each stamped at its session's close."""

    def bars(self, symbols: Sequence[str], today: date) -> dict[str, Bars]:
        """Benchmark bars for `symbols` up to `today`."""
        ...


class AccountDataClient(Protocol):
    """The slice of the Alpaca data client the dashboard reads."""

    def get_stock_bars(self, request_params: StockBarsRequest) -> BarSet:
        """Fetch stock bars for the request."""
        ...

    def get_stock_latest_trade(self, request_params: StockLatestTradeRequest) -> dict[str, Trade]:
        """Fetch the latest trade per requested symbol."""
        ...


def _parse_activity(item: dict[str, Any]) -> Fill | Fee | Dividend | None:
    """Parse one account-activity item into a fill, fee or dividend; `None` for other kinds."""
    # Parsed by hand: the Trading API's activities have no `account_id`, which alpaca-py's activity models require.
    kind = item.get("activity_type")
    if kind == "FILL":
        return Fill(
            time=datetime.fromisoformat(item["transaction_time"]),
            symbol=item["symbol"],
            side=item["side"],
            qty=float(item["qty"]),
            price=float(item["price"]),
        )
    if kind == "FEE" and item.get("status") != "canceled":
        return Fee(day=date.fromisoformat(str(item["date"])[:10]), amount=float(item["net_amount"]))
    if kind in ("DIV", "DIVNRA"):  # DIVNRA: the non-resident tax withheld on a dividend, negative
        return Dividend(day=date.fromisoformat(str(item["date"])[:10]), amount=float(item["net_amount"]))
    return None


def fetch_activities(client: AccountTradingClient) -> tuple[list[Fill], list[Fee], list[Dividend]]:
    """Every fill, fee and dividend (credits and their withholding) of the account, oldest first, following `page_token` until a short page."""
    fills: list[Fill] = []
    fees: list[Fee] = []
    dividends: list[Dividend] = []
    params: dict[str, Any] = {"activity_types": "FILL,FEE,DIV,DIVNRA", "direction": "asc", "page_size": PAGE_SIZE}
    while True:
        page = cast(list[dict[str, Any]], client.get("/account/activities", params))
        for item in page:
            parsed = _parse_activity(item)
            if isinstance(parsed, Fill):
                fills.append(parsed)
            elif isinstance(parsed, Fee):
                fees.append(parsed)
            elif isinstance(parsed, Dividend):
                dividends.append(parsed)
        if len(page) < PAGE_SIZE:
            return fills, fees, dividends
        params = {**params, "page_token": page[-1]["id"]}


def fetch_daily_closes(client: AccountDataClient, symbols: Sequence[str], first_day: date, today: date, adjustment: Adjustment = Adjustment.RAW) -> dict[str, dict[date, float]]:
    """IEX daily closes from `first_day` up to, not including, today; raw by default (unadjusted, like the fills)."""
    if not symbols or first_day >= today:
        return {}
    request = StockBarsRequest(
        symbol_or_symbols=list(symbols),
        timeframe=cast(TimeFrame, TimeFrame.Day),
        start=datetime.combine(first_day, time.min, MARKET_TZ),
        end=datetime.combine(today, time.min, MARKET_TZ),
        feed=DataFeed.IEX,
        adjustment=adjustment,
    )
    barset = client.get_stock_bars(request)
    return {symbol: {market_day(bar.timestamp): bar.close for bar in bars} for symbol, bars in barset.data.items() if bars}


def fetch_latest_prices(client: AccountDataClient, symbols: Sequence[str]) -> dict[str, float]:
    """The latest IEX trade price per symbol, today's price before the close; a symbol without a trade is absent."""
    if not symbols:
        return {}
    assets = [Asset(symbol) for symbol in symbols]
    # shortcut: one request, no 150-symbol chunking (like fetch_daily_closes); chunk if a slice ever holds that many.
    prices = market_data.parse_latest_trades(client.get_stock_latest_trade(market_data.build_latest_trade_request(assets)), assets)
    return {asset.symbol: float(price) for asset, price in prices.items() if price is not None}


def fetch_benchmark_closes(source: BenchmarkBars, data: AccountDataClient, first_day: date, today: date) -> dict[date, float]:
    """The benchmark's closes from a week before `first_day` to today, whose bar is still forming (its close is the latest price).

    Yahoo's, like the backtests': consolidated, official closes, split- and dividend-adjusted. Yahoo sometimes lacks a
    whole session: that day takes Alpaca's close, adjusted the same way.
    """
    start = first_day - timedelta(days=_BASE_DAYS)
    closes = fetch_daily_closes(data, [BENCHMARK_SYMBOL], start, today, Adjustment.ALL).get(BENCHMARK_SYMBOL, {})
    bars = source.bars([BENCHMARK_SYMBOL], today).get(BENCHMARK_SYMBOL)
    if bars is not None:
        closes |= {market_day(cast(datetime, stamp)): float(cast(float, close)) for stamp, close in bars.df["close"].items()}
    return {day: close for day, close in closes.items() if day >= start}


def fetch_equity_closes(client: AccountTradingClient, first_day: date, today: date) -> dict[date, float]:
    """The account's equity at each close from a week before `first_day` (so the first day has a base) to today.

    Alpaca's portfolio history labels a close with the *next* calendar day (Monday's close under Tuesday, Friday's
    under Saturday), so the date is moved back by one. Equity is 0 before the account is funded: kept, and read as
    "no base" downstream.
    """
    history = cast(
        dict[str, Any],
        client.get("/account/portfolio/history", {"timeframe": "1D", "start": (first_day - timedelta(days=_BASE_DAYS)).isoformat(), "end": (today + timedelta(days=1)).isoformat()}),
    )
    return {
        datetime.fromtimestamp(stamp, UTC).date() - timedelta(days=1): float(equity)
        for stamp, equity in zip(history.get("timestamp") or [], history.get("equity") or [], strict=True)
        if equity is not None
    }


def _float(value: str | None) -> float | None:
    """`value` as a float; `None` stays `None`."""
    return None if value is None else float(value)


def to_broker_position(position: Position) -> BrokerPosition:
    """Convert an Alpaca position to the project's position, a short's quantity negative."""
    qty = float(position.qty)
    return BrokerPosition(
        symbol=position.symbol,
        qty=-abs(qty) if position.side == PositionSide.SHORT else qty,
        avg_entry_price=float(position.avg_entry_price),
        current_price=_float(position.current_price),
        market_value=_float(position.market_value),
        unrealized_pl=_float(position.unrealized_pl),
        unrealized_plpc=_float(position.unrealized_plpc),
    )


def load_account_pnl(trading: AccountTradingClient, data: AccountDataClient, today: date) -> AccountPnl:
    """The account's daily P&L: its fills and fees, the daily closes of every symbol it traded, its positions now."""
    positions = [to_broker_position(p) for p in trading.get_all_positions()]
    return _replay(fetch_activities(trading), positions, data, today)


def _replay(activities: tuple[list[Fill], list[Fee], list[Dividend]], positions: list[BrokerPosition], data: AccountDataClient, today: date) -> AccountPnl:
    """Replay a broker's activities against the daily closes of every symbol it traded."""
    fills, fees, dividends = activities
    closes: dict[str, dict[date, float]] = {}
    if fills:
        first_day = min(market_day(f.time) for f in fills)
        closes = fetch_daily_closes(data, sorted({f.symbol for f in fills}), first_day, today)
    allow_short = any(f.side == "sell_short" for f in fills)  # only an account that shorted reads an unmatched sale as a short
    return daily_account_pnl(fills, fees, closes, positions, today, dividends, allow_short)


def load_return_bases(trading: AccountTradingClient, benchmark: BenchmarkBars, data: AccountDataClient, first_day: date, today: date) -> ReturnBases:
    """What the daily % are measured against: the account's equity at each close and the benchmark's closes, both from a week before `first_day` (the first fill's day)."""
    return ReturnBases(equity=fetch_equity_closes(trading, first_day, today), benchmark=fetch_benchmark_closes(benchmark, data, first_day, today))


def load_strategy_pnl(strategy: str, mode: str, env_dir: Path, today: date) -> AccountPnl:
    """The daily P&L of the strategy's broker account, fetched now. The daily closes are Alpaca's for every broker.

    A strategy of the mode's Janus config gets its own slice, from the Janus ledger, not the whole account.
    """
    if is_janus(strategy, mode, env_dir):
        data = cast(AccountDataClient, build_stock_data_client(load_data_credentials(strategy, mode, env_dir)))
        return janus_reader.load_slice_pnl(strategy, mode, env_dir.parent, data, today)
    values = _strategy_env(strategy, mode, env_dir)
    if BrokerSettings.from_env(values).kind == BrokerKind.TASTYTRADE:
        data = cast(AccountDataClient, build_stock_data_client(AlpacaCredentials.for_data(env=values)))
        settings = _tastytrade_settings(values)
        with closing(TastytradeSession(settings)) as session:
            activities, ignored = tastytrade_reader.fetch_transactions(session, settings.account_number)
            pnl = _replay(activities, tastytrade_reader.fetch_positions(session, settings.account_number), data, today)
        return replace(pnl, ignored=ignored)
    trading_creds, data_creds = load_account_credentials(strategy, mode, env_dir)
    trading = cast(AccountTradingClient, build_trading_client(trading_creds))
    data = cast(AccountDataClient, build_stock_data_client(data_creds))
    return load_account_pnl(trading, data, today)


def load_account_value(strategy: str, mode: str, env_dir: Path, pnl: AccountPnl) -> float:
    """The strategy's account value now, cash included, as its broker reports it.

    A Janus slice's is its budget plus `pnl` (the P&L the caller already loaded), like its row on the Janus tab.
    """
    budgets = _janus_budgets(mode, env_dir)
    if strategy in budgets:
        return round(budgets[strategy] + pnl.realized_total + pnl.unrealized_now, 2)
    values = _strategy_env(strategy, mode, env_dir)
    if BrokerSettings.from_env(values).kind == BrokerKind.TASTYTRADE:
        settings = _tastytrade_settings(values)
        with closing(TastytradeSession(settings)) as session:
            return tastytrade_reader.fetch_account_value(session, settings.account_number)
    trading = cast(AccountTradingClient, build_trading_client(AlpacaCredentials.for_trading(env=values)))
    return float(cast(dict[str, Any], trading.get("/account"))["portfolio_value"])


def load_strategy_return_bases(strategy: str, mode: str, env_dir: Path, first_day: date, today: date, pnl: AccountPnl) -> ReturnBases:
    """The equity and benchmark closes the strategy's daily % are measured against, fetched now.

    A Janus slice's equity is its budget plus `pnl` (the P&L the caller already loaded), so its closes are not fetched again.
    """
    # One Yahoo bar per session: enough of them to reach back a week before the first day.
    benchmark = YahooDailyBars(history=max(HISTORY_BARS, (today - first_day).days + _BASE_DAYS))
    data = cast(AccountDataClient, build_stock_data_client(load_data_credentials(strategy, mode, env_dir)))
    budgets = _janus_budgets(mode, env_dir)
    if strategy in budgets:  # a Janus slice: its own equity, the budget plus its P&L
        equity = janus_reader.slice_equity_closes(budgets[strategy], pnl)
        return ReturnBases(equity=equity, benchmark=fetch_benchmark_closes(benchmark, data, first_day, today))
    values = _strategy_env(strategy, mode, env_dir)
    if BrokerSettings.from_env(values).kind == BrokerKind.TASTYTRADE:
        settings = _tastytrade_settings(values)
        with closing(TastytradeSession(settings)) as session:
            equity = tastytrade_reader.fetch_equity_snapshots(session, settings.account_number, first_day - timedelta(days=_BASE_DAYS), today)
        return ReturnBases(equity=equity, benchmark=fetch_benchmark_closes(benchmark, data, first_day, today))
    trading_creds, _ = load_account_credentials(strategy, mode, env_dir)
    trading = cast(AccountTradingClient, build_trading_client(trading_creds))
    return load_return_bases(trading, benchmark, data, first_day, today)
