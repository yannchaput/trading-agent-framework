"""Say yes or no to the diamonds strategy, from its finished backtests.

Spec: docs/superpowers/specs/2026-12-22-diamonds-in-the-rough-design.md ("The decision"). The pass mark was fixed before any run.

Run from the repo root, with the env file of a strategy that has `ALPACA_DATA_*` and `SEC_EDGAR_USER_AGENT`:
uv run --env-file env/.env.<strategy>.paper python -m scripts.diamonds.decision RUN_DIR [RUN_DIR] [--bull-bear RUN_DIR]
"""

from __future__ import annotations

import argparse
import functools
import json
from collections import Counter, defaultdict
from collections.abc import Callable, Iterable, Mapping, Sequence
from datetime import date, timedelta
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from trading_agent_framework.backtesting.delistings import EndingLookup
from trading_agent_framework.fundamentals.edgar_client import default_client
from trading_agent_framework.utils.clock import MARKET_TZ
from trading_agent_strategies.common.all_stocks.bars import read_bars
from trading_agent_strategies.common.all_stocks.build import AllStocks, ensure_all_stocks
from trading_agent_strategies.common.all_stocks.listings import Listing, owner_at
from trading_agent_strategies.common.all_stocks.sec_records import SecRecords, past_records
from trading_agent_strategies.common.sessions import bar_dates
from trading_agent_strategies.diamonds.parameters import DiamondsParams
from trading_agent_strategies.diamonds.pool import MONTH, YEAR, PoolRow, pool_row

THIN = 1e6  # dollars traded per day
OWN_COST = 0.0005  # what the backtest charges
TOLERANCE = 0.001  # the replay must match the backtest's own equity this closely
MAX_BROKEN = 0.02  # share of the sessions that may have no research
Figures = dict[str, float]


def trade_cost(price: float, dollars_per_day: float) -> float:
    """Cost of one trade as a share of its value: more for a stock that trades little, and never under half a cent per share."""
    share = 0.0005 if dollars_per_day >= 50e6 else 0.0025 if dollars_per_day >= THIN else 0.01
    return max(share, 0.005 / price)


def read_fills(trades: pd.DataFrame, listings: Iterable[Listing]) -> pd.DataFrame:
    """The backtest's fills: `day`, `key` (which company the ticker was), `side`, `quantity`, `price` before slippage, `own_cost` in dollars, `ended`."""
    by_ticker: dict[str, list[Listing]] = defaultdict(list)
    for listing in listings:
        by_ticker[listing.ticker].append(listing)
    days = [moment.date() for moment in pd.DatetimeIndex(trades["time"]).tz_convert(MARKET_TZ)]
    ended = trades["event_kind"].str.startswith("delisting")
    owners: list[str] = []
    last_owner: dict[str, str] = {}
    for symbol, day, end in zip(trades["symbol"], days, ended, strict=True):
        if not end:  # a dead company is paid out sessions after its last bar, when another one may already have its ticker
            owner = owner_at(by_ticker[symbol], day)
            if owner is None:
                raise SystemExit(f"{symbol} was traded on {day} but is not in the universe: was it built again since the run?")
            last_owner[symbol] = owner.key
        owners.append(last_owner[symbol])
    slippage = trades["trade_slippage"].fillna(0.0)
    return pd.DataFrame(
        {
            "day": days,
            "key": owners,
            "side": trades["side"].to_numpy(),
            "quantity": trades["filled_quantity"].to_numpy(dtype=float),
            "price": (trades["price"] - np.where(trades["side"] == "buy", 1, -1) * slippage).to_numpy(dtype=float),
            "own_cost": (trades["trade_cost"].fillna(0.0) + slippage * trades["filled_quantity"]).to_numpy(dtype=float),
            "ended": ended.to_numpy(),
        }
    )


def with_volume(fills: pd.DataFrame, frames: Mapping[str, pd.DataFrame]) -> pd.DataFrame:
    """The fills with `traded_price`, the price paid that day, and `dollars`, the median traded per day over the 20 sessions before."""
    prices, dollars = [], []
    for fill in fills.itertuples():
        frame = frames[str(fill.key)]
        bar = frame[frame.index <= fill.day].iloc[-1]
        past = frame[frame.index < fill.day].iloc[-MONTH:]
        prices.append(fill.price * bar["traded_close"] / bar["close"])
        dollars.append((past["traded_close"] * past["traded_volume"]).median())
    return fills.assign(traded_price=prices, dollars=dollars)


def strict_costs(fills: pd.DataFrame) -> pd.Series:
    """Dollars each fill costs at the strict level; a delisted stock is paid out for free."""
    shares = [0.0 if fill.ended else trade_cost(fill.traded_price, fill.dollars) for fill in fills.itertuples()]
    return fills["quantity"] * fills["price"] * pd.Series(shares, index=fills.index, dtype=float)


def replay(fills: pd.DataFrame, closes: pd.DataFrame, budget: float, costs: pd.Series) -> pd.Series:
    """Portfolio value at each close when the same shares are traded at other costs."""
    sign = np.where(fills["side"] == "buy", 1.0, -1.0)
    spent = (sign * fills["quantity"] * fills["price"] + costs).groupby(fills["day"]).sum()
    cash = budget - spent.reindex(closes.index, fill_value=0.0).cumsum()
    moved = (sign * fills["quantity"]).groupby([fills["day"], fills["key"]]).sum().unstack(fill_value=0.0)
    held = moved.reindex(closes.index, fill_value=0.0).cumsum()
    return cash + (held * closes.ffill()[held.columns].fillna(0.0)).sum(axis=1)


def without_thin(fills: pd.DataFrame) -> pd.DataFrame:
    """The fills without the round trips whose first purchase was of a stock trading under $1 million a day."""
    keep: list[bool] = []
    held: dict[str, float] = defaultdict(float)
    thin: dict[str, bool] = {}
    for fill in fills.itertuples():
        key = str(fill.key)
        if held[key] < 1e-6:
            thin[key] = fill.dollars < THIN
        held[key] += fill.quantity if fill.side == "buy" else -fill.quantity
        keep.append(not thin[key])
    return fills[keep]


def month_pool(frames: Mapping[str, pd.DataFrame], first: date, params: DiamondsParams, min_dollars: float) -> dict[str, PoolRow]:
    """The stocks the strategy could buy on the session `first`, that trade at least `min_dollars` a day."""
    past = {}
    for key, frame in frames.items():
        if at := frame.index.searchsorted(first):
            past[key] = frame.iloc[max(0, at - YEAR - 1) : at]
    newest = max((frame.index[-1] for frame in past.values()), default=None)
    pool = {}
    for key, frame in past.items():
        if frame.index[-1] != newest or first not in frames[key].index:
            continue  # halted, or gone that day
        row = pool_row(key, frame, params)
        if row is not None and row.dollars_per_day >= min_dollars:
            pool[key] = row
    return pool


def stock_path(frame: pd.DataFrame, days: Sequence[date], end: date | None, payout: Callable[[], float]) -> tuple[pd.Series, float]:
    """One dollar in a stock bought at the open of `days[0]`: its value at each close, and at the open of `end` when it is sold.

    A stock that stopped trading is worth its last close times `payout()` from then on.
    """
    cost, last = frame.at[days[0], "open"], frame.index[-1]
    path = frame["close"].reindex(days).ffill() / cost
    if last < (end or days[-1]):
        paid = payout()
        path[path.index > last] *= paid
        return path, frame["close"].iloc[-1] * paid / cost
    if end in frame.index:
        return path, frame.at[end, "open"] / cost
    return path, path.iloc[-1]


def basket(
    frames: Mapping[str, pd.DataFrame],
    members: Mapping[str, set[str]],
    window: Sequence[date],
    params: DiamondsParams,
    payout: Callable[[str], float],
    *,
    cost: Callable[[float, float], float],
    min_dollars: float = 0.0,
) -> tuple[pd.Series, list[int]]:
    """The strategy's stock pool held blindly: equal weights, bought at each month's first open.

    Args:
        frames: Daily bars per company, by date.
        members: Companies listed per month.
        window: The sessions.
        params: The settings of the pool.
        payout: Share of its last price a company that stopped trading paid.
        cost: Share of a trade's value it costs, from the price and the dollars traded per day.
        min_dollars: Leave out stocks trading less per day.

    Returns:
        Its value at each close, after the 1 it starts from, and the number of stocks per month.
    """
    months: dict[str, list[date]] = {}
    for day in window:
        months.setdefault(f"{day:%Y-%m}", []).append(day)
    ends = [days[0] for days in months.values()][1:]
    value = 1.0
    held: dict[str, float] = {}  # value per company
    rows: dict[str, PoolRow] = {}  # what the cost of a trade depends on
    curve = {window[0] - timedelta(days=1): 1.0}  # what was paid, so the first session counts
    sizes: list[int] = []
    for (month, days), end in zip(months.items(), [*ends, None], strict=True):
        pool = month_pool({key: frames[key] for key in members.get(month, ()) if key in frames}, days[0], params, min_dollars)
        rows |= pool
        sizes.append(len(pool))
        target = value / len(pool) if pool else 0.0
        for key in {*pool, *held}:
            traded = abs((target if key in pool else 0.0) - held.get(key, 0.0))
            value -= traded * cost(rows[key].price, rows[key].dollars_per_day)
        if not pool:
            held = {}
            curve |= dict.fromkeys(days, value)
            continue
        share = value / len(pool)
        total = pd.Series(0.0, index=pd.Index(days))
        value, held = 0.0, {}
        for key in pool:
            path, final = stock_path(frames[key], days, end, functools.partial(payout, key))
            total += share * path
            value += share * final
            if end is None or frames[key].index[-1] >= end:  # else it was paid out: there is nothing left to sell
                held[key] = share * final
        curve |= total.to_dict()
    return pd.Series(curve), sizes


def figures(curve: pd.Series) -> Figures:
    """Return, deepest fall and Sharpe ratio (252 sessions, no interest) of a value curve."""
    returns = curve.pct_change().dropna()
    spread = returns.std()
    return {"return": curve.iloc[-1] / curve.iloc[0] - 1, "drawdown": (curve / curve.cummax() - 1).min(), "sharpe": returns.mean() / spread * 252**0.5 if spread > 0 else 0.0}


def spy_mix(strategy: pd.Series, spy: pd.Series) -> tuple[float, pd.Series]:
    """The share of SPY that swings as much as the strategy, and the value of holding it with the rest in cash.

    Above 1 it is SPY bought with borrowed money, free of interest: otherwise a strategy could pass by taking more risk.
    """
    weight = strategy.pct_change().std() / spy.pct_change().std()
    return weight, (1 + weight * spy.pct_change().fillna(0.0)).cumprod()


def verdict(run: Mapping[str, Figures]) -> list[tuple[str, bool]]:
    """The pass mark, at strict costs: every line must hold, in both runs."""
    return [
        ("returns more than the basket", run["strategy"]["return"] > run["basket"]["return"]),
        ("with no deeper fall than the basket", run["strategy"]["drawdown"] >= run["basket"]["drawdown"]),
        ("still returns more than the basket without thin stocks", run["strategy_liquid"]["return"] > run["basket_liquid"]["return"]),
        ("returns more than SPY and cash with the same swings", run["strategy"]["return"] > run["mix"]["return"]),
    ]


def broken_sessions(records: Sequence[Mapping[str, Any]], sessions: int) -> int:
    """Sessions without research or news. Too many stop the report: a book that only sells drifts to cash, and cash beats a falling basket."""
    broken = sessions - sum(bool(record.get("healthy")) for record in records)
    if broken > MAX_BROKEN * sessions:
        raise SystemExit(f"{broken} of {sessions} sessions had no research or no news: this run says nothing about the strategy")
    return broken


def count_log(records: Iterable[Mapping[str, Any]]) -> tuple[dict[str, int], dict[str, int]]:
    """How holdings ended, and how often the purchases on the order sheet were made in full, in part (short of cash) or not at all."""
    ended: Counter[str] = Counter()
    purchases = {"full": 0, "part": 0, "none": 0}
    for record in records:
        ended.update(end["how"] for end in record.get("ended", ()))
        for line in record.get("sheet", ()):
            if line["action"] == "buy":
                if not line["sent"]:
                    outcome = "none"
                elif line["sent"] < line["shares"] * 0.999:
                    outcome = "part"
                else:
                    outcome = "full"
                purchases[outcome] += 1
    return dict(ended), purchases


def load_frames(built: AllStocks, last: date) -> dict[str, pd.DataFrame]:
    """The bars of every company of the universe up to `last`, by date."""
    frames: dict[str, pd.DataFrame] = {}
    for listing in built.listings:
        frame = read_bars(built.cache_dir, listing.file)
        frame = frame.set_axis(pd.Index(bar_dates(frame)))
        frame = frame[(frame.index >= listing.first_session) & (frame.index <= min(listing.last_session, last))]
        if len(frame):
            frames[listing.key] = frame
    return frames


def by_half_year(curves: Mapping[str, pd.Series]) -> pd.DataFrame:
    """Return of each curve per half-year."""
    table = {}
    for name, curve in curves.items():
        ends = curve.groupby([f"{day.year} H{(day.month + 5) // 6}" for day in curve.index]).last()
        table[name] = ends / ends.shift(1, fill_value=curve.iloc[0]) - 1
    return pd.DataFrame(table)


def _show(title: str, table: pd.DataFrame) -> None:
    print(f"\n{title}\n{table.to_string(float_format=lambda value: f'{value:.3f}')}")


def report(run_dir: Path, built: AllStocks, frames: Mapping[str, pd.DataFrame], payout: Callable[[str], float], others: Mapping[str, pd.Series], known_until: date | None, records: SecRecords) -> bool:
    """Print everything about one run; True when it passes."""
    settings = json.loads((run_dir / "settings.json").read_text())
    params = DiamondsParams(**{name: value for name, value in settings["parameters"].items() if name in DiamondsParams.__dataclass_fields__})
    equity = pd.read_parquet(run_dir / "equity.parquet")
    days = bar_dates(equity)
    own, spy = equity["portfolio_value"].set_axis(days), equity["benchmark_close"].set_axis(days)
    budget = float(settings["budget"])
    fills = with_volume(read_fills(pd.read_parquet(run_dir / "trades.parquet"), built.listings), frames)
    closes = pd.DataFrame({key: frames[key]["close"].reindex(days) for key in fills["key"].unique()}, index=days)

    gap = (replay(fills, closes, budget, fills["own_cost"]) / own - 1).abs().max()
    if gap > TOLERANCE:
        raise SystemExit(f"{run_dir}: the replay is {gap:.2%} away from the backtest's own equity, so the figures below would be wrong")

    log = [json.loads(line) for line in (run_dir / "decisions.jsonl").read_text().splitlines()]
    broken = broken_sessions(log, len(days))
    liquid = without_thin(fills)
    months = {f"{day:%Y-%m}": set(built.history.on(day)) for day in days}
    firsts = {f"{day:%Y-%m}": day for day in reversed(days)}
    members = {
        month: {listing.key for listing in built.listings if listing.ticker in tickers and records.identified(records.company_id(listing, firsts[month]), listing.ticker, firsts[month])}
        for month, tickers in months.items()
    }
    cheap, sizes = basket(frames, members, days, params, payout, cost=lambda price, dollars: OWN_COST)
    strict, _ = basket(frames, members, days, params, payout, cost=trade_cost)
    strict_liquid, _ = basket(frames, members, days, params, payout, cost=trade_cost, min_dollars=THIN)
    strategy, strategy_liquid = replay(fills, closes, budget, strict_costs(fills)), replay(liquid, closes, budget, strict_costs(liquid))
    share, mix = spy_mix(strategy, spy)
    run = {
        "strategy": figures(strategy),
        "basket": figures(strict),
        "strategy_liquid": figures(strategy_liquid),
        "basket_liquid": figures(strict_liquid),
        "mix": figures(mix),
    }

    print(f"\n=== {run_dir.name}: {days[0]} to {days[-1]}, {len(fills)} trades, basket of {np.mean(sizes):.0f} stocks")
    _show("Strict costs", pd.DataFrame(run | {"SPY": figures(spy)}).T.rename({"mix": f"SPY x {share:.2f} and cash"}))
    _show("The backtest's own costs", pd.DataFrame({"strategy": figures(own), "basket": figures(cheap)}).T)
    curves = {"strategy": strategy, "basket": strict, "SPY": spy}
    _show("Per half-year, strict costs", by_half_year(curves))
    if known_until is not None:
        after = {name: curve[[day > known_until for day in curve.index]] for name, curve in curves.items()}
        _show(f"After {known_until}, the last month the model knows, strict costs", pd.DataFrame({name: figures(curve) for name, curve in after.items() if len(curve) > 2}).T)
    print(f"\nFrom stocks trading under $1 million a day: {run['strategy']['return'] - run['strategy_liquid']['return']:+.1%} of return, {len(fills) - len(liquid)} of {len(fills)} trades")
    ended, purchases = count_log(log)
    print(f"Sessions without research: {broken} of {len(days)}")
    print(f"How holdings ended: {ended}\nPurchases made (part: short of cash; none: refused by the trader or short of cash): {purchases}")
    for name, other in others.items():
        print(f"Correlation of daily returns with {name}: {own.pct_change().corr(other.pct_change()):.2f}")
    checks = verdict(run)
    print("\n" + "\n".join(f"{'PASS' if passed else 'FAIL'}  {text}" for text, passed in checks))
    return all(passed for _, passed in checks)


def main() -> None:
    """Report every run given, then the verdict on all of them."""
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("runs", nargs="+", type=Path, metavar="RUN_DIR")
    parser.add_argument("--bull-bear", type=Path, metavar="RUN_DIR", help="a finished bull_bear backtest, for the correlation")
    parser.add_argument("--known-until", type=date.fromisoformat, metavar="YYYY-MM-DD", help="last day the model knows (knowledge.py): what follows is shown apart")
    args = parser.parse_args()

    days = [day for run in args.runs for day in bar_dates(pd.read_parquet(run / "equity.parquet"))]
    first, last = min(days), max(days)
    built = ensure_all_stocks(first, last)
    listings = {listing.key: listing for listing in built.listings}
    lookup = EndingLookup(Path.cwd())

    @functools.cache
    def payout(key: str) -> float:
        """Share of its last price a company that is gone paid; a company still listed is only halted."""
        listing = listings[key]
        return float(lookup(listing.ticker, listing.last_session, listing.cik).payout) if listing.gone else 1.0

    others: dict[str, pd.Series] = {}
    if args.bull_bear:
        equity = pd.read_parquet(args.bull_bear / "equity.parquet")
        others["bull_bear"] = equity["portfolio_value"].set_axis(bar_dates(equity))
    frames = load_frames(built, last)
    records = past_records(default_client(Path.cwd()), first, last, built)
    passed = [report(run, built, frames, payout, others, args.known_until, records) for run in args.runs]
    if not all(passed):
        answer = "NO GO"
    elif len(passed) < 2:
        answer = "run it once more: two runs with the same settings differ, and both must pass"
    else:
        answer = "PASS, paper trading next"
    print(f"\nVERDICT: {answer}")


if __name__ == "__main__":
    main()
