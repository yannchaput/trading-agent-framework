"""Say yes or no to the diamonds strategy, from its finished backtests.

Spec: docs/superpowers/specs/2026-12-22-diamonds-in-the-rough-design.md ("The decision"). The pass mark was fixed before any run.

Run from the repo root, with the env file of a strategy that has `ALPACA_DATA_*` and `SEC_EDGAR_USER_AGENT`:
uv run --env-file env/.env.<strategy>.paper python -m scripts.diamonds.decision RUN_DIR [RUN_DIR] [--bull-bear RUN_DIR]
"""

from __future__ import annotations

import argparse
import json
from collections import Counter, defaultdict
from collections.abc import Callable, Iterable, Mapping, Sequence
from datetime import date
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from trading_agent_framework.backtesting.delistings import EndingLookup
from trading_agent_framework.utils.clock import MARKET_TZ
from trading_agent_strategies.common.all_stocks.bars import read_bars
from trading_agent_strategies.common.all_stocks.build import AllStocks, ensure_all_stocks
from trading_agent_strategies.common.all_stocks.listings import Listing, owner_at
from trading_agent_strategies.diamonds.parameters import DiamondsParams
from trading_agent_strategies.diamonds.pool import MONTH, YEAR, pool_row

THIN = 1e6  # dollars traded per day
OWN_COST = 0.0005  # what the backtest charges
TOLERANCE = 0.001  # the replay must match the backtest's own equity this closely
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
        Its value at each close, from 1, and the number of stocks per month.
    """
    months: dict[str, list[date]] = {}
    for day in window:
        months.setdefault(f"{day:%Y-%m}", []).append(day)
    starts = [days[0] for days in months.values()][1:]
    value, held, terms = 1.0, {}, {}  # dollars per company at the last open seen; price and volume to cost its sale
    curve: dict[date, float] = {}
    sizes: list[int] = []
    for (month, days), end in zip(months.items(), [*starts, None], strict=True):
        first = days[0]
        past = {key: frame.iloc[max(0, at - YEAR - 1) : at] for key in members.get(month, ()) if (at := frames[key].index.searchsorted(first)) for frame in (frames[key],)}
        newest = max((frame.index[-1] for frame in past.values()), default=None)
        rows = {key: pool_row(key, frame, params) for key, frame in past.items() if frame.index[-1] == newest and first in frames[key].index}
        chosen = {key: row for key, row in rows.items() if row is not None and row.dollars_per_day >= min_dollars}
        terms |= {key: (row.price, row.dollars_per_day) for key, row in chosen.items()}
        target = value / len(chosen) if chosen else 0.0
        value -= sum(abs((target if key in chosen else 0.0) - held.get(key, 0.0)) * cost(*terms[key]) for key in {*chosen, *held})
        sizes.append(len(chosen))
        held = dict.fromkeys(chosen, value / len(chosen)) if chosen else {}

        total = pd.Series(0.0 if held else value, index=pd.Index(days))
        for key, dollars in held.items():
            frame = frames[key]
            path = frame["close"].reindex(days).ffill() / frame.at[first, "open"]
            next_open = frame["open"].get(end, None) if end is not None else None
            if (last := frame.index[-1]) < days[-1] or (end is not None and last < end):
                paid = payout(key)
                path[path.index > last] *= paid
                next_open = frame["close"].iloc[-1] * paid
            total += dollars * path
            held[key] = dollars * (path.iloc[-1] if next_open is None else next_open / frame.at[first, "open"])
        curve |= total.to_dict()
        value = sum(held.values()) if held else value
        held = {key: dollars for key, dollars in held.items() if frames[key].index[-1] >= (end or first)}  # a dead one is cash already
    return pd.Series(curve), sizes


def figures(curve: pd.Series, start: float | None = None) -> Figures:
    """Return, deepest fall and Sharpe ratio (252 sessions, no interest) of a value curve, from `start` when it moved before its first close."""
    if start is not None:
        curve = pd.concat([pd.Series([start]), curve])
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


def count_log(records: Iterable[Mapping[str, Any]]) -> tuple[dict[str, int], dict[str, dict[str, int]]]:
    """How holdings ended, and how often the trader followed, reduced or refused the purchases and trims it could decide on."""
    ended: Counter[str] = Counter()
    sheet = {action: {"followed": 0, "reduced": 0, "refused": 0} for action in ("buy", "trim")}
    for record in records:
        ended.update(end["how"] for end in record.get("ended", ()))
        for line in record.get("sheet", ()):
            if line["action"] in sheet:
                sheet[line["action"]]["refused" if not line["sent"] else "followed" if line["sent"] >= line["shares"] * 0.999 else "reduced"] += 1
    return dict(ended), sheet


def load_frames(built: AllStocks, last: date) -> dict[str, pd.DataFrame]:
    """The bars of every company of the universe up to `last`, by date."""
    frames: dict[str, pd.DataFrame] = {}
    for listing in built.listings:
        frame = read_bars(built.cache_dir, listing.file)
        frame = frame.set_axis(pd.Index([moment.date() for moment in pd.DatetimeIndex(frame.index).tz_convert(MARKET_TZ)]))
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


def report(run_dir: Path, built: AllStocks, frames: Mapping[str, pd.DataFrame], payout: Callable[[str], float], others: Mapping[str, pd.Series], known_until: date | None) -> bool:
    """Print everything about one run; True when it passes."""
    settings = json.loads((run_dir / "settings.json").read_text())
    params = DiamondsParams(**{name: value for name, value in settings["parameters"].items() if name in DiamondsParams.__dataclass_fields__})
    equity = pd.read_parquet(run_dir / "equity.parquet")
    days = [moment.date() for moment in pd.DatetimeIndex(equity.index).tz_convert(MARKET_TZ)]
    own, spy = equity["portfolio_value"].set_axis(days), equity["benchmark_close"].set_axis(days)
    budget = float(settings["budget"])
    fills = with_volume(read_fills(pd.read_parquet(run_dir / "trades.parquet"), built.listings), frames)
    closes = pd.DataFrame({key: frames[key]["close"].reindex(days) for key in fills["key"].unique()}, index=days)

    gap = (replay(fills, closes, budget, fills["own_cost"]) / own - 1).abs().max()
    if gap > TOLERANCE:
        raise SystemExit(f"{run_dir}: the replay is {gap:.2%} away from the backtest's own equity, so the figures below would be wrong")

    liquid = without_thin(fills)
    months = {f"{day:%Y-%m}": set(built.history.on(day)) for day in days}
    members = {month: {listing.key for listing in built.listings if listing.ticker in tickers} for month, tickers in months.items()}
    cheap, sizes = basket(frames, members, days, params, payout, cost=lambda price, dollars: OWN_COST)
    strict, _ = basket(frames, members, days, params, payout, cost=trade_cost)
    strict_liquid, _ = basket(frames, members, days, params, payout, cost=trade_cost, min_dollars=THIN)
    strategy, strategy_liquid = replay(fills, closes, budget, strict_costs(fills)), replay(liquid, closes, budget, strict_costs(liquid))
    share, mix = spy_mix(strategy, spy)
    run = {
        "strategy": figures(strategy),
        "basket": figures(strict, 1.0),
        "strategy_liquid": figures(strategy_liquid),
        "basket_liquid": figures(strict_liquid, 1.0),
        "mix": figures(mix),
    }

    print(f"\n=== {run_dir.name}: {days[0]} to {days[-1]}, {len(fills)} trades, basket of {np.mean(sizes):.0f} stocks")
    _show("Strict costs", pd.DataFrame(run | {"SPY": figures(spy)}).T.rename({"mix": f"SPY x {share:.2f} and cash"}))
    _show("The backtest's own costs", pd.DataFrame({"strategy": figures(own), "basket": figures(cheap, 1.0)}).T)
    curves = {"strategy": strategy, "basket": strict, "SPY": spy}
    _show("Per half-year, strict costs", by_half_year(curves))
    if known_until is not None:
        after = {name: curve[[day > known_until for day in curve.index]] for name, curve in curves.items()}
        _show(f"After {known_until}, the last month the model knows, strict costs", pd.DataFrame({name: figures(curve) for name, curve in after.items() if len(curve) > 2}).T)
    print(f"\nFrom stocks trading under $1 million a day: {run['strategy']['return'] - run['strategy_liquid']['return']:+.1%} of return, {len(fills) - len(liquid)} of {len(fills)} trades")
    ended, sheet = count_log(json.loads(line) for line in (run_dir / "decisions.jsonl").read_text().splitlines())
    print(f"How holdings ended: {ended}\nWhat the trader did with the order sheet: {sheet}")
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

    windows = [pd.DatetimeIndex(pd.read_parquet(run / "equity.parquet").index).tz_convert(MARKET_TZ) for run in args.runs]
    first, last = min(window[0] for window in windows).date(), max(window[-1] for window in windows).date()
    built = ensure_all_stocks(first, last)
    listings = {listing.key: listing for listing in built.listings}
    lookup = EndingLookup(Path.cwd())
    paid: dict[str, float] = {}

    def payout(key: str) -> float:
        """Share of its last price a company that is gone paid; a company still listed is only halted."""
        if "@" not in key:
            return 1.0
        if key not in paid:
            listing = listings[key]
            paid[key] = float(lookup(listing.ticker, listing.last_session, listing.cik).payout)
        return paid[key]

    others: dict[str, pd.Series] = {}
    if args.bull_bear:
        equity = pd.read_parquet(args.bull_bear / "equity.parquet")
        others["bull_bear"] = equity["portfolio_value"].set_axis([moment.date() for moment in pd.DatetimeIndex(equity.index).tz_convert(MARKET_TZ)])
    frames = load_frames(built, last)
    passed = [report(run, built, frames, payout, others, args.known_until) for run in args.runs]
    if len(passed) < 2:
        print("\nOne run is not enough: two runs with the same settings differ. Both must pass.")
    print(f"\nVERDICT: {'PASS, paper trading next' if all(passed) and len(passed) >= 2 else 'NO GO' if not all(passed) else 'run it once more'}")


if __name__ == "__main__":
    main()
