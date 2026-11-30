"""ORB swing spike, step 2: the rule of docs/superpowers/specs/2026-11-30-orb-swing-spike-design.md on the cached data.

Research spike, not product code. Reads `cache/orb_spike/` (built by `orb_fetch.py`) and the cached Yahoo pool.

    uv run python scripts/orb/orb_spike.py            # candidates (cached), grid, holdout, regime, correlation
    uv run python scripts/orb/orb_spike.py check      # the trade-path self-check
"""

from __future__ import annotations

import json
import math
import pickle
import sys
from bisect import bisect_right
from collections import deque
from dataclasses import dataclass
from datetime import date
from decimal import Decimal
from pathlib import Path

import numpy as np
import pandas as pd
from orb_fetch import BARS, CACHE, NY, POOL, UNIVERSE, day_symbols  # the script's own folder is on sys.path

from trading_agent_framework.backtesting.data.yahoo import parse_yahoo_frame
from trading_agent_framework.brokers.fees import TradingFeeFactory
from trading_agent_framework.config.env import BrokerKind

CANDIDATES = CACHE / "candidates.pkl"
BULL_BEAR_RUN = Path("logs/bull_bear/backtesting/2026-11-05_012455_backtesting/equity.parquet")
WINDOWS = {
    "development": (date(2016, 2, 1), date(2022, 12, 30)),
    "holdout": (date(2023, 1, 3), date(2025, 12, 31)),
    "regime Oct-Nov 2026": (date(2026, 10, 1), date(2026, 11, 19)),
}
RVOL_SESSIONS, RVOL_MIN_PRESENT, TOP = 14, 10, 20
MIN_ATR, MIN_PRICE = 0.50, 5.0
START_CASH, SLOTS, RISK = 5000.0, 5, 0.01
FEES = TradingFeeFactory(BrokerKind.TASTYTRADE)


@dataclass(frozen=True)
class Candidate:
    """One in-play symbol at 09:35: its rank key and, if its buy stop filled before 10:30, how (raw prices)."""

    symbol: str
    rvol: float
    stop_buy: float  # first bar's high
    atr: float  # daily ATR(14) at the prior close, raw scale
    entry: float | None  # fill price, None when never triggered
    pre_low: float  # lowest low of the window's bars before the entry bar
    post_low: float  # lowest low from the entry bar to 10:30


@dataclass(frozen=True)
class Daily:
    """One symbol's Yahoo daily bars: adjusted OHLC, raw-to-adjusted ratio, adjusted ATR(14), traded close."""

    dates: dict[date, int]  # session -> row
    days: list[date]  # row -> session
    open: np.ndarray
    high: np.ndarray
    low: np.ndarray
    close: np.ndarray
    ratio: np.ndarray
    atr: np.ndarray
    traded: np.ndarray


def load_daily(symbols: set[str]) -> dict[str, Daily]:
    """The cached pool bars of `symbols` (plus SPY), parsed."""
    out = {}
    for symbol in sorted(symbols | {"SPY"}):
        path = POOL / f"{symbol}.parquet"
        if not path.exists():
            continue
        f = parse_yahoo_frame(pd.read_parquet(path)).dropna(subset=["close", "traded_close"])
        if f.empty:
            continue
        prev = f["close"].shift()
        true_range = pd.concat([f["high"] - f["low"], (f["high"] - prev).abs(), (f["low"] - prev).abs()], axis=1).max(axis=1)
        out[symbol] = Daily(
            dates={stamp.date(): i for i, stamp in enumerate(f.index)},
            days=[stamp.date() for stamp in f.index],
            open=f["open"].to_numpy(float),
            high=f["high"].to_numpy(float),
            low=f["low"].to_numpy(float),
            close=f["close"].to_numpy(float),
            ratio=(f["close"] / f["traded_close"]).to_numpy(float),
            atr=true_range.rolling(14).mean().to_numpy(float),
            traded=f["traded_close"].to_numpy(float),
        )
    return out


def day_candidates(bars: pd.DataFrame, day: date, daily: dict[str, Daily], history: dict[str, deque[float]], requested: list[str]) -> list[Candidate]:
    """The day's top `TOP` qualifying symbols by relative volume, best first; updates the first-bar volume history."""
    bars = bars.assign(ts=bars["ts"].dt.tz_convert(NY)).sort_values(["symbol", "ts"])
    first_volume: dict[str, float] = {}
    ranked: list[Candidate] = []
    for symbol, group in bars.groupby("symbol", sort=False):
        symbol = str(symbol)
        if group["ts"].iloc[0].time().hour != 9 or group["ts"].iloc[0].minute != 30:
            continue
        o, h, low, c, v = (group[col].to_numpy(float) for col in ("open", "high", "low", "close", "volume"))
        first_volume[symbol] = v[0]
        past = history.get(symbol)
        d = daily.get(symbol)
        if past is None or len(past) < RVOL_MIN_PRESENT or d is None or c[0] <= o[0]:
            continue
        mean = sum(past) / len(past)
        j = d.dates.get(day)
        if mean <= 0 or j is None or j < 15:
            continue
        atr = d.atr[j - 1] / d.ratio[j]  # adjusted ATR at the prior close, in today's raw scale
        if not (atr >= MIN_ATR and d.traded[j - 1] >= MIN_PRICE):
            continue
        rvol = v[0] / mean
        if rvol < 1:
            continue
        entry, at = None, len(h)
        for i in range(1, len(h)):
            if h[i] >= h[0]:
                entry, at = max(h[0], o[i]), i
                break
        ranked.append(Candidate(symbol, rvol, h[0], atr, entry, float(low[:at].min()), float(low[at:].min()) if entry is not None else math.inf))
    for symbol in requested:
        history.setdefault(symbol, deque(maxlen=RVOL_SESSIONS)).append(first_volume.get(symbol, 0.0))
    ranked.sort(key=lambda cand: -cand.rvol)
    return ranked[:TOP]


def build_candidates() -> dict[date, list[Candidate]]:
    """Every cached session's candidates (cached to `CANDIDATES`), oldest first."""
    if CANDIDATES.exists():
        return pickle.loads(CANDIDATES.read_bytes())
    universe = json.loads(UNIVERSE.read_text())
    daily = load_daily({s for symbols in universe.values() for s in symbols})
    history: dict[str, deque[float]] = {}
    out = {}
    for path in sorted(BARS.glob("*.parquet")):
        day = date.fromisoformat(path.stem)
        out[day] = day_candidates(pd.read_parquet(path), day, daily, history, day_symbols(universe, day))
    CANDIDATES.write_bytes(pickle.dumps(out))
    return out


def trade_path(d: Daily, j: int, cand: Candidate, k: float) -> tuple[int, float, float]:
    """Pure: (exit index, exit price, entry price), adjusted scale, of a long entered on bar `j` with a k x ATR stop.

    Day 1: stopped when the post-entry window low reaches the stop, or the daily low does and is below every
    pre-entry low (so it came after the entry). After each close the stop rises to the highest close - k x ATR.
    A day opening under the stop exits at the open. Still open at the data's end: the last close.
    """
    assert cand.entry is not None
    entry = cand.entry * d.ratio[j]
    distance = k * cand.atr * d.ratio[j]
    stop = entry - distance
    if cand.post_low * d.ratio[j] <= stop or (d.low[j] <= stop and d.low[j] < cand.pre_low * d.ratio[j]):
        return j, stop, entry
    highest = d.close[j]
    stop = max(stop, highest - distance)
    for t in range(j + 1, len(d.close)):
        if d.open[t] <= stop:
            return t, d.open[t], entry
        if d.low[t] <= stop:
            return t, stop, entry
        highest = max(highest, d.close[t])
        stop = max(stop, highest - distance)
    return len(d.close) - 1, d.close[-1], entry


@dataclass
class Position:
    """An open long: whole shares at a raw fill, valued through the adjusted path."""

    symbol: str
    shares: int
    cost: float  # raw fill price, slippage included
    entry_adj: float
    exit_day: date
    exit_adj: float
    r_multiple: float


def simulate(cands: dict[date, list[Candidate]], daily: dict[str, Daily], k: float, slip: float, start: date, end: date) -> tuple[pd.Series, list[Position]]:
    """The book's daily equity (at each close) and its closed trades over [start, end]."""
    sessions = [d for d in cands if start <= d <= end]
    cash, equity = START_CASH, START_CASH
    held: list[Position] = []
    closed: list[Position] = []
    curve = {}
    for day in sessions:
        free = SLOTS - len(held)
        names = {p.symbol for p in held}
        available = cash  # every resting buy stop holds its cash until 10:30, filled or not
        for cand in [c for c in cands[day] if c.symbol not in names][: max(free, 0)]:
            d = daily[cand.symbol]
            j = d.dates[day]
            reserve_price = cand.stop_buy * (1 + slip)
            shares = math.floor(min(RISK * equity / (k * cand.atr), equity / SLOTS / cand.stop_buy, available / reserve_price))
            if shares < 1:
                continue
            available -= shares * reserve_price
            if cand.entry is None:
                continue
            fill = cand.entry * (1 + slip)
            shares = math.floor(shares * reserve_price / fill)  # a gap through the stop buys fewer shares with the same cash
            if shares < 1:
                continue
            cash -= shares * fill + float(FEES.fees(buy_shares=Decimal(shares), sell_shares=Decimal(0), buy_value=Decimal(0), sell_value=Decimal(0)).buy)
            t, exit_adj, entry_adj = trade_path(d, j, cand, k)
            risk = k * cand.atr * d.ratio[j] / entry_adj
            held.append(Position(cand.symbol, shares, fill, entry_adj, d.days[t], exit_adj, (exit_adj / entry_adj - 1) / risk))
        value = 0.0
        for p in list(held):
            d = daily[p.symbol]
            if p.exit_day <= day:
                gross = p.shares * p.cost / (1 + slip) * p.exit_adj / p.entry_adj * (1 - slip)
                cash += gross - float(FEES.fees(buy_shares=Decimal(0), sell_shares=Decimal(p.shares), buy_value=Decimal(0), sell_value=Decimal(str(round(gross, 2)))).sell)
                held.remove(p)
                closed.append(p)
            else:
                i = bisect_right(d.days, day) - 1  # the last bar at or before `day` (halts)
                value += p.shares * p.cost / (1 + slip) * d.close[i] / p.entry_adj
        equity = cash + value
        curve[day] = equity
    return pd.Series(curve), closed


def stats(curve: pd.Series) -> dict[str, float]:
    """CAGR, Sharpe and max drawdown of a daily equity curve."""
    returns = curve.pct_change().dropna()
    years = len(curve) / 252
    return {
        "cagr": (curve.iloc[-1] / START_CASH) ** (1 / years) - 1 if years else math.nan,
        "sharpe": returns.mean() / returns.std() * math.sqrt(252) if returns.std() > 0 else math.nan,
        "max_dd": (curve / curve.cummax().clip(lower=START_CASH) - 1).min(),
    }


def report(name: str, curve: pd.Series, trades: list[Position], spy: pd.Series) -> str:
    """One markdown row."""
    s = stats(curve)
    bench = spy[(spy.index >= curve.index[0]) & (spy.index <= curve.index[-1])]
    r = np.array([p.r_multiple for p in trades]) if trades else np.array([math.nan])
    return (
        f"| {name} | {curve.iloc[-1] / START_CASH - 1:+.1%} | {s['cagr']:+.1%} | {s['sharpe']:.2f} | {s['max_dd']:.1%} | "
        f"{len(trades)} | {np.mean(r > 0):.0%} | {np.nanmean(r):+.2f} | {bench.iloc[-1] / bench.iloc[0] - 1:+.1%} |"
    )


def main() -> None:
    """Grid on development, holdout once, regime window, correlation with bull_bear."""
    cands = build_candidates()
    daily = load_daily({c.symbol for day in cands.values() for c in day})
    spy_d = daily["SPY"]
    spy = pd.Series({day: spy_d.close[i] for day, i in spy_d.dates.items()})
    header = "| run | total | CAGR | Sharpe | max DD | trades | win | avg R | SPY |\n|---|---|---|---|---|---|---|---|---|"
    print(f"sessions cached: {len(cands)} ({min(cands)} to {max(cands)})\n\n{header}")
    best = None
    for k in (1.0, 2.0, 3.0):
        for slip in (0.0010, 0.0020):
            curve, trades = simulate(cands, daily, k, slip, *WINDOWS["development"])
            print(report(f"development k={k:g} {slip * 1e4:.0f}bps", curve, trades, spy))
            cagr = stats(curve)["cagr"]
            if slip == 0.0020 and (best is None or cagr > best[1]):
                best = (k, cagr)
    assert best is not None
    k = best[0]
    print(f"\nchosen on development at 20 bps: k={k:g}\n\n{header}")
    for name in ("holdout", "regime Oct-Nov 2026"):
        for slip in (0.0010, 0.0020):
            curve, trades = simulate(cands, daily, k, slip, *WINDOWS[name])
            print(report(f"{name} {slip * 1e4:.0f}bps", curve, trades, spy))
    bb = pd.read_parquet(BULL_BEAR_RUN)
    bb_curve = bb[bb.columns[0]]
    bb_curve.index = [stamp.date() for stamp in bb.index]
    start, end = bb_curve.index[0], bb_curve.index[-1]
    curve, _ = simulate(cands, daily, k, 0.0020, start, end)
    joined = pd.concat([curve.pct_change(), bb_curve.pct_change()], axis=1, join="inner").dropna()
    print(f"\ncorrelation with bull_bear daily returns ({start} to {end}, column {bb.columns[0]!r}): {joined.corr().iloc[0, 1]:.2f}")


def self_check() -> None:
    """The trade path on hand-made bars."""
    days = [date(2024, 1, d) for d in range(2, 8)]
    flat = np.ones(6)

    def bars(o: list[float], h: list[float], low: list[float], c: list[float]) -> Daily:
        return Daily({d: i for i, d in enumerate(days)}, days, np.array(o), np.array(h), np.array(low), np.array(c), flat, flat, flat * 20)

    cand = Candidate("X", 2.0, 10.0, 1.0, 10.0, pre_low=9.8, post_low=9.9)
    # Rises to 14, then gaps under the raised stop (14 - 2 = 12): exit at the 11 open.
    d = bars([10, 11, 13, 14, 11, 11], [11, 12, 14, 15, 11, 11], [9.8, 11, 13, 14, 10.5, 11], [10.5, 12, 14, 14.5, 11, 11])
    assert trade_path(d, 0, cand, 2.0) == (4, 11, 10), trade_path(d, 0, cand, 2.0)
    # Same day: the window low after the entry reaches the 9.5 stop.
    assert trade_path(d, 0, Candidate("X", 2.0, 10.0, 1.0, 10.0, 9.8, 9.4), 0.5) == (0, 9.5, 10)
    # A daily low under the stop that is the pre-entry low does not stop it out on day 1.
    d2 = bars([10] * 6, [11] * 6, [9.0, 10, 10, 10, 10, 10], [10.5] * 6)
    assert trade_path(d2, 0, Candidate("X", 2.0, 10.0, 1.0, 10.0, 9.0, 9.9), 0.5)[0] != 0
    print("self-check ok")


if __name__ == "__main__":
    self_check() if sys.argv[1:] == ["check"] else main()
