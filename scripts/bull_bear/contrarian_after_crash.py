"""Spike: the no-LLM rank book ranks by the biggest 6-month losers for a while after a crash (C1 HSE, C2 Daniel-Moskowitz).

Spec: docs/superpowers/specs/2026-11-28-bull-bear-contrarian-after-crash-design.md

Run from the repo root (needs cache/stress_2005): uv run python scripts/bull_bear/contrarian_after_crash.py [--self-check]
"""

import statistics
import sys
from bisect import bisect_left
from datetime import date, timedelta
from itertools import pairwise
from typing import cast

import pandas as pd
from rank_only_stress import CACHE, SLEEVE, TOP_N, WEIGHTS, eligible, load_data, max_drawdown, simulate
from score_variants import DEV, HOLDOUT, LONG_HISTORY, book_picks, passes, ranked, table, window_stats

from trading_agent_framework.core.regime_scorecard import zigzag
from trading_agent_framework.strategies.common.universe_history import month_universe

VARIANTS = ("C1", "C2")
LOOKBACK = 126  # sessions of the contrarian (lowest) total return
CRASH, HIGH_SESSIONS, CONTRARIAN_SESSIONS = 0.15, 252, 63  # C1
BEAR_SESSIONS, LOW_SESSIONS, REBOUND = 504, 20, 0.10  # C2
MOMENTUM_CRASH = (date(2026, 6, 1), date(2026, 9, 30))
FALL, AFTER = 0.15, 63


def c1_modes(spy: list[float]) -> list[bool]:
    """C1 per SPY close: on for the crash close and the next 62 (a close 15% under its 252-session high, re-armed by a new high)."""
    on, armed, left = [], True, 0
    for i, close in enumerate(spy):
        high = max(spy[max(0, i - HIGH_SESSIONS + 1) : i + 1])
        if close >= high:
            armed = True
        if armed and close <= (1 - CRASH) * high:
            armed, left = False, CONTRARIAN_SESSIONS
        on.append(left > 0)
        left = max(0, left - 1)
    return on


def c2_modes(spy: list[float]) -> list[bool]:
    """C2 per SPY close: 504-session return below 0 and the close at least 10% above its 20-session low."""
    return [i >= BEAR_SESSIONS and c < spy[i - BEAR_SESSIONS] and c >= (1 + REBOUND) * min(spy[i - LOW_SESSIONS + 1 : i + 1]) for i, c in enumerate(spy)]


def modes_for(variant: str, frames: dict[str, pd.DataFrame]) -> dict[date, bool]:
    """Contrarian mode per SPY session close for a variant (`today`: never)."""
    spy = frames["SPY"]["close"]
    values = {"today": [False] * len(spy), "C1": c1_modes(spy.tolist()), "C2": c2_modes(spy.tolist())}[variant]
    return dict(zip(spy.index, values, strict=True))


def contrarian(day: date, sessions: list[date], modes: dict[date, bool]) -> bool:
    """The mode of a trade on `day`: read from the previous session's close, never `day`'s own."""
    return modes.get(sessions[bisect_left(sessions, day) - 1], False)


def ranked_variant(day: date, held: set[str], listed: list[str], frames: dict[str, pd.DataFrame], sessions: list[date], modes: dict[date, bool]) -> list[str]:
    """`today`'s ranking, or in contrarian mode the same eligible stocks by lowest 126-session return (ties by today's score)."""
    if not contrarian(day, sessions, modes):
        return ranked(day, held, listed, frames, sessions, "today")
    keys = {}
    for symbol, row, past in eligible(day, held, listed, frames, sessions, LONG_HISTORY):
        closes = past["close"].tolist()
        if len(closes) > LOOKBACK:
            keys[symbol] = (closes[-1] / closes[-1 - LOOKBACK] - 1, -row.score)
    return sorted(keys, key=keys.__getitem__)


def run(variant: str, first: date, last: date, data: tuple, real_rules: bool = False) -> tuple[pd.Series, dict[str, float]]:
    """A fresh book from `first` to `last` (score_variants.run with the contrarian ranking): equity and stats."""
    history, frames, sessions = data
    modes = modes_for(variant, frames)
    window = [day for day in sessions if first <= day <= last]
    books: list[list[str]] = []
    counts: list[int] = []

    def picks(day: date, held: set[str]) -> list[str]:
        order = ranked_variant(day, held, month_universe(history, day, exclude={SLEEVE}), frames, sessions, modes)
        counts.append(len(order))
        books.append(book_picks(order, held) if real_rules else order[:TOP_N])
        return books[-1]

    equity = simulate(frames, window, picks, WEIGHTS[0])
    stats = window_stats(equity)
    part = cast("pd.Series", equity[(equity.index >= MOMENTUM_CRASH[0]) & (equity.index <= MOMENTUM_CRASH[1])])
    if len(part):
        stats["2026-07"] = max_drawdown(part)[0]
    stats["ranked"] = sum(counts) / len(counts)
    stats["turnover"] = statistics.mean(len(set(now) - set(before)) / TOP_N for before, now in pairwise(books))
    stats["contrarian sessions"] = sum(contrarian(d, sessions, modes) for d in window)
    return equity, stats


def show(title: str, results: dict[str, dict[str, float]], curves: dict[str, pd.Series], frames: dict[str, pd.DataFrame]) -> None:
    """The stats table, then each variant's 63-session return after every 15%+ SPY trough against `today`'s."""
    contrarian_days = {name: stats.pop("contrarian sessions") for name, stats in results.items()}
    table(title, results)
    print("contrarian sessions: " + ", ".join(f"{n} {int(c)}" for n, c in contrarian_days.items()))
    days = list(curves["today"].index)
    pos = {d: i for i, d in enumerate(days)}
    spy = frames["SPY"]["close"]
    falls = [ep for ep in zigzag(list(spy.index), spy.tolist(), FALL) if ep.trough in pos and pos[ep.trough] + AFTER < len(days)]
    print(f"\nreturn over the {AFTER} sessions after each SPY {FALL:.0%}+ trough: " + " | ".join(curves))
    for ep in falls:
        i = pos[ep.trough]
        cells = " | ".join(f"{c.iloc[i + AFTER] / c.iloc[i] - 1:+.1%}" for c in curves.values())
        print(f"  {ep.peak} -> {ep.trough} ({ep.depth:+.1%}): {cells}")


def step(title: str, variants: list[str], window: tuple[date, date], data: tuple, real_rules: bool = False) -> dict[str, dict[str, float]]:
    """Run `today` and `variants` on one window, print them, return their stats."""
    curves, results = {}, {}
    for variant in ["today", *variants]:
        curves[variant], results[variant] = run(variant, *window, data, real_rules)
    show(title, {n: dict(s) for n, s in results.items()}, curves, data[1])
    return results


def self_check() -> None:
    """Forced-off equals `today`, the C1 / C2 state machines, and the previous-close read."""
    c1 = c1_modes([100.0] * 10 + [84.0] * 100 + [101.0] + [80.0] * 80)
    assert c1[:10] == [False] * 10 and all(c1[10:73]) and not any(c1[73:111]) and all(c1[111:174]) and not any(c1[174:])
    c2 = c2_modes([200.0] * 510 + [100.0] * 25 + [111.0])
    assert c2[-1] and not c2[-2] and not any(c2[:504])
    assert not c2_modes([100.0] * 520 + [111.0])[-1]  # 504-session return not negative

    days = [date(2023, 1, 1) + timedelta(days=i) for i in range(301)]

    def stock(drift: float) -> pd.DataFrame:
        close = [20.0 * (1 + drift) ** i * (1.001 if i % 2 else 1.0) for i in range(len(days))]
        return pd.DataFrame({"close": close, "volume": 5e6, "traded_close": close, "traded_volume": 5e6}, index=days)

    frames = {"UP": stock(0.002), "FLAT": stock(0.0005), "MID": stock(0.001), "SPY": stock(0.001)}
    listed, day = ["FLAT", "UP", "MID"], days[-1]
    off = dict.fromkeys(days, False)
    assert ranked_variant(day, set(), listed, frames, days, off) == ranked(day, set(), listed, frames, days, "today") == ["UP", "MID", "FLAT"]
    assert ranked_variant(day, set(), listed, frames, days, {**off, days[-2]: True}) == ["FLAT", "MID", "UP"]
    assert ranked_variant(day, set(), listed, frames, days, {**off, days[-1]: True}) == ["UP", "MID", "FLAT"]  # own close not read
    print("self-check ok")


def main() -> None:
    """Step 1 (top 10) on development, holdout for passers; step 2 (book rules) on both windows for step-1 passers."""
    self_check()
    data = load_data()
    dev = step("Step 1, development 2005-2015", list(VARIANTS), DEV, data)
    stress = pd.read_csv(CACHE / "equity.csv", index_col=0)[f"{WEIGHTS[0]:.3f}"]
    stress.index = pd.Index([date.fromisoformat(str(d)) for d in stress.index])
    expected = window_stats(cast("pd.Series", stress[(stress.index >= DEV[0]) & (stress.index <= DEV[1])]))["cagr"]
    print(f"\nSanity: today dev CAGR {dev['today']['cagr']:.2%}, stress test curve {expected:.2%}")
    assert abs(dev["today"]["cagr"] - expected) < 0.01, "today does not reproduce the stress test's book"
    passed = [v for v in VARIANTS if passes(dev[v], dev["today"])]
    print(f"Passed development: {passed or 'none'}")
    if passed:
        hold = step("Step 1, holdout 2016-2026", passed, HOLDOUT, data)
        passed = [v for v in passed if passes(hold[v], hold["today"])]
        print(f"Passed step 1: {passed or 'none'}")
    kept = list(passed)
    for title, window in (("Step 2 (real book rules), 2005-2015", DEV), ("Step 2 (real book rules), 2016-2026", HOLDOUT)):
        if kept:
            results = step(title, kept, window, data, real_rules=True)
            kept = [v for v in kept if passes(results[v], results["today"])]
    for v in VARIANTS:
        print(f"{v}: {'KEPT' if v in kept else 'FAILED'}")


if __name__ == "__main__":
    if "--self-check" in sys.argv:
        self_check()
    else:
        main()
