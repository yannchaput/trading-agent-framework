"""Frog-in-the-pan (information discreteness) momentum variant against today's score on the rank-only book.

Spec: docs/superpowers/specs/2026-11-30-frog-in-the-pan-variant-design.md

Run from the repo root: uv run python scripts/bull_bear/fip_variant.py [--self-check]
"""

import math
import statistics
import sys
from datetime import date, timedelta
from itertools import pairwise

import pandas as pd
from rank_only_stress import CACHE, SLEEVE, TOP_N, WEIGHTS, eligible, load_data, simulate
from score_variants import DEV, HOLDOUT, LONG_HISTORY, book_picks, passes, table, window_stats

from trading_agent_framework.strategies.common.universe_history import month_universe

VARIANTS = ("today", "fip")
DECILE = 0.10
ID_SESSIONS = 252  # daily returns in the 12-1 window
SKIP = 21  # sessions skipped at the end, as R(12-1)
OUT = CACHE / "fip_variant_equity.csv"


def information_discreteness(closes: list[float], ret_12_1m: float) -> float | None:
    """sign(R(12-1)) x (share of down days - share of up days) over the 12-1 window; lower is smoother.

    The window is closes[-274:-21]: 252 daily returns ending 21 sessions back. None when the history is shorter.
    """
    needed = ID_SESSIONS + SKIP + 1
    if len(closes) < needed:
        return None
    window = closes[-needed:-SKIP]
    moves = [after / before - 1 for before, after in pairwise(window)]
    up = sum(move > 0 for move in moves) / len(moves)
    down = sum(move < 0 for move in moves) / len(moves)
    sign = (ret_12_1m > 0) - (ret_12_1m < 0)
    return sign * (down - up)


def order(scores: dict[str, float], ids: dict[str, float | None], variant: str) -> list[str]:
    """Best first. `today`: by score (as score_variants.ranked). `fip`: the top decile re-sorted by ID ascending."""
    today = sorted(scores, key=scores.__getitem__, reverse=True)
    if variant == "today":
        return today
    if variant != "fip":
        raise ValueError(f"unknown variant {variant}")
    top = math.ceil(DECILE * len(today))
    head = sorted(today[:top], key=lambda s: (math.inf if ids[s] is None else ids[s], -scores[s]))
    return head + today[top:]


def ranked(day: date, held: set[str], listed: list[str], frames: dict[str, pd.DataFrame], sessions: list[date], variant: str) -> list[str]:
    """The listed symbols today's filters keep for a trade on `day`, best first under `variant`."""
    scores: dict[str, float] = {}
    ids: dict[str, float | None] = {}
    for symbol, row, past in eligible(day, held, listed, frames, sessions, LONG_HISTORY):
        scores[symbol] = row.score
        ids[symbol] = information_discreteness(past["close"].tolist(), row.inputs.ret_12_1m)
    return order(scores, ids, variant)


def run(variant: str, first: date, last: date, data: tuple, real_rules: bool = False) -> tuple[pd.Series, dict[str, float]]:
    """A fresh book from `first` to `last` ranked on `variant` (score_variants.run with this ranking)."""
    history, frames, sessions = data
    window = [day for day in sessions if first <= day <= last]
    books: list[list[str]] = []
    counts: list[int] = []

    def picks(day: date, held: set[str]) -> list[str]:
        ordered = ranked(day, held, month_universe(history, day, exclude={SLEEVE}), frames, sessions, variant)
        counts.append(len(ordered))
        books.append(book_picks(ordered, held) if real_rules else ordered[:TOP_N])
        return books[-1]

    equity = simulate(frames, window, picks, WEIGHTS[0])
    stats = window_stats(equity)
    stats["ranked"] = sum(counts) / len(counts)
    stats["turnover"] = statistics.mean(len(set(now) - set(before)) / TOP_N for before, now in pairwise(books))
    return equity, stats


def self_check() -> None:
    """Assert the ID and the ordering on hand-worked cases."""
    # 274 closes: 252 window returns = 189 up (+1%), 63 down (-1%), then 21 skipped sessions that must not count.
    steps = [1.01] * 189 + [0.99] * 63
    closes = [100.0]
    for step in steps:
        closes.append(closes[-1] * step)
    closes += [closes[-1] * 0.5] * SKIP  # a crash inside the skip: ignored
    assert len(closes) == 274
    assert information_discreteness(closes, 0.5) == 63 / 252 - 189 / 252  # -0.5, smooth winner
    assert information_discreteness(closes, -0.5) == -(63 / 252 - 189 / 252)
    assert information_discreteness(closes[1:], 0.5) is None  # 273 closes
    flat = [100.0] * 274
    assert information_discreteness(flat, 0.0) == 0  # zero days count in neither share, sign 0

    scores = {f"S{i}": 100.0 - i for i in range(20)}  # S0 best; decile of 20 = 2
    ids: dict[str, float | None] = dict.fromkeys(scores, 0.0)
    ids["S1"] = -0.4  # smoother than S0
    assert order(scores, ids, "today")[:3] == ["S0", "S1", "S2"]
    assert order(scores, ids, "fip")[:3] == ["S1", "S0", "S2"]  # only the top decile is re-sorted
    ids["S2"] = -0.9  # S2 is outside the decile: stays third
    assert order(scores, ids, "fip")[:3] == ["S1", "S0", "S2"]
    ids["S1"] = None  # no ID: last inside the decile
    assert order(scores, ids, "fip")[:2] == ["S0", "S1"]
    odd = {f"T{i}": 50.0 - i for i in range(11)}  # 10% of 11 rounds up to 2
    odd_ids: dict[str, float | None] = {s: (-1.0 if s == "T1" else 0.0) for s in odd}
    assert order(odd, odd_ids, "fip")[:2] == ["T1", "T0"]

    # No look-ahead: the trade day's bar is not read (eligible slices before `day`).
    days = [date(2022, 1, 1) + timedelta(days=i) for i in range(LONG_HISTORY + 1)]

    def stock(drift: float) -> pd.DataFrame:
        close = [20.0 * (1 + drift) ** i * (1.001 if i % 2 else 1.0) for i in range(len(days))]
        return pd.DataFrame({"close": close, "volume": 5e6, "traded_close": close, "traded_volume": 5e6}, index=days)

    frames = {"UP": stock(0.002), "FLAT": stock(0.0005)}
    frames["UP"].loc[days[-1], ["close", "traded_close"]] = 0.01
    assert ranked(days[-1], set(), ["FLAT", "UP"], frames, days, "today") == ["UP", "FLAT"]
    assert ranked(days[-1], set(), ["FLAT", "UP"], frames, days, "fip")[0] == "UP"
    print("self-check ok")


def main() -> None:
    """Development, then the holdout once if passed, then the real book rules once if passed; print the verdict."""
    self_check()
    data = load_data()
    curves: dict[str, pd.Series] = {}

    dev: dict[str, dict[str, float]] = {}
    for variant in VARIANTS:
        curves[f"dev {variant}"], dev[variant] = run(variant, *DEV, data)
    table("Development 2005-2015, rank-only", dev)
    stress = pd.read_csv(CACHE / "equity.csv", index_col=0)[f"{WEIGHTS[0]:.3f}"]
    stress.index = pd.Index([date.fromisoformat(str(day)) for day in stress.index])
    stress = stress[(stress.index >= DEV[0]) & (stress.index <= DEV[1])]
    expected = window_stats(stress)["cagr"]
    print(f"Sanity: today dev CAGR {dev['today']['cagr']:.2%}, stress test curve {expected:.2%}")
    assert abs(dev["today"]["cagr"] - expected) < 0.01, "today does not reproduce the stress test's book"

    verdict = "FAILED development"
    if passes(dev["fip"], dev["today"]):
        holdout: dict[str, dict[str, float]] = {}
        for variant in VARIANTS:
            curves[f"holdout {variant}"], holdout[variant] = run(variant, *HOLDOUT, data)
        table("Holdout 2016-2026, rank-only", holdout)
        verdict = "FAILED holdout"
        if passes(holdout["fip"], holdout["today"]):
            verdict = "KEPT"
            for title, window in (("Real book rules, 2005-2015", DEV), ("Real book rules, 2016-2026", HOLDOUT)):
                real: dict[str, dict[str, float]] = {}
                for variant in VARIANTS:
                    curves[f"{title} {variant}"], real[variant] = run(variant, *window, data, real_rules=True)
                table(title, real)
                if not passes(real["fip"], real["today"]):
                    verdict = f"FAILED step 2 ({title})"
    print(f"\nfip: {verdict}")
    pd.DataFrame(curves).sort_index().to_csv(OUT)


if __name__ == "__main__":
    if "--self-check" in sys.argv:
        self_check()
    else:
        main()
