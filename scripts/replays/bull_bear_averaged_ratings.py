"""Replay: does bull_bear's judge pick better stocks when it sees bull and bear ratings averaged over three runs?

Not a repo command; kept for the record. Spec `docs/superpowers/specs/2026-11-28-bull-bear-averaged-ratings-design.md`.

Source: the 2Y run 2026-11-14_075902 (109 reviews, news on, before the Benzinga archive drop). The researcher is not
rerun. Per review, three arms: `single-1` and `single-2` (bull, bear, judge, as today; the second is the rerun-noise arm)
and `averaged` (a third bull and bear run; the judge gets each stock's labels averaged over runs 1-3: low=1, medium=2,
high=3, label low if the mean < 1.5, high if > 2.5, else medium, with the argument of the run nearest the mean, ties to
the earliest). The judge never sees a number.

The rule, frozen on 2026-11-28 before any result. Per review and arm, A = mean forward return of the judge's `in` stocks
from the open after the review to the open 20 sessions later. d = A(averaged) - mean(A(single-1), A(single-2)),
noise = A(single-1) - A(single-2). Only reviews all arms completed count; more than 5 failed reviews voids the replay.
KEEP if all three hold, else DROP:
1. mean(d) > 0;
2. Newey-West t of d >= 1 (3 lags);
3. mean(d) > |mean(noise)|.

Run from the repository root: `uv run python scripts/replays/bull_bear_averaged_ratings.py run [--limit N]` (resumable:
a review already in the results file is skipped), then `... score`.
"""

from __future__ import annotations

import importlib.util
import statistics
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any


def _load(name: str) -> Any:
    spec = importlib.util.spec_from_file_location(name, Path(__file__).with_name(f"{name}.py"))
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


v1 = _load("bull_bear_bear_balance")  # parse_log, _server_up, _load_env, ServerDown, MAIN
anon = _load("bull_bear_anonymized")  # _Debate: bull, bear and judge built as the strategy builds them

RUN_DIR = v1.MAIN / "logs/bull_bear/backtesting/2026-11-14_075902_backtesting"
REVIEWS_EXPECTED = 109
# `anon` loads its own copy of v1 and sets its review count; this copy is ours.
vars(v1)["REVIEWS_EXPECTED"] = REVIEWS_EXPECTED
RESULTS = v1.MAIN / "docs/superpowers/replays/data/averaged_ratings_results.jsonl"  # docs/ is local only: kept in the main checkout
REPORT = v1.MAIN / "docs/superpowers/replays/2026-11-28-bull-bear-averaged-ratings.md"
MAX_FAILED = 5
ARMS = ("single-1", "single-2", "averaged")
VALUE = {"low": 1, "medium": 2, "high": 3}


# --- averaging (pure) ---------------------------------------------------------------------------


def average_label(ratings: Sequence[str]) -> str:
    """The label of the ratings' mean as 1/2/3; with three runs the mean is never 1.5 or 2.5."""
    mean = statistics.mean(VALUE[rating] for rating in ratings)
    return "low" if mean < 1.5 else "high" if mean > 2.5 else "medium"


def representative(ratings: Sequence[str]) -> int:
    """The index of the rating nearest the mean, ties to the earliest."""
    mean = statistics.mean(VALUE[rating] for rating in ratings)
    return min(range(len(ratings)), key=lambda index: abs(VALUE[ratings[index]] - mean))


def averaged_cases(runs: Sequence[Mapping[str, Mapping[str, Any]]], field: str) -> dict[str, dict[str, Any]]:
    """{symbol: the representative run's case with `field` set to the averaged label and `split` if no run said it}."""
    out = {}
    for symbol in runs[0]:
        cases = [run[symbol] for run in runs]
        ratings = [case[field] for case in cases]
        label = average_label(ratings)
        out[symbol] = {**cases[representative(ratings)], field: label, "split": label not in ratings}
    return out
