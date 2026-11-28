"""Tests of the averaged-ratings replay's pure helpers (run by hand: `uv run pytest scripts/replays/test_bull_bear_averaged_ratings.py`)."""

from __future__ import annotations

import importlib.util
from pathlib import Path
from types import SimpleNamespace

import pytest

_SPEC = importlib.util.spec_from_file_location("bull_bear_averaged_ratings", Path(__file__).with_name("bull_bear_averaged_ratings.py"))
assert _SPEC is not None and _SPEC.loader is not None
ar = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(ar)


@pytest.mark.parametrize(
    ("ratings", "label"),
    [
        (("low", "low", "low"), "low"),
        (("low", "low", "medium"), "low"),
        (("low", "medium", "medium"), "medium"),
        (("low", "low", "high"), "medium"),
        (("medium", "high", "high"), "high"),
        (("low", "high", "high"), "medium"),
        (("high", "high", "high"), "high"),
    ],
)
def test_average_label(ratings: tuple[str, ...], label: str) -> None:
    """The mean of 1/2/3 becomes a label."""
    assert ar.average_label(ratings) == label


def test_representative_is_nearest_the_mean_ties_to_earliest() -> None:
    """The argument comes from the run nearest the mean."""
    assert ar.representative(("low", "medium", "medium")) == 1  # mean 1.67
    assert ar.representative(("low", "low", "high")) == 0  # mean 1.67: low is 0.67 away, high 1.33
    assert ar.representative(("low", "high", "medium")) == 2  # mean 2: exact
    assert ar.representative(("high", "low", "medium")) == 2


def test_averaged_cases_keeps_the_representative_text_and_flags_splits() -> None:
    """A low/low/high split gets the nearest run's text and a flag."""
    runs = [
        {"A": {"risk": "low", "concern": "valuation", "argument": "a1"}},
        {"A": {"risk": "low", "concern": "valuation", "argument": "a2"}},
        {"A": {"risk": "high", "concern": "fundamentals", "argument": "a3"}},
    ]
    assert ar.averaged_cases(runs, "risk") == {"A": {"risk": "medium", "concern": "valuation", "argument": "a1", "split": True}}


def test_averaged_cases_needs_every_symbol_in_every_run() -> None:
    """A symbol missing from a run is an error, never silently dropped."""
    with pytest.raises(KeyError):
        ar.averaged_cases([{"A": {"conviction": "low", "argument": "x"}}, {}], "conviction")


def test_judge_context_shows_labels_and_text_only() -> None:
    """The judge sees labels and arguments, never the `split` flag, and a previous verdict only where one was logged."""
    logged = {
        "current_datetime": "2025-01-07T12:00:00-05:00",
        "stocks": [
            {"fact_sheet": {"symbol": "A"}, "note": "n1", "previous_verdict": {"verdict": "in"}, "bull": {}, "bear": {}},
            {"fact_sheet": {"symbol": "B"}, "note": "n2", "bull": {}, "bear": {}},
        ],
    }
    bull = {s: {"symbol": s, "conviction": "medium", "argument": "up", "split": True} for s in "AB"}
    bear = {s: {"symbol": s, "risk": "low", "concern": "none", "argument": "down", "split": False} for s in "AB"}
    params = SimpleNamespace(max_book_size=10, reason_max_chars=300)

    context = ar.judge_context(logged, bull, bear, params)

    first, second = context["stocks"]
    assert first["bull"] == {"conviction": "medium", "argument": "up"}
    assert first["bear"] == {"risk": "low", "concern": "none", "argument": "down"}
    assert first["previous_verdict"] == {"verdict": "in"} and "previous_verdict" not in second
    assert context["constraints"] == {"max_in": 10, "reason_max_chars": 300}
    assert context["current_datetime"] == logged["current_datetime"]


@pytest.mark.parametrize(
    ("d", "noise", "t", "expected"),
    [
        ([0.01, 0.02], [0.001, -0.001], 1.2, [True, True, True]),
        ([0.01, 0.02], [0.03, 0.03], 1.2, [True, True, False]),
        ([0.01, 0.02], [-0.03, -0.03], 1.0, [True, True, False]),
        ([-0.01, 0.0], [0.0, 0.0], None, [False, False, False]),
    ],
)
def test_gate(d: list[float], noise: list[float], t: float | None, expected: list[bool]) -> None:
    """The frozen rule: positive mean, t at least 1, mean beyond the size of the rerun noise."""
    assert ar.gate(d, noise, t) == expected


def test_in_return_is_none_without_an_in_stock() -> None:
    """An arm that puts nothing in has no return, not a zero one."""
    rows = {"A": SimpleNamespace(raw=0.05), "B": SimpleNamespace(raw=-0.01)}

    assert ar.in_return([{"symbol": "A", "verdict": "in"}, {"symbol": "B", "verdict": "in"}], rows) == pytest.approx(0.02)
    assert ar.in_return([{"symbol": "A", "verdict": "out"}], rows) is None


def test_paired_leaves_out_a_review_with_an_empty_arm() -> None:
    """The d series is averaged minus the mean of the two singles; a review with any arm empty is counted, not zeroed."""
    per = [
        {"single-1": 0.02, "single-2": 0.04, "averaged": 0.05},
        {"single-1": 0.02, "single-2": None, "averaged": 0.05},
    ]

    d, noise, left_out = ar.paired(per)

    assert d == [pytest.approx(0.02)] and noise == [pytest.approx(-0.02)] and left_out == 1


def test_split_by_outcome_counts_failed_reviews_toward_void() -> None:
    """A failed review is never scored and counts toward the void limit."""
    lines = [{"date": f"d{i}", "ok": i >= 6} for i in range(10)]

    done, failed = ar.split_by_outcome(lines)

    assert [line["date"] for line in done] == ["d6", "d7", "d8", "d9"] and failed == 6
    assert failed > ar.MAX_FAILED


@pytest.mark.parametrize(
    ("replayed", "failed", "tests", "expected"),
    [
        (40, 0, [True, True, True], "NOT FINISHED"),
        (109, 6, [], "VOID"),
        (109, 0, [], "NO VERDICT"),
        (109, 5, [True, True, True], "KEEP"),
        (109, 0, [True, False, True], "DROP"),
    ],
)
def test_verdict_needs_the_whole_run(replayed: int, failed: int, tests: list[bool], expected: str) -> None:
    """No KEEP or DROP before every review is replayed; too many failures void the replay even with nothing to test."""
    assert ar.verdict(replayed=replayed, total=109, failed=failed, tests=tests).startswith(expected)
