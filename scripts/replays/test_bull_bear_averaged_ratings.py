"""Tests of the averaged-ratings replay's pure helpers (run by hand: `uv run pytest scripts/replays/test_bull_bear_averaged_ratings.py`)."""

from __future__ import annotations

import importlib.util
from pathlib import Path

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
