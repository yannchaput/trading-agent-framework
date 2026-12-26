"""Tests of the release_rank replay (run by hand: `uv run pytest scripts/replays/test_release_rank.py`)."""

from __future__ import annotations

import importlib.util
from datetime import date
from pathlib import Path
from typing import Any

import pandas as pd
import pytest

_SCRIPTS = Path(__file__).resolve().parents[1]


def _load(path: str) -> Any:
    spec = importlib.util.spec_from_file_location(Path(path).stem, _SCRIPTS / path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


sim = _load("bull_bear/book_sim.py")
rr = _load("replays/release_rank.py")


def test_simulate_trades_only_on_the_given_days() -> None:
    """Given trade days replace the weekly rule."""
    days = [date(2024, 1, d) for d in (2, 3, 4)]
    a = pd.DataFrame({"open": [10.0, 10.0, 20.0], "close": [10.0, 10.0, 20.0]}, index=days)
    asked = []

    def picks(day: date, held: set[str]) -> list[str]:
        asked.append(day)
        return ["A"]

    equity = sim.simulate({"A": a}, days, picks, weight=0.5, cost=0.0, trade_days=[days[1]])
    assert asked == [days[1]]
    assert list(equity) == [1.0, 1.0, 1.5]


# --- the rules -----------------------------------------------------------------------------------

RELEASE = "Revenue fell 12%\n to $3.1 billion.  We lowered our full\u2013year outlook, the company\u2019s second cut."
RATINGS = {"demand": "good", "cash": "mixed", "edge": "excellent"}


def cut(rater: str, label: str, quote: str = "We lowered our full-year outlook") -> dict[str, str]:
    """One skeptic cut."""
    return {"rater": rater, "label": label, "quote": quote}


@pytest.mark.parametrize(
    ("quote", "found"),
    [
        ("Revenue fell 12% to $3.1 billion", True),
        ("we lowered our full-year outlook, the company's second cut", True),
        ("Revenue fell 21% to $3.1 billion", False),
        ("Revenue", False),  # under 20 characters proves nothing
        ("", False),
    ],
)
def test_quote_found(quote: str, found: bool) -> None:
    """A quote counts only when the release says it."""
    assert rr.quote_found(quote, RELEASE) is found


def test_a_quoted_cut_lowers_the_label() -> None:
    """The skeptic lowers a label with a true quote."""
    assert rr.after_skeptic(RATINGS, [cut("demand", "poor")], RELEASE) == ({**RATINGS, "demand": "poor"}, 0)


@pytest.mark.parametrize("bad", [cut("demand", "weak", "an invented sentence, not there"), cut("cash", "good"), cut("edge", "excellent")])
def test_an_invented_quote_or_a_raise_changes_nothing(bad: dict[str, str]) -> None:
    """Invented quotes, raises and no-ops are refused and counted."""
    assert rr.after_skeptic(RATINGS, [bad], RELEASE) == (RATINGS, 1)


def test_total() -> None:
    """Labels count 1 to 5, worst to best."""
    assert rr.total(RATINGS) == 4 + 3 + 5


def test_pick_ranks_by_score_then_momentum() -> None:
    """Ties go to the better momentum rank."""
    assert rr.pick({"A": 9, "B": 12, "C": 9}, ["C", "A", "B"], set(), size=2) == ["B", "C"]


def test_pick_keeps_a_holding_through_rank_15_only() -> None:
    """A holding stays through score rank 15."""
    order = [f"S{n:02d}" for n in range(1, 21)]
    scores = {symbol: 20 - n for n, symbol in enumerate(order)}
    assert "S15" in rr.pick(scores, order, {"S15"})
    assert "S16" not in rr.pick(scores, order, {"S16"})
    assert len(rr.pick(scores, order, {"S15"})) == 10


def test_pick_with_few_scored_stocks() -> None:
    """An unscored stock is never picked, and the book may be short."""
    assert rr.pick({"A": 5}, ["B", "A"], {"B"}) == ["A"]
