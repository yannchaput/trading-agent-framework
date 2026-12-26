"""Tests of the release_rank replay (run by hand: `uv run pytest scripts/replays/test_release_rank.py`)."""

from __future__ import annotations

import importlib.util
from datetime import date
from pathlib import Path
from typing import Any

import pandas as pd

_SCRIPTS = Path(__file__).resolve().parents[1]


def _load(path: str) -> Any:
    spec = importlib.util.spec_from_file_location(Path(path).stem, _SCRIPTS / path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


sim = _load("bull_bear/book_sim.py")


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
