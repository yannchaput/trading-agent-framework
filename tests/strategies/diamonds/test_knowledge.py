from __future__ import annotations

from datetime import date

import pandas as pd
from scripts.diamonds import knowledge


def _frame(moves: dict[str, float], volume: float) -> pd.DataFrame:
    """One bar per month end; `moves` maps a month to its change."""
    closes, value = [], 100.0
    for change in moves.values():
        value *= 1 + change
        closes.append(value)
    return pd.DataFrame({"close": closes, "traded_close": closes, "traded_volume": volume}, index=pd.Index([date.fromisoformat(f"{month}-28") for month in moves]))


def test_questions_alternate_rises_and_falls_of_the_most_traded_stocks() -> None:
    frames = {
        "BIG": _frame({"2024-01": 0.0, "2024-02": 0.5, "2024-03": 0.0}, 1e6),
        "SMALL": _frame({"2024-01": 0.0, "2024-02": 0.9, "2024-03": 0.6}, 1e3),
        "FALLS": _frame({"2024-01": 0.0, "2024-02": -0.4, "2024-03": -0.4}, 1e4),
    }

    questions = knowledge.pick_questions(frames, ["2024-02", "2024-03"], 3)

    assert [(q.key, q.month, q.rose) for q in questions] == [("BIG", "2024-02", True), ("SMALL", "2024-02", True), ("FALLS", "2024-03", False)]


def test_an_answer_is_read_from_its_last_word() -> None:
    assert knowledge.read_answer("It could fall, but I think: ROSE.") is True
    assert knowledge.read_answer("**FELL**") is False
    assert knowledge.read_answer("I do not know") is None
