"""Until which month does the model remember what stocks did? A backtest before that month can profit from memory.

Asks the configured model, without any tool, whether well-known stocks rose or fell sharply in a month. Guessing gives 50%.

Run from the repo root; it needs the model server and the built all-stocks universe:
uv run --env-file env/.env.<strategy>.backtesting python -m scripts.diamonds.knowledge [--questions 40]
"""

from __future__ import annotations

import argparse
import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from datetime import date

import pandas as pd
from scripts.diamonds.decision import load_frames

from trading_agent_framework.agents.config import LLMCredentials
from trading_agent_framework.agents.manager import AgentManager
from trading_agent_strategies.common.all_stocks.build import ensure_all_stocks

FIRST, LAST = date(2024, 1, 1), date(2026, 11, 30)
LARGE_MOVE = 0.25
SYSTEM = "You are tested on what you remember of the US stock market. You have no tools and no data. When you do not remember, guess."


@dataclass(frozen=True, slots=True)
class Question:
    """A stock that moved a lot in a month.

    Attributes:
        key: Company in the universe.
        month: As YYYY-MM.
        rose: Whether it rose.
    """

    key: str
    month: str
    rose: bool


def pick_questions(frames: Mapping[str, pd.DataFrame], months: Sequence[str], count: int) -> list[Question]:
    """The most traded stocks that moved at least 25% in a month, rises and falls in turn, spread evenly over the months."""
    moves: dict[str, list[tuple[float, str, bool]]] = {month: [] for month in months}
    for key, frame in frames.items():
        by_month = frame.assign(month=[f"{day:%Y-%m}" for day in frame.index], dollars=frame["traded_close"] * frame["traded_volume"]).groupby("month")
        change, dollars = by_month["close"].last().pct_change(), by_month["dollars"].mean()
        for month in change.index[change.abs() >= LARGE_MOVE].intersection(months):
            moves[month].append((dollars[month], key, bool(change[month] > 0)))
    questions: list[Question] = []
    rose, used = True, set[str]()
    while len(questions) < count:
        added = 0
        for month in months:
            found = max((move for move in moves[month] if move[2] is rose and move[1] not in used), default=None)
            if found is not None and len(questions) < count:
                questions.append(Question(found[1], month, rose))
                used.add(found[1])
                added += 1
                rose = not rose
        if not added:
            break
    return sorted(questions, key=lambda question: question.month)


def read_answer(text: str) -> bool | None:
    """True for rose, False for fell, None without either."""
    words = re.findall(r"\b(ROSE|FELL)\b", text.upper())
    return words[-1] == "ROSE" if words else None


def main() -> None:
    """Ask, and print the share of right answers per quarter."""
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--questions", type=int, default=40)
    args = parser.parse_args()

    built = ensure_all_stocks(FIRST, LAST)
    tickers = {listing.key: listing.ticker for listing in built.listings}
    months = [f"{month:%Y-%m}" for month in pd.date_range(FIRST, LAST, freq="MS")]
    manager = AgentManager(LLMCredentials.from_env)
    model = manager.create(name="memory", system_prompt=SYSTEM, max_output_tokens=8192)
    rows = []
    for question in pick_questions(load_frames(built, LAST), months, args.questions):
        ticker = tickers[question.key]
        task = f"In {date.fromisoformat(question.month + '-01'):%B %Y}, the US stock {ticker} moved by more than 25%. Did it rise or fall? End with one word: ROSE or FELL."
        answer = read_answer(model.run(task).output)
        rows.append({"quarter": str(pd.Period(question.month, "Q")), "right": answer is question.rose, "no answer": answer is None})
        print(question.month, ticker, "rose" if question.rose else "fell", "->", {True: "rose", False: "fell", None: "no answer"}[answer], flush=True)
    table = pd.DataFrame(rows).groupby("quarter").agg(questions=("right", "size"), right=("right", "mean"), no_answer=("no answer", "sum"))
    print(f"\n{table.to_string(float_format='{:.0%}'.format)}\n\nAll: {pd.DataFrame(rows)['right'].mean():.0%} right; guessing gives 50%")


if __name__ == "__main__":
    main()
