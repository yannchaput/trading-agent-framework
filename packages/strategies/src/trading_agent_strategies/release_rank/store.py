"""What release_rank keeps on disk: its last review (`StateStore`), and every release it has scored (`ScoreStore`)."""

from __future__ import annotations

import json
import logging
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

from trading_agent_framework.utils.log import ColorLogger
from trading_agent_strategies.common.json_state import InvalidState, JsonStateStore, is_int
from trading_agent_strategies.common.run_log import RunLog
from trading_agent_strategies.release_rank.scoring import LABELS, RATERS

logger = ColorLogger(logging.getLogger(__name__), "ReleaseRankStore")

STATE_VERSION = 1


@dataclass(frozen=True, slots=True)
class ReleaseRankState:
    """What one review leaves to the next.

    Attributes:
        last_completed: ISO market date of the last completed review.
        abandoned_streak: Abandoned reviews in a row.
    """

    last_completed: str | None = None
    abandoned_streak: int = 0


def _decode(raw: dict[str, Any]) -> ReleaseRankState:
    last, streak = raw["last_completed"], raw["abandoned_streak"]
    if not (last is None or isinstance(last, str)) or not is_int(streak) or streak < 0:
        raise InvalidState
    return ReleaseRankState(last, streak)


class StateStore(JsonStateStore[ReleaseRankState]):
    """JSON store of the state."""

    def __init__(self, path: Path, *, fresh: bool = False) -> None:
        """Open the store; `fresh` deletes the file first, so a backtest never inherits the last run's state."""
        super().__init__(path, version=STATE_VERSION, empty=ReleaseRankState, decode=_decode, encode=asdict, log=logger, fresh=fresh)


class ScoreStore:
    """The labels of every release scored, one JSON line each, shared by all runs.

    A release never changes, so it is read once per model and version of the prompts. Delete the file to score again: after
    a change to the token limits, the temperature, `after_skeptic` or the text limits too, which the key does not hold.
    """

    def __init__(self, path: Path, *, model: str | None, prompts: str) -> None:
        """Read the scores this `model` gave with this version of the `prompts`."""
        self._key = {"model": model, "prompt_version": prompts}
        self._file = RunLog(path, what="release scores")
        self._labels: dict[str, dict[str, str]] = {}
        lines = path.read_text(encoding="utf-8").splitlines() if path.exists() else []
        for line in lines:
            try:
                saved = json.loads(line)
                if self._key.items() <= saved.items() and _valid_labels(saved["labels"]):
                    self._labels[saved["accession"]] = saved["labels"]
            except ValueError, KeyError, AttributeError:  # a line cut by a crash: that release is scored again
                continue

    def labels(self, accession: str) -> dict[str, str] | None:
        """The labels of a release, None when it was not scored yet."""
        return self._labels.get(accession)

    def add(self, accession: str, result: dict[str, Any]) -> None:
        """Keep the `result` of a scored release (its labels, and the facts and reasons for a reader)."""
        self._labels[accession] = result["labels"]
        self._file.append({"accession": accession, **self._key, **result})


def _valid_labels(labels: Any) -> bool:
    return isinstance(labels, dict) and set(labels) == set(RATERS) and all(label in LABELS for label in labels.values())
