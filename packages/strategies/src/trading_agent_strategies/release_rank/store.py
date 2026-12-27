"""What release_rank keeps on disk: its last review, and the labels of the shortlist."""

from __future__ import annotations

import logging
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

from trading_agent_framework.utils.log import ColorLogger
from trading_agent_strategies.common.json_state import InvalidState, JsonStateStore, is_int
from trading_agent_strategies.release_rank.scoring import LABELS, RATERS

logger = ColorLogger(logging.getLogger(__name__), "ReleaseRankStore")

STATE_VERSION = 1


@dataclass(frozen=True, slots=True)
class ReleaseRankState:
    """What one review leaves to the next.

    Attributes:
        last_completed: ISO market date of the last completed review.
        abandoned_streak: Abandoned reviews in a row.
        ratings: Stock of the last shortlist -> the `accession` of the release that was rated, and its `labels`.
    """

    last_completed: str | None = None
    abandoned_streak: int = 0
    ratings: dict[str, dict[str, Any]] = field(default_factory=dict)


def _decode(raw: dict[str, Any]) -> ReleaseRankState:
    last, streak, ratings = raw["last_completed"], raw["abandoned_streak"], raw["ratings"]
    if not (last is None or isinstance(last, str)) or not is_int(streak) or streak < 0:
        raise InvalidState
    for rating in ratings.values():
        labels = rating["labels"]
        if not isinstance(rating["accession"], str) or set(labels) != set(RATERS) or not set(labels.values()) <= set(LABELS):
            raise InvalidState
    return ReleaseRankState(last, streak, ratings)


class StateStore(JsonStateStore[ReleaseRankState]):
    """JSON store of the state."""

    def __init__(self, path: Path, *, fresh: bool = False) -> None:
        """Open the store; `fresh` deletes the file first, so a backtest never inherits the last run's state."""
        super().__init__(path, version=STATE_VERSION, empty=ReleaseRankState, decode=_decode, encode=asdict, log=logger, fresh=fresh)
