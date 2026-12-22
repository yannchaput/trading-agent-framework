"""What ray_dalio keeps between sessions: the disagreement agent's last baskets and the day code last traded."""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import date, timedelta
from pathlib import Path
from typing import Any

from trading_agent_framework.utils.log import ColorLogger
from trading_agent_strategies.common.json_state import InvalidState, JsonStateStore, valid_weights

BASKETS_KEPT = 10  # sessions averaged into the weekly target
MAX_BASKET_AGE = timedelta(days=30)


@dataclass
class BasketState:
    """The baskets by session day, oldest first, and the last day the book was traded (None: never)."""

    baskets: dict[date, dict[str, float]] = field(default_factory=dict)
    traded_on: date | None = None

    def add(self, day: date, basket: dict[str, float]) -> None:
        """Keep the basket of `day` (a second one the same day replaces it) and forget those older than the last ten."""
        self.baskets[day] = basket
        self.baskets = dict(sorted(self.baskets.items())[-BASKETS_KEPT:])

    def drop_old(self, today: date) -> None:
        """Forget the baskets older than 30 days: after a long stop they are opinions on another market."""
        self.baskets = {day: basket for day, basket in self.baskets.items() if today - day <= MAX_BASKET_AGE}

    def last_basket(self) -> dict[str, float]:
        """The latest basket, empty when there is none."""
        return next(reversed(self.baskets.values()), {})


def _decode(raw: dict[str, Any]) -> BasketState:
    if not all(valid_weights(basket) for basket in raw["baskets"].values()):
        raise InvalidState("a basket is not a map of symbols to weights")
    traded_on = raw["traded_on"]
    return BasketState(
        baskets={date.fromisoformat(day): basket for day, basket in raw["baskets"].items()},
        traded_on=None if traded_on is None else date.fromisoformat(traded_on),
    )


def _encode(state: BasketState) -> dict[str, Any]:
    return {
        "baskets": {day.isoformat(): basket for day, basket in state.baskets.items()},
        "traded_on": None if state.traded_on is None else state.traded_on.isoformat(),
    }


def basket_store(path: Path, *, log: ColorLogger, fresh: bool) -> JsonStateStore[BasketState]:
    """The state file; `fresh` deletes it first (a backtest starts empty)."""
    return JsonStateStore(path, version=1, empty=BasketState, decode=_decode, encode=_encode, log=log, fresh=fresh)
