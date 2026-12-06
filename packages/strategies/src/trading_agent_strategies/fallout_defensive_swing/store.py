"""What fallout_defensive_swing remembers between ticks and restarts: its `SwingState`."""

from __future__ import annotations

from dataclasses import asdict
from datetime import date
from pathlib import Path
from typing import Any

from trading_agent_framework.utils.log import ColorLogger
from trading_agent_strategies.common.json_state import InvalidState, JsonStateStore, parse_decimal
from trading_agent_strategies.fallout_defensive_swing.rule import Phase, SwingState

STATE_VERSION = 1


def _decode(raw: dict[str, Any]) -> SwingState:
    phase, basis, last_sale = Phase(raw["phase"]), raw["basis"], raw["last_sale_session"]
    state = SwingState(
        phase=phase,
        basis=None if basis is None else parse_decimal(basis, positive=True),
        sale_prices={symbol: parse_decimal(price, positive=True) for symbol, price in raw["sale_prices"].items()},
        last_sale_session=None if last_sale is None else date.fromisoformat(last_sale),
        selling=raw["selling"],
    )
    # the two things `decide` relies on
    if not isinstance(state.selling, bool) or (phase is Phase.HOLDING and state.basis is None) or (phase is Phase.CASH and not state.sale_prices):
        raise InvalidState
    return state


class StateStore(JsonStateStore[SwingState]):
    """JSON store of the `SwingState`; amounts and dates are saved as strings."""

    def __init__(self, path: Path, *, log: ColorLogger, fresh: bool = False) -> None:
        """Open the store.

        Args:
            path: State file.
            log: Logger for warnings about an unreadable or invalid file.
            fresh: Delete any existing file first, so a backtest never inherits the last run's state.
        """
        # `atomic_write_json` writes Decimal and date through `str`, which `_decode` reads back
        super().__init__(path, version=STATE_VERSION, empty=SwingState, decode=_decode, encode=asdict, log=log, fresh=fresh)
