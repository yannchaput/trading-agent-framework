"""What fallout_defensive_swing_leveraged remembers between ticks and restarts: one `Sleeve` per sleeve name."""

from __future__ import annotations

from dataclasses import asdict
from datetime import date
from decimal import Decimal, InvalidOperation
from pathlib import Path
from typing import Any

from trading_agent_framework.utils.log import ColorLogger
from trading_agent_strategies.common.json_state import InvalidState, JsonStateStore, is_int
from trading_agent_strategies.fallout_defensive_swing_leveraged.rule import Mode, Sleeve

STATE_VERSION = 1


def _number(value: Any) -> Decimal:
    try:
        number = Decimal(value)
    except InvalidOperation as exc:  # an ArithmeticError, which the store does not catch
        raise InvalidState from exc
    if not number.is_finite() or number < 0:
        raise InvalidState
    return number


def _price(value: Any) -> Decimal | None:
    if value is None:
        return None
    price = _number(value)
    if price == 0:
        raise InvalidState
    return price


def _date(value: Any) -> date | None:
    return None if value is None else date.fromisoformat(value)


def _text(value: Any) -> str | None:
    if value is not None and not isinstance(value, str):
        raise InvalidState
    return value


def _sleeve(raw: dict[str, Any]) -> Sleeve:
    tier = raw["tier"]
    if tier is not None and not is_int(tier):
        raise InvalidState
    sleeve = Sleeve(
        mode=Mode(raw["mode"]),
        held=_text(raw["held"]),
        quantity=_number(raw["quantity"]),
        want=_text(raw["want"]),
        tier=tier,
        entry_price=_price(raw["entry_price"]),
        stop_price=_price(raw["stop_price"]),
        sale_price=_price(raw["sale_price"]),
        stop_session=_date(raw["stop_session"]),
        stop_order_id=_text(raw["stop_order_id"]),
        buyback_order_id=_text(raw["buyback_order_id"]),
        planned_session=_date(raw["planned_session"]),
        stop_refused_session=_date(raw["stop_refused_session"]),
        stop_placed_session=_date(raw["stop_placed_session"]),
        buyback_placed_session=_date(raw["buyback_placed_session"]),
        seen_price=_price(raw["seen_price"]),
        sold_session=_date(raw["sold_session"]),
    )
    # what the rule relies on, per mode
    owns = sleeve.held is not None and sleeve.quantity > 0
    if (
        (sleeve.mode is Mode.INVESTED and (not owns or sleeve.entry_price is None or sleeve.stop_price is None))
        or (sleeve.mode is Mode.PARKED and not owns)
        or (sleeve.mode is Mode.STOPPED and (sleeve.held is not None or sleeve.sale_price is None))
    ):
        raise InvalidState
    return sleeve


def _decode(raw: dict[str, Any]) -> dict[str, Sleeve]:
    return {name: _sleeve(sleeve) for name, sleeve in raw["sleeves"].items()}


def _encode(sleeves: dict[str, Sleeve]) -> dict[str, Any]:
    return {"sleeves": {name: asdict(sleeve) for name, sleeve in sleeves.items()}}


class StateStore(JsonStateStore[dict[str, Sleeve]]):
    """JSON store of the sleeves by name; amounts and dates are saved as strings."""

    def __init__(self, path: Path, *, log: ColorLogger, fresh: bool = False) -> None:
        """Open the store.

        Args:
            path: State file.
            log: Logger for warnings about an unreadable or invalid file.
            fresh: Delete any existing file first, so a backtest never inherits the last run's state.
        """
        # `atomic_write_json` writes Decimal and date through `str`, which `_decode` reads back
        super().__init__(path, version=STATE_VERSION, empty=dict, decode=_decode, encode=_encode, log=log, fresh=fresh)
