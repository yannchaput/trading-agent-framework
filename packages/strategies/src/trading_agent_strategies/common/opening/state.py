"""What an opening strategy must not forget when its process dies: the day, the month's list and every order it answers for, in one JSON file."""

from __future__ import annotations

import fcntl
import json
from dataclasses import asdict, dataclass, field
from datetime import date, datetime
from decimal import Decimal
from pathlib import Path
from typing import IO, Any

from trading_agent_framework.entities.asset import Asset
from trading_agent_framework.entities.enums import OrderIntent, OrderSide, OrderType, PositionSide
from trading_agent_framework.entities.order import Order
from trading_agent_framework.utils.errors import FatalStrategyError
from trading_agent_strategies.common.opening.bars import Pick
from trading_agent_strategies.common.opening.lost_orders import SentOrder
from trading_agent_strategies.common.opening.trades import OpeningTrade

VERSION = 2


@dataclass(kw_only=True)
class OpeningState:
    """The saved state.

    Attributes:
        day: The last day whose entries were begun, or given up: it gets no other entry.
        month: Month of `month_list`, "YYYY-MM".
        month_list: The stocks ranked for that month.
        trades: The trades that are not finished, by symbol.
        sent: The orders without an answer.
        cancelled_at: When the orders whose end is not confirmed were cancelled.
    """

    day: date | None = None
    month: str = ""
    month_list: list[str] = field(default_factory=list)
    trades: dict[str, OpeningTrade] = field(default_factory=dict)
    sent: list[SentOrder] = field(default_factory=list)
    cancelled_at: dict[str, datetime] = field(default_factory=dict)


def lock_state(path: Path, name: str) -> IO[str]:
    """Keep every other process away from this state file until the handle returned is closed, or this process dies.

    Args:
        path: The state file.
        name: The strategy's name, for the error.

    Raises:
        FatalStrategyError: Another process holds it: both would send every entry.
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    handle = path.with_suffix(".lock").open("w")
    try:
        fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError as exc:
        handle.close()
        raise FatalStrategyError(f"another {name} process is running with {path} and follows its trades: stop it before you start this one") from exc
    return handle


def load_state(path: Path, name: str) -> OpeningState:
    """The saved state, an empty one when there is no file.

    Args:
        path: The state file.
        name: The strategy's name, for the error.

    Raises:
        FatalStrategyError: The file cannot be read. It may name open positions, so it is never taken for an empty one.
    """
    try:
        saved = json.loads(path.read_text(encoding="utf-8"))
        if saved["version"] != VERSION:
            raise ValueError(f"version {saved['version']} instead of {VERSION}")
        return _decode(saved)
    except FileNotFoundError:
        return OpeningState()
    except (OSError, ValueError, KeyError, TypeError, AttributeError, ArithmeticError) as exc:
        raise FatalStrategyError(
            f"{name}'s state file {path} cannot be read ({type(exc).__name__}: {exc}). It may name open trades: "
            f"check the account for positions and orders of {name}, close them by hand, then move the file away and start again"
        ) from exc


def encode_state(state: OpeningState) -> dict[str, Any]:
    """The JSON object of a state; `atomic_write_json` writes money and dates as text."""
    return {
        "version": VERSION,
        "day": state.day,
        "month": state.month,
        "month_list": list(state.month_list),
        "trades": {symbol: asdict(trade) for symbol, trade in state.trades.items()},
        "sent": [_encode_order(sent.order) | {"at": sent.at, "pick": None if sent.pick is None else asdict(sent.pick)} for sent in state.sent],
        "cancelled_at": dict(state.cancelled_at),
    }


def _encode_order(order: Order) -> dict[str, Any]:
    """What is needed to find the order again and to take it over."""
    names = ("strategy_name", "side", "order_type", "quantity", "limit_price", "stop_price", "intent", "client_order_id", "identifier")
    return {"symbol": order.asset.symbol, **{name: getattr(order, name) for name in names}}


def _decode(saved: dict[str, Any]) -> OpeningState:
    """The state of a JSON object; raises when anything is missing or is not what it should be."""
    return OpeningState(
        day=None if saved["day"] is None else date.fromisoformat(saved["day"]),
        month=saved["month"],
        month_list=list(saved["month_list"]),
        trades={symbol: _decode_trade(trade) for symbol, trade in saved["trades"].items()},
        sent=[_decode_sent(sent) for sent in saved["sent"]],
        cancelled_at={identifier: datetime.fromisoformat(at) for identifier, at in saved["cancelled_at"].items()},
    )


def _decode_trade(saved: dict[str, Any]) -> OpeningTrade:
    """One trade."""
    values = {
        "side": PositionSide(saved["side"]),
        "entry_type": OrderType(saved["entry_type"]),
        "day": date.fromisoformat(saved["day"]),
        "entry_price": None if saved["entry_price"] is None else Decimal(saved["entry_price"]),
        "exits": {identifier: (Decimal(shares), Decimal(dollars)) for identifier, (shares, dollars) in saved["exits"].items()},
        **{name: Decimal(saved[name]) for name in ("entry_level", "stop_price", "quantity", "entered")},
    }
    return OpeningTrade(**{**saved, **values})


def _decode_sent(saved: dict[str, Any]) -> SentOrder:
    """One order without an answer."""
    order = Order(
        saved["strategy_name"],
        Asset(saved["symbol"]),
        OrderSide(saved["side"]),
        order_type=OrderType(saved["order_type"]),
        quantity=Decimal(saved["quantity"]),
        limit_price=None if saved["limit_price"] is None else Decimal(saved["limit_price"]),
        stop_price=None if saved["stop_price"] is None else Decimal(saved["stop_price"]),
        intent=OrderIntent(saved["intent"]),
        client_order_id=saved["client_order_id"],
        identifier=saved["identifier"],
    )
    pick = saved["pick"]
    if pick is not None:
        amounts = {name: Decimal(pick[name]) for name in ("entry", "stop", "quantity")}
        pick = Pick(**{**pick, "side": PositionSide(pick["side"]), "entry_type": OrderType(pick["entry_type"]), **amounts})
    return SentOrder(order, datetime.fromisoformat(saved["at"]), pick)
