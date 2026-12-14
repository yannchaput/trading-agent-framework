from __future__ import annotations

import json
import logging
from dataclasses import replace
from datetime import date
from decimal import Decimal as D
from pathlib import Path
from typing import Any

import pytest

from trading_agent_framework.utils.log import ColorLogger
from trading_agent_strategies.fallout_defensive_swing_leveraged.rule import Mode, Sleeve, SleeveParams, on_entry_fill, plan_session
from trading_agent_strategies.fallout_defensive_swing_leveraged.store import StateStore


def _full(mode: Mode, fund: str) -> Sleeve:
    return Sleeve(
        mode=mode,
        held=fund,
        quantity=D("12"),
        want=fund,
        tier=2,
        below_ema=True,
        entry_price=D("92.28"),
        seen_price=D("97.50"),
        stop_price=D("85.10"),
        sale_price=D("80.00"),
        stop_session=date(2026, 11, 4),
        stop_order_id="stop-1",
        buyback_order_id="buy-1",
        planned_session=date(2026, 11, 5),
        stop_placed_session=date(2026, 11, 4),
        buyback_placed_session=date(2026, 11, 5),
    )


SAVED = {"spy": _full(Mode.INVESTED, "SSO"), "qqq": _full(Mode.INVESTED, "QLD")}


def _store(path: Path, *, fresh: bool = False) -> StateStore:
    return StateStore(path, log=ColorLogger(logging.getLogger(__name__), "test"), fresh=fresh)


def test_round_trip_keeps_every_field(tmp_path: Path) -> None:
    store = _store(tmp_path / "state.json")
    store.save(SAVED)

    assert store.load() == SAVED


def test_round_trip_of_default_and_stopped_sleeves(tmp_path: Path) -> None:
    sleeves = {"spy": Sleeve(), "qqq": Sleeve(mode=Mode.STOPPED, tier=1, sale_price=D("50"))}
    store = _store(tmp_path / "state.json")
    store.save(sleeves)

    assert store.load() == sleeves


def test_invested_without_stop_round_trips(tmp_path: Path) -> None:
    sleeves = {"spy": replace(SAVED["spy"], stop_price=None)}
    store = _store(tmp_path / "state.json")
    store.save(sleeves)

    assert store.load() == sleeves


def test_a_stopless_1x_still_loads_after_its_index_closes_back_above_the_ema(tmp_path: Path) -> None:
    params = SleeveParams(funds={1: "SPY", 2: "SSO"}, stop_atr=D("1.0"), buyback_dip=D("0.01"), buyback_days=7)
    bought = on_entry_fill(plan_session(Sleeve(), 1, date(2026, 3, 2), params, below_ema=True), "SPY", D("10"), D("100"), D("2"), params)
    recovered = plan_session(bought, 1, date(2026, 3, 3), params, below_ema=False)
    store = _store(tmp_path / "state.json")
    store.save({"spy": recovered})

    assert store.load() == {"spy": recovered}
    assert recovered.stop_price is None


def test_a_file_without_below_ema_loads_it_as_false(tmp_path: Path) -> None:
    path = tmp_path / "state.json"
    store = _store(path)
    store.save(SAVED)
    raw = json.loads(path.read_text(encoding="utf-8"))
    del raw["sleeves"]["spy"]["below_ema"]
    path.write_text(json.dumps(raw), encoding="utf-8")

    assert store.load()["spy"].below_ema is False


def test_missing_file_is_empty(tmp_path: Path) -> None:
    assert _store(tmp_path / "state.json").load() == {}


def test_fresh_wipes_the_file(tmp_path: Path) -> None:
    path = tmp_path / "state.json"
    _store(path).save(SAVED)

    assert _store(path, fresh=True).load() == {}
    assert not path.exists()


@pytest.mark.parametrize(
    ("sleeve", "changes"),
    [
        ("spy", {"mode": "nope"}),
        ("spy", {"below_ema": "yes"}),
        ("spy", {"stop_price": None, "below_ema": False}),  # only a 1x fund bought under its EMA has no stop
        ("spy", {"held": None}),
        ("spy", {"entry_price": None}),
        ("spy", {"quantity": "0"}),
        ("spy", {"quantity": "-1"}),
        ("spy", {"quantity": "NaN"}),
        ("spy", {"quantity": "abc"}),
        ("spy", {"entry_price": "0"}),
        ("spy", {"seen_price": "0"}),
        ("spy", {"stop_price": "-3"}),
        ("spy", {"sale_price": "Infinity"}),
        ("spy", {"mode": "stopped"}),  # still holds a fund
        ("spy", {"mode": "stopped", "held": None, "sale_price": None}),
        ("qqq", {"held": None}),
        ("qqq", {"quantity": "0"}),
        ("spy", {"held": 3}),
        ("spy", {"tier": "2"}),
    ],
)
def test_invalid_sleeve_is_rejected(tmp_path: Path, caplog: pytest.LogCaptureFixture, sleeve: str, changes: dict[str, Any]) -> None:
    path = tmp_path / "state.json"
    store = _store(path)
    store.save(SAVED)
    raw = json.loads(path.read_text(encoding="utf-8"))
    raw["sleeves"][sleeve].update(changes)
    path.write_text(json.dumps(raw), encoding="utf-8")

    assert store.load() == {}
    assert "not a valid state" in caplog.text
