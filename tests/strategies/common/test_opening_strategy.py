"""What every opening strategy gets from the base class: it only has to choose its trades."""

from __future__ import annotations

from collections.abc import Mapping
from datetime import date
from decimal import Decimal
from pathlib import Path

import pytest
from tests.strategies.orb.test_orb_strategy import DAY, DAYS, Rig, _trades

from trading_agent_framework.entities.enums import PositionSide
from trading_agent_strategies.common.opening.bars import Candidate, Pick
from trading_agent_strategies.common.opening.strategy import OpeningStrategy


class OneTrade(OpeningStrategy):
    """Buys 3 AAA above 101, whatever the candidates."""

    chosen: list[tuple[list[str], date]]

    def choose(self, candidates: Mapping[str, Candidate], previous_day: date) -> list[Pick]:
        self.chosen = [(sorted(candidates), previous_day)]
        return [Pick("AAA", PositionSide.LONG, Decimal("101"), Decimal("100.80"), Decimal(3), 3.0, 2.0)]


def test_a_strategy_only_chooses_its_trades(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    rig = Rig(tmp_path, monkeypatch)
    rig.trade_a_and_b(DAY)

    result = rig.run(strategy=OneTrade)

    assert isinstance(rig.strategy, OneTrade)
    assert rig.strategy.chosen == [(["AAA", "BBB"], DAYS[DAYS.index(DAY) - 1])]
    assert [trade[:4] for trade in _trades(result)] == [("AAA", "buy", "03-15 09:37", 3), ("AAA", "sell", "03-15 15:56", 3)]
