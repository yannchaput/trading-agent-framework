"""The live universe file as paper and live trading read it."""

import json
from pathlib import Path

import pytest

from trading_agent_strategies.cross_momentum import utils


@pytest.mark.parametrize("key", ["built", "date"])  # `date`: files saved before the header was shared with the history
def test_the_universe_date_reads_both_formats(key: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    path = tmp_path / "us_stock_universe.json"
    path.write_text(json.dumps({key: "2026-12-21", "symbols": ["AAPL"]}))
    monkeypatch.setattr(utils, "_UNIVERSE_FILE", path)

    last = utils.get_cross_momentum_universe_last_date()

    assert last is not None and last.date().isoformat() == "2026-12-21"
    assert utils.load_cross_momentum_universe() == ["AAPL"]
